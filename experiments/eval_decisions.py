"""Decision quality on held-out positions (docs/plans/PLAN_LORA_V3B.md, section 4A).

    python experiments/eval_decisions.py --positions data/sft_v3b/gate.jsonl --out results/ft_eval_sa \
        --system "SA-v3B prompted|sa|forecasts|qwen2.5:3b-instruct" \
        --system "SA-v3B fine-tuned|sa|forecasts|cuemind-sa-v3b" \
        --system "MA-v3B fine-tuned|ma|forecasts|cuemind-offense,cuemind-position,cuemind-risk,cuemind-coordinator" \
        --compare "SA-v3B fine-tuned,SA-v3B prompted" --control "SA-v3B our conversion,SA-v3B prompted"

Every system decides on the same positions through the same policy code as in games, at its own
information level (the candidate lines are rendered as a game at that level renders them). Two
rules without an LLM are always included: the geometric fallback rule, and the shot with the
highest EV computed only from the numbers printed in v3-B prompts (shows how far those numbers
determine Stat's choice).

Per system: how often it picks Stat's best shot (Wilson CI), mean EV regret (EV of Stat's best
minus EV of the chosen shot; bootstrap CI), fallbacks, calls; for teams also each specialist's
first pick against its role label and unanimity. Pairs (--compare): McNemar exact test on
agreement, paired bootstrap CI of the regret difference. Every pick is saved (picks.jsonl).

Exit 11 (technical failure) if a system has more than --max-fallback fallbacks, or if a
--control pair (our conversion of the base model vs the base model) differs significantly
(McNemar p < 0.01). Performance never stops the run.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from cuemind.candidates.model import Candidate
from cuemind.llm import promptlib as P
from cuemind.policies.base import DecisionContext, fallback_choice
from cuemind.policies.registry import make_policy
from cuemind.sim.state import TableState
from cuemind.train.labels import labels
from cuemind.train.sft import with_info


def wilson(k: int, n: int, z: float = 1.959964) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    p, d = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 3), round(c + h, 3)]


def boot_ci(xs: list[float], reps: int = 10000, seed: int = 0) -> list[float]:
    rng = random.Random(seed)
    n = len(xs)
    means = sorted(sum(rng.choice(xs) for _ in range(n)) / n for _ in range(reps))
    return [round(means[int(0.025 * reps)], 4), round(means[int(0.975 * reps) - 1], 4)]


def mcnemar_p(a: list[bool], b: list[bool]) -> float:
    """Exact two-sided McNemar test on paired successes."""
    n01 = sum(x and not y for x, y in zip(a, b))
    n10 = sum(y and not x for x, y in zip(a, b))
    n = n01 + n10
    if n == 0:
        return 1.0
    k = min(n01, n10)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def shown_ev(c: Candidate) -> float:
    """EV from the numbers a v3-B prompt prints (whole percents, two-decimal ease and threat;
    keeping the turn approximated by potting the called ball)."""
    r = c.rollouts
    pp, ps, pf = round(r.p_pot, 2), round(r.p_scratch, 2), round(r.p_foul, 2)
    ne, ot = round(r.next_ease, 2), round(r.opp_threat, 2)
    keep = pp if c.shot_type == "pot" else 0.0
    return pp * (1 + 0.5 * ne) - 1.5 * ps - 1.0 * (pf - ps) - 0.6 * (1 - keep) * ot


class Rule:
    def __init__(self, name: str, fn):
        self.name, self.fn = name, fn

    def decide(self, ctx: DecisionContext):
        from cuemind.policies.base import Decision
        return Decision(shot_id=self.fn(ctx.candidates).shot_id, intent="offense")


def numbers_rule(cands: list[Candidate]) -> Candidate:
    return min(cands, key=lambda c: (-shown_ev(c), c.shot_id))


def parse_system(spec: str) -> tuple[str, str, str, object]:
    name, kind, info, model = spec.split("|")
    if kind == "sa":
        pol = make_policy("sa", llm=ARGS.llm, model=model)
    elif "," in model:
        off, pos, risk, coord = model.split(",")
        pol = make_policy("ma", llm=ARGS.llm, role_models={"offense": off, "position": pos,
                                                           "safety": risk, "coordinator": coord})
    else:
        pol = make_policy("ma", llm=ARGS.llm, model=model)
    return name, kind, info, pol


def evaluate(name: str, info: str, policy, rows: list[dict], workers: int) -> tuple[dict, list[dict]]:
    def one(r: dict):
        ctx = DecisionContext(state=TableState.model_validate(r["state"]),
                              candidates=[Candidate.model_validate(c) for c in r["candidates"]],
                              history=r["history"], game_id=r["game_id"], ball_in_hand=r["ball_in_hand"],
                              request_tag=f"eval:{r['game_id']}:{r['shot_index']}")
        ctx = with_info(ctx, info)
        return policy.decide(ctx)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        decs = list(ex.map(one, rows))
    picks = []
    for r, d in zip(rows, decs):
        lab = labels([Candidate.model_validate(c) for c in r["candidates"]],
                     tag=f"{r['game_id']}:{r['shot_index']}")
        sl = d.trace.get("shortlists") if d.trace else None
        picks.append({"system": name, "pos": f"{r['game_id']}:{r['shot_index']}", "shot_id": d.shot_id,
                      "best": lab.best, "hit": d.shot_id == lab.best,
                      "regret": round(lab.ev[lab.best] - lab.ev[d.shot_id], 6), "fallback": d.fallback,
                      "calls": (d.usage or {}).get("calls", 0),
                      "cached_calls": (d.usage or {}).get("cached_calls", 0),
                      "shortlists": sl, "unanimous": (d.trace or {}).get("unanimous"), "top": r["top"]})
    n = len(picks)
    k = sum(p["hit"] for p in picks)
    regrets = [p["regret"] for p in picks]
    res = {"system": name, "info": info, "positions": n, "agree_best": round(k / n, 3),
           "agree_best_ci": wilson(k, n), "regret": round(sum(regrets) / n, 4), "regret_ci": boot_ci(regrets),
           "fallback_rate": round(sum(p["fallback"] for p in picks) / n, 3),
           "calls_per_decision": round(sum(p["calls"] for p in picks) / n, 2),
           "cached_calls": int(sum(p["cached_calls"] for p in picks))}
    if any(p["shortlists"] for p in picks):
        for role in P.PERSPECTIVES:
            first = sum(bool(p["shortlists"] and p["shortlists"].get(role))
                        and p["shortlists"][role][0]["shot_id"] == p["top"][role][0] for p in picks)
            res[f"{role}_first_agree"] = round(first / n, 3)
        res["unanimous_rate"] = round(sum(bool(p["unanimous"]) for p in picks) / n, 3)
        res["stat_best_nominated"] = round(sum(
            bool(p["shortlists"]) and any(x["shot_id"] == p["best"] for sl in p["shortlists"].values() for x in sl)
            for p in picks) / n, 3)
    print(json.dumps(res), flush=True)
    return res, picks


def compare(a: str, b: str, picks: dict[str, list[dict]]) -> dict:
    pa, pb = picks[a], picks[b]
    assert [p["pos"] for p in pa] == [p["pos"] for p in pb]
    d = [x["regret"] - y["regret"] for x, y in zip(pa, pb)]
    return {"a": a, "b": b, "agree_diff": round(sum(x["hit"] for x in pa) / len(pa) - sum(y["hit"] for y in pb) / len(pb), 3),
            "mcnemar_p": round(mcnemar_p([x["hit"] for x in pa], [y["hit"] for y in pb]), 5),
            "regret_diff": round(sum(d) / len(d), 4), "regret_diff_ci": boot_ci(d)}


def main(argv: list[str] | None = None) -> int:
    global ARGS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--positions", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--teacher-labels", default=None,
                    help="Stat+ label file (docs/plans/PLAN_STAT_PLUS.md); default: Stat's choice")
    ap.add_argument("--system", action="append", default=[], help="name|sa or ma|geometry or forecasts|model(s)")
    ap.add_argument("--compare", action="append", default=[], help="A,B (system names)")
    ap.add_argument("--control", action="append", default=[], help="A,B: must not differ (technical check)")
    ap.add_argument("--max-fallback", type=float, default=0.05)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--llm", default="ollama", help="ollama, or fake (offline test)")
    ARGS = a = ap.parse_args(argv)
    from cuemind.train.labels import set_teacher
    set_teacher(a.teacher_labels)

    rows = [json.loads(line) for line in open(a.positions, encoding="utf-8") if line.strip()]
    if a.limit:
        rows = rows[:a.limit]
    systems = [("Geometric rule (no LLM)", "geometry", Rule("geo", fallback_choice)),
               ("Numbers-only rule (no LLM)", "forecasts", Rule("numbers", numbers_rule))]
    systems += [(n, info, pol) for n, _, info, pol in map(parse_system, a.system)]
    results, picks = [], {}
    for name, info, pol in systems:
        res, pk = evaluate(name, info, pol, rows, a.workers)
        results.append(res)
        picks[name] = pk
    comparisons = [compare(*c.split(","), picks) for c in a.compare]
    controls = [compare(*c.split(","), picks) for c in a.control]

    failures = [f"{r['system']}: fallbacks {r['fallback_rate']:.1%}" for r in results
                if r["fallback_rate"] > a.max_fallback]
    failures += [f"control {c['a']} vs {c['b']}: McNemar p = {c['mcnemar_p']}" for c in controls
                 if c["mcnemar_p"] < 0.01]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "eval.json").write_text(json.dumps({"positions_file": a.positions, "n": len(rows), "results": results,
                                               "comparisons": comparisons, "controls": controls,
                                               "technical_failures": failures}, indent=2), encoding="utf-8")
    with open(out / "picks.jsonl", "w", encoding="utf-8") as f:
        for pk in picks.values():
            for p in pk:
                f.write(json.dumps(p) + "\n")
    lines = [f"Held-out positions: {len(rows)}"]
    for r in results:
        line = (f"{r['system']:<30} picks Stat's best {r['agree_best']:.1%} {r['agree_best_ci']}, "
                f"EV regret {r['regret']:.3f} {r['regret_ci']}, fallbacks {r['fallback_rate']:.1%}, "
                f"{r['calls_per_decision']} calls")
        if "offense_first_agree" in r:
            line += (" | first pick = role label: " + ", ".join(f"{p} {r[f'{p}_first_agree']:.0%}" for p in P.PERSPECTIVES)
                     + f"; unanimous {r['unanimous_rate']:.0%}; Stat's best nominated {r['stat_best_nominated']:.0%}")
        lines.append(line)
    for c in comparisons + controls:
        lines.append(f"{c['a']} vs {c['b']}: agreement {c['agree_diff']:+.1%} (McNemar p = {c['mcnemar_p']:.4f}), "
                     f"regret {c['regret_diff']:+.3f} {c['regret_diff_ci']}")
    lines += [f"TECHNICAL FAILURE: {x}" for x in failures] or ["technical checks passed"]
    (out / "eval.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 11 if failures else 0


ARGS: argparse.Namespace

if __name__ == "__main__":
    sys.exit(main())
