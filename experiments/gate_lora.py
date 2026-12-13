"""Gate before any LoRA game (docs/plans/PLAN_LORA_3B.md, section 4).

    python experiments/gate_lora.py --gate data/sft/gate.jsonl --out results/lora_gate \
        --base qwen2.5:3b-instruct --control cuemind-base --sa cuemind-sa \
        --roles cuemind-offense,cuemind-position,cuemind-risk,cuemind-coordinator --threshold 0.35

Every system decides on the held-out gate positions through the same policy code as in games.
Reported: agreement with Stat's choice (SA, MA), each specialist's first pick against its own
role label and the overlap of its top 3, fallbacks and calls. The gate passes if SA-LoRA agrees
with Stat's exact shot in at least --threshold of the positions. `--control` is the base model
run through our own convert/quantize path; it should agree about as often as --base.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from cuemind.candidates.model import Candidate
from cuemind.llm import promptlib as P
from cuemind.policies.base import DecisionContext, fallback_choice
from cuemind.policies.registry import make_policy
from cuemind.sim.state import TableState


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p, d = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(c - h, 3), round(c + h, 3)


def contexts(path: str) -> list[tuple[dict, DecisionContext]]:
    out = []
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        ctx = DecisionContext(state=TableState.model_validate(r["state"]),
                              candidates=[Candidate.model_validate(c) for c in r["candidates"]],
                              history=r["history"], game_id=r["game_id"],
                              ball_in_hand=r["ball_in_hand"],
                              request_tag=f"gate:{r['game_id']}:{r['shot_index']}")
        out.append((r, ctx))
    return out


def evaluate(name: str, policy, rows, workers: int) -> dict:
    with ThreadPoolExecutor(max_workers=workers) as ex:
        decs = list(ex.map(lambda rc: policy.decide(rc[1]), rows))
    n = len(rows)
    hit = sum(d.shot_id == r["best"] for (r, _), d in zip(rows, decs))
    res = {"system": name, "positions": n, "agree_best": round(hit / n, 3), "agree_best_ci": wilson(hit, n),
           "fallback_rate": round(sum(d.fallback for d in decs) / n, 3),
           "calls_per_decision": round(sum(d.usage.get("calls", 0) for d in decs) / n, 2),
           "cached_calls": int(sum(d.usage.get("cached_calls", 0) for d in decs))}
    if any("shortlists" in d.trace for d in decs):
        for role in P.PERSPECTIVES:
            first = overlap = 0
            for (r, _), d in zip(rows, decs):
                picks = [p["shot_id"] for p in d.trace.get("shortlists", {}).get(role, [])]
                first += bool(picks) and picks[0] == r["top"][role][0]
                overlap += len(set(picks) & set(r["top"][role])) / len(r["top"][role])
            res[f"{role}_first_agree"] = round(first / n, 3)
            res[f"{role}_top3_overlap"] = round(overlap / n, 3)
        res["unanimous_rate"] = round(sum(bool(d.trace.get("unanimous")) for d in decs) / n, 3)
    print(json.dumps(res), flush=True)
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gate", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default="qwen2.5:3b-instruct")
    ap.add_argument("--control", default=None)
    ap.add_argument("--sa", required=True)
    ap.add_argument("--roles", required=True, help="offense,position,risk,coordinator model names")
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--llm", default="ollama", help="ollama, or fake (offline test)")
    a = ap.parse_args(argv)

    rows = contexts(a.gate)
    off, pos, risk, coord = a.roles.split(",")
    role_models = {"offense": off, "position": pos, "safety": risk, "coordinator": coord}
    systems = [("SA base", make_policy("sa", llm=a.llm, model=a.base))]
    if a.control:
        systems.append(("SA base, our conversion", make_policy("sa", llm=a.llm, model=a.control)))
    systems += [("SA LoRA", make_policy("sa", llm=a.llm, model=a.sa)),
                ("MA base", make_policy("ma", llm=a.llm, model=a.base)),
                ("MA LoRA", make_policy("ma", llm=a.llm, role_models=role_models))]
    geo = sum(fallback_choice(ctx.candidates).shot_id == r["best"] for r, ctx in rows)
    results = [{"system": "Geometric rule (no LLM)", "positions": len(rows),
                "agree_best": round(geo / len(rows), 3), "agree_best_ci": wilson(geo, len(rows)),
                "fallback_rate": 0.0, "calls_per_decision": 0.0, "cached_calls": 0}]
    results += [evaluate(name, pol, rows, a.workers) for name, pol in systems]

    sa_lora = next(r for r in results if r["system"] == "SA LoRA")
    passed = None if a.threshold is None else sa_lora["agree_best"] >= a.threshold
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    report = {"gate_file": a.gate, "threshold": a.threshold, "passed": passed, "models":
              {"base": a.base, "control": a.control, "sa": a.sa, "roles": role_models}, "results": results}
    (out / "gate.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    lines = [f"Gate positions: {len(rows)}; threshold for SA LoRA: {a.threshold}"]
    for r in results:
        line = (f"{r['system']:<26} agrees with Stat {r['agree_best']:.1%} {r['agree_best_ci']}, "
                f"fallbacks {r['fallback_rate']:.1%}, {r['calls_per_decision']} calls")
        if "offense_first_agree" in r:
            line += " | first pick = role label: " + ", ".join(
                f"{p} {r[f'{p}_first_agree']:.0%}" for p in P.PERSPECTIVES)
        lines.append(line)
    lines.append("GATE_PASS" if passed else ("GATE_FAIL" if passed is False else "GATE_NOT_APPLIED"))
    (out / "gate.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0 if passed is not False else 10


if __name__ == "__main__":
    sys.exit(main())
