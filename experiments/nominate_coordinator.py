"""Coordinator training data from the trained specialists' real nominations (docs/plans/PLAN_LORA_V3B.md).

    python experiments/nominate_coordinator.py --positions data/sft_v3b/train_positions.jsonl \
        --roles cuemind-offense,cuemind-position,cuemind-risk --info forecasts \
        --out data/sft_v3b/coordinator.jsonl --max-examples 3000

The v2 run trained the coordinator on perfect nominations, and it learned a shortcut that failed
with real teammates. Here every training position goes through the team exactly as in play (same
graph, same prompts, the fine-tuned specialists served by Ollama). Where play would call the
coordinator (first picks differ), the coordinator's prompt is captured as the graph builds it,
and the target is the highest-EV shot among the shots actually nominated. Positions are taken in
file order (already shuffled) until --max-examples examples exist. Also writes
<out>.nominations.jsonl and <out>.stats.json (how often each specialist's first pick matches its
role label, unanimity, and how often Stat's best shot was nominated at all).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from cuemind.candidates.model import Candidate
from cuemind.llm import promptlib as P
from cuemind.llm.client import LLMResult
from cuemind.llm.schemas import CoordinatorDecision
from cuemind.policies.base import DecisionContext
from cuemind.policies.multi_agent import MultiAgent
from cuemind.policies.registry import make_llm_client
from cuemind.sim.state import TableState
from cuemind.train.labels import labels
from cuemind.train.sft import COORD_RATIONALE, _msgs, with_info

ALLOWED = re.compile(r"Choose one of the nominated shots: ([^\n]+)\.\s*$")


class CaptureCoordinator:
    """Stands in for the coordinator: records the prompt the graph built and answers with the
    first allowed shot (the answer is never used)."""

    def __init__(self):
        self.model = "capture"
        self.calls: list[tuple[str, str]] = []

    def complete(self, *, system: str, user: str, schema, agent: str, repeat_idx: int = 0) -> LLMResult:
        self.calls.append((system, user))
        sid = ALLOWED.search(user).group(1).split(", ")[0]
        obj = schema.model_validate({"shot_id": sid, "rationale": "capture", "followed": []})
        return LLMResult(obj, "", "stop", {}, 0.0, model=self.model)


def context(r: dict, info: str) -> DecisionContext:
    ctx = DecisionContext(state=TableState.model_validate(r["state"]),
                          candidates=[Candidate.model_validate(c) for c in r["candidates"]],
                          history=r["history"], game_id=r["game_id"], ball_in_hand=r["ball_in_hand"],
                          request_tag=f"nominate:{r['game_id']}:{r['shot_index']}")
    return with_info(ctx, info)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--positions", required=True)
    ap.add_argument("--roles", required=True, help="offense,position,risk model names")
    ap.add_argument("--info", default="forecasts")
    ap.add_argument("--out", required=True)
    ap.add_argument("--teacher-labels", default=None,
                    help="Stat+ label file (docs/plans/PLAN_STAT_PLUS.md); default: Stat's choice")
    ap.add_argument("--max-examples", type=int, default=3000)
    ap.add_argument("--limit", type=int, default=0, help="use only the first N positions (smoke runs)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=200)
    ap.add_argument("--llm", default="ollama")
    ap.add_argument("--fake-modes", default="best,best,best", help="offline tests: FakeLLM mode per role")
    a = ap.parse_args(argv)
    from cuemind.train.labels import set_teacher
    set_teacher(a.teacher_labels)

    names, modes = a.roles.split(","), a.fake_modes.split(",")
    clients = {role: make_llm_client(llm=a.llm, model=m, fake_mode=f)
               for role, m, f in zip(P.PERSPECTIVES, names, modes)}
    rows = [json.loads(line) for line in open(a.positions, encoding="utf-8") if line.strip()]
    if a.limit:
        rows = rows[:a.limit]
    system_expected = P.system_coordinator(a.info)

    def run(r: dict) -> dict:
        ctx = context(r, a.info)
        cap = CaptureCoordinator()
        dec = MultiAgent({**clients, "coordinator": cap}).decide(ctx)
        lab = labels(ctx.candidates, tag=f"{r['game_id']}:{r['shot_index']}")
        shortlists = dec.trace.get("shortlists", {})
        nominated = sorted({p["shot_id"] for sl in shortlists.values() for p in sl})
        out = {"game_id": r["game_id"], "shot_index": r["shot_index"], "shortlists": shortlists,
               "unanimous": bool(dec.trace.get("unanimous")), "fallback": dec.fallback,
               "best": lab.best, "top": lab.top, "best_nominated": lab.best in nominated, "example": None}
        if cap.calls:
            system, user = cap.calls[-1]
            assert system == system_expected, "coordinator system prompt differs from play"
            best = lab.best_among(set(nominated))
            followed = [n for n, sl in shortlists.items() if any(p["shot_id"] == best for p in sl)]
            out["example"] = _msgs(system, user, {"shot_id": best, "rationale": COORD_RATIONALE,
                                                  "followed": followed}, CoordinatorDecision)
        return out

    results: list[dict] = []
    n_ex = 0
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for i in range(0, len(rows), a.chunk):
            results += list(ex.map(run, rows[i:i + a.chunk]))
            n_ex = sum(r["example"] is not None for r in results)
            print(f"{len(results)} positions, {n_ex} coordinator examples", flush=True)
            if n_ex >= a.max_examples:
                break

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    kept = 0
    with open(out, "w", encoding="utf-8") as f, \
            open(out.with_suffix(".nominations.jsonl"), "w", encoding="utf-8") as g:
        for r in results:
            if r["example"] is not None and kept < a.max_examples:
                f.write(json.dumps({"messages": r["example"], "game_id": r["game_id"],
                                    "shot_index": r["shot_index"]}, ensure_ascii=False) + "\n")
                kept += 1
            g.write(json.dumps({k: v for k, v in r.items() if k != "example"}) + "\n")
    n = len(results)
    stats = {"positions": n, "coordinator_examples": kept,
             "unanimous": round(sum(r["unanimous"] for r in results) / n, 3),
             "fallback": round(sum(r["fallback"] for r in results) / n, 3),
             "stat_best_nominated": round(sum(r["best_nominated"] for r in results) / n, 3)}
    for role in P.PERSPECTIVES:
        firsts = [r["shortlists"].get(role, [{}])[0].get("shot_id") if r["shortlists"].get(role) else None
                  for r in results]
        stats[f"{role}_first_matches_label"] = round(
            sum(f == r["top"][role][0] for f, r in zip(firsts, results)) / n, 3)
    out.with_suffix(".stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))
    return 0 if kept else 5


if __name__ == "__main__":
    sys.exit(main())
