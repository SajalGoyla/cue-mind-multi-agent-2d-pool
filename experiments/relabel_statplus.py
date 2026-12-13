"""Relabel logged decision positions with a Stat+ variant (docs/plans/PLAN_STAT_PLUS.md, step 3).

Reads every decision record (state + full menu with forecasts) from a raw-log zip or folder,
runs the Stat+ variant on the identical menu, and writes one JSON line per position:

    {game_id, seed, shot_index, state_hash, stat_best, label, stage1, final, weights}

`label` is Stat+'s choice; `final` holds its refined scores for the re-tested shots. The
output is resumable (positions already written are skipped).

Usage:
    python experiments/relabel_statplus.py --src results/raw_logs_lora_datagen.zip \
        --variant statp_rla --out results/statplus_labels/datagen_statp_rla.jsonl --workers 8
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
import zipfile
from pathlib import Path


def records(src: str):
    p = Path(src)
    if p.suffix == ".zip":
        z = zipfile.ZipFile(p)
        names = sorted(n for n in z.namelist() if n.endswith(".jsonl"))
        for n in names:
            for line in z.read(n).decode("utf-8").splitlines():
                r = json.loads(line)
                if r.get("kind") == "decision":
                    yield r
    else:
        for f in sorted(p.glob("*.jsonl")):
            for line in f.read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                if r.get("kind") == "decision":
                    yield r


_POLICY = None
TEST_SEEDS = range(9000, 9060)  # never used for training (build_sft_data.py)


def _init(variant: str) -> None:
    global _POLICY
    from cuemind.policies.registry import make_policy
    from cuemind.sim.execute import warm_up

    warm_up()
    _POLICY = make_policy(variant)


def _label(r: dict) -> dict:
    from cuemind.candidates.model import Candidate
    from cuemind.policies.base import DecisionContext
    from cuemind.policies.search_bot import SearchWeights, expected_value
    from cuemind.sim.state import TableState

    state = TableState.model_validate(r["state"])
    cands = [Candidate.model_validate(c) for c in r["candidates"]]
    tag = f"{r['game_id']}:{r['shot_index']}"
    ctx = DecisionContext(state=state, candidates=cands, game_id=r["game_id"], request_tag=tag,
                          ball_in_hand=bool(r.get("ball_in_hand")), info="forecasts")
    w = SearchWeights()
    stat_best = min(cands, key=lambda c: (-expected_value(c, w), c.shot_id)).shot_id
    t = time.perf_counter()
    d = _POLICY.decide(ctx)
    return {"game_id": r["game_id"], "seed": r["seed"], "shot_index": r["shot_index"],
            "state_hash": r["state_hash"], "stat_best": stat_best, "label": d.shot_id,
            "stage1": d.trace.get("stage1"), "final": d.trace.get("final"),
            "weights": d.trace.get("weights"), "secs": round(time.perf_counter() - t, 2)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--variant", default="statp_rla")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            x = json.loads(line)
            done.add((x["game_id"], x["shot_index"]))
    todo = [r for r in records(a.src) if (r["game_id"], r["shot_index"]) not in done
            and r["seed"] not in TEST_SEEDS and r.get("candidates") and r["candidates"][0].get("rollouts")]
    if a.limit:
        todo = todo[: a.limit]
    print(f"{len(done)} already labelled, {len(todo)} to label with {a.variant} on {a.workers} workers", flush=True)
    t0, n, agree = time.time(), 0, 0
    with mp.Pool(a.workers, initializer=_init, initargs=(a.variant,)) as pool, \
            open(out, "a", encoding="utf-8") as f:
        for res in pool.imap_unordered(_label, todo, chunksize=2):
            f.write(json.dumps(res) + "\n")
            f.flush()
            n += 1
            agree += res["label"] == res["stat_best"]
            if n % 50 == 0 or n == len(todo):
                rate = (time.time() - t0) / n
                print(f"[{n}/{len(todo)}] same as Stat {agree / n:.0%}; "
                      f"{rate * (len(todo) - n) / 60:.0f} min left", flush=True)


if __name__ == "__main__":
    main()
