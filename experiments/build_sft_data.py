"""Build the LoRA training sets and the gate set from raw game logs (docs/PLAN_LORA_3B.md).

    python experiments/build_sft_data.py --zip results/raw_logs_v2.zip \
        --raw-dir results/lora_datagen/raw --gate-seeds 20270-20299 --out data/sft

Positions from the test seeds (9000-9029) are never used. Training positions are de-duplicated,
and every adapter trains on the same sampled positions. The gate set comes only from
--gate-seeds, split by game seed, never by position. Before writing, the rebuilt prompts are
checked against every SA/MA prompt in the sources; any mismatch aborts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import zipfile
from collections import Counter
from pathlib import Path

from cuemind.llm import promptlib as P
from cuemind.train.rebuild import decisions, read_game
from cuemind.train.sft import ADAPTERS, examples

TEST_SEEDS = range(9000, 9030)


def seed_range(text: str) -> range:
    a, b = (int(x) for x in text.split("-"))
    return range(a, b + 1)


def iter_games(zips: list[str], raw_dirs: list[str]):
    for zp in zips:
        with zipfile.ZipFile(zp) as z:
            for name in sorted(z.namelist()):
                if "/raw/" in name and name.endswith(".jsonl"):
                    yield name, read_game(z.read(name).decode("utf-8").splitlines())
    for d in raw_dirs:
        for p in sorted(Path(d).glob("*.jsonl")):
            yield str(p), read_game(p.read_text(encoding="utf-8").splitlines())


def check_prompt(d) -> bool | None:
    r = d.record
    text = P.decision_context_text(d.ctx.state, d.ctx.candidates, d.ctx.history, d.ctx.ball_in_hand)
    if r["system"] == "SA" and "user_prompt" in r.get("trace", {}):
        return P.user_single(text) == r["trace"]["user_prompt"]
    if r["system"] == "MA" and "context_prompt" in r.get("trace", {}):
        return text == r["trace"]["context_prompt"]
    return None


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", action="append", default=[])
    ap.add_argument("--raw-dir", action="append", default=[])
    ap.add_argument("--gate-seeds", required=True, help="e.g. 20270-20299")
    ap.add_argument("--n-train", type=int, default=4000)
    ap.add_argument("--n-gate", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    gate_seeds = seed_range(a.gate_seeds)
    assert not set(gate_seeds) & set(TEST_SEEDS)

    train, gate, seen = [], [], set()
    stats = Counter()
    for name, game in iter_games(a.zip, a.raw_dir):
        for d in decisions(game):
            seed = d.record["seed"]
            if seed in TEST_SEEDS or d.record.get("exp_id") in ("v2_main", "v2_scale14b"):
                stats["skipped_test"] += 1
                continue
            ok = check_prompt(d)
            if ok is False:
                print(f"PROMPT MISMATCH in {name} shot {d.record['shot_index']}", file=sys.stderr)
                return 2
            if ok:
                stats["prompts_checked"] += 1
            if any(c.rollouts is None for c in d.ctx.candidates) or d.key in seen:
                stats["skipped_dup_or_no_forecast"] += 1
                continue
            seen.add(d.key)
            (gate if seed in gate_seeds else train).append(d)
            stats[f"from_{d.record['system']}"] += 1

    rng = random.Random(a.seed)
    rng.shuffle(train)
    rng.shuffle(gate)
    train, gate = train[:a.n_train], gate[:a.n_gate]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    files = {k: open(out / f"{k}.jsonl", "w", encoding="utf-8") for k in ADAPTERS}
    counts = Counter()
    for d in train:
        _, ex = examples(d.ctx)
        for k, msgs in ex.items():
            files[k].write(json.dumps({"messages": msgs, "game_id": d.record["game_id"],
                                       "shot_index": d.record["shot_index"]}, ensure_ascii=False) + "\n")
            counts[k] += 1
    for f in files.values():
        f.close()
    with open(out / "gate.jsonl", "w", encoding="utf-8") as f:
        for d in gate:
            lab, _ = examples(d.ctx)
            f.write(json.dumps({"game_id": d.record["game_id"], "seed": d.record["seed"],
                                "shot_index": d.record["shot_index"],
                                "state": d.record["state"], "candidates": d.record["candidates"],
                                "history": d.ctx.history, "ball_in_hand": d.ctx.ball_in_hand,
                                "best": lab.best, "top": lab.top}) + "\n")
    manifest = {"n_train_positions": len(train), "n_gate_positions": len(gate),
                "examples": dict(counts), "sources": {"zip": a.zip, "raw_dir": a.raw_dir},
                "gate_seeds": a.gate_seeds, "excluded_test_seeds": "9000-9029",
                "prompt_version": P.prompt_version(), "stats": dict(stats),
                "sha256_16": {p.name: sha(p) for p in sorted(out.glob("*.jsonl"))}}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    if stats["prompts_checked"] == 0:
        print("no logged SA/MA prompts were available to check against", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
