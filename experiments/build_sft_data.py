"""Build the LoRA training sets and the held-out set from raw game logs (docs/plans/PLAN_LORA_3B.md,
docs/plans/PLAN_LORA_V3B.md).

    python experiments/build_sft_data.py --zip results/raw_logs_v2.zip \
        --zip results/raw_logs_lora_datagen.zip --gate-seeds 20270-20299 --out data/sft
    # v3-B prompts (forecasts in every candidate line), coordinator built later from real
    # nominations, rendering checked against the logged v3-B prompts:
    python experiments/build_sft_data.py ... --info forecasts --no-teacher-coordinator \
        --check-zip results/raw_logs_v3.zip --out data/sft_v3b

Positions from the test seeds (9000-9059) and from the main runs are never used. Training
positions are de-duplicated, and every adapter trains on the same sampled positions (the same
sources and --seed give the same positions at every information level). The held-out set
("gate") comes only from --gate-seeds, split by game seed, never by position. Before writing,
the rebuilt prompts are checked against every SA/MA prompt logged in the sources and in
--check-zip, at the information level each game was played with (user text and, where logged,
the request hash over model, system prompt and user text); any mismatch aborts.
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
from cuemind.llm.cache import request_key
from cuemind.train.rebuild import decisions, read_game
from cuemind.train.sft import ADAPTERS, examples, with_info

TEST_SEEDS = range(9000, 9060)
MAIN_RUNS = ("v2_main", "v2_scale14b", "v3a_main", "v3b_main")


def seed_range(text: str) -> range:
    a, b = (int(x) for x in text.split("-"))
    return range(a, b + 1)


def iter_games(zips: list[str], raw_dirs: list[str]):
    for zp in zips:
        with zipfile.ZipFile(zp) as z:
            for name in sorted(z.namelist()):
                if ("/raw/" in name or name.startswith("raw/")) and name.endswith(".jsonl"):
                    yield name, read_game(z.read(name).decode("utf-8").splitlines())
    for d in raw_dirs:
        for p in sorted(Path(d).glob("*.jsonl")):
            yield str(p), read_game(p.read_text(encoding="utf-8").splitlines())


def check_prompt(d, check_hash: bool = False) -> bool | None:
    """Rebuild the logged agent's prompts at the game's information level and compare the user
    text; with `check_hash` (strict), the candidate lines are re-rendered from the forecasts and
    the logged request hashes (model, system prompt, user text) must match too.
    Only logs made with the current prompt files can pass the hash check (the v2 dev rounds
    used earlier system prompts)."""
    r = d.record
    info = (r.get("prep") or {}).get("info", "geometry")
    ctx = with_info(d.ctx, info, force=check_hash)  # strict: candidate lines re-rendered too
    text = P.decision_context_text(ctx.state, ctx.candidates, ctx.history, ctx.ball_in_hand)
    trace = r.get("trace", {})
    agents = [a for a in trace.get("agents", []) if check_hash and a.get("attempt") == 0
              and a.get("request_hash")]
    if r["system"] == "SA" and "user_prompt" in trace:
        if P.user_single(text) != trace["user_prompt"]:
            return False
        return all(a["request_hash"] == request_key(
            model=a["model"], temperature=0.7, system=P.system_single(info), user=trace["user_prompt"],
            schema="SingleDecision", repeat_idx=0) for a in agents if a["agent"] == "single")
    if r["system"] == "MA" and "context_prompt" in trace:
        if text != trace["context_prompt"]:
            return False
        return all(a["request_hash"] == request_key(
            model=a["model"], temperature=0.7, system=P.system_specialist(a["agent"], info),
            user=P.user_specialist(text, a["agent"]), schema="Shortlist", repeat_idx=0)
            for a in agents if a["agent"] in P.PERSPECTIVES)
    return None


def position_row(d, lab) -> dict:
    return {"game_id": d.record["game_id"], "seed": d.record["seed"], "shot_index": d.record["shot_index"],
            "state": d.record["state"], "candidates": d.record["candidates"], "history": d.ctx.history,
            "ball_in_hand": d.ctx.ball_in_hand, "best": lab.best, "top": lab.top}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", action="append", default=[])
    ap.add_argument("--raw-dir", action="append", default=[])
    ap.add_argument("--gate-seeds", required=True, help="e.g. 20270-20299")
    ap.add_argument("--n-train", type=int, default=4000)
    ap.add_argument("--n-gate", type=int, default=100000, help="default: every held-out position")
    ap.add_argument("--info", default="geometry", choices=("geometry", "forecasts"))
    ap.add_argument("--no-teacher-coordinator", action="store_true",
                    help="no coordinator.jsonl; it is built later from real nominations")
    ap.add_argument("--check-zip", action="append", default=[],
                    help="logs used only to check prompts (never as training data)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--teacher-labels", default=None,
                    help="Stat+ label file (docs/plans/PLAN_STAT_PLUS.md); default: Stat's choice")
    a = ap.parse_args(argv)
    from cuemind.train.labels import set_teacher
    set_teacher(a.teacher_labels)
    gate_seeds = seed_range(a.gate_seeds)
    assert not set(gate_seeds) & set(TEST_SEEDS)

    train, gate, seen = [], [], set()
    stats = Counter()
    for name, game in iter_games(a.check_zip, []):
        for d in decisions(game):
            if (d.record.get("prep") or {}).get("info", "geometry") not in ("geometry", "forecasts"):
                continue
            ok = check_prompt(d, check_hash=True)
            if ok is False:
                print(f"PROMPT MISMATCH in {name} shot {d.record['shot_index']}", file=sys.stderr)
                return 2
            if ok:
                stats[f"prompts_checked_{(d.record.get('prep') or {}).get('info', 'geometry')}"] += 1
    for name, game in iter_games(a.zip, a.raw_dir):
        for d in decisions(game):
            seed = d.record["seed"]
            if seed in TEST_SEEDS or d.record.get("exp_id") in MAIN_RUNS:
                stats["skipped_test"] += 1
                continue
            ok = check_prompt(d)
            if ok is False:
                print(f"PROMPT MISMATCH in {name} shot {d.record['shot_index']}", file=sys.stderr)
                return 2
            if ok:
                stats[f"prompts_checked_{(d.record.get('prep') or {}).get('info', 'geometry')}"] += 1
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
    adapters = [k for k in ADAPTERS if not (a.no_teacher_coordinator and k == "coordinator")]
    files = {k: open(out / f"{k}.jsonl", "w", encoding="utf-8") for k in adapters}
    counts = Counter()
    with open(out / "train_positions.jsonl", "w", encoding="utf-8") as f:
        for d in train:
            lab, _ = examples(d.ctx, a.info, teacher_coordinator=False)
            f.write(json.dumps(position_row(d, lab)) + "\n")
    for d in train:
        _, ex = examples(d.ctx, a.info, teacher_coordinator=not a.no_teacher_coordinator)
        for k, msgs in ex.items():
            files[k].write(json.dumps({"messages": msgs, "game_id": d.record["game_id"],
                                       "shot_index": d.record["shot_index"]}, ensure_ascii=False) + "\n")
            counts[k] += 1
    for f in files.values():
        f.close()
    with open(out / "gate.jsonl", "w", encoding="utf-8") as f:
        for d in gate:
            lab, _ = examples(d.ctx, a.info, teacher_coordinator=False)
            f.write(json.dumps(position_row(d, lab)) + "\n")
    manifest = {"n_train_positions": len(train), "n_gate_positions": len(gate),
                "examples": dict(counts), "sources": {"zip": a.zip, "raw_dir": a.raw_dir},
                "gate_seeds": a.gate_seeds, "excluded_test_seeds": "9000-9059", "info": a.info,
                "excluded_runs": list(MAIN_RUNS), "check_zip": a.check_zip,
                "prompt_version": P.prompt_version(), "stats": dict(stats),
                "sha256_16": {p.name: sha(p) for p in sorted(out.glob("*.jsonl"))}}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    if not stats[f"prompts_checked_{a.info}"]:
        print(f"no logged SA/MA prompts at info={a.info} were available to check against", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
