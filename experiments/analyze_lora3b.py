"""LoRA 3B results (docs/plans/PLAN_LORA_3B.md, section 5): the three metrics for 3B prompted, 14B
prompted and 3B fine-tuned, plus training GPU-hours.

    python experiments/analyze_lora3b.py

Reads results/v2_main (3B, zero noise), results/v2_scale14b (14B), results/v2_lora3b (LoRA) and
the raw-log zips results/raw_logs_{v2,scale14b,lora3b}.zip; training logs from
results/v2_lora3b/training/*.json; the gate report from results/lora_gate/gate.txt.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("a14", ROOT / "experiments" / "analyze_scale14b.py")
A = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(A)

RUNS = {"3B prompted": ("v2_main", "raw_logs_v2.zip"),
        "14B prompted": ("v2_scale14b", "raw_logs_scale14b.zip"),
        "3B LoRA": ("v2_lora3b", "raw_logs_lora3b.zip")}
MA_ADAPTERS = ("offense", "position", "safety", "coordinator")


def main() -> None:
    gate = ROOT / "results" / "lora_gate" / "gate.txt"
    if gate.exists():
        print("0) Gate (held-out positions, before any game)\n   " +
              gate.read_text(encoding="utf-8").strip().replace("\n", "\n   ") + "\n")

    if not (ROOT / "results" / "v2_lora3b" / "games.jsonl").exists():
        print("No LoRA games (results/v2_lora3b): the gate failed, so the plan stops here. "
              "See docs/RESULTS_LORA_3B.md.")
        return
    wins = {(m, s): A.per_seed_wins(exp, s) for m, (exp, _) in RUNS.items() for s in ("sa", "ma")}
    print("1) Win rate against Stat (zero playing noise; 30 seeds x 2 seat orders = 60 games)")
    for (model, system), w in wins.items():
        k, n = sum(w.values()), 2 * len(w)
        lo, hi = A.wilson(k, n)
        print(f"   {model:<13} {system.upper()}: {k}/{n} = {k / n:.1%}, 95% Wilson CI [{lo:.1%}, {hi:.1%}]")

    print("\n2) Paired per seed (wins in the two games against Stat)")
    for model in RUNS:
        print(f"   MA - SA, {model:<13}: {A.paired(wins[model, 'ma'], wins[model, 'sa'])}")
    for system in ("sa", "ma"):
        for ref in ("3B prompted", "14B prompted"):
            print(f"   {system.upper()}: 3B LoRA - {ref:<12}: {A.paired(wins['3B LoRA', system], wins[ref, system])}")

    print("\n3) Cost per LLM decision (seconds: uncached decisions only; 3B prompted on an RTX 4060 "
          "laptop, 14B and LoRA on an L4)")
    for model, (exp, zip_name) in RUNS.items():
        for system in ("SA", "MA"):
            s = A.decision_stats(exp, zip_name, system)
            print(f"   {model:<13} {system}: {s['calls']:.2f} calls, {s['in']:.0f} in / {s['out']:.0f} out "
                  f"tokens, {s['s_mean']:.1f} s mean ({s['s_median']:.1f} s median); "
                  f"{s['decisions']} decisions, {s['uncached']} uncached")
    tdir = ROOT / "results" / "v2_lora3b" / "training"
    logs = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(tdir.glob("*.json"))}
    if logs:
        sa_h = logs["sa"]["gpu_hours"]
        ma_h = sum(logs[r]["gpu_hours"] for r in MA_ADAPTERS)
        dev = logs["sa"]["device"]
        print(f"   Training ({dev}): SA {sa_h:.2f} GPU-hours (1 adapter), MA {ma_h:.2f} GPU-hours (4 adapters); "
              + ", ".join(f"{k} {v['examples']} examples / {v['steps']} steps / final loss "
                          f"{v['log'][-1]['loss']:.3f}" for k, v in logs.items()))


if __name__ == "__main__":
    main()
