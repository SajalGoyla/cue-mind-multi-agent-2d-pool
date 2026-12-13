#!/usr/bin/env bash
# Analysis on the VM (docs/plans/PLAN_LORA_V3B.md): collect training logs and nomination statistics,
# zip the raw game logs, run experiments/analyze_ft_v3b.py. Safe to run after the single-agent
# half (missing parts are skipped) and again at the end.
set -euo pipefail
W=$1
cd /opt/cm/repo
T=results/ft_v3b/training
mkdir -p $T
cp /opt/cm/inputs/sa_v2/train_log.json $T/sa_v2.json
for r in sa_v3b offense position safety coordinator; do
  [ -f "$W/adapters/$r/train_log.json" ] && cp "$W/adapters/$r/train_log.json" "$T/$r.json"
done
[ -f "$W/sft/coordinator.stats.json" ] && cp "$W/sft/coordinator.stats.json" $T/coordinator.stats.json
cp "$W/sft/manifest.json" results/ft_v3b/sft_manifest.json
rm -f results/raw_logs_ft_v3b.zip
parts=()
for d in ft_v2_sa_prompted ft_v2_sa_tuned ft_v3b_sa_prompted ft_v3b_sa_tuned ft_v3b_ma_prompted ft_v3b_ma_tuned; do
  [ -d results/$d/raw ] && parts+=(results/$d/raw)
done
for d in ft_eval_sa ft_eval_ma; do [ -f results/$d/picks.jsonl ] && parts+=(results/$d/picks.jsonl); done
zip -qr results/raw_logs_ft_v3b.zip "${parts[@]}"
.venv/bin/python experiments/analyze_ft_v3b.py
