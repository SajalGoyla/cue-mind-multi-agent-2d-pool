#!/usr/bin/env bash
# Final analysis on the VM: zip raw logs, collect training logs, run the three metrics.
set -euo pipefail
W=$1
cd /opt/cm/repo
rm -f results/raw_logs_lora3b.zip
zip -qr results/raw_logs_lora3b.zip results/v2_lora3b/raw
mkdir -p results/v2_lora3b/training
for r in sa offense position safety coordinator; do cp "$W/adapters/$r/train_log.json" "results/v2_lora3b/training/$r.json"; done
cp "$W/sft/manifest.json" results/v2_lora3b/sft_manifest.json
.venv/bin/python experiments/analyze_lora3b.py | tee results/v2_lora3b/analysis.txt
