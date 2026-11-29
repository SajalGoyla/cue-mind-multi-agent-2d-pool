#!/usr/bin/env bash
# Copy the pipeline's outputs from the bucket into the repo (results/, plus data/sft manifests,
# adapters and logs under results/lora3b_artifacts/, which is git-ignored except small files).
set -euo pipefail
P=${PROJECT:-cuemind-516017}; B=${BUCKET:-$P-lora}
mkdir -p results results/lora3b_artifacts
gcloud storage rsync -r "gs://$B/out/results" results --project "$P" --quiet
gcloud storage rsync -r "gs://$B/out/logs" results/lora3b_artifacts/logs --project "$P" --quiet
gcloud storage rsync -r "gs://$B/out/work/adapters" results/lora3b_artifacts/adapters --project "$P" --quiet || true
gcloud storage cp "gs://$B/out/work/sft/manifest.json" results/lora3b_artifacts/sft_manifest.json --project "$P" --quiet || true
gcloud storage cp "gs://$B/progress.txt" "gs://$B/STATUS" results/lora3b_artifacts/ --project "$P" --quiet || true
echo "fetched; status: $(cat results/lora3b_artifacts/STATUS 2>/dev/null)"
