#!/usr/bin/env bash
# Copy the pipeline's outputs from the bucket into the repo: results/ft_* (games, evaluations,
# analysis), results/raw_logs_ft_v3b.zip, and under results/ft_v3b_artifacts/ (git-ignored except
# small files) the stage logs, SFT data, adapters, progress and status.
set -euo pipefail
P=${PROJECT:?set PROJECT to your GCP project id}; B=${BUCKET:-$P-lora}; D=results/ft_v3b_artifacts
mkdir -p results $D
gcloud storage rsync -r "gs://$B/out/results" results --project "$P" --quiet
gcloud storage rsync -r "gs://$B/out/logs" $D/logs --project "$P" --quiet
gcloud storage rsync -r "gs://$B/out/work/adapters" $D/adapters --project "$P" --quiet || true
gcloud storage rsync -r "gs://$B/out/work/sft" $D/sft --project "$P" --quiet || true
gcloud storage cp "gs://$B/progress.txt" "gs://$B/STATUS" $D/ --project "$P" --quiet || true
echo "fetched; status: $(cat $D/STATUS 2>/dev/null)"
