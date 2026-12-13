#!/usr/bin/env bash
# One-time VM setup for the model-size runs (docs/plans/PLAN_SCALE_32B.md; run by pipeline_scale.sh as
# root): game Python environment and Ollama with the model. No training stack.
# The 32B model (~20 GB at Q4_K_M) fits the L4's 24 GB with two parallel requests only if the
# KV cache is quantised (q8_0, needs flash attention).
set -euo pipefail
REPO=/opt/cm/repo; MODEL=${1:-qwen2.5:32b-instruct}
export DEBIAN_FRONTEND=noninteractive PATH="/root/.local/bin:$PATH"

for i in $(seq 1 30); do
  apt-get update -q && apt-get install -y -q build-essential git curl zip && break
  echo "apt busy, retry $i"; sleep 20
done
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh

cd $REPO
rm -rf .venv && uv venv -q --python 3.12 .venv
uv pip install -q --python .venv/bin/python -r requirements.txt \
    --extra-index-url https://archive.panda3d.org/simple/ --prerelease=allow --index-strategy unsafe-best-match
uv pip install -q --python .venv/bin/python -e .

command -v ollama >/dev/null || curl -fsSL https://ollama.com/install.sh | sh
mkdir -p /etc/systemd/system/ollama.service.d
printf '[Service]\nEnvironment="OLLAMA_NUM_PARALLEL=2"\nEnvironment="OLLAMA_MAX_LOADED_MODELS=1"\nEnvironment="OLLAMA_KEEP_ALIVE=24h"\nEnvironment="OLLAMA_FLASH_ATTENTION=1"\nEnvironment="OLLAMA_KV_CACHE_TYPE=q8_0"\n' \
  > /etc/systemd/system/ollama.service.d/override.conf
systemctl daemon-reload && systemctl restart ollama && sleep 5
ollama pull "$MODEL" > /dev/null
ollama --version
ollama show "$MODEL"
# load it once with the runs' context size and check it sits fully on the GPU
curl -s http://localhost:11434/api/generate -d "{\"model\":\"$MODEL\",\"prompt\":\"hi\",\"options\":{\"num_ctx\":8192},\"stream\":false}" > /dev/null
ollama ps
ollama ps | grep -q "100% GPU" || { echo "model not fully on GPU"; exit 1; }

nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv
.venv/bin/python -m pytest -q -m "not slow" tests/unit 2>&1 | tail -5
echo SETUP_OK
