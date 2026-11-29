#!/usr/bin/env bash
# One-time VM setup (run by pipeline.sh as root): system packages, game and training Python
# environments, llama.cpp (GGUF convert + quantize), base weights, Ollama with the base model.
set -euo pipefail
ROOT=/opt/cm; REPO=$ROOT/repo; PYT=$ROOT/venv-train/bin/python; LL=$ROOT/llama.cpp
HF=$ROOT/hf/qwen2.5-3b-instruct; LLAMA_TAG=b4100
export DEBIAN_FRONTEND=noninteractive PATH="/root/.local/bin:$PATH"

for i in $(seq 1 30); do
  apt-get update -q && apt-get install -y -q build-essential cmake git curl zip && break
  echo "apt busy, retry $i"; sleep 20
done
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh

cd $REPO
rm -rf .venv && uv venv -q --python 3.12 .venv
uv pip install -q --python .venv/bin/python -r requirements.txt \
    --extra-index-url https://archive.panda3d.org/simple/ --prerelease=allow --index-strategy unsafe-best-match
uv pip install -q --python .venv/bin/python -e .

rm -rf $ROOT/venv-train && uv venv -q --python 3.12 $ROOT/venv-train
uv pip install -q --python $PYT "torch==2.5.1" "transformers==4.46.3" "peft==0.13.2" "accelerate==1.1.1" \
    "huggingface_hub==0.26.2" safetensors sentencepiece protobuf "numpy==1.26.4"

rm -rf $LL
git clone -q --depth 1 --branch $LLAMA_TAG https://github.com/ggml-org/llama.cpp $LL \
  || git clone -q --depth 1 https://github.com/ggml-org/llama.cpp $LL
git -C $LL log -1 --format='llama.cpp %h %cd'
uv pip install -q --python $PYT $LL/gguf-py
cmake -S $LL -B $LL/build -DGGML_CUDA=OFF -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release > /dev/null
cmake --build $LL/build --target llama-quantize -j "$(nproc)" > /dev/null
ls -la $LL/build/bin/llama-quantize

$PYT -c "from huggingface_hub import snapshot_download as s; print(s('Qwen/Qwen2.5-3B-Instruct', local_dir='$HF'))"

curl -fsSL https://ollama.com/install.sh | sh
mkdir -p /etc/systemd/system/ollama.service.d
printf '[Service]\nEnvironment="OLLAMA_NUM_PARALLEL=4"\nEnvironment="OLLAMA_MAX_LOADED_MODELS=5"\nEnvironment="OLLAMA_KEEP_ALIVE=24h"\n' \
  > /etc/systemd/system/ollama.service.d/override.conf
systemctl daemon-reload && systemctl restart ollama && sleep 5
ollama pull qwen2.5:3b-instruct > /dev/null
ollama --version
ollama show qwen2.5:3b-instruct

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
$PYT -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
.venv/bin/python -m pytest -q -m "not slow" tests/unit 2>&1 | tail -40
echo SETUP_OK
