#!/usr/bin/env bash
# Merge one adapter (or none: the conversion control), convert to GGUF, quantize like the Ollama
# base model, and register it in Ollama with the base model's template and parameters.
# usage: convert_one.sh <role> <adapter dir | -> <ollama name> <work dir> <quant type>
set -euo pipefail
role=$1 adapter=$2 name=$3 W=$4 Q=$5
ROOT=/opt/cm; PYT=$ROOT/venv-train/bin/python; LL=$ROOT/llama.cpp; HF=$ROOT/hf/qwen2.5-3b-instruct
mkdir -p "$W/merged" "$W/gguf"
args=(--base "$HF" --out "$W/merged/$role")
[ "$adapter" != - ] && args+=(--adapter "$adapter")
$PYT $ROOT/repo/experiments/merge_lora.py "${args[@]}"
$PYT $LL/convert_hf_to_gguf.py "$W/merged/$role" --outtype f16 --outfile "$W/gguf/$role-f16.gguf"
$LL/build/bin/llama-quantize "$W/gguf/$role-f16.gguf" "$W/gguf/$role-$Q.gguf" "$Q" > /dev/null
rm -rf "$W/merged/$role" "$W/gguf/$role-f16.gguf"
sed "s|^FROM .*|FROM $W/gguf/$role-$Q.gguf|" "$W/base.Modelfile" > "$W/gguf/$role.Modelfile"
ollama rm "$name" > /dev/null 2>&1 || true
ollama create "$name" -f "$W/gguf/$role.Modelfile"
ollama show "$name" > "$W/gguf/$role.show.txt" && head -12 "$W/gguf/$role.show.txt"
