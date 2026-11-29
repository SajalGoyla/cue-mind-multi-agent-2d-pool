"""Merge a LoRA adapter into the base model and save full weights for GGUF conversion.

    python experiments/merge_lora.py --base <hf model dir> --adapter adapters/sa --out merged/sa
    python experiments/merge_lora.py --base <hf model dir> --out merged/base   # no adapter: control

The control (no adapter) runs the base weights through the same save/convert/quantize path, so
the gate can check that conversion alone does not change behaviour.
"""

from __future__ import annotations

import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    try:
        model = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(a.base, torch_dtype=torch.bfloat16)
    if a.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, a.adapter).merge_and_unload()
    model.save_pretrained(a.out, safe_serialization=True)
    AutoTokenizer.from_pretrained(a.base).save_pretrained(a.out)
    print(f"saved {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
