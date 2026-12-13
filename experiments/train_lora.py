"""Train one LoRA adapter on a chat-format SFT file (docs/plans/PLAN_LORA_3B.md, section 3).

    python experiments/train_lora.py --base <hf model dir> --data data/sft/sa.jsonl --out adapters/sa

Identical settings for every adapter: LoRA r=16, alpha=32, dropout 0.05 on all linear layers,
AdamW lr 1e-4 with cosine decay, 1 epoch, effective batch 16 (micro-batch 1), max 3072 tokens,
loss on the answer tokens only, bf16, seed 0. The prompt is tokenized exactly as the serving
template renders it (system + user + "<|im_start|>assistant\\n"); the target is the answer JSON
followed by <|im_end|>. Checkpoints every --save-every steps; rerunning resumes.
Runs in its own environment (torch, transformers, peft); does not import cuemind.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import random
import shutil
import time
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
END = "<|im_end|>"


def encode(tok, msgs: list[dict], max_len: int):
    prompt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    c_ids = tok(msgs[-1]["content"] + END, add_special_tokens=False)["input_ids"]
    if len(p_ids) + len(c_ids) > max_len:
        return None
    return p_ids + c_ids, [-100] * len(p_ids) + c_ids


def load_model(base: str, device: str):
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    try:
        m = AutoModelForCausalLM.from_pretrained(base, dtype=dtype, attn_implementation="sdpa")
    except TypeError:
        m = AutoModelForCausalLM.from_pretrained(base, torch_dtype=dtype, attn_implementation="sdpa")
    return m.to(device)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--accum", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=3072)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--max-steps", type=int, default=0, help="stop early (smoke runs)")
    ap.add_argument("--limit", type=int, default=0, help="use only the first N examples (smoke runs)")
    ap.add_argument("--max-drop-frac", type=float, default=0.01,
                    help="stop if more than this fraction of examples exceeds --max-len")
    a = ap.parse_args(argv)

    out = Path(a.out)
    if (out / "adapter_config.json").exists() and (out / "train_log.json").exists():
        print(f"{out} already trained; nothing to do")
        return 0
    ckpt = out.parent / (out.name + ".ckpt")
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    random.seed(a.seed)
    torch.manual_seed(a.seed)

    tok = AutoTokenizer.from_pretrained(a.base)
    rows = [json.loads(line) for line in open(a.data, encoding="utf-8") if line.strip()]
    if a.limit:
        rows = rows[:a.limit]
    data, dropped = [], 0
    for r in rows:
        e = encode(tok, r["messages"], a.max_len)
        if e is None:
            dropped += 1
        else:
            data.append(e)
    if dropped > a.max_drop_frac * max(len(rows), 1):
        print(f"{dropped} of {len(rows)} examples are longer than {a.max_len} tokens; stopping", flush=True)
        return 4
    order = list(range(len(data)))
    random.Random(a.seed).shuffle(order)
    n_micro = int(len(order) * a.epochs)
    order = (order * math.ceil(a.epochs))[:n_micro]
    total_steps = math.ceil(n_micro / a.accum)
    if a.max_steps:
        total_steps = min(total_steps, a.max_steps)
    n_tok = sum(len(data[i][0]) for i in order)
    print(f"{len(data)} examples ({dropped} longer than {a.max_len} dropped), {n_micro} micro-batches, "
          f"{total_steps} optimizer steps, {n_tok} tokens, device {device}", flush=True)

    model = load_model(a.base, device)
    fwd = inspect.signature(model.forward).parameters
    keep_arg = next((k for k in ("logits_to_keep", "num_logits_to_keep") if k in fwd), None)
    print(f"logits only for answer positions: {keep_arg or 'not supported, full logits'}", flush=True)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    cfg = LoraConfig(r=a.rank, lora_alpha=a.alpha, lora_dropout=a.dropout, target_modules=TARGETS,
                     bias="none", task_type="CAUSAL_LM")
    step, log, t_prev = 0, [], 0.0
    if (ckpt / "adapter" / "adapter_config.json").exists():
        model = PeftModel.from_pretrained(model, ckpt / "adapter", is_trainable=True)
        st = torch.load(ckpt / "state.pt", map_location="cpu", weights_only=False)
        step, log, t_prev = st["step"], st["log"], st["elapsed_s"]
        print(f"resuming from step {step}", flush=True)
    else:
        model = get_peft_model(model, cfg)
    model.print_trainable_parameters()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    sched = get_cosine_schedule_with_warmup(opt, a.warmup, total_steps)
    if step:
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])

    def save_ckpt():
        tmp = out.parent / (out.name + ".ckpt.tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        model.save_pretrained(tmp / "adapter")
        torch.save({"step": step, "log": log, "elapsed_s": t_prev + time.perf_counter() - t0,
                    "opt": opt.state_dict(), "sched": sched.state_dict()}, tmp / "state.pt")
        shutil.rmtree(ckpt, ignore_errors=True)
        tmp.rename(ckpt)

    model.train()
    t0 = time.perf_counter()
    run_loss, run_n, tok_since, t_mark = 0.0, 0, 0, time.perf_counter()
    while step < total_steps:
        opt.zero_grad(set_to_none=True)
        batch = order[step * a.accum:(step + 1) * a.accum]
        n_target = sum(sum(1 for t in data[i][1] if t != -100) for i in batch)
        for i in batch:
            ids, labels = data[i]
            n_c = sum(1 for t in labels if t != -100)  # the answer is the last n_c tokens
            x = torch.tensor([ids], device=device)
            if keep_arg:  # logits only where they are needed: positions predicting the answer
                logits = model(input_ids=x, **{keep_arg: n_c + 1}).logits[:, :-1].float()
            else:
                logits = model(input_ids=x).logits[:, -n_c - 1:-1].float()
            target = x[:, -n_c:]
            loss_sum = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)), target.reshape(-1), reduction="sum")
            (loss_sum / n_target).backward()  # mean over the batch's answer tokens
            run_loss += loss_sum.item()
            run_n += n_c
            tok_since += len(ids)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        step += 1
        if step % 10 == 0 or step == total_steps:
            dt = time.perf_counter() - t_mark
            elapsed = t_prev + time.perf_counter() - t0
            entry = {"step": step, "loss": round(run_loss / max(run_n, 1), 4),
                     "lr": sched.get_last_lr()[0], "tok_per_s": round(tok_since / dt, 1),
                     "elapsed_s": round(elapsed, 1)}
            log.append(entry)
            eta = elapsed / step * (total_steps - step)
            print(f"step {step}/{total_steps} loss {entry['loss']:.4f} lr {entry['lr']:.2e} "
                  f"{entry['tok_per_s']:.0f} tok/s, eta {eta / 60:.1f} min", flush=True)
            run_loss, run_n, tok_since, t_mark = 0.0, 0, 0, time.perf_counter()
        if step % a.save_every == 0 and step < total_steps:
            save_ckpt()

    elapsed = t_prev + time.perf_counter() - t0
    model.save_pretrained(out)
    tok.save_pretrained(out)
    gpu = torch.cuda.get_device_name(0) if device == "cuda" else device
    (out / "train_log.json").write_text(json.dumps({
        "data": a.data, "examples": len(data), "dropped_too_long": dropped, "steps": step,
        "tokens": n_tok, "elapsed_s": round(elapsed, 1), "gpu_hours": round(elapsed / 3600, 3),
        "device": gpu, "settings": {k: v for k, v in vars(a).items() if k not in ("data", "out")},
        "log": log}, indent=2), encoding="utf-8")
    shutil.rmtree(ckpt, ignore_errors=True)
    print(f"saved {out} after {step} steps, {elapsed / 60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
