"""Results of the v3-B fine-tuning experiment (docs/plans/PLAN_LORA_V3B.md, sections 4-5).

    python experiments/analyze_ft_v3b.py            # writes results/ft_v3b/analysis.{txt,json}

Reads the decision-quality evaluations (results/ft_eval_sa, results/ft_eval_ma), the six game
runs (results/ft_<cell>/games.jsonl and raw/), the training logs (results/ft_v3b/training) and
the coordinator's nomination statistics. Missing parts are skipped with a note, so the script
also works after the single-agent half of the run.
"""

from __future__ import annotations

import glob
import importlib.util
import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("a14", ROOT / "experiments" / "analyze_scale14b.py")
A = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(A)

CELLS = {  # exp_id: (label, system)
    "ft_v2_sa_prompted": ("SA, numbers hidden (v2), prompted", "sa"),
    "ft_v2_sa_tuned": ("SA, numbers hidden (v2), fine-tuned", "sa"),
    "ft_v3b_sa_prompted": ("SA, numbers shown (v3-B), prompted", "sa"),
    "ft_v3b_sa_tuned": ("SA, numbers shown (v3-B), fine-tuned", "sa"),
    "ft_v3b_ma_prompted": ("MA, numbers shown (v3-B), prompted", "ma"),
    "ft_v3b_ma_tuned": ("MA, numbers shown (v3-B), fine-tuned", "ma"),
}
PAIRS = [  # (a, b, question)
    ("ft_v3b_sa_tuned", "ft_v3b_sa_prompted", "fine-tuning, numbers shown (SA)"),
    ("ft_v2_sa_tuned", "ft_v2_sa_prompted", "fine-tuning, numbers hidden (SA)"),
    ("ft_v3b_sa_prompted", "ft_v2_sa_prompted", "showing the numbers, prompted SA"),
    ("ft_v3b_sa_tuned", "ft_v2_sa_tuned", "showing the numbers, fine-tuned SA"),
    ("ft_v3b_ma_tuned", "ft_v3b_ma_prompted", "fine-tuning, numbers shown (MA)"),
    ("ft_v3b_ma_prompted", "ft_v3b_sa_prompted", "team vs single agent, prompted"),
    ("ft_v3b_ma_tuned", "ft_v3b_sa_tuned", "team vs single agent, fine-tuned"),
]
EARLIER = {"ft_v2_sa_prompted": ("v2_main", "sa"), "ft_v3b_sa_prompted": ("v3b_main", "sa"),
           "ft_v3b_ma_prompted": ("v3b_main", "ma")}


def have(exp: str) -> bool:
    return (ROOT / "results" / exp / "games.jsonl").exists()


def raw_stats(exp: str, system: str) -> dict:
    calls, tin, tout, lat = [], [], [], []
    for p in glob.glob(str(ROOT / "results" / exp / "raw" / "*.jsonl")):
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            if r.get("kind") != "decision" or r.get("system") != system.upper():
                continue
            u = r.get("usage") or {}
            calls.append(u.get("calls", 0))
            tin.append(u.get("input_tokens", 0))
            tout.append(u.get("output_tokens", 0))
            if u.get("cached_calls", 0) == 0:
                lat.append(r["decision_latency_s"])
    if not calls:
        return {}
    return {"decisions": len(calls), "calls": st.mean(calls), "in": st.mean(tin), "out": st.mean(tout),
            "s_mean": st.mean(lat) if lat else float("nan"), "uncached": len(lat),
            "fallback": None}


def main() -> None:
    out_lines: list[str] = []
    summary: dict = {}

    def say(s: str = "") -> None:
        out_lines.append(s)
        print(s)

    say("0) Decision quality on held-out positions (seeds 20270-20299, never trained on)")
    for part in ("ft_eval_sa", "ft_eval_ma"):
        f = ROOT / "results" / part / "eval.txt"
        if f.exists():
            say("   " + f.read_text(encoding="utf-8").strip().replace("\n", "\n   "))
            summary[part] = json.loads((ROOT / "results" / part / "eval.json").read_text(encoding="utf-8"))
        else:
            say(f"   ({part}: not available)")

    wins = {exp: A.per_seed_wins(exp, sysname) for exp, (_, sysname) in CELLS.items() if have(exp)}
    say("\n1) Win rate against Stat (zero playing noise, seeds 9000-9059 x 2 seat orders)")
    summary["win_rate"] = {}
    for exp, (label, _) in CELLS.items():
        if exp not in wins:
            say(f"   {label:<40} (not played)")
            continue
        w = wins[exp]
        k, n = sum(w.values()), 2 * len(w)
        lo, hi = A.wilson(k, n)
        summary["win_rate"][exp] = {"wins": k, "games": n, "rate": k / n, "ci": [lo, hi]}
        say(f"   {label:<40} {k}/{n} = {k / n:.1%}, 95% Wilson CI [{lo:.1%}, {hi:.1%}]")

    say("\n2) Paired per seed (wins in the two games against Stat; difference a - b)")
    for a, b, q in PAIRS:
        if a in wins and b in wins:
            say(f"   {q:<38}: {A.paired(wins[a], wins[b])}")
    cells = ("ft_v2_sa_prompted", "ft_v2_sa_tuned", "ft_v3b_sa_prompted", "ft_v3b_sa_tuned")
    if all(c in wins for c in cells):
        p2, t2, p3, t3 = (wins[c] for c in cells)
        did = [(t3[s] - p3[s]) - (t2[s] - p2[s]) for s in sorted(p3)]
        lo, hi = A.boot_ci(did)
        say(f"   {'interaction (FT gain shown - hidden)':<38}: mean {st.mean(did):+.3f} wins/seed, "
            f"bootstrap 95% CI [{lo:+.3f}, {hi:+.3f}]")

    say("\n3) Reproducibility: prompted systems on seeds 9000-9029, this run vs the earlier runs")
    for exp, (old, sysname) in EARLIER.items():
        if exp in wins and (ROOT / "results" / old / "games.jsonl").exists():
            new = {s: v for s, v in wins[exp].items() if s < 9030}
            prev = A.per_seed_wins(old, sysname)
            say(f"   {CELLS[exp][0]:<40} this run {sum(new.values())}/{2 * len(new)}, "
                f"earlier ({old}) {sum(prev.values())}/{2 * len(prev)}")

    say("\n4) Cost per LLM decision (L4, 8 game workers; seconds from uncached decisions)")
    for exp, (label, sysname) in CELLS.items():
        s = raw_stats(exp, sysname) if have(exp) else {}
        if s:
            say(f"   {label:<40} {s['calls']:.2f} calls, {s['in']:.0f} in / {s['out']:.0f} out tokens, "
                f"{s['s_mean']:.1f} s; {s['decisions']} decisions")

    tdir = ROOT / "results" / "ft_v3b" / "training"
    logs = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(tdir.glob("*.json"))}
    if logs:
        say("\n5) Training (one L4)")
        for k, v in logs.items():
            if "gpu_hours" in v:
                say(f"   {k:<12} {v['examples']} examples ({v['dropped_too_long']} too long), {v['steps']} steps, "
                    f"{v['gpu_hours']:.2f} GPU-hours, loss {v['log'][0]['loss']:.3f} -> {v['log'][-1]['loss']:.3f}")
        sa_h = logs.get("sa_v3b", {}).get("gpu_hours")
        ma_h = sum(logs[r]["gpu_hours"] for r in ("offense", "position", "safety", "coordinator") if r in logs)
        say(f"   SA {sa_h} GPU-hours (1 adapter); MA {ma_h:.2f} GPU-hours (4 adapters)")
        nom = tdir / "coordinator.stats.json"
        if nom.exists():
            say("   Trained specialists on the training positions: " + nom.read_text(encoding="utf-8").replace("\n", " "))
    out = ROOT / "results" / "ft_v3b"
    out.mkdir(parents=True, exist_ok=True)
    (out / "analysis.txt").write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    (out / "analysis.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
