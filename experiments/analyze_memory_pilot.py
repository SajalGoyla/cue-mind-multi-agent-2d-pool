"""Game-memory pilot results (docs/plans/PLAN_MEMORY_PILOT.md).

    python experiments/analyze_memory_pilot.py      # writes results/pilot_memory/analysis.{txt,json}

Per system: decision quality over all its decisions (EV regret = EV of Stat's best shot minus EV
of the chosen shot, from the forecasts stored with every menu; how often it picks Stat's best),
the same split by how far into the game the decision is (memory can only matter once there is
something to remember), pot success, scratches, safeties, win rate, calls and seconds. Arms are
compared with a bootstrap over seeds (each seed is two games, both seat orders), so decisions
from the same game are kept together.
"""

from __future__ import annotations

import glob
import json
import math
import random
import statistics as st
from collections import defaultdict
from pathlib import Path

from cuemind.candidates.model import Candidate
from cuemind.train.labels import labels

ROOT = Path(__file__).resolve().parents[1]
ARMS = {"pilot_mem_sa_base": ("SA, no memory", "SA"), "pilot_mem_sa_mem": ("SA, game memory", "SA"),
        "pilot_mem_ma_base": ("MA, no memory (4 agents)", "MA"),
        "pilot_mem_ma_mem": ("MA, game analyst (5 agents)", "MA")}
PHASES = ((0, 2, "decisions 1-2"), (2, 5, "decisions 3-5"), (5, 999, "decisions 6+"))


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p, d = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def load(exp: str, system: str) -> dict:
    """Decisions grouped by seed, and wins per seed."""
    by_seed: dict[int, list[dict]] = defaultdict(list)
    for p in sorted(glob.glob(str(ROOT / "results" / exp / "raw" / "*.jsonl"))):
        n_own = 0
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            if r.get("kind") != "decision" or r.get("system") != system:
                continue
            cands = [Candidate.model_validate(c) for c in r["candidates"]]
            if any(c.rollouts is None for c in cands):
                continue
            lab = labels(cands)
            sid = r["decision"]["shot_id"]
            c = next(x for x in cands if x.shot_id == sid)
            o, u = r["outcome"], r.get("usage") or {}
            by_seed[r["seed"]].append({
                "own_idx": n_own, "regret": lab.ev[lab.best] - lab.ev[sid], "hit": sid == lab.best,
                "pot": c.shot_type == "pot", "made": bool(o["called_ball_made"] and o["legal"]),
                "scratch": (o["foul"] or "").startswith("scratch"), "fallback": bool(r.get("fallback")),
                "calls": u.get("calls", 0), "in": u.get("input_tokens", 0),
                "s": r["decision_latency_s"] if not u.get("cached_calls") else None,
                "briefing": (r.get("trace") or {}).get("briefing")})
            n_own += 1
    wins: dict[int, int] = defaultdict(int)
    gpath = ROOT / "results" / exp / "games.jsonl"
    if gpath.exists():
        for line in open(gpath, encoding="utf-8"):
            g = json.loads(line)
            seats = {v: k for k, v in g["players"].items()}
            wins[g["seed"]] += g["winner"] == seats.get(system.lower())
    return {"dec": dict(by_seed), "wins": dict(wins)}


def mean_of(dec: dict, key: str, sel=lambda d: True) -> float:
    xs = [d[key] for ds in dec.values() for d in ds if sel(d)]
    return sum(xs) / len(xs) if xs else float("nan")


def boot_diff(a: dict, b: dict, key: str, sel=lambda d: True, reps: int = 5000) -> tuple[float, float, float]:
    """Difference of decision means (a - b), bootstrap over seeds (same seeds for both arms)."""
    seeds = sorted(set(a) & set(b))
    rng = random.Random(0)

    def m(dec, ss):
        xs = [d[key] for s in ss for d in dec[s] if sel(d)]
        return sum(xs) / len(xs) if xs else 0.0

    est = m(a, seeds) - m(b, seeds)
    sims = sorted(m(a, ss) - m(b, ss) for ss in ([rng.choice(seeds) for _ in seeds] for _ in range(reps)))
    return est, sims[int(0.025 * reps)], sims[int(0.975 * reps) - 1]


def main() -> None:
    lines: list[str] = []
    summary: dict = {}

    def say(s: str = "") -> None:
        lines.append(s)
        print(s)

    data = {exp: load(exp, sysname) for exp, (_, sysname) in ARMS.items()
            if (ROOT / "results" / exp / "raw").exists()}
    say("1) Decision quality (all decisions of the system; EV regret: lower is better; random pick ~0.58)")
    for exp, d in data.items():
        dec = d["dec"]
        n = sum(len(v) for v in dec.values())
        row = {"decisions": n, "regret": mean_of(dec, "regret"), "stat_best": mean_of(dec, "hit"),
               "pot_success": mean_of(dec, "made", lambda x: x["pot"]), "scratch": mean_of(dec, "scratch"),
               "safety_rate": 1 - mean_of(dec, "pot"), "fallback": mean_of(dec, "fallback"),
               "calls": mean_of(dec, "calls"), "input_tokens": mean_of(dec, "in"),
               "seconds": st.median([x["s"] for v in dec.values() for x in v if x["s"] is not None] or [float("nan")])}
        row["by_phase"] = {name: mean_of(dec, "regret", lambda x, lo=lo, hi=hi: lo <= x["own_idx"] < hi)
                           for lo, hi, name in PHASES}
        summary[exp] = row
        say(f"   {ARMS[exp][0]:<30} {n} decisions: regret {row['regret']:.3f}, Stat's best {row['stat_best']:.0%}, "
            f"pot success {row['pot_success']:.0%}, scratch {row['scratch']:.1%}, safeties {row['safety_rate']:.0%}, "
            f"fallbacks {row['fallback']:.1%}; {row['calls']:.2f} calls, {row['input_tokens']:.0f} input tokens, "
            f"{row['seconds']:.1f} s median")
        say("      regret by phase: " + ", ".join(f"{k} {v:.3f}" for k, v in row["by_phase"].items()))

    say("\n2) Paired comparisons over seeds (difference a - b; bootstrap 95% CI)")
    pairs = [("pilot_mem_sa_mem", "pilot_mem_sa_base", "memory, single agent"),
             ("pilot_mem_ma_mem", "pilot_mem_ma_base", "memory + analyst, team"),
             ("pilot_mem_ma_base", "pilot_mem_sa_base", "team vs single, no memory"),
             ("pilot_mem_ma_mem", "pilot_mem_sa_mem", "team vs single, with memory")]
    summary["pairs"] = {}
    for a, b, q in pairs:
        if a in data and b in data:
            r = boot_diff(data[a]["dec"], data[b]["dec"], "regret")
            late = boot_diff(data[a]["dec"], data[b]["dec"], "regret", lambda x: x["own_idx"] >= 5)
            wa, wb = data[a]["wins"], data[b]["wins"]
            dw = [wa.get(s, 0) - wb.get(s, 0) for s in sorted(set(wa) | set(wb))]
            summary["pairs"][q] = {"regret": r, "regret_late": late, "wins_per_seed": st.mean(dw) if dw else None}
            say(f"   {q:<30} regret {r[0]:+.3f} [{r[1]:+.3f}, {r[2]:+.3f}]; decisions 6+ {late[0]:+.3f} "
                f"[{late[1]:+.3f}, {late[2]:+.3f}]; wins per seed {st.mean(dw):+.2f}")

    say("\n3) Win rate against Stat (20 seeds x 2 seat orders)")
    for exp, d in data.items():
        k, n = sum(d["wins"].values()), 2 * len(d["wins"])
        if n:
            lo, hi = wilson(k, n)
            say(f"   {ARMS[exp][0]:<30} {k}/{n} = {k / n:.0%} [{lo:.0%}, {hi:.0%}]")

    if "pilot_mem_ma_mem" in data:
        b = [x["briefing"] for v in data["pilot_mem_ma_mem"]["dec"].values() for x in v if x.get("briefing")]
        say(f"\n4) Game analyst: {len(b)} briefings; three examples (late in a game):")
        late = [x["briefing"] for v in data["pilot_mem_ma_mem"]["dec"].values() for x in v
                if x.get("briefing") and x["own_idx"] >= 5]
        for t in random.Random(1).sample(late, min(3, len(late))):
            say(f"   - {t}")
    out = ROOT / "results" / "pilot_memory"
    out.mkdir(parents=True, exist_ok=True)
    (out / "analysis.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "analysis.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
