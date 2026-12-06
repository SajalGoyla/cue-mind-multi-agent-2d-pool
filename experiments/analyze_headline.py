"""Main results across all experiments: win rates against Stat and paired effects.

    python experiments/analyze_headline.py            # writes results/headline.md and results/figures/headline_win_rates.png
    python experiments/analyze_headline.py --tools    # also prints how the agents used the shot-test tool
                                                      # (needs raw logs: unzip results/raw_logs_32b.zip and
                                                      #  results/raw_logs_shot_test_and_bots.zip from the repo root)

Zero playing noise only. Wilson 95% intervals; effects are paired by seed (bootstrap over seeds).
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import random
from pathlib import Path

RES = Path(__file__).resolve().parents[1] / "results"

# system -> (label, [(experiment, player name), ...]); several experiments = disjoint seed ranges
SYSTEMS = {
    "rule": ("Rule (no LLM, no simulation)", [("rule_vs_stat", "rule_geo")]),
    "sa_3b_hidden": ("3B, no forecasts", [("ft_v2_sa_prompted", "sa")]),
    "ma_3b_hidden": ("3B, no forecasts", [("v2_main", "ma")]),
    "sa_3b": ("3B + forecasts", [("ft_v3b_sa_prompted", "sa")]),
    "ma_3b": ("3B + forecasts", [("ft_v3b_ma_prompted", "ma")]),
    "sa_32b": ("32B + forecasts", [("s32_v3b", "sa")]),
    "ma_32b": ("32B + forecasts", [("s32_v3b", "ma")]),
    "sa_lora": ("3B + forecasts + LoRA fine-tuning", [("ft_v3b_sa_tuned", "sa")]),
    "ma_lora": ("3B + forecasts + LoRA fine-tuning", [("ft_v3b_ma_tuned", "ma")]),
    "sa_3b_tool": ("3B + shot-test tool", [("shot_test", "sa_test")]),
    "ma_3b_tool": ("3B + shot-test tool", [("shot_test", "ma_test")]),
    "sa_32b_tool": ("32B + shot-test tool", [("s32_shot_test", "sa_test")]),
    "ma_32b_tool": ("32B + shot-test tool", [("s32_shot_test", "ma_test")]),
    "bot_tool": ("Test bot (tries 6 shots in the simulator, plays the best)",
                 [("shot_test", "statp_exact6"), ("s32_ref", "statp_exact6")]),
}
ROWS = ["3b_hidden", "3b", "32b", "lora", "3b_tool", "32b_tool"]
EFFECTS = [  # label, system, compared with
    ("Forecasts in the prompt, 3B SA", "sa_3b", "sa_3b_hidden"),
    ("32B instead of 3B, SA", "sa_32b", "sa_3b"), ("32B instead of 3B, MA", "ma_32b", "ma_3b"),
    ("LoRA, SA", "sa_lora", "sa_3b"), ("LoRA, MA", "ma_lora", "ma_3b"),
    ("Shot-test tool, 3B SA", "sa_3b_tool", "sa_3b"), ("Shot-test tool, 3B MA", "ma_3b_tool", "ma_3b"),
    ("Shot-test tool, 32B SA", "sa_32b_tool", "sa_32b"), ("Shot-test tool, 32B MA", "ma_32b_tool", "ma_32b"),
    ("Team instead of single agent, 3B", "ma_3b", "sa_3b"), ("Team instead of single agent, 32B", "ma_32b", "sa_32b"),
    ("Team instead of single agent, LoRA", "ma_lora", "sa_lora"),
    ("Team instead of single agent, 3B tool", "ma_3b_tool", "sa_3b_tool"),
    ("Team instead of single agent, 32B tool", "ma_32b_tool", "sa_32b_tool"),
    ("32B SA with tool vs test bot", "sa_32b_tool", "bot_tool"),
    ("32B SA with tool vs 3B LoRA SA", "sa_32b_tool", "sa_lora"),
    ("3B LoRA SA vs 32B SA", "sa_lora", "sa_32b"),
    ("32B SA vs Rule", "sa_32b", "rule"), ("32B MA vs Rule", "ma_32b", "rule"),
]


def wins(sources: list[tuple[str, str]]) -> dict[int, list[bool]]:
    """Seed -> results of the two games (one per seat) against Stat, zero playing noise."""
    out: dict[int, list[bool]] = collections.defaultdict(list)
    for exp, name in sources:
        for line in (RES / exp / "games.jsonl").read_text(encoding="utf-8").splitlines():
            g = json.loads(line)
            if g["noise"] != "none" or g["status"] != "finished" or set(g["players"].values()) != {name, "stat"}:
                continue
            out[g["seed"]].append(g["players"][g["winner"]] == name)
    return out


def wilson(w: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    p = w / n
    c, h = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return 100 * p, 100 * (c - h) / (1 + z * z / n), 100 * (c + h) / (1 + z * z / n)


def effect(a: dict, b: dict, n_boot: int = 10_000) -> tuple[float, float, float, int]:
    rng = random.Random(0)
    d = [100 * (sum(a[s]) / len(a[s]) - sum(b[s]) / len(b[s])) for s in sorted(set(a) & set(b))]
    boot = sorted(sum(rng.choices(d, k=len(d))) / len(d) for _ in range(n_boot))
    return sum(d) / len(d), boot[int(0.025 * n_boot)], boot[int(0.975 * n_boot)], len(d)


def figure(stats: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [("Rule (no LLM)", [("rule", "0.45", 0)])]
    rows += [(SYSTEMS["sa_" + r][0].replace(" fine-tuning", ""),
              [("sa_" + r, "#2a78d6", -0.14), ("ma_" + r, "#e07b39", 0.14)]) for r in ROWS]
    rows += [("Test bot (no LLM)", [("bot_tool", "0.45", 0)])]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    for y, (_, marks) in enumerate(rows):
        for key, color, dy in marks:
            p, lo, hi, _ = stats[key]
            ax.plot([lo, hi], [y + dy] * 2, color=color, lw=2.5, alpha=0.4)
            ax.plot(p, y + dy, "o", color=color, ms=8)
            ax.text(76, y + dy, f"{p:.1f}%", va="center", color=color, fontsize=10)
    ax.axvline(50, color="0.3", ls="--", lw=1)
    ax.text(50, -0.72, "level with Stat", ha="center", color="0.3", fontsize=9,
            bbox={"fc": "white", "ec": "none", "pad": 2})
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set_ylim(len(rows) - 0.5, -0.95)
    ax.set_xlim(0, 84)
    ax.set_xticks(range(0, 80, 10))
    ax.set_xlabel("Win rate against Stat (%), with 95% interval")
    ax.plot([], [], "o", color="#2a78d6", label="Single agent (SA)")
    ax.plot([], [], "o", color="#e07b39", label="Team (MA)")
    ax.legend(loc="lower left", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(RES / "figures" / "headline_win_rates.png", dpi=200)


def tool_use() -> None:
    """How the agents used the shot-test tool, from the raw decision logs."""
    for exp in ("shot_test", "s32_shot_test"):
        files = list((RES / exp / "raw").glob("*.jsonl"))
        if not files:
            print(f"{exp}: no raw logs (unzip them first, see the module docstring)")
            continue
        st: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
        for f in files:
            for line in f.read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                tests = (r.get("trace") or {}).get("tests")
                if r["kind"] != "decision" or r["system"] not in ("SA-test", "MA-test") or not tests:
                    continue
                c, best = st[r["system"]], max(t["value"] for t in tests)
                chosen = [t["value"] for t in tests if t["shot_id"] == r["decision"]["shot_id"]]
                c["n"] += 1
                c["tests"] += len(tests)
                c["best"] += bool(chosen) and chosen[0] >= best - 1e-9
        for s, c in sorted(st.items()):
            print(f"{exp} {s}: {c['n']} decisions, {c['tests'] / c['n']:.1f} shots tested, "
                  f"picks the best-tested shot {100 * c['best'] / c['n']:.1f}%")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tools", action="store_true")
    a = ap.parse_args()
    data = {k: wins(src) for k, (_, src) in SYSTEMS.items()}
    stats = {}
    for k, d in data.items():
        n = sum(map(len, d.values()))
        stats[k] = (*wilson(sum(map(sum, d.values())), n), n)

    def cell(k: str) -> str:
        p, lo, hi, n = stats[k]
        return f"{p:.1f}% [{lo:.0f}, {hi:.0f}]" + ("" if n == 120 else " *")

    md = ["# CueMind: main results", "",
          "Generated by `python experiments/analyze_headline.py`; do not edit by hand.", "",
          "Win rate against **Stat**, the simulation-based reference player (50% = level with Stat), "
          "with 95% intervals.", "",
          "| System | Single agent (SA) | Team (MA) |", "|---|---|---|"]
    md += [f"| {SYSTEMS['sa_' + r][0]} | {cell('sa_' + r)} | {cell('ma_' + r)} |" for r in ROWS]
    md += ["", "| Bots without an LLM | Win rate vs Stat |", "|---|---|"]
    md += [f"| {SYSTEMS[k][0]} | {cell(k)} |" for k in ("rule", "bot_tool")]
    md += ["", "No playing noise. 120 games per system on seeds 9000-9059, except * = 60 games on seeds 9000-9029.", "",
           "- Only one LLM system is clearly above Stat: the 32B single agent with the shot-test tool. "
           "A bot with the same tests does about as well.",
           "- Fine-tuning brings the 3B single agent level with Stat.",
           "- The team never won significantly more games than the single agent.", "",
           "## Effect of each change", "",
           "Difference in win rate against Stat, in points, paired by seed.", "",
           "| Change | Effect [95% interval] | Seeds |", "|---|---|---|"]
    for label, x, y in EFFECTS:
        m, lo, hi, n = effect(data[x], data[y])
        md.append(f"| {label} | {m:+.1f} [{lo:+.1f}, {hi:+.1f}] | {n} |")
    md += ["", "Details: `docs/RESULTS_SCALE_32B.md`, `docs/RESULTS_LORA_V3B.md`, "
           "`docs/RESULTS_MEMORY_PILOT.md`, `docs/RESULTS_SCALE_14B.md`."]
    (RES / "headline.md").write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")
    figure(stats)
    print("\n".join(md))
    if a.tools:
        tool_use()


if __name__ == "__main__":
    main()
