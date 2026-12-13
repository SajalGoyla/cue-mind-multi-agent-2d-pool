"""Figures and numbers for the final report (docs/report/).

Everything is recomputed from the per-game logs in `results/*/games.jsonl`, so the report
cannot drift from the data. Run from the repository root:

    python experiments/make_report_figures.py

Writes `docs/report/fig_main.pdf`, `docs/report/fig_effects.pdf` and
`docs/report/numbers.txt` (every value quoted in the report, with its source).

Win rates use 95 % Wilson intervals over all games of a system against Stat at zero playing
noise. Paired effects are differences in wins per seed (each seed is played twice, once in
each seat order), reported in win-rate points, with a 95 % bootstrap interval over seeds
(10,000 resamples, fixed seed).
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "report"

# Validated two-slot categorical palette (CVD all-pairs dE 26.6, normal-vision 35.2);
# the no-LLM reference players are a deliberately neutral ink, not a third series.
C_SA, C_MA, C_BOT = "#257de0", "#f47230", "#5c5c5c"
INK, INK2, GRID = "#191919", "#666666", "#d8d8d8"

# system -> (experiment directories, policy name in games.jsonl)
SYSTEMS = {
    "sa_v2":        (["ft_v2_sa_prompted"], "sa"),
    "ma_v2":        (["v2_main"], "ma"),
    "sa_v3b":       (["ft_v3b_sa_prompted"], "sa"),
    "ma_v3b":       (["ft_v3b_ma_prompted"], "ma"),
    "sa_32b":       (["s32_v3b"], "sa"),
    "ma_32b":       (["s32_v3b"], "ma"),
    "sa_lora":      (["ft_v3b_sa_tuned"], "sa"),
    "ma_lora":      (["ft_v3b_ma_tuned"], "ma"),
    "sa_tool_3b":   (["shot_test"], "sa_test"),
    "ma_tool_3b":   (["shot_test"], "ma_test"),
    "sa_tool_32b":  (["s32_shot_test"], "sa_test"),
    "ma_tool_32b":  (["s32_shot_test"], "ma_test"),
    "rule":         (["rule_vs_stat"], "rule_geo"),
    "testbot":      (["shot_test", "s32_ref"], "statp_exact6"),
}


def load(system: str) -> tuple[dict[int, int], dict[int, int]]:
    """seed -> (wins, games) for one system against Stat at zero playing noise."""
    exps, policy = SYSTEMS[system]
    wins: dict[int, int] = defaultdict(int)
    games: dict[int, int] = defaultdict(int)
    for exp in exps:
        path = ROOT / "results" / exp / "games.jsonl"
        for line in path.read_text().splitlines():
            g = json.loads(line)
            if g["status"] != "finished" or g["noise"] != "none":
                continue
            players = g["players"]
            if policy not in players.values():
                continue
            seat = next(k for k, v in players.items() if v == policy)
            if players["P2" if seat == "P1" else "P1"] != "stat":
                continue
            games[g["seed"]] += 1
            wins[g["seed"]] += int(g["winner"] == seat)
    return dict(wins), dict(games)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p, d = k / n, 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (centre - half), 100 * (centre + half)


def win_rate(system: str) -> tuple[float, float, float, int, int]:
    wins, games = load(system)
    k, n = sum(wins.values()), sum(games.values())
    lo, hi = wilson(k, n)
    return 100 * k / n, lo, hi, k, n


def paired(a: str, b: str, boots: int = 10_000) -> tuple[float, float, float, int]:
    """a - b in win-rate points, paired on seeds where both played both seat orders."""
    wa, na = load(a)
    wb, nb = load(b)
    seeds = [s for s in sorted(set(na) & set(nb)) if na[s] == 2 and nb[s] == 2]
    d = np.array([wa[s] - wb[s] for s in seeds], dtype=float)
    rng = np.random.default_rng(0)
    draws = rng.choice(d, size=(boots, len(d)), replace=True).mean(axis=1)
    f = 50.0  # wins per seed (out of 2) -> win-rate points
    return f * d.mean(), f * np.percentile(draws, 2.5), f * np.percentile(draws, 97.5), len(seeds)


def seat_totals(system: str) -> dict[str, float]:
    exps, policy = SYSTEMS[system]
    tot: dict[str, float] = defaultdict(float)
    for exp in exps:
        for line in (ROOT / "results" / exp / "games.jsonl").read_text().splitlines():
            g = json.loads(line)
            if g["status"] != "finished" or g["noise"] != "none":
                continue
            players = g["players"]
            if policy not in players.values():
                continue
            seat = next(k for k, v in players.items() if v == policy)
            metrics = g["seat_metrics"].get(seat)
            if not metrics:
                continue
            for k, v in metrics.items():
                tot[k] += v
            tot["games"] += 1
    return tot


def style(ax) -> None:
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK2, length=0, labelsize=7.4)
    ax.xaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


# --------------------------------------------------------------------------- figure 1
ROWS = [
    ("3B, no forecasts",          "sa_v2",       "ma_v2"),
    ("3B + forecasts",            "sa_v3b",      "ma_v3b"),
    ("32B + forecasts",           "sa_32b",      "ma_32b"),
    ("3B + forecasts + LoRA",     "sa_lora",     "ma_lora"),
    ("3B + shot-test tool",       "sa_tool_3b",  "ma_tool_3b"),
    ("32B + shot-test tool",      "sa_tool_32b", "ma_tool_32b"),
]
BOTS = [("Rule (geometry only)", "rule"), ("Test bot (tests 6 shots)", "testbot")]


def figure_main(lines: list[str]) -> None:
    fig, ax = plt.subplots(figsize=(7.05, 2.95))
    labels, ticks = [], []
    y = 0.0
    for name, sa, ma in ROWS:
        for system, colour, marker, dy in ((sa, C_SA, "o", 0.19), (ma, C_MA, "s", -0.19)):
            p, lo, hi, k, n = win_rate(system)
            ax.plot([lo, hi], [y + dy] * 2, color=colour, lw=2.0, solid_capstyle="round",
                    zorder=2)
            ax.plot([p], [y + dy], marker=marker, ms=5.6, color=colour, mec="white",
                    mew=1.3, zorder=3)
            ax.annotate(f"{p:.1f}", (hi, y + dy), xytext=(5, 0), textcoords="offset points",
                        va="center", fontsize=6.8, color=INK)
            lines.append(f"  {name:24s} {'SA' if colour == C_SA else 'MA'}  "
                         f"{p:5.1f}% [{lo:.0f}, {hi:.0f}]  ({k}/{n})")
        labels.append(name)
        ticks.append(y)
        y -= 1.0
    y -= 0.35
    for name, system in BOTS:
        p, lo, hi, k, n = win_rate(system)
        ax.plot([lo, hi], [y] * 2, color=C_BOT, lw=2.0, solid_capstyle="round", zorder=2)
        ax.plot([p], [y], marker="D", ms=5.0, color=C_BOT, mec="white", mew=1.3, zorder=3)
        ax.annotate(f"{p:.1f}", (hi, y), xytext=(5, 0), textcoords="offset points",
                    va="center", fontsize=6.8, color=INK)
        labels.append(name)
        ticks.append(y)
        lines.append(f"  {name:24s} bot {p:5.1f}% [{lo:.0f}, {hi:.0f}]  ({k}/{n})")
        y -= 1.0

    ax.axvline(50, color=INK2, lw=1.0, ls=(0, (4, 3)), zorder=1)
    ax.annotate("level with Stat", (50, 0.92), xytext=(4, 0), textcoords="offset points",
                fontsize=6.9, color=INK2, va="center")
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, fontsize=7.4, color=INK)
    ax.set_ylim(y + 0.55, 1.25)
    ax.set_xlim(10, 80)
    ax.set_xlabel("win rate against Stat (%), 95 % interval", fontsize=7.4, color=INK2)
    style(ax)
    ax.plot([], [], "o", color=C_SA, ms=5.6, label="single agent (SA)")
    ax.plot([], [], "s", color=C_MA, ms=5.6, label="team of agents (MA)")
    ax.plot([], [], "D", color=C_BOT, ms=5.0, label="no LLM")
    leg = ax.legend(loc="upper right", frameon=False, fontsize=7.2, handletextpad=0.4,
                    borderpad=0.1, labelspacing=0.3)
    for text in leg.get_texts():
        text.set_color(INK)
    fig.tight_layout(pad=0.3)
    for ext in ("pdf", "png"):  # pdf for the report, png for the README
        fig.savefig(OUT / f"fig_main.{ext}", bbox_inches="tight", pad_inches=0.02, dpi=220)
    plt.close(fig)


# --------------------------------------------------------------------------- figure 2
# Panel A: what one added technique is worth, to the single agent and to the team.
EFFECTS = [
    ("Forecasts in the prompt (3B)", ("sa_v3b", "sa_v2"), None),
    ("Bigger model (3B to 32B)",     ("sa_32b", "sa_v3b"), ("ma_32b", "ma_v3b")),
    ("LoRA fine-tuning (3B)",        ("sa_lora", "sa_v3b"), ("ma_lora", "ma_v3b")),
    ("Shot-test tool (3B)",          ("sa_tool_3b", "sa_v3b"), ("ma_tool_3b", "ma_v3b")),
    ("Shot-test tool (32B)",         ("sa_tool_32b", "sa_32b"), ("ma_tool_32b", "ma_32b")),
]
# Panel B: the research question itself, in every setting we could test it in.
TEAM_EFFECT = [
    ("3B + forecasts",        ("ma_v3b", "sa_v3b")),
    ("32B + forecasts",       ("ma_32b", "sa_32b")),
    ("3B + forecasts + LoRA", ("ma_lora", "sa_lora")),
    ("32B + shot-test tool",  ("ma_tool_32b", "sa_tool_32b")),
]


def interval(ax, pair, y, colour, marker, lines, name, who) -> None:
    eff, lo, hi, n = paired(*pair)
    ax.plot([lo, hi], [y] * 2, color=colour, lw=1.9, solid_capstyle="round", zorder=2)
    ax.plot([eff], [y], marker=marker, ms=4.8, color=colour, mec="white", mew=1.2, zorder=3)
    lines.append(f"  {name:32s} {who}  {eff:+5.1f} pts [{lo:+.0f}, {hi:+.0f}]  ({n} seeds)")


def figure_effects(lines: list[str]) -> None:
    fig, ax = plt.subplots(figsize=(3.38, 2.52))
    labels, ticks = [], []
    y = 0.0
    for name, sa_pair, ma_pair in EFFECTS:
        for pair, colour, marker, dy, who in ((sa_pair, C_SA, "o", 0.18, "SA"),
                                              (ma_pair, C_MA, "s", -0.18, "MA")):
            if pair is not None:
                interval(ax, pair, y + dy, colour, marker, lines, name, who)
        labels.append(name)
        ticks.append(y)
        y -= 1.0
    lines.append("")
    y -= 0.45
    sep = y + 0.5
    for name, pair in TEAM_EFFECT:
        interval(ax, pair, y, C_BOT, "^", lines, "team - single, " + name, "  ")
        labels.append(name)
        ticks.append(y)
        y -= 1.0
    ax.axhline(sep, color=GRID, lw=0.8, zorder=1)
    ax.axvline(0, color=INK2, lw=1.0, zorder=1)
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, fontsize=6.3, color=INK)
    ax.set_ylim(y + 0.5, 0.6)
    ax.set_xlabel("effect on win rate (points), paired by seed", fontsize=6.8, color=INK2)
    style(ax)
    ax.tick_params(labelsize=6.6)
    ax.plot([], [], "o", color=C_SA, ms=4.8, label="single agent")
    ax.plot([], [], "s", color=C_MA, ms=4.8, label="team")
    ax.plot([], [], "^", color=C_BOT, ms=4.8, label="team $-$ single")
    leg = ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False,
                    fontsize=6.6, handletextpad=0.3, columnspacing=1.1, borderpad=0.0)
    for text in leg.get_texts():
        text.set_color(INK)
    fig.tight_layout(pad=0.3)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig_effects.{ext}", bbox_inches="tight", pad_inches=0.02, dpi=220)
    plt.close(fig)


# --------------------------------------------------------- figure 3 (report, two panels)
def panel_rates(ax) -> None:
    labels, ticks = [], []
    y = 0.0
    for name, sa, ma in ROWS:
        for system, colour, marker, dy in ((sa, C_SA, "o", 0.19), (ma, C_MA, "s", -0.19)):
            p, lo, hi, _, _ = win_rate(system)
            ax.plot([lo, hi], [y + dy] * 2, color=colour, lw=1.9, solid_capstyle="round", zorder=2)
            ax.plot([p], [y + dy], marker=marker, ms=5.0, color=colour, mec="white", mew=1.2,
                    zorder=3)
            ax.annotate(f"{p:.1f}", (hi, y + dy), xytext=(4, 0), textcoords="offset points",
                        va="center", fontsize=6.2, color=INK)
        labels.append(name)
        ticks.append(y)
        y -= 1.0
    y -= 0.35
    for name, system in BOTS:
        p, lo, hi, _, _ = win_rate(system)
        ax.plot([lo, hi], [y] * 2, color=C_BOT, lw=1.9, solid_capstyle="round", zorder=2)
        ax.plot([p], [y], marker="D", ms=4.5, color=C_BOT, mec="white", mew=1.2, zorder=3)
        ax.annotate(f"{p:.1f}", (hi, y), xytext=(4, 0), textcoords="offset points", va="center",
                    fontsize=6.2, color=INK)
        labels.append(name)
        ticks.append(y)
        y -= 1.0
    ax.axvline(50, color=INK2, lw=1.0, ls=(0, (4, 3)), zorder=1)
    ax.annotate("level with Stat", (50, 0.95), xytext=(4, 0), textcoords="offset points",
                fontsize=6.3, color=INK2, va="center")
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, fontsize=6.8, color=INK)
    ax.set_ylim(y + 0.55, 1.3)
    ax.set_xlim(10, 80)
    ax.set_xlabel("(a) win rate against Stat (%)", fontsize=6.9, color=INK2)
    style(ax)
    ax.tick_params(labelsize=6.3)


def panel_effects(ax) -> None:
    sink: list[str] = []
    labels, ticks = [], []
    y = 0.0
    for name, sa_pair, ma_pair in EFFECTS:
        for pair, colour, marker, dy in ((sa_pair, C_SA, "o", 0.19), (ma_pair, C_MA, "s", -0.19)):
            if pair is not None:
                interval(ax, pair, y + dy, colour, marker, sink, name, "")
        labels.append(name)
        ticks.append(y)
        y -= 1.0
    y -= 0.35
    sep = y + 0.5
    for name, pair in TEAM_EFFECT:
        interval(ax, pair, y, C_BOT, "^", sink, name, "")
        labels.append(name)
        ticks.append(y)
        y -= 1.0
    ax.axhline(sep, color=GRID, lw=0.8, zorder=1)
    ax.axvline(0, color=INK2, lw=1.0, zorder=1)
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, fontsize=6.8, color=INK)
    ax.set_ylim(y + 0.55, 1.3)
    ax.set_xlabel("(b) effect on win rate (points)", fontsize=6.9, color=INK2)
    style(ax)
    ax.tick_params(labelsize=6.3)


def figure_combined() -> None:
    """The single report figure: win rates (a) beside per-technique effects (b)."""
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 1.74),
                             gridspec_kw={"width_ratios": [1.26, 1.0], "wspace": 0.42})
    panel_rates(axes[0])
    panel_effects(axes[1])
    handles = [
        axes[0].plot([], [], "o", color=C_SA, ms=5.0, label="single agent (SA)")[0],
        axes[0].plot([], [], "s", color=C_MA, ms=5.0, label="team of agents (MA)")[0],
        axes[0].plot([], [], "D", color=C_BOT, ms=4.5, label="no LLM / team $-$ single")[0],
    ]
    leg = fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.045), ncol=3,
                     frameon=False, fontsize=7.0, handletextpad=0.35, columnspacing=1.6)
    for text in leg.get_texts():
        text.set_color(INK)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig_report.{ext}", bbox_inches="tight", pad_inches=0.03, dpi=220)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    lines = ["Numbers quoted in the report (recomputed from results/*/games.jsonl).", "",
             "Win rate against Stat, zero playing noise, 95 % Wilson interval",
             "(figure 1; 120 games per system, 60 for the 3B shot-test rows):"]
    figure_main(lines)
    lines += ["", "Paired effects in win-rate points, 95 % bootstrap interval (figure 2):"]
    figure_effects(lines)
    figure_combined()

    lines += ["", "Head-to-head comparisons quoted in the text:"]
    for label, a, b in [("32B SA-test  - test bot", "sa_tool_32b", "testbot"),
                        ("32B SA-test  - 3B LoRA SA", "sa_tool_32b", "sa_lora"),
                        ("32B SA-test  - Rule", "sa_tool_32b", "rule"),
                        ("3B LoRA SA   - Rule", "sa_lora", "rule"),
                        ("MA - SA, 3B + forecasts", "ma_v3b", "sa_v3b"),
                        ("MA - SA, 3B + LoRA", "ma_lora", "sa_lora"),
                        ("MA - SA, 32B + tool", "ma_tool_32b", "sa_tool_32b")]:
        eff, lo, hi, n = paired(a, b)
        lines.append(f"  {label:28s} {eff:+5.1f} pts [{lo:+.0f}, {hi:+.0f}]  ({n} seeds)")

    lines += ["", "Per-decision play and cost (all games of the system against Stat):"]
    for label, system in [("Rule", "rule"), ("3B SA prompted", "sa_v3b"),
                          ("3B SA fine-tuned", "sa_lora"), ("32B SA-test", "sa_tool_32b"),
                          ("32B MA-test", "ma_tool_32b")]:
        t = seat_totals(system)
        lines.append(
            f"  {label:18s} decisions {t['decisions']:5.0f}  "
            f"pot success {t['pots_made'] / t['pot_attempts']:.3f}  "
            f"fouls/game {t['fouls'] / t['games']:.2f}  "
            f"scratches/decision {t['scratches'] / t['decisions']:.3f}  "
            f"LLM calls/decision {t['calls'] / t['decisions']:.2f}  "
            f"input tokens/decision {t['input_tokens'] / t['decisions']:.0f}")

    (OUT / "numbers.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwrote fig_report, fig_main, fig_effects (.pdf/.png) and numbers.txt in {OUT}")


if __name__ == "__main__":
    main()
