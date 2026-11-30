"""Game-level analysis of the v3-B fine-tuning run (docs/RESULTS_LORA_V3B.md, docs/ANALYSIS_GAMES_V3B.md).

    python experiments/analyze_games_ft_v3b.py
        -> results/ft_v3b/game_analysis.{txt,json}, results/figures/ft_v3b_*.png

Reads every shot of the six game runs (720 games against Stat, seeds 9000-9059, both seat orders,
zero playing noise) from results/<exp>/raw/, or from results/raw_logs_ft_v3b.zip when the raw
folders are absent (they are git-ignored). Every decision carries its whole menu with the
forecasts, so each choice can be valued exactly as Stat values it (EV), whoever made it.

Sections: shot-selection profile; where the lost value comes from (kind of mistake); situations;
list-position bias; what the prompted model writes as its reason; the team's nominations; fouls;
how games end; turns at the table; paired-seed divergence (zero noise makes a seed's game
identical across systems until the first different choice).
"""

from __future__ import annotations

import io
import json
import math
import random
import re
import zipfile
from collections import defaultdict
from pathlib import Path

import pandas as pd

from cuemind.candidates.model import Candidate
from cuemind.train.labels import labels, parts

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "ft_v3b"
FIG = ROOT / "results" / "figures"
ZIP = ROOT / "results" / "raw_logs_ft_v3b.zip"
SYSTEMS = {  # exp -> (short label, long label)
    "ft_v2_sa_prompted": ("SA hidden prompted", "SA, numbers hidden, prompted"),
    "ft_v2_sa_tuned": ("SA hidden tuned", "SA, numbers hidden, fine-tuned"),
    "ft_v3b_sa_prompted": ("SA shown prompted", "SA, numbers shown, prompted"),
    "ft_v3b_sa_tuned": ("SA shown tuned", "SA, numbers shown, fine-tuned"),
    "ft_v3b_ma_prompted": ("Team shown prompted", "Team, numbers shown, prompted"),
    "ft_v3b_ma_tuned": ("Team shown tuned", "Team, numbers shown, fine-tuned"),
}
SHORT = {k: v[0] for k, v in SYSTEMS.items()}
SOLIDS, STRIPES = {str(i) for i in range(1, 8)}, {str(i) for i in range(9, 16)}
MISTAKE = {"same": "Stat's best", "same pot, other stroke": "right pot, other speed/spin",
           "same ball, other pocket": "other ball or pocket", "other ball": "other ball or pocket"}
PAIRS = [("ft_v3b_sa_prompted", "ft_v3b_sa_tuned"), ("ft_v2_sa_prompted", "ft_v3b_sa_prompted"),
         ("ft_v2_sa_tuned", "ft_v3b_sa_tuned"), ("ft_v3b_ma_prompted", "ft_v3b_ma_tuned"),
         ("ft_v3b_sa_prompted", "ft_v3b_ma_prompted"), ("ft_v3b_sa_tuned", "ft_v3b_ma_tuned")]
# chart tokens (dataviz reference palette, light mode)
INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
SERIES = ["#257de0", "#f47230", "#00b894"]


# ---------------------------------------------------------------- loading

def game_files() -> dict[str, list[list[dict]]]:
    """exp -> list of games, each a list of shot records in order."""
    out: dict[str, list[list[dict]]] = {}
    for exp in SYSTEMS:
        raw = sorted((ROOT / "results" / exp / "raw").glob("*.jsonl"))
        if raw:
            out[exp] = [[json.loads(x) for x in open(p, encoding="utf-8")] for p in raw]
    missing = [e for e in SYSTEMS if e not in out]
    if missing:
        with zipfile.ZipFile(ZIP) as z:
            for exp in missing:
                names = sorted(n for n in z.namelist() if n.startswith(f"results/{exp}/raw/") and n.endswith(".jsonl"))
                out[exp] = [[json.loads(x) for x in io.TextIOWrapper(z.open(n), encoding="utf-8")] for n in names]
    return out


def group_left(balls: dict, g: str | None) -> int | None:
    return {"solids": len(SOLIDS & set(balls)), "stripes": len(STRIPES & set(balls))}.get(g or "")


def situation(bih: bool, group: str | None, left: int | None) -> str:
    if bih:
        return "ball in hand"
    if group not in ("solids", "stripes"):  # no group yet (logged as None or "open")
        return "open table"
    if left == 0:
        return "on the 8"
    return "1-2 balls left" if left <= 2 else "3+ balls left"


def mistake(c: Candidate, b: Candidate) -> str:
    if c.shot_id == b.shot_id:
        return "same"
    if c.shot_type != b.shot_type:
        return "pot vs safety"
    if c.target_ball == b.target_ball and c.pocket == b.pocket:
        return "same pot, other stroke"
    return "same ball, other pocket" if c.target_ball == b.target_ball else "other ball"


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    dec, games = [], []
    for exp, gl in game_files().items():
        for recs in gl:
            first = recs[0]
            llm_first = first["game_id"].split("_none_")[0].endswith("_vs_stat")
            last = recs[-1]["outcome"]
            n_own: dict[str, int] = defaultdict(int)
            for r in recs:
                if r["kind"] != "decision":
                    continue
                cands = [Candidate.model_validate(c) for c in r["candidates"]]
                if any(c.rollouts is None for c in cands):
                    continue
                lab = labels(cands)
                ids = [c.shot_id for c in cands]
                byid = {c.shot_id: c for c in cands}
                sid = r["decision"]["shot_id"]
                c, b = byid[sid], byid[lab.best]
                pc, pb = parts(c), parts(b)
                st = r["state"]
                me = st["shooter"]
                g = (st.get("groups") or {}).get(me)
                o = r["outcome"]
                foul = o.get("foul") or ""
                best_ev = lab.ev[lab.best]
                trace = r.get("trace") or {}
                dec.append(dict(
                    exp=exp, llm=r["system"] != "Stat", system=r["system"], seed=r["seed"], llm_first=llm_first,
                    game_id=r["game_id"], shot_index=r["shot_index"], own_idx=n_own[r["system"]],
                    state_hash=r["state_hash"], sit=situation(bool(r.get("ball_in_hand")), g, group_left(st["balls"], g)),
                    n_cands=len(ids), pos_chosen=ids.index(sid), pos_best=ids.index(lab.best),
                    tied_best=sum(abs(v - best_ev) < 1e-9 for v in lab.ev.values()) > 1,
                    chosen=sid, best=lab.best, hit=sid == lab.best, ev=lab.ev[sid], regret=best_ev - lab.ev[sid],
                    d_offense=pb.offense - pc.offense, d_position=0.5 * (pb.position - pc.position),
                    d_risk=pc.risk - pb.risk, mistake=mistake(c, b),
                    type=c.shot_type, power=c.power_label, spin=c.spin_label,
                    p_pot=c.rollouts.p_pot, p_scratch=c.rollouts.p_scratch, p_foul=c.rollouts.p_foul,
                    next_ease=c.rollouts.next_ease, best_p_pot=b.rollouts.p_pot, best_next=b.rollouts.next_ease,
                    best_p_scratch=b.rollouts.p_scratch,
                    made=bool(o.get("called_ball_made") and o.get("legal")), foul=foul,
                    turn_over=bool(o.get("turn_over")), game_over=bool(o.get("game_over")),
                    won=o.get("winner") == r["seat"] if o.get("game_over") else False,
                    rationale=r["decision"].get("rationale") or "",
                    unanimous=trace.get("unanimous"),
                    shortlists=json.dumps({k: [x["shot_id"] for x in v] for k, v in (trace.get("shortlists") or {}).items()})))
                n_own[r["system"]] += 1
            # the LLM's seat from the seat order (a game can end on the break before the LLM shoots)
            llm_seat = "P1" if llm_first else "P2"
            games.append(dict(exp=exp, seed=first["seed"], llm_first=llm_first, llm_won=last.get("winner") == llm_seat,
                              n_shots=len(recs), illegal_8="illegally" in (last.get("note") or ""),
                              last_shooter_llm=recs[-1]["system"] != "Stat"))
    d = pd.DataFrame(dec).sort_values(["exp", "seed", "llm_first", "shot_index"]).reset_index(drop=True)
    return d, pd.DataFrame(games)


# ---------------------------------------------------------------- statistics

def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p, den = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def sign_test(a: int, b: int) -> float:
    n = a + b
    if n == 0:
        return 1.0
    k = min(a, b)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def boot_seeds(df: pd.DataFrame, stat, reps: int = 2000) -> tuple[float, float, float]:
    """Statistic of a frame, with a bootstrap 95 % interval over seeds (both games of a seed kept together)."""
    by = {s: x for s, x in df.groupby("seed")}
    seeds = sorted(by)
    rng = random.Random(0)
    est = stat(df)
    sims = sorted(stat(pd.concat([by[rng.choice(seeds)] for _ in seeds])) for _ in range(reps))
    return est, sims[int(0.025 * reps)], sims[int(0.975 * reps) - 1]


# ---------------------------------------------------------------- turns at the table

def visits(d: pd.DataFrame) -> pd.DataFrame:
    """One row per turn at the table: consecutive decisions of one player until the turn passes or the game ends."""
    rows = []
    for (exp, seed, lf), g in d.groupby(["exp", "seed", "llm_first"], sort=False):
        cur = None
        for r in g.itertuples():
            if cur is None or cur["llm"] != r.llm or cur["closed"]:
                if cur:
                    rows.append(cur)
                cur = dict(exp=exp, seed=seed, llm_first=lf, llm=r.llm, shots=0, made=0, closed=False, end="", won=False)
            cur["shots"] += 1
            cur["made"] += int(r.made)
            if r.game_over or r.turn_over:
                cur["closed"] = True
                cur["won"] = bool(r.game_over and r.won)
                cur["end"] = ("win" if cur["won"] else "loss") if r.game_over else (
                    "foul" if r.foul else "safety" if r.type == "safety" else "miss")
        rows.append(cur)
    v = pd.DataFrame(rows)
    # did the next turn (the other player's) win the game right away?
    v["next_wins"] = False
    for _, g in v.groupby(["exp", "seed", "llm_first"], sort=False):
        idx = list(g.index)
        for i, j in zip(idx, idx[1:]):
            v.loc[i, "next_wins"] = bool(v.loc[j, "won"])
    return v


# ---------------------------------------------------------------- divergence

def divergence(d: pd.DataFrame, g: pd.DataFrame, a: str, b: str) -> pd.DataFrame:
    seq = {k: x for k, x in d[d.exp.isin([a, b])].groupby(["exp", "seed", "llm_first"])}
    won = {(r.exp, r.seed, r.llm_first): r.llm_won for r in g.itertuples()}
    rows = []
    for seed in sorted(d.seed.unique()):
        for lf in (True, False):
            A, B = seq[(a, seed, lf)], seq[(b, seed, lf)]
            row = dict(seed=seed, llm_first=lf, kind="identical", won_a=won[(a, seed, lf)], won_b=won[(b, seed, lf)])
            for ra, rb in zip(A.itertuples(), B.itertuples()):
                if ra.state_hash != rb.state_hash:
                    row.update(kind="state")  # never expected: physics and Stat are deterministic
                    break
                if ra.chosen != rb.chosen:
                    row.update(kind="choice", by_llm=ra.llm, own_idx=ra.own_idx, ev_a=ra.ev, ev_b=rb.ev)
                    break
            rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figures

def _style(ax, xlabel: str = "") -> None:
    ax.set_facecolor(SURFACE)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK2, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    if xlabel:
        ax.set_xlabel(xlabel, color=INK2)


def figures(summary: dict) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK2, "font.family": "DejaVu Sans"})
    order = list(SYSTEMS)[::-1]
    names = [SYSTEMS[e][1] for e in order]
    made = []

    # 1) where the lost value comes from
    fig, ax = plt.subplots(figsize=(8.6, 3.6), dpi=200)
    cats = ["right pot, other speed/spin", "other ball or pocket", "pot vs safety"]
    left = [0.0] * len(order)
    for k, cat in enumerate(cats):
        vals = [summary["lost_value"][e]["per_decision"].get(cat, 0.0) for e in order]
        ax.barh(names, vals, left=left, height=0.56, color=SERIES[k], edgecolor=SURFACE, linewidth=1.5, label=cat)
        left = [x + y for x, y in zip(left, vals)]
    for i, e in enumerate(order):
        ax.text(left[i] + 0.006, i, f"{summary['profile'][e]['regret']:.3f}", va="center", color=INK, fontsize=9)
    _style(ax, "EV lost per decision against Stat's best shot (lower is better)")
    ax.legend(frameon=False, loc="lower right", fontsize=9, labelcolor=INK2)
    ax.set_title("Where the lost value comes from", loc="left", color=INK, fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG / "ft_v3b_lost_value.png", facecolor=SURFACE)
    made.append("ft_v3b_lost_value.png")
    plt.close(fig)

    # 2) list-position bias: observed vs chance, 1st and 2nd listed
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.4), dpi=200, sharey=True)
    for ax, key, title in zip(axes, ("first", "second"), ("Picks the 1st-listed shot", "Picks the 2nd-listed shot")):
        obs = [summary["list_position"][e][key] for e in order]
        chance = [summary["list_position"][e][key + "_chance"] for e in order]
        ax.barh(names, obs, height=0.56, color=SERIES[0], edgecolor=SURFACE, linewidth=1.5)
        for i, (o, c) in enumerate(zip(obs, chance)):
            ax.plot([c, c], [i - 0.36, i + 0.36], color=INK, linewidth=1.5)
            ax.text(max(o, c) + 0.012, i, f"{o:.0%}", va="center", color=INK, fontsize=9)
        _style(ax, "share of decisions")
        ax.set_title(title, loc="left", color=INK, fontsize=11)
        ax.set_xlim(0, 0.65)
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    fig.text(0.99, 0.01, "Black tick: pure chance (the menu is shuffled for every decision)", ha="right",
             color=INK2, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(FIG / "ft_v3b_list_position.png", facecolor=SURFACE)
    made.append("ft_v3b_list_position.png")
    plt.close(fig)

    # 3) turns at the table: balls per turn, and converting the opponent's turnover
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.4), dpi=200, sharey=True)
    specs = (("balls_per_turn", "Balls potted per turn at the table", "balls", "{:.1f}"),
             ("converts", "Wins the game on its turn right after\nStat hands over the table", "share of chances", "{:.0%}"))
    for ax, (key, title, xl, fmt) in zip(axes, specs):
        est = [summary["turns"][e][key][0] for e in order]
        lo = [summary["turns"][e][key][0] - summary["turns"][e][key][1] for e in order]
        hi = [summary["turns"][e][key][2] - summary["turns"][e][key][0] for e in order]
        ax.barh(names, est, height=0.56, color=SERIES[0], edgecolor=SURFACE, linewidth=1.5)
        ax.errorbar(est, range(len(order)), xerr=[lo, hi], fmt="none", ecolor=INK2, elinewidth=1, capsize=2)
        stat = summary["turns"]["Stat"][key]
        ax.axvline(stat, color=INK, linewidth=1.2, linestyle=(0, (3, 2)), label="Stat, same games")
        for i, x in enumerate(est):
            ax.text(x + hi[i] + 0.02 * max(est), i, fmt.format(x), va="center", color=INK, fontsize=9,
                    bbox=dict(facecolor=SURFACE, edgecolor="none", pad=0.6))
        _style(ax, xl + " (95 % interval over seeds)")
        ax.set_title(title, loc="left", color=INK, fontsize=10.5)
        ax.set_xlim(0, max(e_ + h_ for e_, h_ in zip(est, hi)) * 1.18)
        if key == "converts":
            ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    fig.text(0.99, 0.01, "Dashed line: Stat in the same games", ha="right", color=INK2, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(FIG / "ft_v3b_turns.png", facecolor=SURFACE)
    made.append("ft_v3b_turns.png")
    plt.close(fig)

    # 4) paired seeds: games that only one of the two systems won, after their first different choice
    show = [p for p in PAIRS if p[0] != "ft_v2_sa_tuned"]
    fig, ax = plt.subplots(figsize=(8.6, 3.2), dpi=200)
    labels_ = [f"{SHORT[a]}  vs  {SHORT[b]}" for a, b in show][::-1]
    va = [summary["divergence"][f"{a} vs {b}"]["only_a_won"] for a, b in show][::-1]
    vb = [summary["divergence"][f"{a} vs {b}"]["only_b_won"] for a, b in show][::-1]
    ax.barh(labels_, [-x for x in va], height=0.56, color=SERIES[1], edgecolor=SURFACE, linewidth=1.5, label="only the left system won")
    ax.barh(labels_, vb, height=0.56, color=SERIES[0], edgecolor=SURFACE, linewidth=1.5, label="only the right system won")
    for i, (x, y) in enumerate(zip(va, vb)):
        ax.text(-x - 1, i, str(x), va="center", ha="right", color=INK, fontsize=9)
        ax.text(y + 1, i, str(y), va="center", color=INK, fontsize=9)
    ax.axvline(0, color=INK2, linewidth=0.8)
    _style(ax, "games that only one of the two won (of 120 paired games)")
    ax.set_xlim(-50, 50)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{abs(int(x))}"))
    ax.set_title("Same start, one different choice: who went on to win", loc="left", color=INK, fontsize=12)
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, loc="lower right", ncol=2, fontsize=8.5, labelcolor=INK2)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(FIG / "ft_v3b_divergence.png", facecolor=SURFACE)
    made.append("ft_v3b_divergence.png")
    plt.close(fig)
    return made


# ---------------------------------------------------------------- main

def main() -> None:
    lines: list[str] = []
    S: dict = {}

    def say(s: str = "") -> None:
        lines.append(s)
        print(s)

    d, g = load()
    llm = d[d.llm]
    stat = d[~d.llm]
    say(f"{len(g)} games, {len(llm)} LLM decisions, {len(stat)} Stat decisions (all valued with the stored forecasts)")

    # 1) profile
    say("\n1) Shot selection (all decisions in the games; pots only for speed, pot chance and next-shot ease)")
    S["profile"] = {}
    for key, x in [*((e, llm[llm.exp == e]) for e in SYSTEMS), ("Stat", stat)]:
        pots = x[x.type == "pot"]
        row = dict(n=len(x), hit=x.hit.mean(), regret=x.regret.mean(), safety=(x.type != "pot").mean(),
                   soft=(pots.power == "soft").mean(), firm=(pots.power == "firm").mean(),
                   p_pot=pots.p_pot.mean(), next_ease=pots.next_ease.mean(), pot_success=pots.made.mean(),
                   risky=(x.p_foul > 0).mean(), lost_offense=x.d_offense.mean(),
                   lost_position=x.d_position.mean(), lost_risk=x.d_risk.mean())
        S["profile"][key] = row
        name = SYSTEMS[key][1] if key in SYSTEMS else "Stat (all its decisions)"
        say(f"   {name:<34} n {row['n']:>4}  Stat's best {row['hit']:4.0%}  regret {row['regret']:.3f} "
            f"(pot chance {row['lost_offense']:.3f} + position {row['lost_position']:.3f} + risk {row['lost_risk']:.3f})  "
            f"safeties {row['safety']:3.0%}  soft {row['soft']:3.0%} firm {row['firm']:3.0%}  "
            f"pot chance {row['p_pot']:.2f}  next-shot ease {row['next_ease']:.2f}  pot success {row['pot_success']:3.0%}  "
            f"forecast-risky choices {row['risky']:4.1%}")

    # 2) kinds of mistakes
    say("\n2) Where the lost value comes from (kind of deviation from Stat's best; share of decisions, EV lost per decision)")
    S["lost_value"] = {}
    llm = llm.assign(kind=llm.mistake.map(lambda m: MISTAKE.get(m, m)))
    for e in SYSTEMS:
        x = llm[llm.exp == e]
        share = x.kind.value_counts(normalize=True).to_dict()
        per = (x.groupby("kind").regret.sum() / len(x)).to_dict()
        S["lost_value"][e] = {"share": share, "per_decision": per}
        say(f"   {SYSTEMS[e][1]:<34} " + "; ".join(f"{k} {share.get(k, 0):.0%} ({per.get(k, 0):.3f})"
                                                   for k in ["Stat's best", "right pot, other speed/spin",
                                                             "other ball or pocket", "pot vs safety"]))
    w = llm[llm.mistake == "same pot, other stroke"]
    say("   Right pot, other speed/spin: chosen stroke vs Stat's stroke for the same pot")
    S["stroke"] = {}
    for e in SYSTEMS:
        x = w[w.exp == e]
        S["stroke"][e] = dict(n=len(x), p_pot=(x.p_pot.mean(), x.best_p_pot.mean()), next=(x.next_ease.mean(), x.best_next.mean()),
                              scratch=(x.p_scratch.mean(), x.best_p_scratch.mean()))
        say(f"      {SYSTEMS[e][1]:<34} n {len(x):>3}: pot chance {x.p_pot.mean():.2f} vs {x.best_p_pot.mean():.2f}, "
            f"next-shot ease {x.next_ease.mean():.2f} vs {x.best_next.mean():.2f}, "
            f"scratch chance {x.p_scratch.mean():.1%} vs {x.best_p_scratch.mean():.1%}")

    # 3) situations
    say("\n3) Picks Stat's best shot, by situation")
    sits = ["open table", "3+ balls left", "1-2 balls left", "on the 8", "ball in hand"]
    S["situations"] = {}
    for e in SYSTEMS:
        x = llm[llm.exp == e]
        S["situations"][e] = {s: (x[x.sit == s].hit.mean(), x[x.sit == s].regret.mean(), int((x.sit == s).sum())) for s in sits}
        say(f"   {SYSTEMS[e][1]:<34} " + "; ".join(f"{s} {v[0]:.0%} (regret {v[1]:.2f}, n {v[2]})"
                                                   for s, v in S["situations"][e].items()))

    # 4) list position
    say("\n4) List-position bias (the menu is shuffled for every decision; chance accounts for menu length)")
    S["list_position"] = {}
    for key, x in [*((e, llm[llm.exp == e]) for e in SYSTEMS), ("Stat", stat)]:
        r = dict(first=(x.pos_chosen == 0).mean(), first_chance=(1 / x.n_cands).mean(),
                 second=(x.pos_chosen == 1).mean(), second_chance=((x.n_cands > 1) / x.n_cands).mean(),
                 first_not_best=(x[x.pos_best != 0].pos_chosen == 0).mean(),
                 second_not_best=(x[x.pos_best != 1].pos_chosen == 1).mean())
        S["list_position"][key] = r
        name = SYSTEMS[key][1] if key in SYSTEMS else "Stat"
        say(f"   {name:<34} 1st listed {r['first']:4.0%} (chance {r['first_chance']:.0%}; when it is not the best "
            f"{r['first_not_best']:.0%})   2nd listed {r['second']:4.0%} (chance {r['second_chance']:.0%}; when not the best "
            f"{r['second_not_best']:.0%})")
    S["tied_best"] = stat.tied_best.mean()
    say(f"   Stat's best is tied with another shot in {S['tied_best']:.0%} of positions; the label then goes to the "
        "lowest id, which a model that cannot see the numbers can pick up as 'choose the first listed'.")

    # 5) reasons of the prompted SA with numbers shown
    say("\n5) What the prompted single agent (numbers shown) writes as its reason")
    x = llm[llm.exp == "ft_v3b_sa_prompted"].copy()
    q = x.rationale.map(lambda t: (lambda m: int(m.group(1)) if m else None)(re.search(r"(\d{1,3})\s?%", t)))
    y = x[q.notna()].assign(q=q[q.notna()], true=lambda z: (z.p_pot * 100).round())
    S["reasons"] = dict(quotes_pct=float(q.notna().mean()), quote_correct=float((y.q == y.true).mean()),
                        mentions={k: float(x.rationale.str.contains(p, case=False).mean()) for k, p in
                                  {"position or next shot": "position|next shot", "scratch": "scratch",
                                   "the opponent": "opponent"}.items()})
    say(f"   quotes a percentage in {S['reasons']['quotes_pct']:.0%} of reasons; the first quoted number is the chosen "
        f"shot's pot chance in {S['reasons']['quote_correct']:.0%} of those")
    say("   mentions " + ", ".join(f"{k} {v:.0%}" for k, v in S["reasons"]["mentions"].items()))

    # 6) team
    say("\n6) The team: nominations and the coordinator")
    S["team"] = {}
    for e in ("ft_v3b_ma_prompted", "ft_v3b_ma_tuned"):
        m = llm[llm.exp == e].copy()
        sl = m.shortlists.map(json.loads)
        nom = [set(sum(s.values(), [])) for s in sl]
        m["best_nom"] = [b in n for b, n in zip(m.best, nom)]
        first = {r: float(sum(bool(s.get(r)) and s[r][0] == c for c, s in zip(m.chosen, sl)) / len(m))
                 for r in ("offense", "position", "safety")}
        r = dict(unanimous=float(m.unanimous.mean()), best_nominated=float(m.best_nom.mean()), chosen_best=float(m.hit.mean()),
                 nominated_not_chosen=float((m.best_nom & ~m.hit).mean()), follows_first_pick=first)
        S["team"][e] = r
        say(f"   {SYSTEMS[e][1]:<34} specialists unanimous {r['unanimous']:.0%}; Stat's best nominated {r['best_nominated']:.0%}, "
            f"chosen {r['chosen_best']:.0%} (nominated but passed over {r['nominated_not_chosen']:.0%}); chosen shot = first pick of "
            + ", ".join(f"{k} {v:.0%}" for k, v in first.items()))

    # 7) fouls
    say("\n7) Fouls per 100 decisions (LLM | Stat in the same games); share of fouls the forecast did not foresee")
    S["fouls"] = {}
    for e in SYSTEMS:
        a, b = llm[llm.exp == e], stat[stat.exp == e]
        f = lambda z, k: 100 * z.foul.str.startswith(k).mean()  # noqa: E731
        fa = a[a.foul != ""]
        S["fouls"][e] = dict(scratch=f(a, "scratch"), wrong_ball=f(a, "wrong first"), stat_scratch=f(b, "scratch"),
                             stat_wrong_ball=f(b, "wrong first"), unforeseen=float((fa.p_foul == 0).mean()))
        r = S["fouls"][e]
        say(f"   {SYSTEMS[e][1]:<34} scratch {r['scratch']:.1f}, wrong ball first {r['wrong_ball']:.1f} | Stat {r['stat_scratch']:.1f}, "
            f"{r['stat_wrong_ball']:.1f}; forecast said no foul for {r['unforeseen']:.0%} of the LLM's fouls")
    S["fouls"]["Stat_unforeseen"] = float((stat[stat.foul != ""].p_foul == 0).mean())
    say(f"   Stat: the forecast said no foul for {S['fouls']['Stat_unforeseen']:.0%} of its own fouls")

    # 8) game endings and seat
    say("\n8) How the LLM's games end (of 120) and win rate by who breaks")
    S["endings"] = {}
    for e in SYSTEMS:
        x = g[g.exp == e]
        r = dict(llm_legal_8=int((x.llm_won & ~x.illegal_8).sum()), stat_illegal_8=int((x.llm_won & x.illegal_8).sum()),
                 stat_legal_8=int((~x.llm_won & ~x.illegal_8).sum()), llm_illegal_8=int((~x.llm_won & x.illegal_8).sum()),
                 win_llm_breaks=float(x[x.llm_first].llm_won.mean()), win_stat_breaks=float(x[~x.llm_first].llm_won.mean()))
        S["endings"][e] = r
        say(f"   {SYSTEMS[e][1]:<34} LLM wins: pots the 8 {r['llm_legal_8']}, Stat fouls on the 8 {r['stat_illegal_8']} | "
            f"Stat wins: pots the 8 {r['stat_legal_8']}, LLM fouls on the 8 {r['llm_illegal_8']} | "
            f"win rate when the LLM breaks {r['win_llm_breaks']:.0%}, when Stat breaks {r['win_stat_breaks']:.0%}")

    # 9) turns at the table
    say("\n9) Turns at the table (95 % interval over seeds)")
    v = visits(d)
    S["turns"] = {}
    for e in SYSTEMS:
        x = v[v.exp == e]
        mine = x[x.llm]
        # chances: the turn after Stat hands over the table without the game ending
        chances = x[(~x.llm) & x.end.isin(["foul", "safety", "miss"])]
        given = x[x.llm & x.end.isin(["foul", "safety", "miss"])]
        r = dict(turns=int(len(mine)), balls_per_turn=boot_seeds(mine, lambda z: z.made.mean()),
                 wins_turn=boot_seeds(mine, lambda z: z.won.mean()),
                 converts=boot_seeds(chances, lambda z: z.next_wins.mean()),
                 stat_converts=boot_seeds(given, lambda z: z.next_wins.mean()),
                 ends={k: float(val) for k, val in mine.end.value_counts(normalize=True).items()})
        S["turns"][e] = r
        f3 = lambda t, p="{:.2f}": f"{p.format(t[0])} [{p.format(t[1])}, {p.format(t[2])}]"  # noqa: E731
        say(f"   {SYSTEMS[e][1]:<34} {r['turns']} turns; balls per turn {f3(r['balls_per_turn'])}; turns that win the game "
            f"{f3(r['wins_turn'], '{:.0%}')}; wins on the turn after Stat hands over {f3(r['converts'], '{:.0%}')}; "
            f"Stat wins on the turn after the LLM hands over {f3(r['stat_converts'], '{:.0%}')}")
        say("      how its turns end: " + ", ".join(f"{k} {val:.0%}" for k, val in sorted(r["ends"].items(), key=lambda t: -t[1])))
    sv = v[~v.llm]
    S["turns"]["Stat"] = dict(balls_per_turn=float(sv.made.mean()),
                              converts=float(v[v.llm & v.end.isin(["foul", "safety", "miss"])].next_wins.mean()))
    say(f"   Stat, all games: balls per turn {S['turns']['Stat']['balls_per_turn']:.2f}; wins on the turn after the LLM "
        f"hands over {S['turns']['Stat']['converts']:.0%}")
    after = v[v.llm & v.end.isin(["foul", "safety", "miss"])]
    S["turns"]["stat_wins_after_llm_turnover_by_kind"] = after.groupby("end").next_wins.mean().to_dict()
    say("   Stat wins on its next turn after the LLM's turn ended in: " + ", ".join(
        f"{k} {val:.0%}" for k, val in S["turns"]["stat_wins_after_llm_turnover_by_kind"].items()))

    # 10) divergence
    say("\n10) Paired seeds: zero noise makes a seed's game identical in two runs until the first different choice")
    S["divergence"] = {}
    for a, b in PAIRS:
        o = divergence(d, g, a, b)
        ch = o[o.kind == "choice"]
        ga, gb = int((ch.won_a & ~ch.won_b).sum()), int((ch.won_b & ~ch.won_a).sum())
        r = dict(identical=int((o.kind == "identical").sum()), diverged=int(len(ch)), by_stat=int((o.kind == "state").sum()),
                 at_llm_decision_median=float(ch.own_idx.median() + 1) if len(ch) else None,
                 b_better=float((ch.ev_b > ch.ev_a + 1e-9).mean()), a_better=float((ch.ev_a > ch.ev_b + 1e-9).mean()),
                 ev_gap=float((ch.ev_b - ch.ev_a).mean()), only_a_won=ga, only_b_won=gb, sign_p=sign_test(ga, gb))
        S["divergence"][f"{a} vs {b}"] = r
        say(f"   {SYSTEMS[a][1]} vs {SYSTEMS[b][1]}: identical games {r['identical']}, diverged {r['diverged']} "
            f"(at the LLM's decision #{r['at_llm_decision_median']:.0f}, median; caused by Stat {r['by_stat']})")
        say(f"      at the first different choice, the higher-value shot was {SHORT[b]}'s in {r['b_better']:.0%}, "
            f"{SHORT[a]}'s in {r['a_better']:.0%} (mean EV gap {r['ev_gap']:+.3f}); games only one won: "
            f"{SHORT[a]} {ga}, {SHORT[b]} {gb} (sign test p = {r['sign_p']:.3f})")

    made = figures(S)
    say("\nFigures: " + ", ".join(f"results/figures/{m}" for m in made))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "game_analysis.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / "game_analysis.json").write_text(json.dumps(S, indent=2, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
