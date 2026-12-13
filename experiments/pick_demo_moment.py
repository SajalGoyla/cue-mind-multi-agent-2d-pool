"""Choose the two duels the demo is built around, by a published rule.

    python experiments/pick_demo_moment.py             # score every candidate, print the top few
    python experiments/pick_demo_moment.py --write     # write demo/demo_moments.json
    python experiments/pick_demo_moment.py --duel tool --top 10

A *candidate* is a (seed, who breaks, shot) where a single agent and its team, on the
same rung of the ladder, reached an identical position and answered differently. Because
a seed fixes the rack, the break and the simulator's random streams, "identical" is
literal: the two logs agree on the position hash and on the strokes they were offered.

Candidates must also end the way the study's headline does - the single agent wins the
game and the team loses it - so the demo shows the paper's result rather than an
exception to it. Everything after that is about whether the moment *reads* on a screen,
and those criteria are fixed here, before any score is looked at:

    endgame    few shots left after the split, so the closing animation is short
    lateness   the split comes late in the game, so the ending follows from it
    menu       a menu with enough options to be worth choosing from
    variety    those options spread over several target balls, not nine ways to play
               the same one - a menu listing a single ball reads as a formality
    clarity    few balls left on the table, so the picture is readable
    teaching   the moment shows *why* the team lost, not merely that it did:
               for a tool duel, the team measured a better shot and played a worse
               one; otherwise, the two answers differ in as few ways as possible,
               so the camera has one thing to point at

Run it with the repository root on PYTHONPATH:

    PYTHONPATH=src python experiments/pick_demo_moment.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cuemind.demo import RawLogIndex, ladder_for, shot_key
from cuemind.demo.moments import DUELS, MomentError, build_moment

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "demo" / "demo_moments.json"

SEEDS = range(9000, 9060)
ORDERS = ("system", "stat")

#: Fixed before the scores were read. They sum to 1.
WEIGHTS = {
    "endgame": 0.24,
    "teaching": 0.22,
    "variety": 0.18,
    "lateness": 0.14,
    "clarity": 0.12,
    "menu": 0.10,
}

#: Shots left after the split that make the closing animation the right length.
IDEAL_ENDGAME = (2, 6)


def _clamp(x: float) -> float:
    return max(0.0, min(1.0, x))


def endgame_score(remaining: int) -> float:
    """Best when 2-6 shots remain; falls away on either side."""
    lo, hi = IDEAL_ENDGAME
    if remaining < lo:
        return 0.35
    if remaining <= hi:
        return 1.0
    return _clamp(1.0 - (remaining - hi) / 8.0)


def teaching_score(moment) -> float:
    """How clearly the moment shows *why* the team lost."""
    if moment.uses_tool:
        tests = moment.team.tests
        if not tests:
            return 0.0
        best = max(t.value for t in tests)
        chosen = next((t.value for t in tests if t.chosen), None)
        if chosen is None:
            return 0.3
        # The team measured something better and played something worse: the bigger
        # that gap, the plainer the lesson.
        return _clamp(0.45 + 14.0 * (best - chosen))
    a, b = shot_key(moment.single.picked), shot_key(moment.team.picked)
    if a[1] != b[1] or a[2] != b[2]:
        return 0.35          # different ball: striking, but two things changed at once
    differing = (a[3] != b[3]) + (a[4] != b[4])
    return 1.0 if differing == 1 else 0.6


def variety_score(moment) -> float:
    """How many different balls the menu offers. One ball is a menu in name only."""
    targets = {c.get("target_ball") for c in moment.menu
               if c.get("shot_type") != "safety"}
    return _clamp((len(targets) - 1) / 3.0)


def score(moment, remaining: int) -> tuple[float, dict[str, float]]:
    n_balls = 1 + len(moment.state.get("balls") or {})
    parts = {
        "endgame": endgame_score(remaining),
        "teaching": teaching_score(moment),
        "variety": variety_score(moment),
        "lateness": _clamp(moment.shot_index / max(1, len(moment.single.game) - 1)),
        "clarity": _clamp((10 - n_balls) / 7.0),
        "menu": _clamp((len(moment.menu) - 2) / 10.0),
    }
    return sum(WEIGHTS[k] * v for k, v in parts.items()), parts


def candidates(duel: str, index: RawLogIndex) -> list[dict]:
    """Every (seed, order, shot) that could carry this duel, scored."""
    single_spec, team_spec = ladder_for([DUELS[duel]["single"], DUELS[duel]["team"]])
    rows: list[dict] = []
    for seed in SEEDS:
        for order in ORDERS:
            breaks = order == "system"
            try:
                a = index.read(single_spec.log_name(seed, system_breaks=breaks))
                b = index.read(team_spec.log_name(seed, system_breaks=breaks))
            except Exception:
                continue
            own_b = {s.index: s for s in b}
            for s in a:
                t = own_b.get(s.index)
                if t is None or s.state_hash != t.state_hash:
                    continue
                if not s.is_decision or not t.is_decision:
                    continue
                if s.raw.get("system") in (None, "Stat"):
                    continue
                try:
                    moment = build_moment(duel, seed, order, s.index, index)
                except MomentError:
                    continue
                remaining = max(len(moment.single.game), len(moment.team.game)) - s.index
                total, parts = score(moment, remaining)
                rows.append({"duel": duel, "seed": seed, "order": order,
                             "shot_index": s.index, "remaining": remaining,
                             "total": round(total, 4),
                             "parts": {k: round(v, 3) for k, v in parts.items()},
                             "difference": moment.difference,
                             "single": moment.single.label, "team": moment.team.label})
    rows.sort(key=lambda r: -r["total"])
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--duel", choices=sorted(DUELS), help="score only this duel")
    ap.add_argument("--top", type=int, default=5, help="how many to print")
    ap.add_argument("--write", action="store_true", help=f"write {OUT.relative_to(ROOT)}")
    args = ap.parse_args()

    index = RawLogIndex()
    wanted = [args.duel] if args.duel else list(DUELS)
    chosen: dict[str, dict] = {}
    for duel in wanted:
        rows = candidates(duel, index)
        print(f"\n=== {DUELS[duel]['title']} - {DUELS[duel]['subtitle']} ===")
        print(f"{len(rows)} candidate moments "
              f"(same position, different answers, single agent wins and team loses)")
        if not rows:
            continue
        for r in rows[:args.top]:
            p = r["parts"]
            print(f"  seed {r['seed']} {r['order']:6s} shot {r['shot_index']:>2}  "
                  f"end {r['remaining']:>2}  "
                  f"[end {p['endgame']:.2f} teach {p['teaching']:.2f} "
                  f"var {p['variety']:.2f} late {p['lateness']:.2f} "
                  f"clear {p['clarity']:.2f} menu {p['menu']:.2f}]  -> {r['total']:.3f}"
                  f"   ({r['difference']})")
        best = rows[0]
        chosen[duel] = {k: best[k] for k in
                        ("seed", "order", "shot_index", "remaining", "total",
                         "difference", "single", "team")}
        chosen[duel]["parts"] = best["parts"]
        print(f"  chosen: seed {best['seed']}, {best['order']} breaks, shot {best['shot_index']}")

    if args.write:
        if len(chosen) != len(DUELS):
            raise SystemExit("refusing to write a partial choice; run without --duel")
        OUT.write_text(json.dumps(
            {"_comment": "Written by experiments/pick_demo_moment.py; do not hand-edit.",
             "weights": WEIGHTS, "moments": chosen}, indent=2) + "\n")
        print(f"\nwrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
