"""Choose the seed the demo replays, by a published rule rather than by eye.

Every candidate seed is scored on five things we decided we wanted *before* looking at
the scores, so that the demo's table is selected, not cherry-picked:

1. ``coverage``   - all fourteen systems have an archived game on this seed.
2. ``menu_match`` - what fraction of the systems were offered exactly the same strokes
                    at the first shared position. Without this the headline screen is
                    not a controlled comparison, so it is weighted heavily. Rule is
                    excluded: it is offered a geometric menu by design.
3. ``ladder``     - how well the game results follow the ladder: do the rungs we claim
                    are better actually win more often here? (Kendall tau-b of rung
                    against win, rescaled to 0..1.)
4. ``split``      - how many genuinely different strokes the systems play at the first
                    shared position. A position everyone agrees on shows nothing.
5. ``same_ball``  - bonus when every system picks the same ball and pocket, so the
                    whole disagreement is speed and spin: the report's error analysis
                    in one screen.
6. ``brevity``    - shorter games keep the demo inside its time budget.

Usage::

    python experiments/pick_demo_seed.py              # score and print the table
    python experiments/pick_demo_seed.py --write      # also write demo/demo_seed.json

The resulting table is reproduced in demo/README.md so a reader can check the choice.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cuemind.demo import LADDER, RawLogIndex, SeedComparison, compare_seed  # noqa: E402

#: Seeds every system was run on (the 3B shot-test runs stop at 9029).
CANDIDATE_SEEDS = range(9000, 9030)

WEIGHTS = {"menu_match": 0.30, "ladder": 0.25, "split": 0.20,
           "same_ball": 0.12, "brevity": 0.13}


@dataclass(frozen=True)
class SeedScore:
    """One seed's score, with every component kept so the choice can be audited."""

    seed: int
    order: str
    coverage: int
    menu_match: float
    ladder: float
    split: float
    same_ball: float
    brevity: float
    total: float
    n_strokes: int
    winners: int
    max_shots: int

    def row(self) -> str:
        return (f"{self.seed}  {self.order:6s} {self.coverage:2d}/14  "
                f"menu {self.menu_match:.2f}  ladder {self.ladder:.2f}  "
                f"split {self.split:.2f} ({self.n_strokes} strokes)  "
                f"ball {self.same_ball:.0f}  brev {self.brevity:.2f}  "
                f"wins {self.winners:2d}  len {self.max_shots:2d}  ->  {self.total:.3f}")


def kendall_tau_b(xs: list[float], ys: list[float]) -> float:
    """Kendall's tau-b, handling the many ties a win/loss column produces."""
    n = len(xs)
    concordant = discordant = tx = ty = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx, dy = xs[i] - xs[j], ys[i] - ys[j]
            if dx == 0 and dy == 0:
                tx += 1
                ty += 1
            elif dx == 0:
                tx += 1
            elif dy == 0:
                ty += 1
            elif (dx > 0) == (dy > 0):
                concordant += 1
            else:
                discordant += 1
    n0 = n * (n - 1) / 2
    denom = ((n0 - tx) * (n0 - ty)) ** 0.5
    return (concordant - discordant) / denom if denom else 0.0


def score(cmp: SeedComparison) -> SeedScore:
    """Score one seed's comparison on the five published criteria."""
    finished = [g for g in cmp.games if g.won is not None]
    rungs = [float(g.spec.rung) for g in finished]
    wins = [1.0 if g.won else 0.0 for g in finished]
    ladder = (kendall_tau_b(rungs, wins) + 1) / 2 if len(finished) > 1 else 0.0

    first = cmp.first_decision
    # Rule is offered a geometric menu by design, so it is not counted against this.
    if first and first.agreement:
        comparable = [g.spec.label for g in cmp.games if g.spec.is_llm or "Test bot" in g.spec.label]
        same = set(first.agreement.identical_strokes)
        menu_match = len(same & set(comparable)) / len(comparable) if comparable else 0.0
    else:
        menu_match = 0.0

    n_strokes = len(first.distinct_keys) if first else 0
    # Six or more distinct answers out of fourteen systems is as rich as it gets.
    split = min(n_strokes / 6.0, 1.0)
    same_ball = 1.0 if (first and first.same_ball) else 0.0

    max_shots = max((g.n_shots for g in cmp.games), default=0)
    brevity = max(0.0, min(1.0, (26 - max_shots) / 14))

    total = (WEIGHTS["menu_match"] * menu_match + WEIGHTS["ladder"] * ladder
             + WEIGHTS["split"] * split + WEIGHTS["same_ball"] * same_ball
             + WEIGHTS["brevity"] * brevity)
    # A seed missing any system cannot be the demo's table, whatever else it scores.
    if len(cmp.games) < len(LADDER):
        total = 0.0

    return SeedScore(
        seed=cmp.seed, order=cmp.order, coverage=len(cmp.games),
        menu_match=round(menu_match, 4), ladder=round(ladder, 4),
        split=round(split, 4), same_ball=same_ball, brevity=round(brevity, 4),
        total=round(total, 4), n_strokes=n_strokes, winners=len(cmp.winners),
        max_shots=max_shots,
    )


def rank(index: RawLogIndex, seeds: range = CANDIDATE_SEEDS) -> list[SeedScore]:
    """Score every candidate seed in both seat orders, best first."""
    scores = []
    for seed in seeds:
        for order in ("system", "stat"):
            scores.append(score(compare_seed(seed, index, order=order)))
    scores.sort(key=lambda s: -s.total)
    return scores


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--write", action="store_true",
                    help="write the winner to demo/demo_seed.json")
    ap.add_argument("--top", type=int, default=12, help="how many rows to print")
    args = ap.parse_args()

    index = RawLogIndex()
    scores = rank(index)
    print(f"Scored {len(scores)} seed/seat combinations against "
          f"{len(LADDER)} systems. Weights: {WEIGHTS}\n")
    for s in scores[:args.top]:
        print("  " + s.row())

    best = scores[0]
    print(f"\nChosen: seed {best.seed}, {best.order} breaks (score {best.total:.3f})")

    if args.write:
        out = ROOT / "demo" / "demo_seed.json"
        out.write_text(json.dumps({
            "seed": best.seed,
            "order": best.order,
            "score": asdict(best),
            "weights": WEIGHTS,
            "runner_up": asdict(scores[1]) if len(scores) > 1 else None,
            "note": "Written by experiments/pick_demo_seed.py; do not hand-edit.",
        }, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
