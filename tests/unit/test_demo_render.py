"""The demo's pictures must show what the logs actually recorded.

The GIFs are built by replaying each logged stroke from its logged position. That is
only honest if the replay is exact, which it is because the study ran with zero
playing noise - but "because" is not evidence, so this checks every stroke the demo
draws.

Needs the simulator; skipped where pooltool is not installed (CI runs the log-only
tests).
"""

from __future__ import annotations

import pytest

pytest.importorskip("pooltool", reason="the renderer needs the physics engine")

from pathlib import Path  # noqa: E402

from cuemind.demo.moments import load_all  # noqa: E402
from cuemind.sim.execute import Stroke, extract_events, simulate  # noqa: E402
from cuemind.sim.state import TableState, to_system  # noqa: E402

MEDIA = Path(__file__).resolve().parents[2] / "demo" / "media"


def _replay(raw: dict) -> dict[str, str]:
    state = TableState.model_validate(raw["state"])
    events = extract_events(simulate(to_system(state), Stroke(**raw["executed"])))
    return {b: p for b, p in events.pocketed.items() if b != "cue"}


@pytest.mark.slow
def test_every_stroke_the_demo_draws_replays_exactly():
    """Each shot in each duel's ending pots exactly what its log says it potted."""
    checked = 0
    for moment in load_all():
        for side in moment.sides():
            for shot in side.endgame:
                want = dict(shot.raw["outcome"].get("potted") or {})
                assert _replay(shot.raw) == want, (moment.key, side.who, shot.index)
                checked += 1
    assert checked >= 10, f"only {checked} strokes checked"


@pytest.mark.slow
def test_the_decisive_strokes_differ_only_as_the_demo_claims():
    """The tuned duel's two strokes share an aim line; only cue speed changes."""
    m = next(x for x in load_all() if x.key == "tuned")
    a, b = m.single.stroke, m.team.stroke
    for field in ("phi", "a", "b", "theta"):
        assert a[field] == pytest.approx(b[field]), field
    assert a["V0"] > b["V0"]
    # Both pot the ball - the speed decides where the cue ball *stops*, and the demo
    # says exactly that, so check it. If a future moment were ever picked where one
    # side missed, the copy in step 3 would be wrong and this would catch it.
    assert _replay(m.single.decision.raw) == _replay(m.team.decision.raw) != {}
    rest = [tuple(s.raw["state"]["cue"]) for s in
            (m.single.endgame[1], m.team.endgame[1])]
    gap = sum((x - y) ** 2 for x, y in zip(*rest)) ** 0.5
    assert gap > 0.05, f"the two cue balls stop {gap * 100:.1f} cm apart - too close to show"


@pytest.mark.slow
def test_the_renderer_draws_a_table_and_a_gif(tmp_path):
    from cuemind.demo.render import Clip, stroke_gif, table_png

    m = next(x for x in load_all() if x.key == "tuned")
    state = TableState.model_validate(m.state)
    png = table_png(state, tmp_path / "t.png", width=450, height=277)
    assert png.stat().st_size > 1000

    gif = stroke_gif([Clip(state, Stroke(**m.single.stroke), "test")],
                     tmp_path / "t.gif", width=450, height=277, fps=10, banner="POTTED")
    assert gif.stat().st_size > 5000
    from PIL import Image
    with Image.open(gif) as im:
        assert im.n_frames > 5
        assert im.size == (450, 277)


def test_tables_are_drawn_upright_like_the_paper():
    """The demo must not reorient the table.

    pooltool's frame runs x across the short side and y along the long one, every
    pocket name in the prompts is read off that frame, and the report's figures draw x
    horizontal and y vertical. Upright is therefore the only orientation in which the
    picture, the prompt and the paper agree.
    """
    from PIL import Image

    moment = load_all()[0]  # any duel; they share the renderer
    for name in (f"{moment.key}_position.png", f"{moment.key}_single_shot.gif"):
        with Image.open(MEDIA / name) as im:
            w, h = im.size
        assert h > w, f"{name} is {w}x{h}: the table must be drawn upright"
        assert 0.45 < w / h < 0.56, f"{name} aspect {w / h:.2f} is off the table's 1:2"


def test_every_pocket_is_drawn_where_the_experiment_says_it_is():
    """All six pockets, not just the ones this demo happens to use.

    The names come from pooltool's frame and go straight into the prompts the models
    read, so the picture has to agree with them exactly - otherwise a quoted rationale
    saying "the top-right corner" would point somewhere else on screen. Checking all
    six means a future moment can pot into any pocket safely.
    """
    from cuemind.demo.render import screen_corner
    from cuemind.sim.state import POCKET_LABEL, TABLE

    corner_of = {pid: screen_corner(float(p.center[0]), float(p.center[1]))
                 for pid, p in TABLE.pockets.items()}

    for pid in sorted(TABLE.pockets):
        spoken = POCKET_LABEL[pid].replace(" corner", "").replace(" ", "-")
        assert corner_of[pid] == spoken, (
            f"the demo says {pid!r} is the {POCKET_LABEL[pid]}, but it is drawn "
            f"{corner_of[pid]} on screen")


def test_the_demos_stat_scorer_is_the_experiments_own():
    """`cuemind.demo.moments.stat_value` restates Stat's objective; pin it to the real one.

    The demo cannot import `cuemind.policies.search_bot` (it drags in the physics
    engine), so the formula is written out a second time. Two copies of a formula drift
    unless something compares them - this does, candidate by candidate, including the
    weights.
    """
    from dataclasses import asdict

    from cuemind.candidates.model import Candidate
    from cuemind.demo.moments import STAT_WEIGHTS, stat_value
    from cuemind.policies.search_bot import SearchWeights, expected_value

    assert STAT_WEIGHTS == asdict(SearchWeights()), "the demo's weights have drifted"

    weights = SearchWeights()
    checked = 0
    for moment in load_all():
        for side in moment.sides():
            for raw in side.decision.candidates:
                mine = stat_value(raw)
                theirs = expected_value(Candidate.model_validate(raw), weights)
                assert mine == pytest.approx(theirs), raw["shot_id"]
                checked += 1
    assert checked >= 30, f"only {checked} candidates compared"


def test_the_demos_tool_budget_is_the_experiments_own():
    """The 32B team's pipeline shows a cap ("up to 6"); pin it to the real budget.

    `demo/tab_duel.py` restates it because importing `cuemind.policies.tool_agents`
    drags in the physics engine. If the experiment's budget ever moves, the number on
    screen becomes a lie - so compare them.
    """
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "demo"))
    import tab_duel

    from cuemind.policies.tool_agents import BUDGET

    assert tab_duel.TOOL_BUDGET == BUDGET
