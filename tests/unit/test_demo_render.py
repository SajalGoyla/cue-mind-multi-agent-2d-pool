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
    # And that difference is the whole story: one pots, the other does not.
    assert _replay(m.single.decision.raw)
    assert not _replay(m.team.decision.raw)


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


def test_tables_are_drawn_landscape():
    """Two tables sit side by side on a 16:9 screen, so they must be wider than tall.

    A real table is 2:1. Drawn portrait, one picture is twice as tall as it is wide and
    the audience has to scroll to see the far end - which defeats showing two at once.
    """
    from PIL import Image

    moment = load_all()[0]  # any duel; they share the renderer
    for name in (f"{moment.key}_position.png", f"{moment.key}_single_shot.gif"):
        path = MEDIA / name
        with Image.open(path) as im:
            w, h = im.size
        assert w > h, f"{name} is {w}x{h}: tables must be landscape"
        assert 1.5 < w / h < 1.9, f"{name} aspect {w / h:.2f} is off the table's 2:1"


def test_every_pocket_the_demo_names_is_where_it_says_it_is():
    """The landscape view is a transpose, so only some pocket names survive it.

    The bottom-left and top-right corners land where their names claim; the other four
    do not, because turning a table turns its names with it. Both duels happen to use
    only those two - including inside the rationales the models wrote, which are quoted
    verbatim and cannot be relabelled. This pins that, so a future moment that pots
    into a side pocket fails here instead of mislabelling the picture.
    """
    from cuemind.demo.render import screen_corner
    from cuemind.sim.state import POCKET_LABEL, TABLE

    corner_of = {pid: screen_corner(float(p.center[0]), float(p.center[1]))
                 for pid, p in TABLE.pockets.items()}

    named: set[str] = set()
    for moment in load_all():
        for side in moment.sides():
            named.add(side.picked["pocket"])
            # anything the model named out loud, in words, in its own rationale
            words = side.rationale.lower()
            named |= {pid for pid in TABLE.pockets
                      if POCKET_LABEL[pid].lower() in words}

    assert named, "no pockets named anywhere - the check would be vacuous"
    for pid in sorted(named):
        spoken = POCKET_LABEL[pid].replace(" corner", "").replace(" ", "-")
        assert corner_of[pid] == spoken, (
            f"the demo says {pid!r} is the {POCKET_LABEL[pid]}, but it is drawn "
            f"{corner_of[pid]} on screen")
