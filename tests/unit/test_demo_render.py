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

from cuemind.demo.moments import load_all  # noqa: E402
from cuemind.sim.execute import Stroke, extract_events, simulate  # noqa: E402
from cuemind.sim.state import TableState, to_system  # noqa: E402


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
    png = table_png(state, tmp_path / "t.png", width=210, height=380)
    assert png.stat().st_size > 1000

    gif = stroke_gif([Clip(state, Stroke(**m.single.stroke), "test")],
                     tmp_path / "t.gif", width=210, height=380, fps=10, banner="POTTED")
    assert gif.stat().st_size > 5000
    from PIL import Image
    with Image.open(gif) as im:
        assert im.n_frames > 5
        assert im.size == (210, 380)
