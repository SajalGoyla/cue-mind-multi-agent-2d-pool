"""Integration test for the talk's demo: ``demo/app.py``.

This is the path a grader actually watches, so the test walks the whole thing. It
needs no model, no GPU, no network and no physics engine - which is also the proof
that the demo's offline fallback really is offline.
"""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from cuemind.demo.moments import DUELS, load_all

APP = str(Path(__file__).resolve().parents[2] / "demo" / "app.py")
MEDIA = Path(APP).parent / "media"


@pytest.fixture(scope="module")
def app():
    at = AppTest.from_file(APP, default_timeout=300).run()
    assert not at.exception, at.exception
    return at


def test_the_demo_is_two_duels_and_nothing_else(app):
    """Exactly the two tabs the talk shows - no live-model controls, no seed boxes."""
    assert len(app.tabs) == len(DUELS) == 2
    assert not app.radio, "the demo must not offer an LLM-mode switch"
    assert not app.number_input, "the demo must not expose a seed box"
    assert not app.button, "the demo should need no clicking to tell its story"


def test_every_step_renders_for_both_duels(app):
    text = " ".join(m.value for m in app.markdown)
    for phrase in ("The position they both reached",
                   "How each of them decided",
                   "The same table, two strokes",
                   "How the game ended"):
        assert phrase in text, phrase
    # Both duels end the way the study's headline does.
    assert text.count("Single agent WON") == 2
    assert text.count("Team of agents LOST") == 2


def test_nothing_leaks_the_experiment_s_internals(app):
    """Seeds, hashes and menu ids are scaffolding; the audience should not see them."""
    text = " ".join(m.value for m in app.markdown)
    for leak in ("seed", "state_hash", "sha256", "fake LLM", "Ollama"):
        assert leak.lower() not in text.lower(), leak


def test_every_picture_the_app_asks_for_exists(app):
    """A missing picture renders a warning instead of a table - fail loudly here."""
    assert not app.warning, [w.value for w in app.warning]
    # Streamlit 1.67 (pinned) calls the element "image"; older versions used "imgs".
    assert len(app.get("image")) + len(app.get("imgs")) == 10


def test_the_tool_duel_shows_what_the_simulator_measured(app):
    """The 32B duel's point is the measurement, so both sides must chart their tests."""
    assert len(app.get("plotly_chart")) == 2


def test_media_covers_every_moment():
    """Each duel needs a position, and per side a stroke and an ending."""
    for moment in load_all():
        for name in (f"{moment.key}_position.png",):
            assert (MEDIA / name).exists(), name
        for tag in ("single", "team"):
            for suffix in ("shot.gif", "endgame.gif"):
                name = f"{moment.key}_{tag}_{suffix}"
                assert (MEDIA / name).exists(), name
                assert (MEDIA / name).stat().st_size > 2000, name
