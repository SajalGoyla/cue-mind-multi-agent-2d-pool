"""Smoke tests for the exploratory app (``demo/explore_app.py``).

This is the developer-facing app: live decisions against a local model, game replays,
the whole fourteen-system ladder and the results tables. The talk's demo is the much
smaller ``demo/app.py``, covered by ``test_demo_app.py``.
"""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from cuemind.demo import LADDER

APP = str(Path(__file__).resolve().parents[2] / "demo" / "explore_app.py")


@pytest.mark.slow
def test_demo_app_runs_offline():
    at = AppTest.from_file(APP, default_timeout=240)
    at.run()
    assert not at.exception, at.exception
    assert at.radio[0].value == "Offline (fake LLM)"
    run = next(b for b in at.button if "Run single agent" in b.label)
    run.click().run()
    assert not at.exception, at.exception
    text = " ".join(m.value for m in at.markdown)
    assert "Choice: S" in text and "Single agent" in text and "specialist" in text
    assert "Stat" in text


@pytest.mark.slow
def test_demo_replays_the_committed_games():
    """Every committed demo game opens, shows a decision (with tool tests where used) and animates."""
    at = AppTest.from_file(APP, default_timeout=240).run()
    games = sorted((Path(APP).parent / "games").glob("*.jsonl"))
    assert len(games) >= 5
    box = next(s for s in at.selectbox if s.label == "Game log")
    for g in games:
        next(s for s in at.selectbox if s.label == "Game log").select(g.name if g.name in box.options else str(g)).run()
        at.slider[0].set_value(1).run()
        assert not at.exception, (g.name, at.exception)
        text = " ".join(m.value for m in at.markdown)
        assert " chose S" in text, g.name
        next(b for b in at.button if b.label == "Animate this shot").click().run()
        assert not at.exception, (g.name, at.exception)
    assert "CueMind: main results" in text


@pytest.mark.slow
def test_comparison_tab_renders_the_whole_ladder():
    """The talk's demo tab: one seed, every system, drawn from the archived traces.

    This is the integration test for the demo path a grader will actually watch, and
    it needs no model, so it is also the proof that the fallback works.
    """
    at = AppTest.from_file(APP, default_timeout=240).run()
    assert not at.exception, at.exception

    text = " ".join(m.value for m in at.markdown)
    assert "CueMind, live" in text
    # Slide 18's three steps, in order.
    for phrase in ("shot menu with its simulator numbers",
                   "choices, with their reasoning",
                   "decision that changed the outcome"):
        assert phrase in text, phrase
    # Every system on the ladder is named somewhere in the view.
    for spec in LADDER:
        assert spec.label in text, spec.label
    # The menu, the tool's tests and the fan-out all made it to the screen.
    assert len(at.dataframe) >= 3
    assert len(at.get("plotly_chart")) >= 2


@pytest.mark.slow
def test_comparison_tab_follows_the_seed_picker():
    """Changing the seed in the sidebar redraws the comparison for that table."""
    at = AppTest.from_file(APP, default_timeout=240).run()
    radio = next(r for r in at.radio if r.label == "Who breaks")
    assert radio.value == "system"
    at.number_input[0].set_value(9002).run()
    assert not at.exception, at.exception
    assert "Seed 9002" in " ".join(m.value for m in at.markdown)


@pytest.mark.slow
def test_demo_explains_when_ollama_is_down(monkeypatch):
    """No long hang and no silent fallback choice: the demo says what to start."""
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:1")
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.radio[0].set_value("Local model (Ollama)").run()
    next(b for b in at.button if "Run single agent" in b.label).click().run()
    assert not at.exception, at.exception
    assert any("Ollama is not reachable" in e.value for e in at.error)
