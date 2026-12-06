"""Demo smoke test: the app loads, renders a position, and runs both systems offline."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[2] / "demo" / "app.py")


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
    assert len(games) >= 7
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
def test_demo_explains_when_ollama_is_down(monkeypatch):
    """No long hang and no silent fallback choice: the demo says what to start."""
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:1")
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.radio[0].set_value("Local model (Ollama)").run()
    next(b for b in at.button if "Run single agent" in b.label).click().run()
    assert not at.exception, at.exception
    assert any("Ollama is not reachable" in e.value for e in at.error)
