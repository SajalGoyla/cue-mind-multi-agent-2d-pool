"""Invalid inputs and service failures give clear messages instead of crashes."""

from __future__ import annotations

import sys
from pathlib import Path

import httpx
import pytest

from cuemind.llm.client import OllamaClient
from cuemind.sim.state import TableState, validate

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments"))
from run_tournament import ConfigError, load_config, main  # noqa: E402

GOOD = """exp_id: demo_check
pairings:
  - [rule, stat]
seeds: {start: 9000, count: 2}
noise_levels: [none]
"""


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "cfg.yaml"
    path.write_text(text, encoding="utf-8")
    return path


# --- experiment configs ------------------------------------------------------------------

def test_every_committed_config_is_valid():
    configs = sorted((ROOT / "experiments" / "configs").glob("*.yaml"))
    assert configs
    for path in configs:
        load_config(path)


def test_good_config_loads(tmp_path):
    assert load_config(write(tmp_path, GOOD))["exp_id"] == "demo_check"


def test_missing_config_file_is_reported(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "nope.yaml")


def test_broken_yaml_is_reported(tmp_path):
    with pytest.raises(ConfigError, match="not valid YAML"):
        load_config(write(tmp_path, "pairings: [rule, stat\n"))


def test_all_config_problems_are_reported_together(tmp_path):
    bad = GOOD.replace("[rule, stat]", "[rule, alphago]").replace("[none]", "[huge]")
    bad += "prep: {menu: forecast, info: hints}\n"
    with pytest.raises(ConfigError) as err:
        load_config(write(tmp_path, bad))
    msg = str(err.value)
    assert "3 problem(s)" in msg
    assert "unknown policy 'alphago'" in msg
    assert "unknown noise level 'huge'" in msg
    assert "prep:" in msg


def test_cli_exits_with_a_message_instead_of_a_traceback(tmp_path, capsys):
    with pytest.raises(SystemExit) as stop:
        main(["--config", str(tmp_path / "missing.yaml")])
    assert stop.value.code == 2
    assert "config file not found" in capsys.readouterr().err


# --- local model service -----------------------------------------------------------------

class _Tags:
    def __init__(self, names):
        self.names = names

    def raise_for_status(self):
        pass

    def json(self):
        return {"models": [{"name": n} for n in self.names]}


def test_ollama_down_is_explained(monkeypatch):
    def refuse(*args, **kwargs):
        raise httpx.ConnectError("connection refused")

    monkeypatch.setattr(httpx, "get", refuse)
    msg = OllamaClient("qwen2.5:3b-instruct", host="127.0.0.1:1").problem()
    assert msg and "not reachable" in msg and "ollama serve" in msg


def test_missing_model_is_explained(monkeypatch):
    monkeypatch.setattr(httpx, "get", lambda *a, **k: _Tags(["llama3:8b"]))
    msg = OllamaClient("qwen2.5:3b-instruct").problem()
    assert msg and "ollama pull qwen2.5:3b-instruct" in msg


def test_ready_model_reports_no_problem(monkeypatch):
    monkeypatch.setattr(httpx, "get", lambda *a, **k: _Tags(["qwen2.5:3b-instruct"]))
    assert OllamaClient("qwen2.5:3b-instruct").problem() is None


# --- table positions (demo input) --------------------------------------------------------

def test_invalid_positions_are_listed_not_raised():
    bad = TableState(cue=(float("nan"), 0.5), balls={"1": (0.2, 0.5), "99": (0.3, 0.3)},
                     groups={"P1": "solids", "P2": "stripes"})
    problems = validate(bad)
    assert any("non-finite" in p for p in problems)
    assert any("unknown ball id" in p for p in problems)
