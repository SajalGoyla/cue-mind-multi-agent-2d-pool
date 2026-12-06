"""The demo seed is chosen by a published rule; these tests keep the rule honest."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load_picker():
    """Import experiments/pick_demo_seed.py, which is a script rather than a package."""
    spec = importlib.util.spec_from_file_location(
        "pick_demo_seed", ROOT / "experiments" / "pick_demo_seed.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    # Register before executing: the module defines dataclasses, and the dataclass
    # machinery resolves annotations through sys.modules[cls.__module__].
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def picker():
    return _load_picker()


def test_kendall_tau_b_on_known_rankings(picker):
    assert picker.kendall_tau_b([1, 2, 3], [1, 2, 3]) == pytest.approx(1.0)
    assert picker.kendall_tau_b([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)
    # All ties on one side: no information, and no division by zero.
    assert picker.kendall_tau_b([1, 1, 1], [1, 2, 3]) == 0.0


def test_weights_sum_to_one(picker):
    assert sum(picker.WEIGHTS.values()) == pytest.approx(1.0)


def test_committed_seed_matches_what_the_rule_chooses_now(picker):
    """The file in demo/ must be what the published scoring actually selects."""
    committed = json.loads((ROOT / "demo" / "demo_seed.json").read_text(encoding="utf-8"))
    from cuemind.demo import RawLogIndex

    best = picker.rank(RawLogIndex(ROOT / "results"))[0]
    assert (best.seed, best.order) == (committed["seed"], committed["order"])
    assert best.total == pytest.approx(committed["score"]["total"])


def test_chosen_seed_is_fully_covered_and_controlled(picker):
    committed = json.loads((ROOT / "demo" / "demo_seed.json").read_text(encoding="utf-8"))
    score = committed["score"]
    assert score["coverage"] == 14, "the demo table must have every system on it"
    assert score["menu_match"] == 1.0, "every comparable system must see the same menu"
    assert score["n_strokes"] >= 3, "a position everyone agrees on shows nothing"
