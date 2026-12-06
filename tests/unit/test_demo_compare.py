"""The demo's seed comparison: it must compare like with like, or it is a lie on screen.

These tests pin the two things that could silently corrupt the demo - comparing by menu
id instead of by physical stroke, and claiming a shared position that was not shared -
and cross-check the replayed results against the study's own run summaries.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from cuemind.demo import (
    LADDER,
    RawLogIndex,
    compare_seed,
    ladder_for,
    shot_key,
    shot_label,
)
from cuemind.demo.compare import INFO_FORECASTS, info_regime
from cuemind.demo.logs import RawLogError

ROOT = Path(__file__).resolve().parents[2]
SEED = 9025  # the seed experiments/pick_demo_seed.py selected


@pytest.fixture(scope="module")
def index() -> RawLogIndex:
    return RawLogIndex(ROOT / "results")


@pytest.fixture(scope="module")
def comparison(index: RawLogIndex):
    return compare_seed(SEED, index, order="system")


# ------------------------------------------------------------------- stroke identity
def test_shot_key_ignores_the_menu_id():
    """Two menu entries describing one stroke are the same shot, whatever they are called."""
    a = {"shot_id": "S01", "shot_type": "pot", "target_ball": "10", "pocket": "rt",
         "power_label": "firm", "spin_label": "draw"}
    b = dict(a, shot_id="S13")
    assert shot_key(a) == shot_key(b)
    assert shot_key(dict(a, power_label="soft")) != shot_key(a)


def test_menu_ids_really_are_ambiguous_across_systems(comparison):
    """The reason the comparison is keyed on strokes and not on ids.

    The menu is shuffled before every decision, so an id labels a different stroke for
    different systems. If this ever stops being true the keying is still correct, but
    the comment explaining why would have gone stale - so assert the hazard is real.
    """
    by_id: dict[str, set] = {}
    for pick in comparison.first_decision.picks:
        for c in pick.shot.candidates:
            by_id.setdefault(c["shot_id"], set()).add(shot_key(c))
    ambiguous = [sid for sid, keys in by_id.items() if len(keys) > 1]
    assert ambiguous, "expected shuffled menus to make ids ambiguous across systems"


def test_shot_label_is_readable():
    assert shot_label(("pot", "10", "rt", "firm", "draw")) == \
        "10 into the top-right corner, firm + draw"
    assert shot_label(("safety", "3", None, "soft", "stun")) == "safety off 3, soft + stun"


# ------------------------------------------------------------------- archive reading
def test_index_sees_the_archived_games(index: RawLogIndex):
    assert len(index) > 2000
    seeds = index.seeds_for("s32_shot_test", "sa_test")
    assert SEED in seeds and len(seeds) >= 30


def test_unknown_game_raises_rather_than_returning_nothing(index: RawLogIndex):
    with pytest.raises(RawLogError):
        index.read("results/nope/raw/nope_sa_vs_stat_none_s1.jsonl")


def test_missing_archives_are_reported_clearly(tmp_path):
    with pytest.raises(RawLogError, match="archives"):
        RawLogIndex(tmp_path)


# ---------------------------------------------------------------- the shared position
def test_every_system_has_a_game_on_the_demo_seed(comparison):
    assert not comparison.missing
    assert len(comparison.games) == len(LADDER)


def test_the_first_decision_is_one_position_for_everybody(comparison):
    point = comparison.first_decision
    assert point is not None
    assert len(point.picks) == len(LADDER)
    # One position hash, by construction of the grouping - assert it anyway.
    assert len({p.shot.state_hash for p in point.picks}) == 1


def test_the_forecast_systems_were_offered_the_same_strokes(comparison):
    """Rule gets a geometric menu by design; everyone else must see identical strokes."""
    point = comparison.first_decision
    forecast = [p for p in point.picks if info_regime(p.shot) == INFO_FORECASTS]
    stroke_sets = {frozenset(shot_key(c) for c in p.shot.candidates) for p in forecast}
    assert len(stroke_sets) == 1, "forecast systems saw different menus"
    assert point.agreement is not None
    assert point.agreement.different_menu == ("Rule (geometry only)",)


def test_the_systems_disagree_and_the_split_is_counted_by_stroke(comparison):
    point = comparison.first_decision
    assert point.is_split
    assert len(point.distinct_keys) == len(point.by_key())
    assert sum(len(v) for v in point.by_key().values()) == len(point.picks)


# ------------------------------------------------------------------------ correctness
def test_replayed_results_match_the_run_summaries(comparison):
    """The demo's win/loss must agree with the study's own per-game summaries."""
    for game in comparison.games:
        summary = ROOT / "results" / game.spec.run / "games.jsonl"
        want_id = f"{game.spec.run}_{game.spec.who}_vs_stat_none_s{SEED}"
        record = next(
            (json.loads(line) for line in summary.read_text(encoding="utf-8").splitlines()
             if line.strip() and json.loads(line)["game_id"] == want_id), None)
        assert record is not None, f"no summary row for {want_id}"
        seat = {v: k for k, v in record["players"].items()}[game.spec.who]
        assert game.won == (record["winner"] == seat), game.spec.label


def test_a_seed_without_logs_degrades_instead_of_raising(index: RawLogIndex):
    cmp = compare_seed(1234, index)
    assert cmp.missing and not cmp.games
    assert cmp.first_decision is None


def test_ladder_filter_keeps_ladder_order():
    picked = ladder_for(["3B + LoRA (SA)", "Rule (geometry only)"])
    assert [s.label for s in picked] == ["Rule (geometry only)", "3B + LoRA (SA)"]
    assert ladder_for() == LADDER


def test_log_names_follow_the_archive_convention():
    spec = next(s for s in LADDER if s.label == "32B + shot-test tool (SA)")
    assert spec.log_name(9025) == \
        "results/s32_shot_test/raw/s32_shot_test_sa_test_vs_stat_none_s9025.jsonl"
    assert "stat_vs_sa_test" in spec.log_name(9025, system_breaks=False)
