"""The demo's two duels must stay true to the archived logs.

Every claim the demo makes out loud is checked here against the records, so the
screen cannot quietly start lying: that both sides faced the same position, that they
were offered the same strokes, that they answered differently, and that the game then
ended the way the demo says it did.

Needs no simulator - these read logs only.
"""

from __future__ import annotations

import json

import pytest

from cuemind.demo import RawLogIndex, ladder_for, shot_key
from cuemind.demo.moments import (CHOICE_PATH, DUELS, Moment, MomentError,
                                  build_moment, choices, load_all, load_moment)


@pytest.fixture(scope="module")
def moments() -> tuple[Moment, ...]:
    return load_all()


def test_both_duels_load(moments):
    assert len(moments) == len(DUELS) == 2
    assert {m.key for m in moments} == set(DUELS)


def test_the_two_sides_are_at_the_very_same_table(moments):
    """The whole comparison rests on this, so assert it rather than trust it."""
    for m in moments:
        assert m.single.decision.state_hash == m.team.decision.state_hash
        assert m.single.decision.raw["state"] == m.team.decision.raw["state"]


def test_the_two_sides_were_offered_the_same_strokes(moments):
    for m in moments:
        a = {shot_key(c) for c in m.single.decision.candidates}
        b = {shot_key(c) for c in m.team.decision.candidates}
        assert a == b, m.key


def test_menu_ids_are_never_trusted_across_sides(moments):
    """Ids are shuffled per decision; the demo must key on the physical stroke.

    At these two moments the two logs happen to agree on the ordering, so this test
    pins the *mechanism* instead: the label the demo prints is derived from the stroke,
    not from the id, and so survives any relabelling.
    """
    for m in moments:
        for side in m.sides():
            assert side.label == _label_of(side.picked)
            relabelled = dict(side.picked, shot_id="ZZ99")
            assert _label_of(relabelled) == side.label


def _label_of(cand: dict) -> str:
    from cuemind.demo.compare import shot_label
    return shot_label(shot_key(cand))


def test_the_sides_really_did_answer_differently(moments):
    for m in moments:
        assert shot_key(m.single.picked) != shot_key(m.team.picked)
        assert m.difference and m.difference != "the same stroke"


def test_the_single_agent_wins_and_the_team_loses(moments):
    """The demo shows the study's headline, not an exception to it."""
    for m in moments:
        assert m.single.won is True, m.key
        assert m.team.won is False, m.key


def test_the_ending_is_short_enough_to_watch(moments):
    for m in moments:
        longest = max(len(s.endgame) for s in m.sides())
        assert 2 <= longest <= 6, (m.key, longest)


def test_the_tuned_duel_differs_only_in_speed(moments):
    """Same ball, same pocket, same spin - one word apart. That is the demo."""
    m = next(x for x in moments if x.key == "tuned")
    a, b = shot_key(m.single.picked), shot_key(m.team.picked)
    assert m.same_ball
    assert a[4] == b[4], "spin should match"
    assert a[3] != b[3], "speed should differ"
    assert m.single.stroke["phi"] == pytest.approx(m.team.stroke["phi"]), "same aim"
    assert m.single.stroke["V0"] != m.team.stroke["V0"], "different cue speed"


def test_the_tool_duel_shows_the_team_overruling_its_own_measurement(moments):
    """The 32B duel's lesson: the team measured better shots and played a worse one.

    It is *not* the worst shot it tested - the screen must not say so - but there were
    better ones on its own list, and it passed them over for the consensus pick.
    """
    m = next(x for x in moments if x.key == "tool")
    assert m.single.tests and m.team.tests
    played = next(t for t in m.team.tests if t.chosen)
    better = [t for t in m.team.tests if t.value > played.value]
    assert better, "the team's pick was already the best it measured - no lesson here"
    # And the single agent did the opposite: it played the best thing it measured.
    sa_played = next(t for t in m.single.tests if t.chosen)
    assert sa_played.value == max(t.value for t in m.single.tests)


def test_the_team_costs_more_than_the_single_agent(moments):
    for m in moments:
        assert m.team.calls > m.single.calls, m.key


def test_the_team_shortlists_three_specialists(moments):
    for m in moments:
        assert set(m.team.shortlists) == {"offense", "position", "safety"}
        for picks in m.team.shortlists.values():
            assert len(picks) == 3
        assert not m.single.shortlists


def test_the_committed_choice_is_what_the_published_rule_selects():
    """`demo/demo_moments.json` must not drift from experiments/pick_demo_moment.py."""
    import importlib.util
    import sys
    from pathlib import Path

    path = Path(__file__).resolve().parents[2] / "experiments" / "pick_demo_moment.py"
    spec = importlib.util.spec_from_file_location("pick_demo_moment", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    index = RawLogIndex()
    committed = choices()
    for duel in DUELS:
        best = module.candidates(duel, index)[0]
        assert best["seed"] == committed[duel]["seed"], duel
        assert best["order"] == committed[duel]["order"], duel
        assert best["shot_index"] == committed[duel]["shot_index"], duel


def test_the_choice_file_records_the_weights_it_used():
    data = json.loads(CHOICE_PATH.read_text())
    assert abs(sum(data["weights"].values()) - 1.0) < 1e-9


def test_a_moment_that_is_not_true_is_refused():
    """Building a moment the logs do not support must fail loudly, not quietly."""
    with pytest.raises(MomentError):
        build_moment("tuned", 9031, "stat", 3)      # not a shared position
    with pytest.raises(MomentError):
        build_moment("tuned", 9031, "system", 17)   # wrong seat order


def test_moments_are_cached():
    assert load_moment("tuned") is load_moment("tuned")


def test_the_group_each_side_plays_matches_what_it_shoots_at(moments):
    """The demo states a group out loud, so check it against the actual decisions.

    Both sides of a duel reached the same position from the same chair, so they are on
    the same group - and the ball each of them picked has to belong to it (or be the 8,
    once their group is cleared).
    """
    from cuemind.demo.moments import GROUP_BALLS

    for m in moments:
        assert m.group in GROUP_BALLS, m.key
        assert m.opponent_group in GROUP_BALLS, m.key
        assert m.group != m.opponent_group, m.key
        assert m.single.group == m.team.group == m.group
        assert m.single.seat == m.team.seat

        for side in m.sides():
            ball = side.picked["target_ball"]
            assert ball in GROUP_BALLS[m.group] | {"8"}, (
                f"{m.key}/{side.who} plays {m.group} but shot at the {ball}")

        # The balls the demo says are left really are on the table, and the two groups
        # do not overlap.
        on_table = set(m.state["balls"])
        mine, theirs = m.balls_left(m.group), m.balls_left(m.opponent_group)
        assert set(mine) <= on_table and set(theirs) <= on_table
        assert not set(mine) & set(theirs)
        assert "8" not in mine and "8" not in theirs


def test_stat_scoring_reproduces_its_real_decisions():
    """The demo says "Stat would play X". That claim has to be the actual Stat.

    `stat_value` restates the objective from `cuemind.policies.search_bot`, because
    importing that module needs the physics engine and this one must not. Restating is
    only safe if it is checked, so run it against every decision Stat actually made in
    the archives and require it to choose what Stat chose.
    """
    from cuemind.demo.moments import stat_ranking

    idx = RawLogIndex()
    checked = agreed = 0
    for duel in DUELS.values():
        for label in (duel["single"], duel["team"]):
            spec = ladder_for([label])[0]
            for seed in range(9000, 9020):
                for breaks in (True, False):
                    try:
                        shots = idx.read(spec.log_name(seed, system_breaks=breaks))
                    except Exception:
                        continue
                    for shot in shots:
                        raw = shot.raw
                        if raw.get("system") != "Stat" or raw.get("kind") != "decision":
                            continue
                        if not raw.get("candidates"):
                            continue
                        checked += 1
                        best = stat_ranking(raw["candidates"])[0]["shot_id"]
                        agreed += best == raw["decision"]["shot_id"]
    assert checked > 200, f"only {checked} Stat decisions found - check is too weak"
    assert agreed == checked, f"matched only {agreed} of {checked} of Stat's own choices"


def test_the_demo_reports_where_each_answer_sits_in_stats_ranking(moments):
    for m in moments:
        n = len(m.menu)
        for side in m.sides():
            assert 1 <= side.stat_rank <= n
            assert side.agrees_with_stat == (side.stat_rank == 1)
        # Stat's own top pick must be rank 1 by construction.
        assert m.stat_label
        best = stat_best_label(m)
        assert best == m.stat_label


def stat_best_label(moment):
    from cuemind.demo.compare import shot_label
    from cuemind.demo.moments import stat_ranking
    return shot_label(shot_key(stat_ranking(list(moment.menu))[0]))


def test_each_menu_offers_more_than_one_ball(moments):
    """A menu listing nine ways to play a single ball reads as a formality on screen."""
    for m in moments:
        targets = {c["target_ball"] for c in m.menu if c["shot_type"] != "safety"}
        assert len(targets) >= 2, (m.key, targets)
