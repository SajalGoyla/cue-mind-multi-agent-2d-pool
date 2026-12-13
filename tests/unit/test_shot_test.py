"""Shot-test tool agents (docs/plans/PLAN_SHOT_TEST.md)."""

from cuemind.llm import promptlib as P
from cuemind.llm.schemas import Pick, Shortlist
from cuemind.policies.stat_plus import shot_test_text
from cuemind.policies.tool_agents import shortlist_picks, union_round_robin


def _sl(*ids):
    return [{"shot_id": i, "reason": ""} for i in ids]


def test_union_round_robin_order_and_budget():
    sls = {"offense": _sl("S01", "S02", "S03"), "position": _sl("S01", "S04", "S05"),
           "safety": _sl("S06", "S02", "S07")}
    assert union_round_robin(sls, 6) == ["S01", "S06", "S02", "S04", "S03", "S05"]
    assert union_round_robin(sls, 3) == ["S01", "S06", "S02"]
    assert union_round_robin({"offense": [], "position": [], "safety": []}, 6) == []


def test_shortlist_picks_dedupes_and_validates():
    sl = Shortlist(picks=[Pick(shot_id="S01", reason="a"), Pick(shot_id="S99", reason="b"),
                          Pick(shot_id="S01", reason="c"), Pick(shot_id="S02", reason="d")])
    assert [p["shot_id"] for p in shortlist_picks(sl, {"S01", "S02"}, 6)] == ["S01", "S02"]
    assert shortlist_picks(None, {"S01"}, 6) == []


def test_tool_prompts_do_not_change_main_prompt_hash():
    # tool prompts live in prompts/tools/, outside prompt_version()
    assert "Shot tests" not in P.system_single("forecasts")
    assert "Shot tests" in P.system_single_final("forecasts")
    assert "{k}" not in P.system_single_shortlist("forecasts", 6)


def test_coordinator_tests_prompt_lists_only_tested_ids():
    u = P.user_coordinator_tests("CTX", {"offense": [{"shot_id": "S01", "reason": "r"}]}, ["S01"],
                                 {"S01": "Pot 1"}, ["S01 (Pot 1): called ball potted. Test value +1.00"])
    assert u.endswith("Choose one of the tested shots: S01.")
    assert "Choose one of the nominated shots" not in u
    assert "## Shot tests" in u


def test_shot_test_text():
    r = {"shot_id": "S03", "potted": True, "foul": None, "game_over": False, "won": False,
         "keep_turn": True, "next_chance": 1.0, "opp_chance": None, "cue_end": "near the top rail",
         "value": 1.4}
    t = shot_test_text(r, "Pot 3 top-right")
    assert t.startswith("S03 (Pot 3 top-right): called ball potted; you keep the turn")
    assert t.endswith("Test value +1.40")
