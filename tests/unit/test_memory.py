"""Game memory pilot: the game log, SA with memory, and the team's game analyst."""

from cuemind.candidates.pipeline import PrepConfig
from cuemind.game.runner import play_game
from cuemind.llm import promptlib as P
from cuemind.llm.client import FakeLLM
from cuemind.policies.multi_agent import MultiAgent
from cuemind.policies.search_bot import SearchBot
from cuemind.policies.single_agent import SingleAgent

FAST = PrepConfig(n_forecast=1)

LOG = [
    {"turn": 1, "seat": "P2", "kind": "break", "shot": "break", "reason": "", "fallback": False,
     "potted": [], "called_made": False, "foul": None, "turn_over": True, "cue_end": [0.5, 0.6]},
    {"turn": 2, "seat": "P1", "kind": "decision", "shot": "Pot 5 into the top-left corner, soft speed, stun.",
     "reason": "Easy cut, good position for the 3.", "fallback": False, "potted": ["5"], "called_made": True,
     "foul": None, "turn_over": False, "cue_end": [0.4, 1.2]},
    {"turn": 3, "seat": "P1", "kind": "decision", "shot": "Pot 3 into the right side, firm speed, follow.",
     "reason": "x", "fallback": False, "potted": [], "called_made": False, "foul": "scratch",
     "turn_over": True, "cue_end": None},
]


def test_game_log_text_from_each_side():
    me = P.game_log_text(LOG, "P1")
    assert "Turn 1, opponent: break" in me and "turn passed to you" in me
    assert 'Your reason: "Easy cut' in me and "potted 5 (the called ball); you shot again" in me
    assert "FOUL (scratch); the opponent got ball in hand; cue ball pocketed" in me
    them = P.game_log_text(LOG, "P2")
    assert "Your reason" not in them  # the opponent's reasons are never shown
    assert P.game_log_text([], "P1") == "No shots yet in this game."


def test_memory_game_sa_sees_whole_game_and_baseline_unchanged():
    fake = FakeLLM("best")
    res = play_game({"P1": SingleAgent(fake, memory=True), "P2": SearchBot()}, seed=4, noise="none",
                    prep=FAST, max_shots=12)
    sa = [r for r in res.records if r.get("system") == "SA" and r["kind"] == "decision"]
    assert sa, "SA made no decision"
    last = sa[-1]["trace"]["user_prompt"]
    assert "## This game so far" in last and "## Recent shots" not in last
    assert last.count("- Turn ") == sa[-1]["shot_index"]  # every earlier shot is listed
    base = play_game({"P1": SingleAgent(FakeLLM("best")), "P2": SearchBot()}, seed=4, noise="none",
                     prep=FAST, max_shots=12)
    first = next(r for r in base.records if r.get("system") == "SA" and r["kind"] == "decision")
    assert "## Recent shots" in first["trace"]["user_prompt"]
    assert "Game log" not in P.system_single("geometry") and "Game log" in P.system_single("geometry", True)


def test_memory_team_analyst_briefs_every_specialist():
    fake = FakeLLM("first")
    res = play_game({"P1": MultiAgent(fake, memory=True), "P2": SearchBot()}, seed=4, noise="none",
                    prep=FAST, max_shots=8)
    ma = [r for r in res.records if r.get("system") == "MA" and r["kind"] == "decision"]
    assert ma
    t = ma[0]["trace"]
    assert t["agents"][0]["agent"] == "analyst" and t["briefing"].startswith("fake briefing")
    assert fake.calls[0]["schema"] == "Briefing"
    assert sum(c["schema"] == "Briefing" for c in fake.calls) == len(ma)
    assert P.BRIEFING_HEADER not in t["context_prompt"]  # logged context is the team's base context
