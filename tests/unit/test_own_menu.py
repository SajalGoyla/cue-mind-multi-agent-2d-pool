"""A policy with its own menu settings (rule_geo) gets that menu; the opponent keeps the shared one."""

from cuemind.candidates.pipeline import PrepConfig
from cuemind.game.runner import play_game
from cuemind.policies.registry import make_policy


def test_each_player_gets_its_own_menu():
    res = play_game({"P1": make_policy("rule_geo"), "P2": make_policy("stat")}, 9000, noise="none",
                    prep=PrepConfig(menu="forecast", info="forecasts"), max_shots=12)
    assert res.error is None
    seen = {"Rule": 0, "Stat": 0}
    for r in res.records:
        if r["kind"] != "decision":
            continue
        assert not r["fallback"]
        seen[r["system"]] += 1
        has_forecast = any(c["rollouts"] for c in r["candidates"])
        assert has_forecast == (r["system"] == "Stat")
        assert r["prep"]["menu"] == ("forecast" if r["system"] == "Stat" else "geometric")
    assert min(seen.values()) > 0
