"""Training data for the LoRA adapters (docs/plans/PLAN_LORA_3B.md): labels, prompt rebuilding, targets."""

import json
import zipfile
from pathlib import Path

import pytest

from cuemind.llm import promptlib as P
from cuemind.train.labels import labels
from cuemind.train.rebuild import decisions, read_game
from cuemind.train.sft import ADAPTERS, examples

ZIP = Path(__file__).resolve().parents[2] / "results" / "raw_logs_v2.zip"
pytestmark = pytest.mark.skipif(not ZIP.exists(), reason="raw v2 logs not available")


def _games(prefix: str, n: int):
    with zipfile.ZipFile(ZIP) as z:
        names = sorted(x for x in z.namelist() if x.startswith(prefix) and x.endswith(".jsonl"))[:n]
        return [read_game(z.read(x).decode("utf-8").splitlines()) for x in names]


def test_rebuilt_prompts_match_logged_sa_and_ma_prompts():
    checked = {"SA": 0, "MA": 0}
    for prefix in ("results/v2_floor/raw/", "results/v2_dev/raw/"):
        for game in _games(prefix, 6):
            for d in decisions(game):
                r = d.record
                text = P.decision_context_text(d.ctx.state, d.ctx.candidates, d.ctx.history,
                                               d.ctx.ball_in_hand)
                if r["system"] == "SA":
                    assert P.user_single(text) == r["trace"]["user_prompt"]
                    checked["SA"] += 1
                elif r["system"] == "MA":
                    assert text == r["trace"]["context_prompt"]
                    checked["MA"] += 1
    assert checked["SA"] > 10 and checked["MA"] > 10, checked


def test_labels_reproduce_stats_logged_choices():
    n = 0
    for game in _games("results/v2_pilot/raw/", 4):
        for d in decisions(game):
            if d.record["system"] == "Stat":
                assert labels(d.ctx.candidates).best == d.record["decision"]["shot_id"]
                n += 1
    assert n > 20


def test_examples_follow_schemas_and_role_labels():
    game = _games("results/v2_pilot/raw/", 1)[0]
    seen = set()
    for d in decisions(game):
        lab, ex = examples(d.ctx)
        seen |= set(ex)
        sa = json.loads(ex["sa"][-1]["content"])
        assert list(sa) == ["shot_id", "rationale"] and sa["shot_id"] == lab.best
        for role in P.PERSPECTIVES:
            msgs = ex[role]
            assert [m["role"] for m in msgs] == ["system", "user", "assistant"]
            assert msgs[0]["content"] == P.system_specialist(role)
            picks = [p["shot_id"] for p in json.loads(msgs[-1]["content"])["picks"]]
            assert picks == lab.top[role]
        if "coordinator" in ex:
            c = json.loads(ex["coordinator"][-1]["content"])
            assert list(c) == ["shot_id", "rationale", "followed"] and c["followed"]
            assert "Specialist nominations" in ex["coordinator"][1]["content"]
        else:
            assert lab.unanimous
        for msgs in ex.values():  # no forecast numbers leak into any prompt or answer
            assert "p_pot" not in json.dumps(msgs) and "rollout" not in json.dumps(msgs).lower()
    assert seen <= set(ADAPTERS) and {"sa", "offense", "position", "safety"} <= seen
