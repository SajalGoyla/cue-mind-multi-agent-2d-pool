"""v3-B fine-tuning data (docs/plans/PLAN_LORA_V3B.md): prompts with forecasts, coordinator examples from
nominations, decision-quality statistics."""

import importlib.util
import json
import zipfile
from pathlib import Path

import pytest

from cuemind.llm import promptlib as P
from cuemind.llm.cache import request_key
from cuemind.train.labels import labels
from cuemind.train.rebuild import decisions, read_game
from cuemind.train.sft import coordinator_example, examples, with_info

ROOT = Path(__file__).resolve().parents[2]
ZIP3 = ROOT / "results" / "raw_logs_v3.zip"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "experiments" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _v3b_games(n: int):
    with zipfile.ZipFile(ZIP3) as z:
        names = sorted(x for x in z.namelist() if x.startswith("results/v3_dev_b/raw/") and x.endswith(".jsonl"))[:n]
        return [read_game(z.read(x).decode("utf-8").splitlines()) for x in names]


@pytest.mark.skipif(not ZIP3.exists(), reason="raw v3 logs not available")
def test_v3b_prompts_rebuilt_from_forecasts_match_logged_requests():
    """Candidate lines re-rendered from the stored forecasts give the exact logged requests."""
    checked = 0
    for game in _v3b_games(4):
        for d in decisions(game):
            r = d.record
            if r["system"] not in ("SA", "MA"):
                continue
            ctx = with_info(d.ctx, "forecasts", force=True)
            text = P.decision_context_text(ctx.state, ctx.candidates, ctx.history, ctx.ball_in_hand)
            for a in r["trace"]["agents"]:
                if a["attempt"] != 0 or a["agent"] == "coordinator":
                    continue
                if a["agent"] == "single":
                    key = request_key(model=a["model"], temperature=0.7, system=P.system_single("forecasts"),
                                      user=P.user_single(text), schema="SingleDecision", repeat_idx=0)
                else:
                    key = request_key(model=a["model"], temperature=0.7,
                                      system=P.system_specialist(a["agent"], "forecasts"),
                                      user=P.user_specialist(text, a["agent"]), schema="Shortlist", repeat_idx=0)
                assert key == a["request_hash"]
                checked += 1
    assert checked > 20


@pytest.mark.skipif(not ZIP3.exists(), reason="raw v3 logs not available")
def test_forecast_examples_and_real_nomination_coordinator():
    game = _v3b_games(1)[0]
    d = next(d for d in decisions(game) if len(d.ctx.candidates) > 3)
    lab, ex = examples(d.ctx, "forecasts", teacher_coordinator=False)
    assert "coordinator" not in ex
    assert ex["sa"][0]["content"] == P.system_single("forecasts")
    assert "realistic strokes" in ex["sa"][1]["content"]
    assert json.loads(ex["sa"][-1]["content"])["shot_id"] == lab.best
    ctx = with_info(d.ctx, "forecasts")
    ids = [c.shot_id for c in ctx.candidates]
    same = {r: [{"shot_id": ids[0], "reason": "x"}] for r in P.PERSPECTIVES}
    assert coordinator_example(ctx, lab, same, "forecasts") is None  # unanimous: coordinator skipped
    split = {"offense": [{"shot_id": ids[0], "reason": "x"}], "position": [{"shot_id": ids[1], "reason": "y"}],
             "safety": [{"shot_id": ids[2], "reason": "z"}, {"shot_id": ids[0], "reason": "w"}]}
    msgs = coordinator_example(ctx, lab, split, "forecasts")
    ans = json.loads(msgs[-1]["content"])
    assert ans["shot_id"] == lab.best_among({ids[0], ids[1], ids[2]})
    assert ans["followed"] == [r for r, sl in split.items() if any(p["shot_id"] == ans["shot_id"] for p in sl)]
    assert msgs[0]["content"] == P.system_coordinator("forecasts")
    assert "Specialist nominations" in msgs[1]["content"]


def test_mcnemar_and_numbers_rule():
    ev = _load("eval_decisions")
    assert ev.mcnemar_p([True] * 10, [True] * 10) == 1.0
    assert ev.mcnemar_p([True] * 12 + [False] * 8, [False] * 12 + [False] * 8) < 0.001
    if ZIP3.exists():
        game = _v3b_games(1)[0]
        hits = n = 0
        for d in decisions(game):
            if d.record["system"] == "Stat":
                n += 1
                hits += ev.numbers_rule(d.ctx.candidates).shot_id == labels(d.ctx.candidates).best
        assert n and hits / n > 0.9  # the printed numbers nearly determine Stat's choice
