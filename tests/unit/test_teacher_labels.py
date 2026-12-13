"""Stat+ teacher labels plug into the training labels (docs/plans/PLAN_STAT_PLUS.md)."""

import json

import pytest

from cuemind.candidates.model import Candidate, Geometry, Rollouts
from cuemind.train import labels as L


def _cand(sid, p_pot, p_scratch=0.0):
    return Candidate(shot_id=sid, shot_type="pot", target_ball="1", pocket="lb", power_label="medium",
                     phi=0.0, V0=2.5, geometry=Geometry(),
                     rollouts=Rollouts(n=3, p_pot=p_pot, p_scratch=p_scratch, p_foul=p_scratch,
                                       p_keep_turn=p_pot, next_ease=0.5, opp_threat=0.5))


def test_teacher_overrides_best_and_scores(tmp_path):
    cands = [_cand("S01", 0.9), _cand("S02", 0.6)]
    assert L.labels(cands).best == "S01"
    f = tmp_path / "t.jsonl"
    f.write_text(json.dumps({"game_id": "g", "shot_index": 3, "label": "S02",
                             "final": {"S01": 0.4, "S02": 0.7}}) + "\n")
    try:
        assert L.set_teacher(str(f)) == 1
        lab = L.labels(cands, tag="g:3")
        assert lab.best == "S02" and lab.ev["S02"] > lab.ev["S01"]
        assert lab.top["offense"][0] == "S01"          # specialists keep Stat's decomposition
        assert lab.best_among({"S01", "S02"}) == "S02"
        with pytest.raises(KeyError):
            L.labels(cands, tag="g:4")                   # unlabelled position: fail loudly
    finally:
        L.set_teacher(None)
    assert L.labels(cands, tag="g:3").best == "S01"
