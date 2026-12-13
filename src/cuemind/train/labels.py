"""Training labels from the menu's stored forecasts (docs/plans/PLAN_LORA_3B.md, section 1).

Stat's objective splits exactly into one part per specialist role:

    EV = offense + W_NEXT * position - risk
    offense  = p_pot
    position = p_pot * next_ease
    risk     = W_SCRATCH * p_scratch + W_FOUL * (p_foul - p_scratch)
               + W_THREAT * (1 - p_keep_turn) * opp_threat

so the offense, position and risk specialists each learn one part, and SA and the coordinator
learn Stat's choice (the highest EV). Ties break on shot id, as in Stat.
"""

from __future__ import annotations

from dataclasses import dataclass

from cuemind.candidates.model import Candidate
from cuemind.policies.search_bot import SearchWeights, expected_value

K = 3
W = SearchWeights()


@dataclass(frozen=True)
class Parts:
    offense: float
    position: float
    risk: float
    ev: float


def parts(c: Candidate, w: SearchWeights = W) -> Parts:
    r = c.rollouts
    if r is None:
        raise ValueError(f"{c.shot_id} has no forecasts")
    offense = r.p_pot
    position = r.p_pot * r.next_ease
    risk = (w.scratch * r.p_scratch + w.foul * (r.p_foul - r.p_scratch)
            + w.threat * (1 - r.p_keep_turn) * r.opp_threat)
    ev = expected_value(c, w)
    assert abs(ev - (offense + w.next * position - risk)) < 1e-9, "EV decomposition changed"
    return Parts(offense, position, risk, ev)


@dataclass(frozen=True)
class Labels:
    best: str                       # Stat's choice (highest EV)
    top: dict[str, list[str]]       # role -> its K best shot ids, best first
    ev: dict[str, float]

    def best_among(self, ids: set[str]) -> str:
        return min(ids, key=lambda s: (-self.ev[s], s))

    @property
    def unanimous(self) -> bool:
        return len({v[0] for v in self.top.values()}) == 1


# Optional teacher (docs/plans/PLAN_STAT_PLUS.md): Stat+ labels keyed by "game_id:shot_index".
_TEACHER: dict[str, dict] = {}


def set_teacher(path: str | None) -> int:
    """Load Stat+ labels (experiments/relabel_statplus.py output). With a teacher loaded, the
    overall best shot and the scores (`ev`) come from the teacher for every position it covers;
    the specialists' per-role targets stay Stat's decomposition of the prompt's forecasts."""
    import json
    from pathlib import Path

    _TEACHER.clear()
    if path:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            x = json.loads(line)
            _TEACHER[f"{x['game_id']}:{x['shot_index']}"] = x
    return len(_TEACHER)


def labels(cands: list[Candidate], k: int = K, tag: str | None = None) -> Labels:
    p = {c.shot_id: parts(c) for c in cands}
    ids = sorted(p)
    top = {"offense": sorted(ids, key=lambda s: (-p[s].offense, s))[:k],
           "position": sorted(ids, key=lambda s: (-p[s].position, s))[:k],
           "safety": sorted(ids, key=lambda s: (p[s].risk, s))[:k]}  # "safety" = the risk role
    ev = {s: p[s].ev for s in ids}
    t = _TEACHER.get(tag) if tag else None
    if t is not None and set(t["final"]) == set(ids):
        ev = {s: float(t["final"][s]) for s in ids}
        return Labels(best=t["label"], top=top, ev=ev)
    if _TEACHER and tag is not None:
        raise KeyError(f"teacher labels missing or stale for {tag}")
    return Labels(best=min(ids, key=lambda s: (-ev[s], s)), top=top, ev=ev)
