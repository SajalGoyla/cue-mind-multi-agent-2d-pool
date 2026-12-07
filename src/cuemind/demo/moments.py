"""The two duels the demo is built around, loaded and checked against the archived logs.

Each duel is one *moment*: a single position, late in one game, that a single agent
and a team both reached with the same balls on the table and the same menu of legal
shots in front of them - and answered differently. Because a seed fixes the rack, the
break and the simulator's random streams, "the same position" is literal: the two logs
agree on the position hash.

A moment is therefore a controlled experiment with a visible ending. The demo shows
the menu, each side's answer and its reasoning, the chosen stroke played out, and the
rest of the game, which the two sides finish differently.

The moments are *chosen by a rule*, not by eye - see ``experiments/pick_demo_moment.py``
- and the choice is written to ``demo/demo_moments.json``. Everything this module
exposes is read back out of the logs and re-checked on load, so a moment cannot quietly
stop being true.

Reads logs only: no simulator, no model, no network.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from cuemind.demo.compare import shot_key, shot_label
from cuemind.demo.ladder import SystemSpec, ladder_for
from cuemind.demo.logs import RawLogIndex, SeatOrder, Shot, default_index

#: Where the picker writes its choice.
CHOICE_PATH = Path(__file__).resolve().parents[3] / "demo" / "demo_moments.json"

#: The two duels, in the order the demo shows them. Each names the pair of systems and
#: a one-line framing; the seed and the shot are supplied by the picker's choice file.
DUELS: dict[str, dict[str, str]] = {
    "tuned": {
        "title": "Fine-tuned 3B",
        "subtitle": "single agent vs team",
        "single": "3B + LoRA (SA)",
        "team": "3B + LoRA (MA)",
    },
    "tool": {
        "title": "32B with the shot-test tool",
        "subtitle": "single agent vs team",
        "single": "32B + shot-test tool (SA)",
        "team": "32B + shot-test tool (MA)",
    },
}


#: Stat's objective, copied from :class:`cuemind.policies.search_bot.SearchWeights`.
#: Reproduced here because importing that module pulls in the physics engine and this
#: one must not; ``tests/unit/test_demo_moments.py`` checks the two agree candidate by
#: candidate, and that this scoring reproduces Stat's real logged decisions.
STAT_WEIGHTS = {"next": 0.5, "scratch": 1.5, "foul": 1.0, "threat": 0.6}


def stat_value(candidate: dict[str, Any]) -> float:
    """What Stat, the simulation-based reference player, thinks a shot is worth.

    Stat sees the same menu as everyone else and ranks it by expected value under a
    hand-written objective (D-011). Showing its ranking beside each system's answer
    turns "the model chose this" into "the model chose this, and the reference player
    would have chosen that".
    """
    w = STAT_WEIGHTS
    r = candidate.get("rollouts")
    if r is not None:
        return (r["p_pot"] * (1 + w["next"] * r["next_ease"])
                - w["scratch"] * r["p_scratch"]
                - w["foul"] * (r["p_foul"] - r["p_scratch"])
                - w["threat"] * (1 - r["p_keep_turn"]) * r["opp_threat"])
    p = candidate.get("preview")
    if p is not None:
        nxt = min(p["next_viable_pots"], 5) / 5
        return ((1 + w["next"] * nxt if p["pots_called"] else 0.0)
                - (w["scratch"] if p["scratch"] else 0.0)
                - (w["foul"] if (p["foul"] and not p["scratch"]) else 0.0))
    return candidate["geometry"]["ease"] if candidate["shot_type"] == "pot" else 0.0


def stat_ranking(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The menu in Stat's preferred order, best first (ties broken by id, as Stat does)."""
    return sorted(candidates, key=lambda c: (-stat_value(c), c["shot_id"]))


class MomentError(RuntimeError):
    """A curated moment no longer matches the archived logs."""


@dataclass(frozen=True, slots=True)
class Nomination:
    """One specialist's suggestion: a menu id and the reason it gave."""

    shot_id: str
    reason: str


@dataclass(frozen=True, slots=True)
class ToolTest:
    """One shot the agent actually played in the simulator before choosing."""

    shot_id: str
    label: str
    potted: bool
    keep_turn: bool
    value: float
    cue_end: str
    chosen: bool = False


#: Which rack numbers belong to each group. Spelled out here rather than imported from
#: :mod:`cuemind.sim.state`, which needs the physics engine; this module must not.
GROUP_BALLS = {"solids": {str(n) for n in range(1, 8)},
               "stripes": {str(n) for n in range(9, 16)}}


@dataclass(frozen=True, slots=True)
class Side:
    """Everything one system did at the moment, and how its game ended."""

    spec: SystemSpec
    decision: Shot
    game: tuple[Shot, ...]
    won: bool

    @property
    def is_team(self) -> bool:
        return self.spec.family == "ma"

    @property
    def who(self) -> str:
        return "Team of agents" if self.is_team else "Single agent"

    @property
    def seat(self) -> str:
        """Which chair this system played from, ``"P1"`` or ``"P2"``."""
        return str(self.decision.raw["seat"])

    @property
    def group(self) -> str:
        """``"solids"``, ``"stripes"`` or ``"open"`` - what this side has to pot."""
        return str(self.decision.raw["state"]["groups"][self.seat])

    @property
    def stat_rank(self) -> int:
        """Where this side's choice sits in Stat's ranking of the same menu, 1 = best."""
        order = stat_ranking(self.decision.candidates)
        for i, c in enumerate(order, start=1):
            if c["shot_id"] == self.picked_id:
                return i
        raise MomentError(f"{self.spec.label}: its choice is not in its own menu")

    @property
    def agrees_with_stat(self) -> bool:
        return self.stat_rank == 1

    @property
    def picked_id(self) -> str:
        return str(self.decision.raw["decision"]["shot_id"])

    @property
    def picked(self) -> dict[str, Any]:
        for c in self.decision.candidates:
            if c["shot_id"] == self.picked_id:
                return c
        raise MomentError(f"{self.spec.label}: chose {self.picked_id}, not in its own menu")

    @property
    def label(self) -> str:
        """The chosen stroke in words, independent of the id it was labelled with."""
        return shot_label(shot_key(self.picked))

    @property
    def rationale(self) -> str:
        return str(self.decision.raw["decision"].get("rationale") or "")

    @property
    def stroke(self) -> dict[str, float]:
        """The stroke as executed, for replay."""
        return dict(self.decision.raw["executed"])

    @property
    def trace(self) -> dict[str, Any]:
        return self.decision.raw.get("trace") or {}

    @property
    def shortlists(self) -> dict[str, tuple[Nomination, ...]]:
        """Each specialist's three nominations (team only; empty for a single agent)."""
        out: dict[str, tuple[Nomination, ...]] = {}
        raw = self.trace.get("shortlists") or {}
        for role, picks in raw.items():
            out[role] = tuple(Nomination(str(p["shot_id"]), str(p.get("reason") or ""))
                              for p in picks)
        return out

    @property
    def followed(self) -> tuple[str, ...]:
        """Which specialists the coordinator says it followed."""
        return tuple(self.trace.get("followed") or ())

    @property
    def unanimous(self) -> bool:
        return bool(self.trace.get("unanimous"))

    @property
    def tests(self) -> tuple[ToolTest, ...]:
        """Shots this side actually played in the simulator before choosing."""
        by_id = {c["shot_id"]: c for c in self.decision.candidates}
        out = []
        for t in self.trace.get("tests") or ():
            sid = str(t["shot_id"])
            cand = by_id.get(sid)
            out.append(ToolTest(
                shot_id=sid,
                label=shot_label(shot_key(cand)) if cand else sid,
                potted=bool(t.get("potted")),
                keep_turn=bool(t.get("keep_turn")),
                value=float(t.get("value") or 0.0),
                cue_end=str(t.get("cue_end") or ""),
                chosen=(sid == self.picked_id),
            ))
        return tuple(out)

    @property
    def calls(self) -> int:
        return int((self.decision.raw.get("usage") or {}).get("calls") or 0)

    @property
    def latency_s(self) -> float:
        return float((self.decision.raw.get("usage") or {}).get("latency_s") or 0.0)

    @property
    def endgame(self) -> tuple[Shot, ...]:
        """Every shot from the decision onward, this side's and the opponent's."""
        return tuple(s for s in self.game if s.index >= self.decision.index)

    @property
    def result_text(self) -> str:
        return "WON" if self.won else "LOST"


@dataclass(frozen=True, slots=True)
class Moment:
    """One duel: a shared position, two answers, two endings."""

    key: str
    title: str
    subtitle: str
    seed: int
    order: SeatOrder
    shot_index: int
    single: Side
    team: Side
    menu: tuple[dict[str, Any], ...] = field(repr=False, default=())

    @property
    def state(self) -> dict[str, Any]:
        """The position both sides faced (they agree, so either log will do)."""
        return self.single.decision.raw["state"]

    @property
    def stat_choice(self) -> dict[str, Any]:
        """The shot Stat would have played from this very menu."""
        return stat_ranking(list(self.menu))[0]

    @property
    def stat_label(self) -> str:
        return shot_label(shot_key(self.stat_choice))

    @property
    def group(self) -> str:
        """The group both sides play. They share a seat, so they share a group."""
        return self.single.group

    @property
    def opponent_group(self) -> str:
        groups = self.state["groups"]
        other = "P1" if self.single.seat == "P2" else "P2"
        return str(groups[other])

    def balls_left(self, group: str) -> list[str]:
        """The balls that group still has to pot, before the 8, lowest first."""
        on_table = set(self.state.get("balls") or {})
        if group == "open":
            return sorted(on_table - {"8"}, key=int)
        return sorted(on_table & GROUP_BALLS[group], key=int)

    @property
    def same_ball(self) -> bool:
        a, b = shot_key(self.single.picked), shot_key(self.team.picked)
        return a[1] == b[1] and a[2] == b[2]

    @property
    def difference(self) -> str:
        """The shortest honest description of how the two answers differ."""
        a, b = shot_key(self.single.picked), shot_key(self.team.picked)
        if not self.same_ball:
            return "a different ball, into a different pocket"
        parts = []
        if a[3] != b[3]:
            parts.append(f"{a[3]} against {b[3]}")
        if a[4] != b[4]:
            parts.append(f"{a[4]} against {b[4]}")
        return " and ".join(parts) or "the same stroke"

    @property
    def uses_tool(self) -> bool:
        return bool(self.single.tests or self.team.tests)

    def sides(self) -> tuple[Side, Side]:
        return self.single, self.team


def _game_for(spec: SystemSpec, seed: int, order: SeatOrder,
              index: RawLogIndex) -> tuple[Shot, ...]:
    return tuple(index.read(spec.log_name(seed, system_breaks=(order == "system"))))


def _won(game: tuple[Shot, ...]) -> bool:
    """True when the system's own seat is the winner recorded on the final shot."""
    last = game[-1].raw["outcome"]
    winner = last.get("winner")
    if winner is None:
        raise MomentError("the last shot of the game records no winner")
    seat = next(s.raw["seat"] for s in game if s.raw.get("system") not in (None, "Stat"))
    return winner == seat


def build_moment(key: str, seed: int, order: SeatOrder, shot_index: int,
                 index: RawLogIndex | None = None) -> Moment:
    """Load one duel and check every claim the demo makes about it."""
    duel = DUELS[key]
    idx = index or default_index()
    single_spec, team_spec = ladder_for([duel["single"], duel["team"]])
    sides = []
    for spec in (single_spec, team_spec):
        game = _game_for(spec, seed, order, idx)
        hits = [s for s in game if s.index == shot_index]
        if not hits:
            raise MomentError(f"{spec.label}: no shot {shot_index} in seed {seed}")
        sides.append(Side(spec=spec, decision=hits[0], game=game, won=_won(game)))
    single, team = sides

    if single.decision.state_hash != team.decision.state_hash:
        raise MomentError(
            f"{key}: the two sides are not at the same position at shot {shot_index}")
    ks = {c["shot_id"]: shot_key(c) for c in single.decision.candidates}
    kt = {c["shot_id"]: shot_key(c) for c in team.decision.candidates}
    if set(ks.values()) != set(kt.values()):
        raise MomentError(f"{key}: the two sides were offered different strokes")
    if shot_key(single.picked) == shot_key(team.picked):
        raise MomentError(f"{key}: both sides chose the same stroke - nothing to show")
    if not single.won or team.won:
        raise MomentError(
            f"{key}: expected the single agent to win and the team to lose "
            f"(single won={single.won}, team won={team.won})")

    return Moment(key=key, title=duel["title"], subtitle=duel["subtitle"], seed=seed,
                  order=order, shot_index=shot_index, single=single, team=team,
                  menu=tuple(single.decision.candidates))


def choices(path: Path | None = None) -> dict[str, dict[str, Any]]:
    """The picker's committed choice of seed and shot for each duel."""
    p = path or CHOICE_PATH
    if not p.exists():
        raise MomentError(f"no moment choice at {p}; run experiments/pick_demo_moment.py --write")
    return json.loads(p.read_text())["moments"]


@lru_cache(maxsize=4)
def load_moment(key: str) -> Moment:
    """The committed moment for one duel, checked against the logs."""
    c = choices()[key]
    return build_moment(key, int(c["seed"]), c["order"], int(c["shot_index"]))


def load_all() -> tuple[Moment, ...]:
    """Both duels, in demo order."""
    return tuple(load_moment(k) for k in DUELS)
