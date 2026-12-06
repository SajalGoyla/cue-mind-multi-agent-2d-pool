"""Line one seed's games up across every system and find where their judgement differs.

Because a seed fixes the rack, the break and the simulator's random streams, every
system starts from the same table and faces the same opponent. They therefore share a
prefix of the game until the first time one of them chooses differently - and at that
first decision all of them are looking at an identical position and an identical set of
legal shots. That position is the demo's centrepiece: one table, one menu, many answers.

Two subtleties this module is careful about, because getting either wrong would make the
comparison a lie:

*Menu ids are not comparable.* The menu is shuffled before every decision so that list
order carries no information (D-019), which means ``S13`` labels a different stroke for
different systems. Everything here is therefore keyed on the *physical shot* - ball,
pocket, speed and spin - and ids are shown only as each system's own local label.

*Information regimes differ by design.* The no-forecast systems were shown the same
strokes with the simulator's numbers removed, and Rule is offered a geometric menu of
its own. :class:`MenuAgreement` reports exactly which systems were offered the same
strokes, so the screen can say so rather than assume it.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from cuemind.demo.ladder import LADDER, SystemSpec
from cuemind.demo.logs import RawLogError, RawLogIndex, SeatOrder, Shot

try:  # The demo reads archived logs and must not need the simulator installed.
    from cuemind.sim.state import POCKET_LABEL
except ImportError:  # pragma: no cover - exercised only without pooltool
    POCKET_LABEL = {
        "lb": "bottom-left corner", "rb": "bottom-right corner",
        "lc": "left side", "rc": "right side",
        "lt": "top-left corner", "rt": "top-right corner",
    }

#: A shot as a physical act, independent of the id it happened to be labelled with:
#: ``(shot_type, target_ball, pocket, power_label, spin_label)``.
ShotKey = tuple[str, str, str | None, str, str]

#: How much the player was told about each option.
INFO_FORECASTS = "forecasts"
INFO_HIDDEN = "hidden"
INFO_HINTS = "hints"


def shot_key(candidate: dict[str, Any]) -> ShotKey:
    """The physical stroke a menu entry describes, independent of its ``shot_id``."""
    return (
        str(candidate.get("shot_type", "")),
        str(candidate.get("target_ball", "")),
        candidate.get("pocket"),
        str(candidate.get("power_label", "")),
        str(candidate.get("spin_label", "")),
    )


def shot_label(key: ShotKey) -> str:
    """A short human name for a stroke, e.g. ``13 into the left side, firm + draw``."""
    kind, ball, pocket, power, spin = key
    stroke = f"{power} + {spin}"
    if kind == "safety":
        return f"safety off {ball}, {stroke}"
    return f"{ball} into the {POCKET_LABEL.get(pocket or '', pocket or 'a pocket')}, {stroke}"


def info_regime(shot: Shot) -> str:
    """What this system was told about the options: forecasts, hidden numbers, or hints."""
    return str((shot.raw.get("prep") or {}).get("info") or INFO_HIDDEN)


@dataclass(frozen=True, slots=True)
class Pick:
    """What one system chose on a shared position, and the evidence behind it."""

    spec: SystemSpec
    shot: Shot

    @property
    def shot_id(self) -> str:
        """This system's own local label for its choice - not comparable across systems."""
        return self.shot.shot_id or "-"

    @property
    def candidate(self) -> dict[str, Any]:
        """The menu entry this system chose, from its own copy of the menu."""
        return next((c for c in self.shot.candidates if c.get("shot_id") == self.shot_id), {})

    @property
    def key(self) -> ShotKey:
        """The physical stroke chosen. This is what comparisons are keyed on."""
        return shot_key(self.candidate)

    @property
    def label(self) -> str:
        return shot_label(self.key)

    @property
    def info(self) -> str:
        return info_regime(self.shot)

    @property
    def rationale(self) -> str:
        """The player's own words, verbatim from the log."""
        return self.shot.rationale

    @property
    def tests(self) -> list[dict[str, Any]]:
        """Shot-test tool results, best value first. Empty unless the tool was used."""
        return sorted(self.shot.trace.get("tests") or [],
                      key=lambda t: -float(t.get("value", 0.0)))

    @property
    def shortlists(self) -> dict[str, list[dict[str, Any]]]:
        """Specialist nominations. Empty unless this system is a team."""
        return self.shot.trace.get("shortlists") or {}

    @property
    def unanimous(self) -> bool:
        """True when the specialists agreed and the coordinator was skipped."""
        return bool(self.shot.trace.get("unanimous"))

    @property
    def calls(self) -> float:
        return float(self.shot.usage.get("calls", 0) or 0)

    @property
    def latency_s(self) -> float:
        return float(self.shot.usage.get("latency_s", 0.0) or 0.0)

    @property
    def outcome_text(self) -> str:
        return self.shot.outcome_text()


@dataclass(frozen=True, slots=True)
class MenuAgreement:
    """Whether the systems at a position were really offered the same strokes."""

    regimes: dict[str, tuple[str, ...]]
    """Information regime -> the systems in it."""

    stroke_sets: int
    """How many distinct sets of physical strokes were offered."""

    identical_strokes: tuple[str, ...]
    """Systems offered exactly the same strokes as the forecast menu."""

    different_menu: tuple[str, ...]
    """Systems offered a different menu by design (Rule's geometric menu)."""

    @property
    def holds(self) -> bool:
        """True when every system at this position was offered the same strokes."""
        return not self.different_menu


@dataclass(frozen=True, slots=True)
class SharedPoint:
    """A position that several systems faced, with what each of them did about it."""

    shot_index: int
    state_hash: str
    state: dict[str, Any] = field(repr=False)
    menu: list[dict[str, Any]] = field(repr=False)
    """The menu as the forecast-regime systems saw it, numbers included."""
    picks: tuple[Pick, ...] = ()
    agreement: MenuAgreement | None = None

    @property
    def distinct_keys(self) -> list[ShotKey]:
        """The genuinely different strokes played here, most popular first."""
        counts: dict[ShotKey, int] = defaultdict(int)
        for p in self.picks:
            counts[p.key] += 1
        return [k for k, _ in sorted(counts.items(), key=lambda kv: (-kv[1], shot_label(kv[0])))]

    @property
    def is_split(self) -> bool:
        return len(self.distinct_keys) > 1

    @property
    def same_ball(self) -> bool:
        """True when every system chose the same object ball and pocket.

        When this holds, the whole ladder is visible in speed and spin alone - the
        report's error analysis in one picture.
        """
        targets = {(k[0], k[1], k[2]) for k in self.distinct_keys}
        return len(targets) == 1

    def by_key(self) -> dict[ShotKey, list[Pick]]:
        """Picks grouped by the stroke they chose, in ``distinct_keys`` order."""
        groups: dict[ShotKey, list[Pick]] = {k: [] for k in self.distinct_keys}
        for p in self.picks:
            groups[p.key].append(p)
        return groups

    def menu_entry(self, key: ShotKey) -> dict[str, Any] | None:
        """The forecast menu's entry for a stroke, so its numbers can be shown."""
        return next((c for c in self.menu if shot_key(c) == key), None)

    def pick_for(self, label: str) -> Pick | None:
        return next((p for p in self.picks if p.spec.label == label), None)


@dataclass(frozen=True, slots=True)
class SystemGame:
    """One system's whole game on this seed."""

    spec: SystemSpec
    shots: tuple[Shot, ...] = field(repr=False)
    seat: str = "P1"

    @property
    def own_shots(self) -> tuple[Shot, ...]:
        """This system's own decisions: not the opponent's, and not the break."""
        return tuple(s for s in self.shots if s.is_decision and s.seat == self.seat)

    @property
    def won(self) -> bool | None:
        """True if this system won, False if it lost, None if the game never finished."""
        for shot in reversed(self.shots):
            if shot.outcome.get("game_over"):
                return shot.outcome.get("winner") == self.seat
        return None

    @property
    def result(self) -> str:
        return {True: "win", False: "loss", None: "unfinished"}[self.won]

    @property
    def n_shots(self) -> int:
        return len(self.shots)

    @property
    def calls(self) -> float:
        """Model calls spent across the game."""
        return sum(float(s.usage.get("calls", 0) or 0) for s in self.own_shots)

    @property
    def latency_s(self) -> float:
        return sum(float(s.usage.get("latency_s", 0.0) or 0.0) for s in self.own_shots)

    @property
    def fouls(self) -> int:
        return sum(1 for s in self.shots if s.seat == self.seat and s.outcome.get("foul"))

    @property
    def potted(self) -> int:
        return sum(len(s.outcome.get("potted") or {})
                   for s in self.shots if s.seat == self.seat)


@dataclass(frozen=True, slots=True)
class SeedComparison:
    """Every system's game on one seed, plus the positions where they can be compared."""

    seed: int
    order: SeatOrder
    games: tuple[SystemGame, ...]
    shared_points: tuple[SharedPoint, ...]
    missing: tuple[str, ...] = ()

    @property
    def first_decision(self) -> SharedPoint | None:
        """The first position every system faced - the controlled comparison."""
        return self.shared_points[0] if self.shared_points else None

    @property
    def splits(self) -> tuple[SharedPoint, ...]:
        """Shared positions where the systems disagreed."""
        return tuple(p for p in self.shared_points if p.is_split)

    @property
    def winners(self) -> tuple[SystemGame, ...]:
        return tuple(g for g in self.games if g.won)

    def game_for(self, label: str) -> SystemGame | None:
        return next((g for g in self.games if g.spec.label == label), None)

    def summary_rows(self) -> list[dict[str, Any]]:
        """One row per system: first choice, result, length, cost. Ready for a table."""
        first = self.first_decision
        rows = []
        for g in self.games:
            pick = first.pick_for(g.spec.label) if first else None
            rows.append({
                "System": g.spec.label,
                "First choice": pick.label if pick else "-",
                "Result": g.result,
                "Shots": g.n_shots,
                "Potted": g.potted,
                "Fouls": g.fouls,
                "Model calls": round(g.calls, 1),
            })
        return rows


def compare_seed(
    seed: int,
    index: RawLogIndex,
    systems: tuple[SystemSpec, ...] = LADDER,
    order: SeatOrder = "system",
    min_systems: int = 2,
) -> SeedComparison:
    """Load every system's game on ``seed`` and find the positions they share.

    Args:
        seed: the seed to replay. Seeds 9000-9029 have all fourteen systems.
        index: an open archive index.
        systems: which systems to compare, in ladder order.
        order: ``"system"`` if the system breaks, ``"stat"`` if the reference does.
        min_systems: a position counts as shared once this many systems faced it.

    Returns:
        A :class:`SeedComparison`. Systems with no archived game for this seed are
        listed in ``missing`` rather than raising, so the demo degrades gracefully.
    """
    games: list[SystemGame] = []
    missing: list[str] = []
    for spec in systems:
        member = spec.log_name(seed, system_breaks=order == "system")
        try:
            shots = index.read(member)
        except RawLogError:
            missing.append(spec.label)
            continue
        if not shots:
            missing.append(spec.label)
            continue
        games.append(SystemGame(spec, tuple(shots), _seat_of(shots)))

    return SeedComparison(
        seed=seed,
        order=order,
        games=tuple(games),
        shared_points=_shared_points(games, min_systems),
        missing=tuple(missing),
    )


def _seat_of(shots: list[Shot]) -> str:
    """Which seat the system under test occupies; the other seat is the reference player."""
    for s in shots:
        if s.is_decision and s.system != "Stat":
            return s.seat
    return "P1"


def _agreement(entries: list[tuple[SystemSpec, Shot]]) -> MenuAgreement:
    """Report which of these systems were offered the same physical strokes."""
    regimes: dict[str, list[str]] = defaultdict(list)
    strokes: dict[str, frozenset[ShotKey]] = {}
    for spec, shot in entries:
        regimes[info_regime(shot)].append(spec.label)
        strokes[spec.label] = frozenset(shot_key(c) for c in shot.candidates)

    reference = next(
        (strokes[label] for label in regimes.get(INFO_FORECASTS, []) if label in strokes),
        next(iter(strokes.values()), frozenset()),
    )
    identical = tuple(label for label, s in strokes.items() if s == reference)
    different = tuple(label for label, s in strokes.items() if s != reference)
    return MenuAgreement(
        regimes={k: tuple(v) for k, v in regimes.items()},
        stroke_sets=len(set(strokes.values())),
        identical_strokes=identical,
        different_menu=different,
    )


def _shared_points(games: list[SystemGame], min_systems: int) -> tuple[SharedPoint, ...]:
    """Group every system's own decisions by position hash; keep the shared ones."""
    buckets: dict[str, list[tuple[SystemSpec, Shot]]] = defaultdict(list)
    for g in games:
        seen: set[str] = set()
        for shot in g.own_shots:
            # One entry per system per position, in case a game revisits a layout.
            if shot.state_hash in seen:
                continue
            seen.add(shot.state_hash)
            buckets[shot.state_hash].append((g.spec, shot))

    points: list[SharedPoint] = []
    for state_hash, entries in buckets.items():
        if len(entries) < min_systems:
            continue
        entries.sort(key=lambda e: (e[0].rung, e[0].label))
        head = entries[0][1]
        # Show the menu as the forecast systems saw it, so its numbers are available.
        with_numbers = next((s for _, s in entries if info_regime(s) == INFO_FORECASTS), head)
        points.append(SharedPoint(
            shot_index=head.index,
            state_hash=state_hash,
            state=head.state,
            menu=with_numbers.candidates,
            picks=tuple(Pick(spec, shot) for spec, shot in entries),
            agreement=_agreement(entries),
        ))
    points.sort(key=lambda p: (p.shot_index, -len(p.picks)))
    return tuple(points)
