"""Read archived per-shot traces straight out of ``results/raw_logs_*.zip``.

The study logged every decision it ever made: the table state, the whole shot menu
with its forecasts, the chosen shot and its rationale, the team's specialist
nominations, the shot-test tool's results, token usage and the outcome. Those traces
are ~600 MB unpacked, so the repository ships them as eight zip archives and this
module reads members out of them in place - nothing is ever extracted to disk.

Reading is lazy and cached: building the index touches only the archives' central
directories (a few milliseconds), and a game is parsed the first time it is asked for.
"""

from __future__ import annotations

import json
import zipfile
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

#: Which side breaks. The break is a shared, seeded, non-LLM procedure either way.
SeatOrder = Literal["system", "stat"]

_REPO_ROOT = Path(__file__).resolve().parents[3]
_ARCHIVE_GLOB = "raw_logs_*.zip"


class RawLogError(RuntimeError):
    """A game was asked for that the archives do not contain."""


@dataclass(frozen=True, slots=True)
class Shot:
    """One logged shot: the break, or a decision by one of the two players."""

    raw: dict[str, Any] = field(repr=False)

    @property
    def index(self) -> int:
        """Position in the game, 0 for the break."""
        return int(self.raw["shot_index"])

    @property
    def system(self) -> str:
        """Name of the player that took this shot, e.g. ``SA-test`` or ``Stat``."""
        return str(self.raw["system"])

    @property
    def seat(self) -> str:
        """``P1`` or ``P2``."""
        return str(self.raw["seat"])

    @property
    def is_decision(self) -> bool:
        """False for the break, which no player chooses."""
        return self.raw.get("kind") == "decision"

    @property
    def state_hash(self) -> str:
        """Hash of the table state this shot was played from.

        Two systems that show the same hash faced exactly the same position, which is
        what makes a side-by-side comparison of their choices meaningful.
        """
        return str(self.raw["state_hash"])

    @property
    def state(self) -> dict[str, Any]:
        """Ball positions this shot was played from."""
        return self.raw["state"]

    @property
    def candidates(self) -> list[dict[str, Any]]:
        """The shot menu offered, identical for every player on a shared position."""
        return self.raw.get("candidates") or []

    @property
    def shot_id(self) -> str | None:
        """Menu id of the chosen shot, or None for the break."""
        d = self.raw.get("decision")
        return str(d["shot_id"]) if d else None

    @property
    def rationale(self) -> str:
        """The player's own words, verbatim from the log."""
        return str((self.raw.get("decision") or {}).get("rationale") or "")

    @property
    def trace(self) -> dict[str, Any]:
        """Extra per-system evidence: specialist shortlists, tool tests, EV table."""
        return self.raw.get("trace") or {}

    @property
    def usage(self) -> dict[str, Any]:
        """Model calls, tokens and latency for this decision (empty for no-LLM players)."""
        return self.raw.get("usage") or {}

    @property
    def outcome(self) -> dict[str, Any]:
        """What actually happened when the stroke was played."""
        return self.raw["outcome"]

    @property
    def fallback(self) -> bool:
        """True when the answer could not be parsed and the fallback rule chose."""
        return bool(self.raw.get("fallback"))

    def outcome_text(self) -> str:
        """One short line describing the result, for captions."""
        o = self.outcome
        if o.get("foul"):
            return f"foul: {o['foul']}"
        potted = o.get("potted") or {}
        if potted:
            return "potted " + ", ".join(sorted(potted, key=_ball_sort))
        return "nothing potted"


def _ball_sort(ball: str) -> tuple[int, str]:
    return (int(ball), "") if ball.isdigit() else (99, ball)


class RawLogIndex:
    """Lookup from a game's archive member name to the archive that holds it.

    Args:
        results_dir: directory holding ``raw_logs_*.zip``. Defaults to the
            repository's ``results/``.

    Raises:
        RawLogError: if the directory holds no archives at all.
    """

    def __init__(self, results_dir: Path | None = None) -> None:
        self.results_dir = Path(results_dir) if results_dir else _REPO_ROOT / "results"
        self._members: dict[str, Path] = {}
        self._open: dict[Path, zipfile.ZipFile] = {}
        self._build()

    def _build(self) -> None:
        archives = sorted(self.results_dir.glob(_ARCHIVE_GLOB))
        if not archives:
            raise RawLogError(
                f"no {_ARCHIVE_GLOB} archives in {self.results_dir}. "
                "The demo replays archived games; see demo/README.md."
            )
        for path in archives:
            try:
                with zipfile.ZipFile(path) as zf:
                    for name in zf.namelist():
                        if name.endswith(".jsonl"):
                            self._members.setdefault(name, path)
            except zipfile.BadZipFile as exc:  # pragma: no cover - corrupt download
                raise RawLogError(f"{path.name} is not a readable zip archive") from exc

    def __contains__(self, member: str) -> bool:
        return member in self._members

    def __len__(self) -> int:
        return len(self._members)

    @property
    def members(self) -> dict[str, Path]:
        """Every archived game log, mapped to the archive holding it."""
        return dict(self._members)

    def seeds_for(self, run: str, who: str, order: SeatOrder = "system") -> list[int]:
        """Seeds this run has a logged game for, sorted."""
        matchup = f"{who}_vs_stat" if order == "system" else f"stat_vs_{who}"
        prefix = f"results/{run}/raw/{run}_{matchup}_none_s"
        out = []
        for name in self._members:
            if name.startswith(prefix) and name.endswith(".jsonl"):
                out.append(int(name[len(prefix):-len(".jsonl")]))
        return sorted(out)

    def read(self, member: str) -> list[Shot]:
        """Parse one archived game log into shots, in play order.

        Raises:
            RawLogError: if the archives do not hold ``member``.
        """
        archive = self._members.get(member)
        if archive is None:
            raise RawLogError(f"no archived game log named {member}")
        zf = self._open.get(archive)
        if zf is None:
            zf = self._open[archive] = zipfile.ZipFile(archive)
        shots = [
            Shot(json.loads(line))
            for line in zf.read(member).decode("utf-8").splitlines()
            if line.strip()
        ]
        shots.sort(key=lambda s: s.index)
        return shots

    def close(self) -> None:
        """Close any archives opened for reading."""
        for zf in self._open.values():
            zf.close()
        self._open.clear()

    def __enter__(self) -> RawLogIndex:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


@lru_cache(maxsize=1)
def default_index() -> RawLogIndex:
    """A process-wide index, so Streamlit reruns do not rescan the archives."""
    return RawLogIndex()
