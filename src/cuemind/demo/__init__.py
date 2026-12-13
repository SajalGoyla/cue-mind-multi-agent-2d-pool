"""Demo support: replay one seed through every system in the study, side by side.

The study's headline runs all share the same seeds, the same deterministic break and
the same simulator random streams (D-016, common random numbers). That makes a single
seed a controlled experiment in miniature: every system below meets an identical table
and an identical opponent, so any difference in the game is a difference in judgement.

This package reads the per-shot traces archived in ``results/raw_logs_*.zip`` and
aligns them, so the demo needs no model, no GPU and no network.

Public API:

    from cuemind.demo import LADDER, RawLogIndex, compare_seed

    index = RawLogIndex()
    cmp = compare_seed(9002, index)
    cmp.shared_points[0].picks      # what every system chose on the same position
"""

from __future__ import annotations

from cuemind.demo.compare import (
    MenuAgreement,
    Pick,
    SeedComparison,
    SharedPoint,
    ShotKey,
    SystemGame,
    compare_seed,
    shot_key,
    shot_label,
)
from cuemind.demo.ladder import LADDER, SystemSpec, ladder_for
from cuemind.demo.logs import RawLogIndex, SeatOrder, Shot

__all__ = [
    "LADDER",
    "MenuAgreement",
    "Pick",
    "RawLogIndex",
    "SeatOrder",
    "SeedComparison",
    "SharedPoint",
    "Shot",
    "ShotKey",
    "SystemGame",
    "SystemSpec",
    "compare_seed",
    "ladder_for",
    "shot_key",
    "shot_label",
]
