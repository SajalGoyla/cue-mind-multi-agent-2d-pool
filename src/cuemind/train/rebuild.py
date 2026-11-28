"""Rebuild decision contexts (and so the exact LLM prompts) from raw game logs.

The runner logs, for every decision, the state after ball-in-hand placement, the full menu and
the shot's outcome; the history shown to the LLM is the last HISTORY_LEN decisions of the same
game (cuemind.game.runner). Rebuilding from these records gives the same DecisionContext the
policies saw, which tests/unit/test_train_data.py checks against the prompts SA and MA logged.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

from cuemind.candidates.model import Candidate
from cuemind.game.runner import HISTORY_LEN
from cuemind.policies.base import DecisionContext
from cuemind.sim.state import TableState


@dataclass
class LoggedDecision:
    record: dict
    ctx: DecisionContext

    @property
    def key(self) -> tuple[str, str]:
        return (self.record["state_hash"], self.record["candidates_hash"])


def result_text(outcome: dict) -> str:
    """Same wording as the runner's history entries."""
    if outcome.get("foul"):
        return "foul: " + outcome["foul"]
    potted = outcome.get("potted") or []
    return "potted " + ",".join(potted) if potted else "nothing potted"


def decisions(records: Iterable[dict]) -> Iterator[LoggedDecision]:
    """Decision contexts of one game's records, in shot order."""
    history: list[dict] = []
    for r in sorted(records, key=lambda r: r["shot_index"]):
        if r.get("kind") != "decision":
            continue
        ctx = DecisionContext(state=TableState.model_validate(r["state"]),
                              candidates=[Candidate.model_validate(c) for c in r["candidates"]],
                              history=history[-HISTORY_LEN:],
                              game_id=r.get("game_id", ""),
                              ball_in_hand=bool(r.get("ball_in_hand")),
                              request_tag=f"{r.get('game_id', '')}:{r['shot_index']}")
        yield LoggedDecision(r, ctx)
        history.append({"seat": r["seat"], "shot_id": r["decision"]["shot_id"],
                        "intent": r["decision"]["intent"], "result": result_text(r["outcome"])})


def read_game(lines: Iterable[str]) -> list[dict]:
    return [json.loads(line) for line in lines if line.strip()]
