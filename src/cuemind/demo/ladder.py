"""The ladder of systems the demo compares, in the order the study built them.

Each rung adds exactly one technique to the rung below it, for both the single agent
(SA) and the team (MA), with everything else held fixed by the fairness contract
(D-019). The two no-LLM players bracket the ladder: ``Rule`` is the floor and
``Test bot`` is the control for the shot-test tool.

``run`` and ``who`` locate a system's archived games: a game log is named
``results/<run>/raw/<run>_<who>_vs_stat_none_s<seed>.jsonl`` when the system breaks,
and ``..._stat_vs_<who>_...`` when the reference player breaks.
"""

from __future__ import annotations

from dataclasses import dataclass

#: Families, used for colour and grouping in the demo UI.
FAMILY_SA = "sa"
FAMILY_MA = "ma"
FAMILY_BOT = "bot"


@dataclass(frozen=True, slots=True)
class SystemSpec:
    """One player in the comparison, and where its archived games live."""

    label: str
    """Human-readable name, as used in the report and the slides."""

    run: str
    """Results directory the games were written to."""

    who: str
    """Seat name inside the game id."""

    family: str
    """``sa``, ``ma`` or ``bot`` - drives colour and grouping."""

    rung: int
    """Position on the ladder; equal rungs are the SA/MA pair of one technique."""

    blurb: str
    """One line explaining what this system has that the rung below does not."""

    @property
    def is_llm(self) -> bool:
        """True for the LLM systems, False for Rule and the test bot."""
        return self.family in (FAMILY_SA, FAMILY_MA)

    def log_name(self, seed: int, system_breaks: bool = True) -> str:
        """Archive member name of this system's game on ``seed``."""
        matchup = f"{self.who}_vs_stat" if system_breaks else f"stat_vs_{self.who}"
        return f"results/{self.run}/raw/{self.run}_{matchup}_none_s{seed}.jsonl"


#: Every system in the headline comparison, floor first, best last.
LADDER: tuple[SystemSpec, ...] = (
    SystemSpec("Rule (geometry only)", "rule_vs_stat", "rule_geo", FAMILY_BOT, 0,
               "No simulation and no LLM: geometry and physics hints only."),
    SystemSpec("3B, no forecasts (SA)", "v2_main", "sa", FAMILY_SA, 1,
               "One 3B agent choosing from the menu with the simulator numbers hidden."),
    SystemSpec("3B, no forecasts (MA)", "v2_main", "ma", FAMILY_MA, 1,
               "The same, split across three specialists and a coordinator."),
    SystemSpec("3B + forecasts (SA)", "ft_v3b_sa_prompted", "sa", FAMILY_SA, 2,
               "Every option now carries the statistics the reference player decides on."),
    SystemSpec("3B + forecasts (MA)", "ft_v3b_ma_prompted", "ma", FAMILY_MA, 2,
               "The team sees the same forecasts as the single agent."),
    SystemSpec("32B + forecasts (SA)", "s32_v3b", "sa", FAMILY_SA, 3,
               "Same prompt, same menu, a ten times larger model."),
    SystemSpec("32B + forecasts (MA)", "s32_v3b", "ma", FAMILY_MA, 3,
               "The larger model in every seat of the team."),
    SystemSpec("3B + LoRA (SA)", "ft_v3b_sa_tuned", "sa", FAMILY_SA, 4,
               "The 3B model fine-tuned to reproduce the reference player's choice."),
    SystemSpec("3B + LoRA (MA)", "ft_v3b_ma_tuned", "ma", FAMILY_MA, 4,
               "One adapter per role; the coordinator trained on real nominations."),
    SystemSpec("3B + shot-test tool (SA)", "shot_test", "sa_test", FAMILY_SA, 5,
               "Six exact simulator tests per decision, then choose from the results."),
    SystemSpec("3B + shot-test tool (MA)", "shot_test", "ma_test", FAMILY_MA, 5,
               "The same test budget, filled from the specialists' nominations."),
    SystemSpec("32B + shot-test tool (SA)", "s32_shot_test", "sa_test", FAMILY_SA, 6,
               "The tool with a model big enough to act on what it returns."),
    SystemSpec("32B + shot-test tool (MA)", "s32_shot_test", "ma_test", FAMILY_MA, 6,
               "The team with the same tool and the same model."),
    SystemSpec("Test bot (tests 6 shots)", "shot_test", "statp_exact6", FAMILY_BOT, 7,
               "No LLM: tests six shots exactly and plays the best. The tool's control."),
)


def ladder_for(labels: list[str] | tuple[str, ...] | None = None) -> tuple[SystemSpec, ...]:
    """Return the ladder, optionally filtered to ``labels`` while keeping ladder order."""
    if labels is None:
        return LADDER
    wanted = set(labels)
    return tuple(s for s in LADDER if s.label in wanted)
