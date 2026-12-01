"""Prompt assembly. Prompt text lives in llm/prompts/*.md (versioned; hash logged per call).

Fairness: the single agent's system prompt contains the union of the three specialists'
strategy knowledge, verbatim (tested in tests/unit/test_llm_agents.py).
"""

from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

from cuemind.candidates.describe import state_summary, where
from cuemind.candidates.model import Candidate
from cuemind.sim.state import TableState

PROMPT_DIR = Path(__file__).parent / "prompts"
PERSPECTIVES = ("offense", "position", "safety")


@lru_cache(maxsize=None)
def _read(name: str) -> str:
    return (PROMPT_DIR / f"{name}.md").read_text(encoding="utf-8").strip()


def knowledge(perspective: str) -> str:
    return _read(f"knowledge_{perspective}")


def all_knowledge() -> str:
    return "\n\n".join(knowledge(p) for p in PERSPECTIVES)


def rules_for(info: str = "geometry") -> str:
    """Rules plus, for v3, the block explaining the extra information in the candidate lines.
    With info="geometry" this is exactly the v2 rules text (prompts-v2 unchanged)."""
    if info == "geometry":
        return _read("rules")
    return _read("rules") + "\n\n" + _read(f"info_{info}")


def system_single(info: str = "geometry", memory: bool = False) -> str:
    rules = rules_for(info) + ("\n\n" + _read("memory/info_memory") if memory else "")
    return "\n\n".join([rules, all_knowledge(), _read("role_single")])


# The safety specialist is presented to the model as the "risk" specialist: a 3B model told it
# is the "safety" specialist nominated safety shots first in ~90 % of dev decisions (D-030).
DISPLAY = {"offense": "offense", "position": "position", "safety": "risk"}
RISK_RULE = ("\n\nAs the risk specialist, judge which shots are least likely to foul, scratch or hand "
             "the opponent an easy shot. A pot with easy or moderate geometry is usually the lowest-risk "
             "shot; nominate a safety first only if every pot on the list has hard geometry.")


def system_specialist(perspective: str, info: str = "geometry") -> str:
    role = _read("role_specialist").replace("{perspective}", DISPLAY[perspective])
    if perspective == "safety":
        role += RISK_RULE
    return "\n\n".join([rules_for(info), knowledge(perspective), role])


def system_coordinator(info: str = "geometry") -> str:
    return "\n\n".join([rules_for(info), all_knowledge(), _read("role_coordinator")])


def prompt_version() -> str:
    """Hash of every prompt file; logged with each decision."""
    h = hashlib.sha256()
    for p in sorted(PROMPT_DIR.glob("*.md")):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:12]


def candidate_table(cands: list[Candidate]) -> str:
    return "\n".join(f"{c.shot_id} | {c.description}" for c in cands)


def history_text(history: list[dict], shooter: str) -> str:
    if not history:
        return "No previous shots in this game (or this is the first decision)."
    lines = []
    for h in history:
        who = "You" if h["seat"] == shooter else "Opponent"
        lines.append(f"- {who}: {h['intent']} ({h['shot_id']}), result: {h['result']}")
    return "\n".join(lines)


def decision_context_text(state: TableState, cands: list[Candidate], history: list[dict],
                          ball_in_hand: bool = False) -> str:
    parts = ["## Position", state_summary(state)]
    if ball_in_hand:
        parts.append("You had ball in hand; the cue ball has already been placed.")
    parts += ["## Recent shots", history_text(history, state.shooter),
              "## Candidate shots", candidate_table(cands)]
    return "\n".join(parts)


def user_single(ctx_text: str) -> str:
    return ctx_text + "\n\nChoose one shot id."


def user_specialist(ctx_text: str, perspective: str) -> str:
    return ctx_text + f"\n\nNominate your 3 best shots from the {DISPLAY[perspective]} perspective."


def user_coordinator(ctx_text: str, shortlists: dict[str, list[dict]],
                     nominated: list[str], descriptions: dict[str, str] | None = None) -> str:
    """The coordinator sees the position, the full candidate table and every specialist's
    ranked nominations, each repeated with its full shot line (a small model otherwise mixes
    up which id is which shot) and the specialist's reason."""
    desc = descriptions or {}
    parts = []
    for name, picks in shortlists.items():
        lines = "\n".join(f"  {i + 1}. {p['shot_id']} ({desc.get(p['shot_id'], '?')}): {p['reason']}"
                          for i, p in enumerate(picks))
        parts.append(f"### {name} specialist\n{lines or '  (no valid nominations)'}")
    return (f"{ctx_text}\n\n## Specialist nominations\n" + "\n".join(parts)
            + f"\n\nChoose one of the nominated shots: {', '.join(nominated)}.")


# --- Game memory (pilot, docs/PLAN_MEMORY_PILOT.md). Prompt files live in prompts/memory/, outside
# the prompt_version hash, so runs without memory keep their logged prompt version.

BRIEFING_HEADER = "## Game briefing from your team's game analyst"


def memory_prompt_version() -> str:
    h = hashlib.sha256()
    for p in sorted((PROMPT_DIR / "memory").glob("*.md")):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:12]


def _trim(text: str, words: int) -> str:
    w = " ".join(text.split()).replace('"', "'").split(" ")
    return " ".join(w[:words]) + (" ..." if len(w) > words else "")


def _result_line(e: dict, who: str, other: str) -> str:
    if e["foul"]:
        res = f"FOUL ({e['foul']}); {other} got ball in hand"
    else:
        if e["kind"] == "break":
            res = "potted " + ", ".join(e["potted"]) if e["potted"] else "nothing potted"
        elif e["called_made"]:
            res = "potted " + ", ".join(e["potted"]) + " (the called ball)"
        elif e["potted"]:
            res = "potted " + ", ".join(e["potted"]) + " but not the called ball"
        else:
            res = "nothing potted"
        res += f"; turn passed to {other}" if e["turn_over"] else f"; {who} shot again"
    cue = f"cue ball stopped at {where(tuple(e['cue_end']))}" if e["cue_end"] else "cue ball pocketed"
    return f"{res}; {cue}"


def game_log_text(log: list[dict], shooter: str) -> str:
    """Every shot of this game so far, from the shooter's point of view."""
    if not log:
        return "No shots yet in this game."
    lines = []
    for e in log:
        mine = e["seat"] == shooter
        who, other = ("you", "the opponent") if mine else ("the opponent", "you")
        line = f"- Turn {e['turn']}, {'you' if mine else 'opponent'}: {e['shot']}"
        if mine and e["kind"] == "decision":
            line += (" Your reason: (none; the fallback rule chose this shot)." if e["fallback"]
                     else f' Your reason: "{_trim(e["reason"], 30)}"')
        lines.append(f"{line} Result: {_result_line(e, who, other)}.")
    return "\n".join(lines)


def memory_context_text(state: TableState, cands: list[Candidate], log: list[dict],
                        ball_in_hand: bool = False) -> str:
    """Like decision_context_text, with the whole game so far instead of the last 3 shots."""
    parts = ["## Position", state_summary(state)]
    if ball_in_hand:
        parts.append("You had ball in hand; the cue ball has already been placed.")
    parts += ["## This game so far", game_log_text(log, state.shooter),
              "## Candidate shots", candidate_table(cands)]
    return "\n".join(parts)


def system_analyst(info: str = "geometry") -> str:
    rules = rules_for(info) + "\n\n" + _read("memory/info_memory")
    return "\n\n".join([rules, all_knowledge(), _read("memory/role_analyst")])


def user_analyst(state: TableState, log: list[dict], ball_in_hand: bool = False) -> str:
    parts = ["## Position", state_summary(state)]
    if ball_in_hand:
        parts.append("We had ball in hand; the cue ball has already been placed.")
    parts += ["## This game so far", game_log_text(log, state.shooter)]
    return "\n".join(parts) + "\n\nBrief your teammates for this turn."


def with_briefing(ctx_text: str, briefing: str) -> str:
    return f"{ctx_text}\n{BRIEFING_HEADER}\n{briefing}"


# --- Shot-test tool (docs/PLAN_SHOT_TEST.md). Prompt files live in prompts/tools/, outside the
# prompt_version hash, so runs without the tool keep their logged prompt version.

def tools_prompt_version() -> str:
    h = hashlib.sha256()
    for p in sorted((PROMPT_DIR / "tools").glob("*.md")):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:12]


def _rules_tests(info: str) -> str:
    return rules_for(info) + "\n\n" + _read("tools/info_tests")


def system_single_shortlist(info: str, k: int) -> str:
    return "\n\n".join([_rules_tests(info), all_knowledge(),
                        _read("tools/role_single_shortlist").replace("{k}", str(k))])


def system_single_final(info: str) -> str:
    return "\n\n".join([_rules_tests(info), all_knowledge(), _read("tools/role_single_final")])


def system_specialist_tests(perspective: str, info: str) -> str:
    """Specialists are told about the tests (their picks get tested); otherwise as in MA."""
    role = _read("role_specialist").replace("{perspective}", DISPLAY[perspective])
    if perspective == "safety":
        role += RISK_RULE
    return "\n\n".join([_rules_tests(info), knowledge(perspective), role])


def system_coordinator_tests(info: str) -> str:
    return "\n\n".join([_rules_tests(info), all_knowledge(), _read("role_coordinator"),
                        _read("tools/role_coordinator_tests")])


def user_single_shortlist(ctx_text: str, k: int) -> str:
    return ctx_text + f"\n\nShortlist your {k} best shots to test, best first."


def tests_block(lines: list[str]) -> str:
    return "## Shot tests (each shot played once on the testing table)\n" + "\n".join(lines)


def user_single_final(ctx_text: str, lines: list[str], tested: list[str]) -> str:
    return f"{ctx_text}\n\n{tests_block(lines)}\n\nChoose one of the tested shots: {', '.join(tested)}."


def user_coordinator_tests(ctx_text: str, shortlists: dict[str, list[dict]], tested: list[str],
                           descriptions: dict[str, str], lines: list[str]) -> str:
    base = user_coordinator(ctx_text, shortlists, tested, descriptions)
    head = base.rsplit("\n\nChoose one of the nominated shots", 1)[0]
    return f"{head}\n\n{tests_block(lines)}\n\nChoose one of the tested shots: {', '.join(tested)}."
