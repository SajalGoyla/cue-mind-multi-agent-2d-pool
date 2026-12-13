"""Supervised fine-tuning examples, one set per adapter (docs/plans/PLAN_LORA_3B.md, section 1;
docs/plans/PLAN_LORA_V3B.md for the v3-B prompts).

Inputs are the exact prompts each agent sees in play (cuemind.llm.promptlib) at the given
information level: "geometry" (v2: candidate lines without forecasts) or "forecasts" (v3-B: the
forecast statistics in every candidate line). Targets follow the frozen output schemas
(cuemind.llm.schemas), with keys in schema order. Reasons and rationales are fixed templates.
"""

from __future__ import annotations

import dataclasses
import json

from cuemind.agents.graph_multi import K
from cuemind.candidates.pipeline import describe_for
from cuemind.llm import promptlib as P
from cuemind.llm.schemas import CoordinatorDecision, Shortlist, SingleDecision
from cuemind.policies.base import DecisionContext
from cuemind.train.labels import Labels, labels

ADAPTERS = ("sa", "offense", "position", "safety", "coordinator")
REASONS = {
    "offense": ["best chance to pot", "second-best chance to pot", "third-best chance to pot"],
    "position": ["best position for the next shot", "second-best position for the next shot",
                 "third-best position for the next shot"],
    "safety": ["lowest risk of a foul, a scratch or an easy shot for the opponent",
               "second-lowest risk", "third-lowest risk"],
}
COORD_RATIONALE = "best overall among the nominations: pot chance, position and risk together"


def _msgs(system: str, user: str, answer: dict, schema) -> list[dict]:
    schema.model_validate(answer)  # targets must satisfy the frozen schema
    return [{"role": "system", "content": system}, {"role": "user", "content": user},
            {"role": "assistant", "content": json.dumps(answer, ensure_ascii=False)}]


def sa_rationale(lab: Labels) -> str:
    """SA gets the same information as the team: each role's top 3 and the overall best."""
    names = {"offense": "offense", "position": "position", "safety": "risk"}
    roles = "; ".join(f"{names[r]}: {', '.join(lab.top[r])}" for r in P.PERSPECTIVES)
    return f"{roles}; best overall: {lab.best}"


def teacher_shortlists(lab: Labels) -> dict[str, list[dict]]:
    """The nominations perfectly trained specialists would make (role order as in MA's traces)."""
    return {r: [{"shot_id": s, "reason": REASONS[r][i]} for i, s in enumerate(lab.top[r][:K])]
            for r in P.PERSPECTIVES}


def with_info(ctx: DecisionContext, info: str, force: bool = False) -> DecisionContext:
    """The context as a game at this information level would present it (candidate lines
    rendered by the same code as in play). At the v2 level the logged lines are kept unless
    `force`."""
    if info == "geometry" and ctx.info == "geometry" and not force:
        return ctx
    cands = [c.model_copy(update={"description": describe_for(c, info)}) for c in ctx.candidates]
    return dataclasses.replace(ctx, candidates=cands, info=info)


def coordinator_example(ctx: DecisionContext, lab: Labels, shortlists: dict[str, list[dict]],
                        info: str = "geometry") -> list[dict] | None:
    """The coordinator's example for these nominations, or None where play skips the coordinator
    (all three first picks equal) or nothing was nominated. Target: the highest-EV nominated shot."""
    firsts = [sl[0]["shot_id"] for sl in shortlists.values() if sl]
    nominated = sorted({p["shot_id"] for sl in shortlists.values() for p in sl})
    if not nominated or (len(firsts) == len(P.PERSPECTIVES) and len(set(firsts)) == 1):
        return None
    best = lab.best_among(set(nominated))
    followed = [r for r, sl in shortlists.items() if any(p["shot_id"] == best for p in sl)]
    ctx_text = P.decision_context_text(ctx.state, ctx.candidates, ctx.history, ctx.ball_in_hand)
    user = P.user_coordinator(ctx_text, shortlists, nominated,
                              {c.shot_id: c.description for c in ctx.candidates})
    return _msgs(P.system_coordinator(info), user,
                 {"shot_id": best, "rationale": COORD_RATIONALE, "followed": followed},
                 CoordinatorDecision)


def examples(ctx: DecisionContext, info: str = "geometry",
             teacher_coordinator: bool = True) -> tuple[Labels, dict[str, list[dict]]]:
    """Training examples for one position: adapter -> messages. With `teacher_coordinator`, the
    coordinator's example uses perfect nominations (the v2 run); otherwise it is left out and
    built later from the trained specialists' real nominations (coordinator_example)."""
    ctx = with_info(ctx, info)
    lab = labels(ctx.candidates, tag=ctx.request_tag)
    ctx_text = P.decision_context_text(ctx.state, ctx.candidates, ctx.history, ctx.ball_in_hand)
    out = {"sa": _msgs(P.system_single(info), P.user_single(ctx_text),
                       {"shot_id": lab.best, "rationale": sa_rationale(lab)}, SingleDecision)}
    shortlists = teacher_shortlists(lab)
    for r in P.PERSPECTIVES:
        out[r] = _msgs(P.system_specialist(r, info), P.user_specialist(ctx_text, r),
                       {"picks": shortlists[r]}, Shortlist)
    if teacher_coordinator:
        ex = coordinator_example(ctx, lab, shortlists, info)
        if ex is not None:
            out["coordinator"] = ex
    return lab, out
