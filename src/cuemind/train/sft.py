"""Supervised fine-tuning examples, one set per adapter (docs/PLAN_LORA_3B.md, section 1).

Inputs are the exact prompts each agent sees in play (cuemind.llm.promptlib); targets follow
the frozen output schemas (cuemind.llm.schemas), with keys in schema order. Reasons and
rationales are fixed templates that never mention forecast numbers (the models never see them).
"""

from __future__ import annotations

import json

from cuemind.agents.graph_multi import K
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


def examples(ctx: DecisionContext) -> tuple[Labels, dict[str, list[dict]]]:
    """Training examples for one position: adapter -> messages (the coordinator only when the
    three first picks differ, as in play)."""
    lab = labels(ctx.candidates)
    ctx_text = P.decision_context_text(ctx.state, ctx.candidates, ctx.history, ctx.ball_in_hand)
    out = {"sa": _msgs(P.system_single(), P.user_single(ctx_text),
                       {"shot_id": lab.best, "rationale": sa_rationale(lab)}, SingleDecision)}
    shortlists = teacher_shortlists(lab)
    for r in P.PERSPECTIVES:
        out[r] = _msgs(P.system_specialist(r), P.user_specialist(ctx_text, r),
                       {"picks": shortlists[r]}, Shortlist)
    if not lab.unanimous:
        nominated = sorted({p["shot_id"] for sl in shortlists.values() for p in sl})
        best = lab.best_among(set(nominated))
        followed = [r for r in P.PERSPECTIVES if best in lab.top[r]]
        user = P.user_coordinator(ctx_text, shortlists, nominated,
                                  {c.shot_id: c.description for c in ctx.candidates})
        out["coordinator"] = _msgs(P.system_coordinator(), user,
                                   {"shot_id": best, "rationale": COORD_RATIONALE,
                                    "followed": followed}, CoordinatorDecision)
    return lab, out
