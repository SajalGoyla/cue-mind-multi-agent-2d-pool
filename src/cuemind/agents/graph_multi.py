"""MA v2 decision graph (LangGraph, D-029).

    START ──► offense ──┐
          ├─► position ─┼─► join ──(all three rank the same shot first)──► END
          └─► safety ───┘      └──(otherwise)──► coordinator ──► END

Each specialist sees the rules, its own strategy block and the full candidate table, and
returns a ranked shortlist of k = 3 shot ids with one short reason each. The coordinator
sees the rules, all three strategy blocks, the candidate table and the nominations, and must
choose from the union of the shortlists.

`build_graph` takes one client for every role, or a dict with one client per role (keys
offense, position, safety, coordinator), e.g. a separately fine-tuned model per role.

With `memory=True` (memory pilot) a game analyst runs first: it reads the whole game so far and
writes a short briefing that is added to every specialist's and the coordinator's context.

    START ──► analyst ──► offense / position / safety ──► join ──► (coordinator) ──► END
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph

from cuemind.agents.common import call_with_check
from cuemind.llm import promptlib as P
from cuemind.llm.client import LLMClient
from cuemind.llm.schemas import Briefing, CoordinatorDecision, Shortlist

K = 3


class MAState(TypedDict, total=False):
    ctx_text: str
    valid_ids: list[str]
    descriptions: dict[str, str]
    sample_idx: int
    shortlists: Annotated[dict[str, list[dict]], operator.or_]
    attempts: Annotated[list[dict], operator.add]
    decision: dict | None
    unanimous: bool
    analyst_user: str
    briefing: str


def clean_picks(sl: Shortlist, valid: set[str]) -> list[dict]:
    """Valid, de-duplicated picks, best first, at most K; reasons trimmed to 20 words."""
    out, seen = [], set()
    for p in sl.picks:
        if p.shot_id in valid and p.shot_id not in seen:
            out.append({"shot_id": p.shot_id, "reason": " ".join(p.reason.split()[:20])})
            seen.add(p.shot_id)
        if len(out) == K:
            break
    return out


def _specialist_node(client: LLMClient, perspective: str, info: str):
    system = P.system_specialist(perspective, info)

    def node(state: MAState) -> dict[str, Any]:
        valid = set(state["valid_ids"])
        res, att = call_with_check(client, system=system,
                                   user=P.user_specialist(state["ctx_text"], perspective),
                                   schema=Shortlist, agent=perspective, valid_ids=valid,
                                   is_valid=lambda s: bool(clean_picks(s, valid)),
                                   repeat_idx=state.get("sample_idx", 0))
        picks = clean_picks(res.parsed, valid) if res.parsed is not None else []
        return {"shortlists": {perspective: picks}, "attempts": att}

    return node


def _analyst_node(client: LLMClient, info: str):
    system = P.system_analyst(info)

    def node(state: MAState) -> dict[str, Any]:
        res, att = call_with_check(client, system=system, user=state["analyst_user"], schema=Briefing,
                                   agent="analyst", valid_ids=set(),
                                   is_valid=lambda b: bool(b.briefing.strip()),
                                   repeat_idx=state.get("sample_idx", 0))
        if res.parsed is None or not res.parsed.briefing.strip():
            return {"attempts": att, "briefing": ""}
        text = " ".join(res.parsed.briefing.split()[:60])
        return {"attempts": att, "briefing": text, "ctx_text": P.with_briefing(state["ctx_text"], text)}

    return node


def _join(state: MAState) -> dict[str, Any]:
    firsts = [sl[0]["shot_id"] for sl in state.get("shortlists", {}).values() if sl]
    if len(firsts) == len(P.PERSPECTIVES) and len(set(firsts)) == 1:
        return {"unanimous": True,
                "decision": {"shot_id": firsts[0], "rationale": "all three specialists ranked "
                             "this shot first", "followed": list(P.PERSPECTIVES)}}
    return {"unanimous": False}


def _route(state: MAState) -> str:
    return END if state.get("unanimous") else "coordinator"


def _coordinator_node(client: LLMClient, info: str):
    system = P.system_coordinator(info)

    def node(state: MAState) -> dict[str, Any]:
        shortlists = state.get("shortlists", {})
        nominated = sorted({p["shot_id"] for sl in shortlists.values() for p in sl})
        if not nominated:  # every specialist failed: the policy applies the fallback rule
            return {"decision": None}
        allowed = set(nominated)
        res, att = call_with_check(client, system=system,
                                   user=P.user_coordinator(state["ctx_text"], shortlists, nominated,
                                                           state.get("descriptions")),
                                   schema=CoordinatorDecision, agent="coordinator",
                                   valid_ids=allowed,
                                   is_valid=lambda d: d.shot_id in allowed,
                                   repeat_idx=state.get("sample_idx", 0))
        dec = None
        if res.parsed is not None and res.parsed.shot_id in allowed:
            d = res.parsed
            followed = [n for n, sl in shortlists.items() if any(p["shot_id"] == d.shot_id for p in sl)]
            dec = {"shot_id": d.shot_id, "rationale": d.rationale, "followed": followed,
                   "claimed_followed": list(d.followed)}
        return {"decision": dec, "attempts": att}

    return node


ROLES = (*P.PERSPECTIVES, "coordinator")


def role_clients(client: LLMClient | dict[str, LLMClient]) -> dict[str, LLMClient]:
    if isinstance(client, dict):
        missing = [r for r in ROLES if r not in client]
        if missing:
            raise ValueError(f"no client for roles {missing}")
        return {r: client[r] for r in ROLES}
    return {r: client for r in ROLES}


def build_graph(client: LLMClient | dict[str, LLMClient], info: str = "geometry", memory: bool = False):
    clients = role_clients(client)
    g = StateGraph(MAState)
    if memory:
        analyst = client.get("analyst", clients["coordinator"]) if isinstance(client, dict) else client
        g.add_node("analyst", _analyst_node(analyst, info))
        g.add_edge(START, "analyst")
    for s in P.PERSPECTIVES:
        g.add_node(s, _specialist_node(clients[s], s, info))
        g.add_edge("analyst" if memory else START, s)
    g.add_node("join", _join)
    g.add_edge(list(P.PERSPECTIVES), "join")
    g.add_node("coordinator", _coordinator_node(clients["coordinator"], info))
    g.add_conditional_edges("join", _route, ["coordinator", END])
    g.add_edge("coordinator", END)
    return g.compile()
