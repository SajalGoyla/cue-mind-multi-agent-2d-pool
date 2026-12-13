"""SA and MA with a shot-test tool (docs/plans/PLAN_SHOT_TEST.md).

Both systems get the same test budget B (default 6) per decision. Each test plays a shot once on
a copy of the table, scored exactly like Stat+ "exact" (stat_plus.run_shot_test).

SA-test:  1. one call shortlists B shots;  2. the B shots are tested;  3. a second call chooses
          one tested shot from the results.                                       (2 calls)
MA-test:  1. offense, position and risk specialists nominate 3 shots each (as in MA);
          2. up to B shots from the union are tested, taken round-robin by rank;
          3. the coordinator chooses one tested shot from nominations + results.  (4 calls)
          There is no unanimity shortcut: the coordinator always sees the tests.

Only the shortlisting differs between the two (one generalist vs three perspectives), which is
the hypothesis: a more diverse shortlist finds the best shot more often.
"""

from __future__ import annotations

import time

from cuemind.agents.common import call_with_check, sum_usage
from cuemind.agents.graph_multi import clean_picks, role_clients
from cuemind.llm import promptlib as P
from cuemind.llm.client import LLMClient
from cuemind.llm.schemas import CoordinatorDecision, Shortlist, SingleDecision
from cuemind.policies.base import Decision, DecisionContext, fallback_choice, intent_of
from cuemind.policies.stat_plus import run_shot_test, shot_test_text

BUDGET = 6


def shortlist_picks(sl: Shortlist | None, valid: set[str], k: int) -> list[dict]:
    """Valid, de-duplicated picks, best first, at most k; reasons trimmed to 20 words."""
    out, seen = [], set()
    for p in (sl.picks if sl is not None else []):
        if p.shot_id in valid and p.shot_id not in seen:
            out.append({"shot_id": p.shot_id, "reason": " ".join(p.reason.split()[:20])})
            seen.add(p.shot_id)
        if len(out) == k:
            break
    return out


def run_tests(ctx: DecisionContext, ids: list[str]) -> tuple[list[dict], list[str]]:
    key = ("statplus", ctx.request_tag or ctx.game_id)
    results = [run_shot_test(ctx.state, ctx.by_id(s), key) for s in ids]
    lines = [shot_test_text(r, ctx.by_id(r["shot_id"]).description) for r in results]
    return results, lines


def union_round_robin(shortlists: dict[str, list[dict]], budget: int) -> list[str]:
    """Rank-1 picks of offense, position, risk, then rank 2, ...; duplicates skipped."""
    out: list[str] = []
    for rank in range(max((len(v) for v in shortlists.values()), default=0)):
        for name in P.PERSPECTIVES:
            sl = shortlists.get(name, [])
            if rank < len(sl) and sl[rank]["shot_id"] not in out and len(out) < budget:
                out.append(sl[rank]["shot_id"])
    return out


def _decision(ctx: DecisionContext, shot_id: str | None, rationale: str, trace: dict,
              usage: dict, results: list[dict] | None = None) -> Decision:
    trace["tools_prompt_version"] = P.tools_prompt_version()
    if shot_id is None and results:  # tests ran but no valid final answer: best test value
        shot_id = max(results, key=lambda r: (r["value"], r["shot_id"]))["shot_id"]
        trace["final_fallback"] = True
        return Decision(shot_id=shot_id, intent=intent_of(ctx.by_id(shot_id)), fallback=True,
                        rationale="fallback: best test value", trace=trace, usage=usage)
    if shot_id is None:
        fb = fallback_choice(ctx.candidates)
        return Decision(shot_id=fb.shot_id, intent=intent_of(fb), fallback=True,
                        rationale="fallback: no valid model answer", trace=trace, usage=usage)
    return Decision(shot_id=shot_id, intent=intent_of(ctx.by_id(shot_id)), rationale=rationale,
                    trace=trace, usage=usage)


class SingleAgentTest:
    name = "SA-test"

    def __init__(self, client: LLMClient, budget: int = BUDGET):
        self.client, self.budget = client, budget

    def decide(self, ctx: DecisionContext) -> Decision:
        t0 = time.perf_counter()
        text = P.decision_context_text(ctx.state, ctx.candidates, ctx.history, ctx.ball_in_hand)
        valid = {c.shot_id for c in ctx.candidates}
        k = min(self.budget, len(valid))
        res, att = call_with_check(self.client, system=P.system_single_shortlist(ctx.info, k),
                                   user=P.user_single_shortlist(text, k), schema=Shortlist,
                                   agent="single_shortlist", valid_ids=valid,
                                   is_valid=lambda s: bool(shortlist_picks(s, valid, k)),
                                   repeat_idx=ctx.sample_idx)
        picks = shortlist_picks(res.parsed, valid, k)
        trace = {"prompt_version": P.prompt_version(), "shortlist": picks, "tested_ids": [],
                 "agents": att}
        if not picks:
            return _decision(ctx, None, "", trace, sum_usage(att, time.perf_counter() - t0))
        tested = [p["shot_id"] for p in picks]
        results, lines = run_tests(ctx, tested)
        allowed = set(tested)
        user = P.user_single_final(text, lines, tested)
        res2, att2 = call_with_check(self.client, system=P.system_single_final(ctx.info), user=user,
                                     schema=SingleDecision, agent="single_final", valid_ids=allowed,
                                     is_valid=lambda d: d.shot_id in allowed, repeat_idx=ctx.sample_idx)
        att += att2
        trace.update({"agents": att, "tested_ids": tested, "tests": results, "final_prompt": user})
        usage = sum_usage(att, time.perf_counter() - t0)
        usage["tests"] = len(tested)
        ok = res2.parsed is not None and res2.parsed.shot_id in allowed
        return _decision(ctx, res2.parsed.shot_id if ok else None,
                         res2.parsed.rationale if ok else "", trace, usage, results)


class MultiAgentTest:
    name = "MA-test"

    def __init__(self, client: LLMClient | dict[str, LLMClient], budget: int = BUDGET):
        self.clients = role_clients(client)
        self.budget = budget

    def decide(self, ctx: DecisionContext) -> Decision:
        t0 = time.perf_counter()
        text = P.decision_context_text(ctx.state, ctx.candidates, ctx.history, ctx.ball_in_hand)
        valid = {c.shot_id for c in ctx.candidates}
        att: list[dict] = []
        shortlists: dict[str, list[dict]] = {}
        for s in P.PERSPECTIVES:
            res, a = call_with_check(self.clients[s], system=P.system_specialist_tests(s, ctx.info),
                                     user=P.user_specialist(text, s), schema=Shortlist, agent=s,
                                     valid_ids=valid, is_valid=lambda sl: bool(clean_picks(sl, valid)),
                                     repeat_idx=ctx.sample_idx)
            att += a
            shortlists[s] = clean_picks(res.parsed, valid) if res.parsed is not None else []
        tested = union_round_robin(shortlists, self.budget)
        trace = {"prompt_version": P.prompt_version(), "shortlists": shortlists, "tested_ids": tested,
                 "agents": att, "unanimous": False}
        if not tested:
            return _decision(ctx, None, "", trace, sum_usage(att, time.perf_counter() - t0))
        results, lines = run_tests(ctx, tested)
        allowed = set(tested)
        desc = {c.shot_id: c.description for c in ctx.candidates}
        user = P.user_coordinator_tests(text, shortlists, tested, desc, lines)
        res, a = call_with_check(self.clients["coordinator"], system=P.system_coordinator_tests(ctx.info),
                                 user=user, schema=CoordinatorDecision, agent="coordinator",
                                 valid_ids=allowed, is_valid=lambda d: d.shot_id in allowed,
                                 repeat_idx=ctx.sample_idx)
        att += a
        trace.update({"agents": att, "tests": results, "final_prompt": user})
        usage = sum_usage(att, time.perf_counter() - t0)
        usage["tests"] = len(tested)
        ok = res.parsed is not None and res.parsed.shot_id in allowed
        if ok:
            trace["followed"] = [n for n, sl in shortlists.items()
                                 if any(p["shot_id"] == res.parsed.shot_id for p in sl)]
        return _decision(ctx, res.parsed.shot_id if ok else None,
                         res.parsed.rationale if ok else "", trace, usage, results)
