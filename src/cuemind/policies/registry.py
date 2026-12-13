"""Build policies from short names used in CLIs and experiment configs (v2).

Names: stat (simulation-based reference player), rule (hint-based reference player, v3-A),
b1 (easiest pot; pilot only),
sa (single LLM agent), ma (multi-agent team),
sa_test / ma_test (the same with the shot-test tool, budget: tests per decision, default 6).

LLM policies accept keyword arguments from experiment configs:
    llm: "ollama" (default, or CUEMIND_LLM) or "fake" (offline tests)
    model: override CUEMIND_OLLAMA_MODEL (default qwen2.5:3b-instruct)
    temperature: sampling temperature (default 0.7)
    offline: true -> cache-only (no model calls)
    role_models (ma only): {offense, position, safety, coordinator: model name}, one model per
        role (e.g. a fine-tuned adapter per role); every other setting is shared
"""

from __future__ import annotations

import os
from typing import Any

from cuemind.candidates.pipeline import PrepConfig
from cuemind.policies.rule_bot import RuleBot
from cuemind.policies.search_bot import SearchBot
from cuemind.policies.simple_bots import GeometricBot
from cuemind.policies.stat_plus import VARIANTS as STATPLUS_VARIANTS
from cuemind.policies.stat_plus import StatPlus


def make_llm_client(**kw: Any):
    from cuemind.llm.cache import ResponseCache
    from cuemind.llm.client import FakeLLM, OllamaClient

    kind = kw.get("llm") or os.environ.get("CUEMIND_LLM", "ollama")
    if kind == "fake":
        return FakeLLM(kw.get("fake_mode", "best"))
    if kind != "ollama":
        raise ValueError(f"unknown llm kind {kind!r}; use ollama or fake")
    cache = ResponseCache(kw.get("cache_path") or os.environ.get(
        "CUEMIND_LLM_CACHE", "results/cache/llm_cache.sqlite"))
    return OllamaClient(kw.get("model"), temperature=float(kw.get("temperature", 0.7)),
                        cache=cache, offline=bool(kw.get("offline", False)))


def _sa(**kw):
    from cuemind.policies.single_agent import SingleAgent

    return SingleAgent(make_llm_client(**kw), memory=bool(kw.get("memory", False)))


def _ma(**kw):
    from cuemind.agents.graph_multi import ROLES
    from cuemind.policies.multi_agent import MultiAgent

    role_models = kw.pop("role_models", None)
    memory = bool(kw.pop("memory", False))
    if not role_models:
        return MultiAgent(make_llm_client(**kw), memory=memory)
    unknown = set(role_models) - set(ROLES)
    if unknown or set(role_models) != set(ROLES):
        raise ValueError(f"role_models needs exactly the roles {ROLES}; got {sorted(role_models)}")
    return MultiAgent({r: make_llm_client(**{**kw, "model": role_models[r]}) for r in ROLES}, memory=memory)


def _sa_test(**kw):
    from cuemind.policies.tool_agents import SingleAgentTest

    budget = int(kw.pop("budget", 6))
    return SingleAgentTest(make_llm_client(**kw), budget=budget)


def _ma_test(**kw):
    from cuemind.agents.graph_multi import ROLES
    from cuemind.policies.tool_agents import MultiAgentTest

    budget = int(kw.pop("budget", 6))
    role_models = kw.pop("role_models", None)
    if not role_models:
        return MultiAgentTest(make_llm_client(**kw), budget=budget)
    if set(role_models) != set(ROLES):
        raise ValueError(f"role_models needs exactly the roles {ROLES}; got {sorted(role_models)}")
    return MultiAgentTest({r: make_llm_client(**{**kw, "model": role_models[r]}) for r in ROLES}, budget=budget)


_BUILDERS = {
    "stat": lambda **kw: SearchBot(),
    "b1": lambda **kw: GeometricBot(),
    **{name: (lambda cfg, name: (lambda **kw: StatPlus(cfg, name=name)))(cfg, name)  # noqa: B023 - bound by the outer call
       for name, cfg in STATPLUS_VARIANTS.items()},
    "rule": lambda **kw: RuleBot(),
    # Rule with its own simulation-free menu, for games against Stat (which needs forecasts)
    "rule_geo": lambda **kw: RuleBot(PrepConfig(menu="geometric", info="hints")),
    "sa": _sa,
    "ma": _ma,
    "sa_test": _sa_test,  # shot-test tool (docs/plans/PLAN_SHOT_TEST.md)
    "ma_test": _ma_test,
}


def make_policy(name: str, **kwargs: Any):
    key = name.lower()
    if key not in _BUILDERS:
        raise ValueError(f"unknown policy {name!r}; known: {sorted(_BUILDERS)}")
    return _BUILDERS[key](**kwargs)


def known_policies() -> list[str]:
    return sorted(_BUILDERS)
