"""Stat+: a stronger simulation-based player, used as a teacher (docs/plans/PLAN_STAT_PLUS.md).

Stat scores each menu shot from 3 noisy test strokes and looks one shot ahead only through a
geometric "ease" number. Stat+ starts from the same menu and the same objective and adds three
switchable upgrades, so each one's effect can be measured on its own:

R  refine     Re-test Stat's top-K shots with M more noisy strokes (same noise model as the
              menu forecasts, independent random streams) and pool them with the menu's 3.
L  lookahead  In each test stroke, value the position that follows by test-shooting it:
              if I keep the turn, the chance that my best next pot goes in (the 2 easiest
              direct pots, a few noisy strokes each); if the turn passes, the same for the
              opponent. Ball in hand or a lost game counts as 1 for the opponent.
A  adaptive   Weights change with the game situation: the opponent close to finishing makes
              giving up the turn costlier; on the 8 my next shot no longer matters.

Stat+ plays from the same menu as everyone else; only its scoring differs. It never sees the
execution noise of the real shot (forecasts use the menu's noise preset).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

from cuemind.candidates.annotate import _outcome
from cuemind.candidates.direct import direct_pots
from cuemind.candidates.model import POWERS, Candidate
from cuemind.game.rules import Call, judge
from cuemind.policies.base import Decision, DecisionContext, intent_of
from cuemind.policies.search_bot import SearchWeights, expected_value
from cuemind.sim.execute import Stroke, extract_events, simulate
from cuemind.sim.noise import get_noise, rng_for
from cuemind.sim.state import TableState, group_balls, to_system


@dataclass(frozen=True)
class StatPlusConfig:
    refine: bool = True
    lookahead: bool = False
    adaptive: bool = False
    top_k: int = 4          # shots re-tested
    extra: int = 12         # extra noisy strokes per re-tested shot
    noise: str = "low"      # forecast noise (same as the menu's)
    look_pots: int = 2      # next pots test-shot in the lookahead
    look_strokes: int = 2   # noisy strokes per next pot


def balls_left(state: TableState, seat: str) -> int:
    g = state.groups.get(seat, "open")
    if g == "open":
        return 7
    return sum(1 for b in group_balls(g) if b in state.balls)


def situation_weights(state: TableState, w: SearchWeights) -> SearchWeights:
    me = state.shooter
    opp = "P2" if me == "P1" else "P1"
    mine, theirs = balls_left(state, me), balls_left(state, opp)
    threat = w.threat * (2.5 if theirs == 0 else 1.6 if theirs <= 2 else 1.0)
    nxt = 0.0 if mine == 0 else w.next
    return replace(w, threat=threat, next=nxt)


def next_pot_chance(state: TableState, key: tuple, cfg: StatPlusConfig) -> float:
    """Chance that the shooter in `state` pots their best next ball (test-shot)."""
    if state.cue is None:
        return 1.0  # ball in hand
    targets = state.legal_targets
    if not targets:
        return 0.0
    try:
        pots = direct_pots(to_system(state), targets)[: cfg.look_pots]
    except Exception:  # noqa: BLE001 - degenerate geometry
        return 0.0
    if not pots:
        return 0.0
    nm = get_noise(cfg.noise)
    best = 0.0
    for g in pots:
        made = 0
        base = Stroke(phi=g.phi, V0=POWERS["medium"])
        call = Call(ball=g.target_ball, pocket=g.pocket)
        for i in range(cfg.look_strokes):
            try:
                shot = simulate(to_system(state), nm.apply(base, rng_for(*key, g.target_ball, g.pocket, i)))
            except Exception:  # noqa: BLE001 - SimulationError or a pooltool failure: no pot
                continue
            j = judge(state, extract_events(shot), call)
            made += int(bool(j.called_ball_made and j.legal) or (j.game_over and j.winner == state.shooter))
        best = max(best, made / cfg.look_strokes)
    return best


def retest(state: TableState, c: Candidate, cfg: StatPlusConfig, key: tuple, w: SearchWeights) -> float:
    """Score one shot from extra noisy strokes, optionally with the test-shot lookahead.
    Returns the mean per-stroke value, pooled with the menu's forecast value."""
    system = to_system(state)
    nm = get_noise(cfg.noise)
    me = state.shooter
    vals = []
    for i in range(cfg.extra):
        stroke = nm.apply(c.stroke, rng_for(*key, *c.key, i, "statplus"))
        j, nxt, _ = _outcome(state, system, c, stroke)
        potted = bool(j.called_ball_made and j.legal)
        scratch = (j.foul or "").startswith("scratch")
        v = -w.scratch * scratch - w.foul * (j.foul is not None and not scratch)
        if j.game_over:
            v += (1.0 + w.next) if j.winner == me else -w.threat * 1.0 - 1.0
        elif not j.turn_over:
            nxt_v = (next_pot_chance(nxt, (*key, *c.key, i, "mine"), cfg) if cfg.lookahead
                     else _ease(nxt))
            v += float(potted) + w.next * nxt_v
        else:
            v += float(potted)
            if j.foul is not None:
                v -= w.threat * 1.0
            else:
                opp_v = (next_pot_chance(nxt, (*key, *c.key, i, "opp"), cfg) if cfg.lookahead
                         else _ease(nxt))
                v -= w.threat * opp_v
        vals.append(v)
    n0 = c.rollouts.n if c.rollouts else 0
    v0 = expected_value(c, w) if c.rollouts else 0.0
    return (n0 * v0 + sum(vals)) / max(1, n0 + len(vals))


def _ease(state: TableState) -> float:
    from cuemind.candidates.annotate import ease_from

    return ease_from(state) if state.cue is not None else 1.0


class StatPlus:
    def __init__(self, cfg: StatPlusConfig | None = None, name: str = "Stat+"):
        self.cfg = cfg or StatPlusConfig()
        self.name = name
        self.base = SearchWeights()

    def decide(self, ctx: DecisionContext) -> Decision:
        w = situation_weights(ctx.state, self.base) if self.cfg.adaptive else self.base
        first = sorted(((expected_value(c, w), c) for c in ctx.candidates), key=lambda t: (-t[0], t[1].shot_id))
        scores = {c.shot_id: v for v, c in first}
        if self.cfg.refine or self.cfg.lookahead:
            key = ("statplus", ctx.request_tag or ctx.game_id)
            for _, c in first[: self.cfg.top_k]:
                if c.shot_type == "contact_only":
                    continue
                scores[c.shot_id] = retest(ctx.state, c, self.cfg, key, w)
            # shots outside the top-K keep their (single-stage) score
        best_id = min(scores, key=lambda s: (-scores[s], s))
        best = ctx.by_id(best_id)
        return Decision(shot_id=best_id, intent=intent_of(best),
                        rationale=f"Stat+ value {scores[best_id]:.3f}",
                        trace={"stage1": {c.shot_id: round(v, 4) for v, c in first},
                               "final": {k: round(v, 4) for k, v in scores.items()},
                               "weights": asdict(w), "config": asdict(self.cfg)})


VARIANTS = {
    "statp_r": StatPlusConfig(refine=True),
    "statp_rl": StatPlusConfig(refine=True, lookahead=True),
    "statp_ra": StatPlusConfig(refine=True, adaptive=True),
    "statp_rla": StatPlusConfig(refine=True, lookahead=True, adaptive=True),
    # round 2 (PLAN_STAT_PLUS.md step 1): a larger budget, and test strokes that use the real
    # playing noise ("knows its own skill"; at zero noise one exact stroke per shot suffices)
    "statp_big": StatPlusConfig(refine=True, lookahead=True, adaptive=True, top_k=6, extra=30,
                                look_strokes=4),
    "statp_exact": StatPlusConfig(refine=True, lookahead=True, adaptive=True, top_k=15, extra=1,
                                  noise="none", look_strokes=1),
    # shot-test baseline (PLAN_SHOT_TEST.md): the same exact test as "exact", on Stat's top 6
    # only (the LLM agents' test budget), with no LLM
    "statp_exact6": StatPlusConfig(refine=True, lookahead=True, adaptive=True, top_k=6, extra=1,
                                   noise="none", look_strokes=1),
}


# --- Shot-test tool for the LLM agents (docs/plans/PLAN_SHOT_TEST.md) -------------------------------

TOOL_CFG = VARIANTS["statp_exact"]


def run_shot_test(state: TableState, c: Candidate, key: tuple, w: SearchWeights | None = None,
                  cfg: StatPlusConfig = TOOL_CFG) -> dict:
    """One test stroke of a shot, scored exactly like Stat+ "exact" (same lookahead, same
    situation weights, pooled with the menu forecast). Returns the outcome in words-ready form
    and the test value. At zero playing noise the test stroke is the real outcome."""
    from cuemind.candidates.describe import where
    from cuemind.sim.state import positions_from_system

    w = w or situation_weights(state, SearchWeights())
    system = to_system(state)
    nm = get_noise(cfg.noise)
    me = state.shooter
    stroke = nm.apply(c.stroke, rng_for(*key, *c.key, 0, "statplus"))
    j, nxt, shot = _outcome(state, system, c, stroke)
    out = {"shot_id": c.shot_id, "potted": bool(j.called_ball_made and j.legal), "foul": j.foul,
           "game_over": bool(j.game_over), "won": bool(j.game_over and j.winner == me),
           "keep_turn": bool(not j.turn_over and not j.game_over), "next_chance": None,
           "opp_chance": None, "cue_end": None}
    try:
        cue, _ = positions_from_system(shot)
        out["cue_end"] = where(tuple(cue)) if cue is not None else None
    except Exception:  # noqa: BLE001
        pass
    if not j.game_over and nxt is not None:
        if out["keep_turn"]:
            out["next_chance"] = next_pot_chance(nxt, (*key, *c.key, 0, "mine"), cfg)
        elif j.foul is None:
            out["opp_chance"] = next_pot_chance(nxt, (*key, *c.key, 0, "opp"), cfg)
    out["value"] = round(retest(state, c, cfg, key, w), 3)
    return out


def shot_test_text(r: dict, description: str) -> str:
    """One line per tested shot, as the agents see it."""
    if r["game_over"]:
        res = "you WIN the game" if r["won"] else "you LOSE the game"
    else:
        parts = ["called ball potted" if r["potted"] else "called ball NOT potted"]
        if r["foul"]:
            parts.append(f"FOUL ({r['foul']}), opponent gets ball in hand")
        elif r["keep_turn"]:
            parts.append("you keep the turn")
            if r["next_chance"] is not None:
                parts.append("your next pot is " + ("makeable" if r["next_chance"] >= 0.5 else "hard or blocked"))
        else:
            parts.append("turn passes to the opponent")
            if r["opp_chance"] is not None:
                parts.append("the opponent's next pot is " + ("makeable" if r["opp_chance"] >= 0.5
                                                               else "hard or blocked"))
        if r["cue_end"]:
            parts.append(f"cue ball stops {r['cue_end']}")
        res = "; ".join(parts)
    return f"{r['shot_id']} ({description}): {res}. Test value {r['value']:+.2f}"
