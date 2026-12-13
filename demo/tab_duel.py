"""One duel, shown as four steps: the position, the two answers, the shots, the ending.

The view is deliberately picture-first. Everything it draws comes from the archived
logs and from pictures built ahead of time by ``experiments/build_demo_media.py``, so
nothing here needs a model, a GPU, a network or the physics engine.
"""

from __future__ import annotations

import re
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

from cuemind.demo import theme as cm
from cuemind.demo.compare import shot_key
from cuemind.demo.moments import Moment, Side, load_moment

MEDIA = Path(__file__).resolve().parent / "media"

#: What each specialist is asked to optimise, in the words the demo uses out loud.
#: The shot-test simulator budget, from :data:`cuemind.policies.tool_agents.BUDGET`.
#: Restated rather than imported because that module needs the physics engine;
#: ``tests/unit/test_demo_render.py`` checks the two still agree.
TOOL_BUDGET = 6

ROLE_BLURB = {
    "offense": "best chance to pot",
    "position": "best leave for the next shot",
    "safety": "lowest risk if it misses",
}


def short_shot(cand: dict | None, fallback: str = "") -> str:
    """A compact label that still tells two variants of the same pot apart.

    Most of a menu is one ball into one pocket played nine ways, so the long form
    ("6 into the bottom-left corner") is the *same* string for most of it. Speed and
    spin are the part that differs, so they always survive here.
    """
    if not cand:
        return fallback
    if cand.get("shot_type") == "safety":
        return f"safety off {cand.get('target_ball')} · {cand.get('power_label')}"
    return (f"{cand.get('target_ball')} → {cand.get('power_label')}"
            f" + {cand.get('spin_label')}")


def _media(name: str) -> Path | None:
    p = MEDIA / name
    return p if p.exists() else None


def _show(name: str, caption: str = "") -> None:
    p = _media(name)
    if p is None:
        st.warning(f"missing picture `{name}` - run "
                   "`PYTHONPATH=src python experiments/build_demo_media.py`")
        return
    # Deliberately NOT use_container_width: that sets width:100% on the <img>, and the
    # viewport height cap in the theme then squashes the height to match - which breaks
    # the aspect ratio and draws the balls as ovals. Left at its natural size, the cap
    # scales the picture down proportionally instead.
    st.image(str(p), caption=caption or None)


def _ball_list(balls: list[str]) -> str:
    """``["2", "3", "6"]`` -> ``"the 2, 3 and 6"``; empty means they are on the 8."""
    if not balls:
        return "nothing"
    if len(balls) == 1:
        return f"the {balls[0]}"
    return "the " + ", ".join(balls[:-1]) + f" and {balls[-1]}"


def groups_line(moment: Moment) -> str:
    """Who is playing which half of the rack, in one sentence.

    Both sides of a duel reached the same position from the same chair, so they are on
    the same group; the sentence says so rather than implying they differ.
    """
    mine = moment.balls_left(moment.group)
    theirs = moment.balls_left(moment.opponent_group)
    ours = (f"Both the single agent and the team are playing <b>{moment.group}</b> \u2014 "
            f"{_ball_list(mine)} left, then the 8."
            if mine else
            f"Both the single agent and the team are playing <b>{moment.group}</b>, and "
            f"are already on the 8.")
    them = (f" The reference player has <b>{moment.opponent_group}</b>, with "
            f"{_ball_list(theirs)} left."
            if theirs else
            f" The reference player has cleared the <b>{moment.opponent_group}</b> and "
            f"is on the 8 \u2014 so a miss here hands over the game.")
    return ours + them


def _side_class(side: Side) -> str:
    return "cm-side-ma" if side.is_team else "cm-side-sa"


def _chip_class(side: Side) -> str:
    return "cm-shotchip-ma" if side.is_team else "cm-shotchip-sa"


# --------------------------------------------------------------------------- step 1


def _menu_chips(moment: Moment) -> str:
    """Every legal shot as a chip, with each side's answer picked out in its colour."""
    sa_key, ma_key = shot_key(moment.single.picked), shot_key(moment.team.picked)
    out = []
    for cand in moment.menu:
        key = shot_key(cand)
        cls = "cm-shotchip"
        if key == sa_key:
            cls += " cm-shotchip-sa"
        elif key == ma_key:
            cls += " cm-shotchip-ma"
        out.append(f'<span class="{cls}">{short_shot(cand)}</span>')
    return "".join(out)


def _step_position(moment: Moment) -> None:
    st.markdown(cm.step(1, "The position they both reached"), unsafe_allow_html=True)
    left, right = st.columns([1.05, 1.0], gap="large")
    with left:
        _show(f"{moment.key}_position.png")
    with right:
        pots = [c for c in moment.menu if c.get("shot_type") != "safety"]
        balls = sorted({str(c.get("target_ball")) for c in pots}, key=lambda b: int(b))
        ball_text = (f"the {balls[0]}" if len(balls) == 1
                     else "the " + ", ".join(balls[:-1]) + f" or the {balls[-1]}")
        st.markdown(
            f'<div class="cm-lead">Same rack, same break, same bounces — so both '
            f'players arrive at <b>this identical table</b>, with the same '
            f'<b>{len(moment.menu)} legal shots</b> in front of them.</div>',
            unsafe_allow_html=True)
        st.markdown(f'<div class="cm-lead">{groups_line(moment)}</div>',
                    unsafe_allow_html=True)
        st.markdown(
            f'<div class="cm-muted">Code finds every legal shot and crosses it with '
            f'three speeds and three spins. Here that is {len(pots)} ways to play '
            f'{ball_text}, plus {len(moment.menu) - len(pots)} safeties. The models are '
            f'never asked for an angle or a speed — only to pick one of these.</div>',
            unsafe_allow_html=True)
        st.markdown(f'<div style="margin-top:0.6rem">{_menu_chips(moment)}</div>',
                    unsafe_allow_html=True)
        st.markdown(
            f'<div class="cm-muted" style="margin-top:0.6rem">'
            f'<span style="color:{cm.SERIES_ON_FELT["sa"]}">●</span> the single '
            f'agent’s answer'
            f'<span style="display:inline-block;width:1.2rem"></span>'
            f'<span style="color:{cm.SERIES_ON_FELT["ma"]}">●</span> the '
            f'team’s answer</div>', unsafe_allow_html=True)


# --------------------------------------------------------------------------- step 2


def _test_chart(side: Side) -> go.Figure:
    """What the simulator said about each shot this side actually tested.

    One series, one highlighted bar: the shot that was played wears the side's colour
    and the rest wear the theme's neutral. That neutral trips the dataviz validator's
    chroma floor on purpose - the floor exists to stop grey standing in for a
    *category*, and here grey means "measured but not played". Checked against the
    cream surface: the neutral separates from both series (CVD dE 18.3 protan, 28.5
    normal) and clears 3:1, and every bar carries its value as a direct label, which is
    the relief the orange series needs at 2.48:1.
    """
    tests = sorted(side.tests, key=lambda t: t.value)
    by_id = {c["shot_id"]: c for c in side.decision.candidates}
    colour = cm.SERIES["ma"] if side.is_team else cm.SERIES["sa"]
    fig = go.Figure(go.Bar(
        x=[t.value for t in tests],
        y=[short_shot(by_id.get(t.shot_id), t.shot_id) for t in tests],
        orientation="h",
        marker=dict(color=[colour if t.chosen else cm.SERIES["bot"] for t in tests],
                    line=dict(color="#FFFFFF", width=2)),
        text=[f"{t.value:.2f}" + ("  ◀ played" if t.chosen else "") for t in tests],
        textposition="outside", textfont=dict(size=14, color="#2b2b2b"),
        hoverinfo="skip", cliponaxis=False))
    fig.update_layout(
        height=50 * len(tests) + 80, margin=dict(l=4, r=96, t=36, b=28),
        paper_bgcolor=cm.CREAM, plot_bgcolor=cm.CREAM, showlegend=False,
        title=dict(text="What the simulator measured", font=dict(size=15, color="#2b2b2b"),
                   x=0, xanchor="left"),
        xaxis=dict(showgrid=True, gridcolor="#DED8C6", zeroline=False,
                   tickfont=dict(size=12, color="#4a4a4a"), range=[0, max(
                       [t.value for t in tests] + [1]) * 1.28]),
        yaxis=dict(tickfont=dict(size=13, color="#2b2b2b")))
    return fig


def _humanise(text: str, by_id: dict) -> str:
    """Swap internal shot ids out of a model's own words for the stroke they name.

    The models answer in ids - "S13" - because that is what the menu gives them. An id
    is meaningless to anyone watching, and ids are exactly the plumbing this demo is
    meant to hide, so each one is replaced by the stroke it stands for.
    """
    def swap(match: re.Match[str]) -> str:
        cand = by_id.get(match.group(0))
        return short_shot(cand) if cand else match.group(0)

    return re.sub(r"\bS\d{2}\b", swap, text)


def _node(kicker: str, body: str, kind: str = "", delay: float = 0.0) -> str:
    """One stage of the pipeline, as a card that rises into place."""
    return (f'<div class="cm-node {kind}" style="animation-delay:{delay:.2f}s">'
            f'<div class="cm-node-k">{kicker}</div>'
            f'<div class="cm-node-v">{body}</div></div>')


def _pipe() -> str:
    """The connector between two stages; a pulse travels down it."""
    return '<div class="cm-pipe"></div>'


def _specialist_node(role: str, picks, by_id: dict, delay: float) -> str:
    names = "".join(f"\u00b7 {short_shot(by_id.get(n.shot_id), n.shot_id)}<br>"
                    for n in picks)
    return (f'<div class="cm-node" style="animation-delay:{delay:.2f}s">'
            f'<div class="cm-spec-head">{role}</div>'
            f'<div class="cm-spec-why">{ROLE_BLURB.get(role, "")}</div>'
            f'<div class="cm-spec-pick">{names}</div></div>')


def _flow_html(side: Side, moment: Moment) -> str:
    """The whole decision pipeline for one side, top to bottom."""
    by_id = {c["shot_id"]: c for c in side.decision.candidates}
    tint = "cm-node-ma" if side.is_team else "cm-node-sa"
    parts = ['<div class="cm-flowchart">']
    d = 0.0

    parts.append(_node("the menu", f"<b>{len(side.decision.candidates)} legal shots</b>, "
                       f"each already simulated<br><em>the same list both sides were "
                       f"handed</em>", "cm-node-menu", d))
    parts.append(_pipe())
    d += 0.25

    if side.is_team:
        fan = "".join(_specialist_node(role, picks, by_id, d + 0.1 * i)
                      for i, (role, picks) in enumerate(side.shortlists.items()))
        parts.append(f'<div class="cm-fan">{fan}</div>')
        parts.append(_pipe())
        d += 0.45
        if side.tests:
            # With the tool, pooling is capped: union_round_robin walks the three
            # shortlists rank by rank and stops at the simulator budget. The cap is
            # the fact worth showing - how many survived de-duplication this once is
            # an accident of the instance, and the node below already counts them.
            body = f"<b>up to {TOOL_BUDGET} shots</b> nominated between them"
        else:
            n_nom = len({n.shot_id for picks in side.shortlists.values() for n in picks})
            body = f"<b>{n_nom} shots</b> nominated between them"
        parts.append(_node("pooled", body, "cm-node-menu", d))
        parts.append(_pipe())
        d += 0.25
    else:
        # With the tool, the first call does not commit to anything - it says which
        # shots are worth spending simulator time on. Calling it "the answer" would
        # misdescribe the pipeline the tab exists to show.
        first = ("picks the handful worth testing, and calls the tool"
                 if side.tests else
                 "reads the position and the menu and answers with a shot id")
        parts.append(_node("first model call" if side.tests else "one model call",
                           f"the model {first}", f"cm-node-model {tint}", d))
        parts.append(_pipe())
        d += 0.25

    if side.tests:
        best = max(side.tests, key=lambda t: t.value)
        parts.append(_node(
            "shot-test tool",
            ("each shortlisted shot is actually played in the simulator"
             if side.is_team else
             f"each of <b>{len(side.tests)}</b> shortlisted shots is actually played "
             f"in the simulator")
            + f"<br><em>best measured: {short_shot(by_id.get(best.shot_id))} "
            f"at {best.value:.2f}</em>", "cm-node-tool", d))
        parts.append(_pipe())
        d += 0.25

    if side.is_team:
        followed = ", ".join(side.followed) or "none"
        parts.append(_node("coordinator", "weighs the nominations"
                           + (" and the test results" if side.tests else "")
                           + f"<br><em>followed: {followed}</em>",
                           f"cm-node-model {tint}", d))
        parts.append(_pipe())
        d += 0.25
    elif side.tests:
        parts.append(_node("second model call", "the model is shown what the tool "
                           "measured and commits", f"cm-node-model {tint}", d))
        parts.append(_pipe())
        d += 0.25

    words = _humanise(side.rationale.strip(), by_id)
    if len(words) > 340:
        words = words[:337].rsplit(" ", 1)[0] + "\u2026"
    parts.append(_node("played", f"<b>{side.label}</b>"
                       + (f'<br><em>\u201c{words}\u201d</em>' if words else ""),
                       "cm-node-out", d))
    parts.append("</div>")
    return "".join(parts)


def _stat_note(side: Side, moment: Moment) -> str:
    """How this side's answer compares with the reference player's."""
    if side.agrees_with_stat:
        return ('<div class="cm-stat">Same shot <b>Stat</b> would play \u2014 '
                '<span class="cm-agree">its first choice</span> of '
                f'{len(side.decision.candidates)}.</div>')
    return ('<div class="cm-stat"><b>Stat</b> would play '
            f'<b>{moment.stat_label}</b> instead \u2014 this one is its '
            f'<span class="cm-disagree">#{side.stat_rank}</span> of '
            f'{len(side.decision.candidates)}.</div>')


def _side_column(side: Side, moment: Moment) -> None:
    plural = "s" if side.calls != 1 else ""
    st.markdown(
        f'<div class="cm-side {_side_class(side)}"><h3>{side.who}</h3>'
        f'<div class="cm-cost">playing {side.group} \u00b7 {side.calls} model call'
        f'{plural} \u00b7 {side.latency_s:.0f}s</div></div>',
        unsafe_allow_html=True)
    st.markdown(_flow_html(side, moment), unsafe_allow_html=True)
    if side.tests:
        st.plotly_chart(_test_chart(side), use_container_width=True,
                        key=f"tests_{moment.key}_{'ma' if side.is_team else 'sa'}")
    st.markdown(_stat_note(side, moment), unsafe_allow_html=True)


def _pick_card(side: Side) -> None:
    st.markdown(
        f'<div class="cm-pick"><small>played</small>{side.label}</div>',
        unsafe_allow_html=True)
    words = side.rationale.strip()
    if words:
        if len(words) > 215:
            words = words[:212].rsplit(" ", 1)[0] + "…"
        st.markdown(f'<div class="cm-quote">“{words}”</div>',
                    unsafe_allow_html=True)
        if "best overall:" in words.lower():
            st.markdown(
                '<div class="cm-muted" style="margin-top:0.25rem">The fine-tuned model '
                'answers in the format it was trained on — role shortlists and a '
                'verdict, written in its own menu ids, with no prose. That is also why '
                'it is cheap: 64 output tokens against 107.</div>',
                unsafe_allow_html=True)


def _step_decide(moment: Moment) -> None:
    st.markdown(cm.step(2, "How each of them decided"), unsafe_allow_html=True)
    left, right = st.columns(2, gap="large")
    with left:
        _side_column(moment.single, moment)
    with right:
        _side_column(moment.team, moment)

    if moment.uses_tool:
        by_id = {c["shot_id"]: c for c in moment.team.decision.candidates}
        best = max(moment.team.tests, key=lambda t: t.value, default=None)
        played = next((t for t in moment.team.tests if t.chosen), None)
        if best is not None and played is not None and best.value > played.value:
            better = sum(1 for t in moment.team.tests if t.value > played.value)
            sa_played = next((t for t in moment.single.tests if t.chosen), None)
            sa_note = ""
            if sa_played is not None and sa_played.value == max(
                    t.value for t in moment.single.tests):
                sa_note = (" The single agent, holding the same tool, played the best "
                           "shot it had measured.")
            st.markdown(
                f'<div class="cm-lead" style="margin-top:0.8rem">The team measured '
                f'<b>{short_shot(by_id.get(best.shot_id))}</b> at <b>{best.value:.2f}</b> '
                f'and played <b>{short_shot(by_id.get(played.shot_id))}</b> at '
                f'<b>{played.value:.2f}</b> instead — it had tested '
                f'<b>{better} better shots</b> — because every specialist had '
                f'nominated that one. Consensus overruled the measurement.{sa_note}</div>',
                unsafe_allow_html=True)


# --------------------------------------------------------------------------- step 3


def _replayed_pot(side: Side) -> list[str]:
    """Which balls this side's stroke actually sank, straight from the log."""
    return sorted((side.decision.raw["outcome"].get("potted") or {}), key=int)


def _step3_lead(moment: Moment) -> str:
    """What to watch in the two clips - not the same thing in both duels.

    When the strokes pot different balls the clips speak for themselves. When they
    pot the *same* ball and differ only in speed, nothing visible separates them
    until the cue ball stops, so the sentence has to point at the ring.
    """
    mine, theirs = _replayed_pot(moment.single), _replayed_pot(moment.team)
    if mine and mine == theirs:
        return (f"They differ by <b>{moment.difference}</b> \u2014 and <b>both pot the "
                f"{', '.join(mine)}</b>. What separates them is where the cue ball "
                f"<b>stops</b>, ringed at the end of each clip: that is the table the "
                f"next shot inherits.")
    return (f"They differ by <b>{moment.difference}</b>. Watch what that is worth "
            f"\u2014 each clip rests on the table it leaves behind.")


def _step_play(moment: Moment) -> None:
    st.markdown(cm.step(3, "The same table, two strokes"), unsafe_allow_html=True)
    st.markdown(
        f'<div class="cm-lead">{_step3_lead(moment)}</div>',
        unsafe_allow_html=True)
    cols = st.columns(2, gap="large")
    for col, side in zip(cols, moment.sides()):
        with col:
            tag = "team" if side.is_team else "single"
            _show(f"{moment.key}_{tag}_shot.gif")


# --------------------------------------------------------------------------- step 4


def _step_finish(moment: Moment) -> None:
    st.markdown(cm.step(4, "How the game ended"), unsafe_allow_html=True)
    n = max(len(s.endgame) for s in moment.sides())
    st.markdown(
        f'<div class="cm-lead">From that one choice, the rest of the game is only '
        f'<b>{n} shots</b>. Here it is, both sides at once.</div>',
        unsafe_allow_html=True)
    cols = st.columns(2, gap="large")
    for col, side in zip(cols, moment.sides()):
        with col:
            tag = "team" if side.is_team else "single"
            _show(f"{moment.key}_{tag}_endgame.gif")
            kind = "win" if side.won else "loss"
            st.markdown(
                f'<div class="cm-verdict cm-verdict-{kind}">{side.who} '
                f'{side.result_text}</div>', unsafe_allow_html=True)


# ----------------------------------------------------------------------------- page


def render(key: str) -> None:
    """Draw one whole duel."""
    moment = load_moment(key)
    st.markdown(cm.eight_ball(f"{moment.title} · {moment.subtitle}"),
                unsafe_allow_html=True)
    st.markdown('<div class="cm-rail"></div>', unsafe_allow_html=True)

    _step_position(moment)
    st.markdown("<div style='height:0.9rem'></div>", unsafe_allow_html=True)
    _step_decide(moment)
    st.markdown("<div style='height:0.9rem'></div>", unsafe_allow_html=True)
    _step_play(moment)
    st.markdown("<div style='height:0.9rem'></div>", unsafe_allow_html=True)
    _step_finish(moment)

    st.markdown(
        '<div class="cm-muted" style="margin-top:1.1rem">One game shows the mechanism, '
        'not the result. The win rates behind it come from 120 games per system; '
        'every shot here is replayed from the archived logs of those runs.</div>',
        unsafe_allow_html=True)
