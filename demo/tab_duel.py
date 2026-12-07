"""One duel, shown as four steps: the position, the two answers, the shots, the ending.

The view is deliberately picture-first. Everything it draws comes from the archived
logs and from pictures built ahead of time by ``experiments/build_demo_media.py``, so
nothing here needs a model, a GPU, a network or the physics engine.
"""

from __future__ import annotations

from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

from cuemind.demo import theme as cm
from cuemind.demo.compare import shot_key
from cuemind.demo.moments import Moment, Side, load_moment

MEDIA = Path(__file__).resolve().parent / "media"

#: What each specialist is asked to optimise, in the words the demo uses out loud.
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
        textposition="outside", textfont=dict(size=11, color="#333333"),
        hoverinfo="skip", cliponaxis=False))
    fig.update_layout(
        height=42 * len(tests) + 70, margin=dict(l=4, r=70, t=28, b=24),
        paper_bgcolor=cm.CREAM, plot_bgcolor=cm.CREAM, showlegend=False,
        title=dict(text="What the simulator measured", font=dict(size=12, color="#333333"),
                   x=0, xanchor="left"),
        xaxis=dict(showgrid=True, gridcolor="#DED8C6", zeroline=False,
                   tickfont=dict(size=10, color="#555555"), range=[0, max(
                       [t.value for t in tests] + [1]) * 1.28]),
        yaxis=dict(tickfont=dict(size=11, color="#333333")))
    return fig


def _single_column(side: Side, moment: Moment) -> None:
    st.markdown(
        f'<div class="cm-side {_side_class(side)}"><h3>{side.who}</h3>'
        f'<div class="cm-cost">playing {side.group} · {side.calls} model call'
        f'{"s" if side.calls != 1 else ""} · {side.latency_s:.0f}s</div></div>',
        unsafe_allow_html=True)
    if side.tests:
        st.markdown(
            '<div class="cm-flow"><b>read the menu</b> → <b>shortlist</b> → '
            f'<b>test {len(side.tests)} in the simulator</b> → <b>choose</b></div>',
            unsafe_allow_html=True)
        st.plotly_chart(_test_chart(side), use_container_width=True,
                        key=f"tests_{moment.key}_{'ma' if side.is_team else 'sa'}")
    else:
        st.markdown('<div class="cm-flow"><b>read the menu</b> → <b>choose</b>'
                    '</div>', unsafe_allow_html=True)
    _pick_card(side)


def _team_column(side: Side, moment: Moment) -> None:
    st.markdown(
        f'<div class="cm-side {_side_class(side)}"><h3>{side.who}</h3>'
        f'<div class="cm-cost">playing {side.group} · {side.calls} model calls · '
        f'{side.latency_s:.0f}s</div></div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="cm-flow"><b>three specialists nominate</b> → '
        + ('<b>the shortlist is tested</b> → ' if side.tests else '')
        + '<b>a coordinator decides</b></div>', unsafe_allow_html=True)

    cols = st.columns(3, gap="small")
    by_id = {c["shot_id"]: c for c in side.decision.candidates}
    for col, (role, picks) in zip(cols, side.shortlists.items()):
        with col:
            names = [short_shot(by_id.get(n.shot_id), n.shot_id) for n in picks]
            items = "".join(f"<span>· {t}</span><br>" for t in names)
            st.markdown(
                f'<div class="cm-spec"><b>{role}</b><br>'
                f'<span style="font-size:0.72rem">{ROLE_BLURB.get(role, "")}</span><br>'
                f'<div style="margin-top:0.25rem">{items}</div></div>',
                unsafe_allow_html=True)
    st.markdown('<div class="cm-arrow">▼</div>', unsafe_allow_html=True)
    if side.tests:
        st.plotly_chart(_test_chart(side), use_container_width=True,
                        key=f"tests_{moment.key}_ma")
    _pick_card(side)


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
        _single_column(moment.single, moment)
    with right:
        _team_column(moment.team, moment)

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


def _step_play(moment: Moment) -> None:
    st.markdown(cm.step(3, "The same table, two strokes"), unsafe_allow_html=True)
    st.markdown(
        f'<div class="cm-lead">They differ by <b>{moment.difference}</b>. Watch what '
        f'that is worth — each clip rests on the table it leaves behind.</div>',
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
