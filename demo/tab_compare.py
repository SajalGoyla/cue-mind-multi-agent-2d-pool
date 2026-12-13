"""The demo's headline view: one seed, one position, every system's answer.

Laid out as the three steps on the deck's demo slide:

    1. Pick a table and show the shot menu with its simulator numbers.
    2. Show the single agent's and the team's choices, with their reasoning.
    3. Replay a split game and point at the decision that changed the outcome.

Everything on screen is read from the archived per-shot traces, so this view needs no
model, no GPU and no network - which is also why it is the fallback when a live model
misbehaves during the talk.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from cuemind.candidates.model import Candidate
from cuemind.demo import (
    Pick,
    RawLogIndex,
    SeedComparison,
    SharedPoint,
    compare_seed,
    shot_label,
)
from cuemind.demo import theme as T
from cuemind.sim.state import TableState
from cuemind.viz.table_plot import table_figure

ROOT = Path(__file__).resolve().parents[1]
SEED_FILE = ROOT / "demo" / "demo_seed.json"


# --------------------------------------------------------------------------- loading
@st.cache_resource(show_spinner=False)
def _index() -> RawLogIndex:
    """One archive index per process; Streamlit reruns must not rescan the zips."""
    return RawLogIndex()


@st.cache_resource(show_spinner=False)
def _comparison(seed: int, order: str) -> SeedComparison:
    return compare_seed(seed, _index(), order=order)  # type: ignore[arg-type]


def chosen_seed() -> tuple[int, str, dict[str, Any]]:
    """The seed selected by ``experiments/pick_demo_seed.py``, with its score."""
    if SEED_FILE.exists():
        data = json.loads(SEED_FILE.read_text(encoding="utf-8"))
        return int(data["seed"]), str(data["order"]), data
    return 9025, "system", {}


# ----------------------------------------------------------------------------- pieces
def _chip(pick_or_spec: Any, extra: str = "") -> str:
    """A system's name as a coloured chip, SA / MA / no-LLM."""
    spec = getattr(pick_or_spec, "spec", pick_or_spec)
    css = {"sa": "cm-sa", "ma": "cm-ma", "bot": "cm-bot"}[spec.family]
    return f'<span class="cm-chip {css}">{spec.label}{extra}</span>'


def _result_word(won: bool | None) -> str:
    if won is None:
        return '<span class="cm-muted">unfinished</span>'
    return ('<span class="cm-win">WON</span>' if won
            else '<span class="cm-loss">lost</span>')


def _menu_frame(point: SharedPoint) -> pd.DataFrame:
    """The menu as the forecast systems saw it: every number they were given."""
    rows = []
    for c in point.menu:
        r = c.get("rollouts") or {}
        g = c.get("geometry") or {}
        rows.append({
            "Shot": shot_label(
                (c.get("shot_type", ""), c.get("target_ball", ""), c.get("pocket"),
                 c.get("power_label", ""), c.get("spin_label", ""))),
            "Pots": f"{float(r.get('p_pot', 0)) * 100:.0f}%",
            "Scratch": f"{float(r.get('p_scratch', 0)) * 100:.0f}%",
            "Keeps turn": f"{float(r.get('p_keep_turn', 0)) * 100:.0f}%",
            "Next shot": round(float(r.get("next_ease", 0.0)), 2),
            "Cut": f"{float(g.get('cut_deg', 0)):.0f}°",
        })
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------- the steps
def _step1(cmp: SeedComparison, point: SharedPoint) -> None:
    st.markdown(T.step(1, "Pick a table and show the shot menu with its simulator numbers."),
                unsafe_allow_html=True)

    state = TableState.model_validate(point.state)
    cands = [Candidate.model_validate(c) for c in point.menu]
    left, right = st.columns([1, 1.3])
    with left:
        st.plotly_chart(
            table_figure(state, cands,
                         title=f"Seed {cmp.seed} · shot {point.shot_index}"),
            use_container_width=False)
    with right:
        st.markdown(
            f'<span class="cm-muted">Every player below is handed this same menu of '
            f'<b>{len(point.menu)} legal shots</b> with the simulator’s numbers. '
            f'Nobody is asked for an angle or a speed: code enumerates the shots, the '
            f'model only picks one.</span>', unsafe_allow_html=True)
        st.dataframe(_menu_frame(point), hide_index=True, height=330,
                     use_container_width=True)
        a = point.agreement
        if a:
            same = len(a.identical_strokes)
            st.markdown(
                f'<span class="cm-muted">Checked, not assumed: <b>{same}</b> of '
                f'{len(point.picks)} systems were offered exactly these strokes. '
                + (f'{", ".join(a.different_menu)} gets a geometric menu by design '
                   f'(it never sees a simulation).' if a.different_menu else '')
                + f' Position hash <code>{point.state_hash[7:21]}</code>.</span>',
                unsafe_allow_html=True)


#: A fine-tuned model answers in the teacher's compact format rather than in prose:
#: role shortlists and a verdict, no explanation. Worth naming on screen, because it
#: otherwise reads as a broken answer.
_TERSE_ANSWER = "best overall:"


def _rationale_block(p: Pick) -> str:
    """One system's reasoning, quoted from its log."""
    words = p.rationale.strip()
    if not words:
        return '<div class="cm-muted">No rationale logged — this player has no LLM.</div>'
    note = ""
    if _TERSE_ANSWER in words.lower():
        note = ('<div class="cm-muted" style="margin-top:0.25rem">Fine-tuned models '
                'answer in the teacher’s compact format — shortlists and a '
                'verdict, no prose. That is also why they are cheaper: 64 output '
                'tokens against 107.</div>')
    if len(words) > 230:
        words = words[:227].rsplit(" ", 1)[0] + "…"
    return f'<div class="cm-quote">“{words}”</div>{note}'


def _step2(cmp: SeedComparison, point: SharedPoint) -> None:
    st.markdown(T.step(2, "Show the single agent’s and the team’s choices, "
                          "with their reasoning."), unsafe_allow_html=True)

    groups = point.by_key()
    headline = (f"All {len(point.picks)} chose the same ball and the same pocket — they "
                f"differ only in speed and spin. That is the study's error analysis in "
                f"one screen: the prompted models pick the right pot and the wrong "
                f"stroke, and speed and spin are 48–65% of the value they lose."
                if point.same_ball
                else f"{len(groups)} genuinely different shots.")
    st.markdown(f'<span class="cm-muted">One position, '
                f'<b>{len(groups)} different answers</b>. {headline}</span>',
                unsafe_allow_html=True)

    cols = st.columns(len(groups))
    for col, (key, picks) in zip(cols, groups.items()):
        entry = point.menu_entry(key) or {}
        r = entry.get("rollouts") or {}
        with col:
            best = max(
                (float((point.menu_entry(k) or {}).get("rollouts", {}).get("next_ease", 0))
                 for k in groups), default=0.0)
            hot = float(r.get("next_ease", 0.0)) >= best and best > 0
            st.markdown(
                f'<div class="cm-card {"cm-card-hot" if hot else ""}">'
                f'<div style="font-weight:700;font-size:0.95rem;color:{T.CREAM_BRIGHT}">'
                f'{shot_label(key)}</div>'
                f'<div class="cm-muted" style="margin:0.25rem 0 0.5rem 0">'
                f'pots {float(r.get("p_pot", 0)) * 100:.0f}% · '
                f'scratch {float(r.get("p_scratch", 0)) * 100:.0f}% · '
                f'next shot {float(r.get("next_ease", 0)):.2f}</div>'
                + "".join(_chip(p) for p in picks)
                + '</div>', unsafe_allow_html=True)

    st.markdown(
        '<div class="cm-muted" style="margin:0.5rem 0 0.2rem 0">In their own words. '
        'Each quote names shots by <i>that system’s</i> menu ids — the menu is '
        'shuffled before every decision, so compare the strokes above, never the '
        'ids.</div>', unsafe_allow_html=True)

    # Reasoning, read in the system's own words.
    focus = _default_focus(point)
    interesting = [p for p in point.picks if p.spec.label in focus]
    rcols = st.columns(len(interesting) or 1)
    for col, p in zip(rcols, interesting):
        with col:
            st.markdown(_chip(p), unsafe_allow_html=True)
            st.markdown(_rationale_block(p), unsafe_allow_html=True)
            if p.tests:
                _tool_table(p)
            elif p.shortlists:
                _specialists(p)
            if p.calls:
                st.markdown(f'<span class="cm-muted">{p.calls:.0f} model call'
                            f'{"s" if p.calls != 1 else ""} · '
                            f'{p.latency_s:.0f}s</span>', unsafe_allow_html=True)


def _default_focus(point: SharedPoint) -> list[str]:
    """Which systems to read aloud: the plain pair, the trained pair, the tool pair."""
    wanted = ["3B + forecasts (SA)", "3B + forecasts (MA)",
              "3B + LoRA (SA)", "32B + shot-test tool (SA)"]
    have = {p.spec.label for p in point.picks}
    return [w for w in wanted if w in have]


def _tool_table(p: Pick) -> None:
    """The six exact simulator tests this decision was allowed, best first."""
    st.markdown('<span class="cm-muted">Shot-test tool — each row was actually '
                'played in the simulator before choosing:</span>',
                unsafe_allow_html=True)
    rows = [{
        "Shot": t["shot_id"] + (" ← chose" if t["shot_id"] == p.shot_id else ""),
        "Potted": "yes" if t.get("potted") else "no",
        "Foul": t.get("foul") or "-",
        "Keeps turn": "yes" if t.get("keep_turn") else "no",
        "Value": round(float(t.get("value", 0)), 2),
    } for t in p.tests]
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True,
                 height=min(38 * (len(rows) + 1), 250))


def _specialists(p: Pick) -> None:
    """What each role nominated, and whether the coordinator was needed."""
    st.markdown('<span class="cm-muted">Specialists nominated:</span>',
                unsafe_allow_html=True)
    for role, picks in p.shortlists.items():
        ids = ", ".join(x["shot_id"] for x in picks)
        st.markdown(f'<span class="cm-muted">· <b>{role}</b>: {ids}</span>',
                    unsafe_allow_html=True)
    verdict = ("all three agreed, coordinator skipped" if p.unanimous
               else "coordinator broke the tie")
    st.markdown(f'<span class="cm-muted">{verdict}</span>', unsafe_allow_html=True)


def _fanout_chart(cmp: SeedComparison) -> go.Figure:
    """Where that one position led: every system's game, in ladder order.

    Won and lost are written out beside each marker, never carried by colour alone;
    marker shape separates single agent, team and the no-LLM players.
    """
    games = sorted(cmp.games, key=lambda g: (g.spec.rung, g.spec.family != "sa"))
    labels = [g.spec.label for g in games]

    fig = go.Figure()
    # Alternating bands group the rungs, so "one technique per step" reads at a glance.
    for i, g in enumerate(games):
        if g.spec.rung % 2 == 0:
            fig.add_shape(type="rect", xref="paper", x0=0, x1=1,
                          y0=i - 0.5, y1=i + 0.5, layer="below",
                          fillcolor="#ebe4d0", line_width=0)

    for family, marker, name in (("sa", "circle", "single agent"),
                                 ("ma", "square", "team"),
                                 ("bot", "diamond", "no LLM")):
        rows = [(i, g) for i, g in enumerate(games) if g.spec.family == family]
        if not rows:
            continue
        fig.add_trace(go.Scatter(
            x=[g.n_shots for _, g in rows], y=[labels[i] for i, _ in rows],
            mode="markers+text", name=name,
            marker=dict(size=13, symbol=marker, color=T.series_color(family),
                        line=dict(color="#ffffff", width=1.2)),
            text=[("<b>WON</b>" if g.won else "lost") for _, g in rows],
            textposition="middle right",
            textfont=dict(size=11, color="#191919"),
            hovertemplate="%{y}<br>%{x} shots<extra></extra>"))

    fig.update_layout(
        height=360, margin=dict(l=8, r=62, t=30, b=38),
        paper_bgcolor=T.CREAM, plot_bgcolor=T.CREAM,
        font=dict(family="Arial", size=11, color="#191919"),
        legend=dict(orientation="h", y=1.13, x=0, bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(title="shots the game lasted", gridcolor="#ded7c2",
                   zeroline=False, dtick=2),
        yaxis=dict(categoryorder="array", categoryarray=labels[::-1],
                   showgrid=False, ticklabelposition="outside",
                   automargin=True, ticksuffix="  "))
    return fig


def _step3(cmp: SeedComparison, point: SharedPoint) -> None:
    st.markdown(T.step(3, "Replay the split game and point at the decision that "
                          "changed the outcome."), unsafe_allow_html=True)

    left, right = st.columns([1.15, 1])
    with left:
        st.plotly_chart(_fanout_chart(cmp), use_container_width=True)
    with right:
        rows = cmp.summary_rows()
        st.dataframe(pd.DataFrame(rows), hide_index=True, height=330,
                     use_container_width=True)
    won = len(cmp.winners)
    st.markdown(
        f'<span class="cm-muted">From that one position, <b>{won} of '
        f'{len(cmp.games)}</b> went on to beat the reference player on this table. '
        f'One seed illustrates; it does not prove — the win rates in the report '
        f'come from 120 games per system.</span>', unsafe_allow_html=True)

    later = [p for p in cmp.splits if p.shot_index > point.shot_index]
    if later:
        st.markdown("<div style='height:0.4rem'></div>", unsafe_allow_html=True)
        st.markdown(
            f'<span class="cm-muted">The tables drift apart after this, so later '
            f'comparisons are only fair where two systems happen to reach the same '
            f'position again. That happens <b>{len(later)}</b> more time'
            f'{"s" if len(later) != 1 else ""} in this game:</span>',
            unsafe_allow_html=True)
        pick = st.select_slider(
            "Later shared position", options=[p.shot_index for p in later],
            value=later[0].shot_index, key="cm_later")
        chosen = next(p for p in later if p.shot_index == pick)
        _later_point(chosen)


def _later_point(point: SharedPoint) -> None:
    state = TableState.model_validate(point.state)
    cands = [Candidate.model_validate(c) for c in point.menu]
    left, right = st.columns([1, 1.3])
    with left:
        st.plotly_chart(table_figure(state, cands, title=f"shot {point.shot_index}",
                                     height=420), use_container_width=False)
    with right:
        for key, picks in point.by_key().items():
            entry = point.menu_entry(key) or {}
            r = entry.get("rollouts") or {}
            st.markdown(
                f'<div class="cm-card" style="margin-bottom:0.45rem">'
                f'<b>{shot_label(key)}</b>'
                f'<div class="cm-muted">pots {float(r.get("p_pot", 0)) * 100:.0f}% '
                f'· next shot {float(r.get("next_ease", 0)):.2f}</div>'
                + "".join(_chip(p) for p in picks)
                + "".join(f'<div class="cm-muted" style="margin-top:0.3rem">'
                          f'{p.spec.label}: played it, {p.outcome_text}</div>'
                          for p in picks[:2])
                + '</div>', unsafe_allow_html=True)


# ------------------------------------------------------------------------------ entry
def sidebar_controls() -> tuple[int, str]:
    """Seed and seat-order pickers. Call inside ``st.sidebar``, after the LLM controls.

    Kept out of :func:`render` so the view owns no global chrome and the sidebar's
    widget order stays stable for the app's tests.

    Returns:
        The chosen ``(seed, order)``, defaulting to the seed that
        ``experiments/pick_demo_seed.py`` selected.
    """
    default_seed, default_order, meta = chosen_seed()
    st.markdown("### Table to replay")
    seed = st.number_input("Seed", min_value=9000, max_value=9029,
                           value=default_seed, step=1, key="cm_seed")
    order = st.radio("Who breaks", ["system", "stat"], key="cm_order",
                     index=0 if default_order == "system" else 1,
                     format_func=lambda o: "the system" if o == "system"
                     else "the reference player")
    if meta:
        st.caption(f"Seed {meta['seed']} was chosen by experiments/pick_demo_seed.py, "
                   f"scoring {meta['score']['total']} on published criteria — "
                   f"not picked by hand.")
    return int(seed), str(order)


def render(seed: int | None = None, order: str | None = None) -> None:
    """Draw the whole comparison view for one seed."""
    if seed is None or order is None:
        seed, order, _ = chosen_seed()

    st.markdown(T.eight_ball("demo · one seed, every system"), unsafe_allow_html=True)
    st.markdown("## CueMind, live")
    st.markdown('<div class="cm-rail"></div>', unsafe_allow_html=True)

    cmp = _comparison(int(seed), str(order))
    if cmp.missing:
        st.warning("No archived game for: " + ", ".join(cmp.missing))
    point = cmp.first_decision
    if point is None:
        st.error("No position in this game was faced by more than one system.")
        return

    st.markdown(
        f'<span class="cm-muted">Seed {cmp.seed} fixes the rack, the break and the '
        f'simulator’s random streams, so all <b>{len(cmp.games)}</b> systems below '
        f'meet an identical table and an identical opponent. The first decision of the '
        f'game is therefore a controlled experiment: same position, same menu, '
        f'{len(point.distinct_keys)} different answers.</span>',
        unsafe_allow_html=True)
    st.markdown("---")

    _step1(cmp, point)
    st.markdown("---")
    _step2(cmp, point)
    st.markdown("---")
    _step3(cmp, point)
