"""The presentation deck's visual language, so the demo and the slides look like one thing.

Every value here is read off the deck's own theme (``CueMind - Google Slides.pptx``):
a deep felt green, a cream text ink, a gold accent for numerals and emphasis, and the
wood of the rail. Keeping them in one module means the demo cannot drift from the
slides, and a colour can be changed in exactly one place.

The categorical colours for charts are a separate, validated pair - see
:data:`SERIES` - because deck accents are chosen to look good, not to stay separable
for colourblind viewers.
"""

from __future__ import annotations

from typing import Final

# --------------------------------------------------------------------------- surfaces
FELT: Final = "#0F4D38"
"""Slide background: the cloth."""

FELT_LIGHT: Final = "#275E4B"
"""Lit centre of the cloth, used for raised cards."""

FELT_DEEP: Final = "#0B3A2A"
"""Shadowed cloth, used behind recessed panels."""

INK_DEEP: Final = "#16231E"
"""Near-black green; the darkest surface on the deck."""

RAIL: Final = "#7B4F2A"
"""The table's wooden rail."""

RAIL_DARK: Final = "#5B3A1E"
"""Shadowed edge of the rail."""

# ------------------------------------------------------------------------------- inks
CREAM: Final = "#F4EEDD"
"""Body text on felt."""

CREAM_BRIGHT: Final = "#FAF9F5"
"""Headings on felt."""

SAGE: Final = "#B8CFC2"
"""Secondary text and captions on felt."""

MIST: Final = "#D7E5DC"
"""Hairlines, dividers and table borders."""

# ---------------------------------------------------------------------------- accents
GOLD: Final = "#F2C12E"
"""The deck's accent: step numerals, the current item, the winning answer."""

SKY: Final = "#9ECFFF"
"""Cool accent, used for the reference player."""

APRICOT: Final = "#FFB685"
"""Warm accent, used sparingly for warnings."""

# ------------------------------------------------------------- categorical for charts
#: Single agent, team, no-LLM - the same three series the report's Figure 1 uses, so
#: the demo and the paper cannot disagree about which colour means what.
#:
#: These are for **cream panels**, not for the felt: deck accents are picked to look
#: good, not to stay separable for colourblind readers, and the felt is too dark a
#: surface for a categorical ramp. Checked with the dataviz skill's validator against
#: the cream surface: the SA/MA pair passes every gate (all-pairs CVD dE 26.6 protan,
#: 31.8 tritan; normal-vision 35.2), with one documented relief - orange sits at 2.48:1
#: against cream, under the 3:1 bar, so every chart carries direct value labels.
#:
#: ``bot`` is deliberately a neutral rather than a third categorical hue: the no-LLM
#: players are a reference, not a peer series. It therefore always ships with its own
#: marker shape (diamond) and a direct label, never colour alone.
SERIES: Final = {
    "sa": "#257de0",
    "ma": "#f47230",
    "bot": "#5c5c5c",
}

#: Lighter variants of :data:`SERIES`, for chips that sit on the felt.
SERIES_ON_FELT: Final = {
    "sa": "#6FB1FF",
    "ma": "#FFA14A",
    "bot": "#CFE3D8",
}

#: Win / loss, used for result stamps. Never colour alone - always with a word.
RESULT: Final = {
    "win": "#5FD3A0",
    "loss": "#FF8A80",
    "unfinished": SAGE,
}


def series_color(family: str, on_felt: bool = False) -> str:
    """Colour for a ladder family (``sa``, ``ma`` or ``bot``).

    Args:
        family: the ladder family.
        on_felt: True for chips drawn on the felt background, False for charts on a
            cream panel. The two sets are tuned for their own surface.
    """
    table = SERIES_ON_FELT if on_felt else SERIES
    return table.get(family, SAGE)


def css() -> str:
    """Streamlit style block that dresses the app in the deck's theme.

    Returns a complete ``<style>`` element; pass it to ``st.markdown`` with
    ``unsafe_allow_html=True``.
    """
    return f"""
<style>
  .stApp {{
    background:
      radial-gradient(ellipse at 50% 38%, {FELT_LIGHT} 0%, {FELT} 55%, {FELT_DEEP} 100%);
    color: {CREAM};
  }}
  /* The demo is read from across a room, so the whole page runs a size up. Everything
     below is in rem, which makes this the single knob that scales all of it. */
  html {{ font-size: 19px; }}
  .stApp, .stApp p, .stApp li, .stApp label, .stApp span {{
    font-family: Arial, Helvetica, sans-serif;
  }}
  .stApp p, .stApp li {{ font-size: 1.02rem; line-height: 1.55; }}
  .stApp h2 {{ font-size: 2.0rem; }}
  .stApp h3 {{ font-size: 1.25rem; }}
  .stTabs [data-baseweb="tab"] {{ font-size: 1.05rem; padding: 0.6rem 1.1rem; }}
  .stApp h1, .stApp h2, .stApp h3, .stApp h4 {{
    color: {CREAM_BRIGHT}; font-family: Arial, Helvetica, sans-serif;
    letter-spacing: -0.01em;
  }}
  .cm-eyebrow {{
    color: {GOLD}; font-weight: 700; font-size: 0.9rem;
    letter-spacing: 0.18em; text-transform: uppercase;
  }}
  .cm-step {{
    color: {GOLD}; font-weight: 700; font-size: 1.7rem;
    line-height: 1; margin-right: 0.6rem;
  }}
  .cm-card {{
    background: {FELT_DEEP}; border: 1px solid rgba(215,229,220,0.18);
    border-radius: 10px; padding: 0.7rem 0.85rem; height: 100%;
  }}
  .cm-card-hot {{ border-color: {GOLD}; box-shadow: 0 0 0 1px {GOLD} inset; }}
  .cm-chip {{
    display: inline-block; border-radius: 999px; padding: 0.12rem 0.6rem;
    font-size: 0.74rem; font-weight: 700; margin: 0.12rem 0.2rem 0.12rem 0;
    border: 1px solid rgba(215,229,220,0.35);
  }}
  .cm-sa {{ background: rgba(111,177,255,0.16); color: {SERIES_ON_FELT['sa']};
            border-color: {SERIES_ON_FELT['sa']}; }}
  .cm-ma {{ background: rgba(255,161,74,0.16); color: {SERIES_ON_FELT['ma']};
            border-color: {SERIES_ON_FELT['ma']}; }}
  .cm-bot {{ background: rgba(207,227,216,0.14); color: {MIST};
             border-color: {MIST}; }}
  .cm-win {{ color: {RESULT['win']}; font-weight: 700; }}
  .cm-loss {{ color: {RESULT['loss']}; font-weight: 700; }}
  .cm-muted {{ color: {SAGE}; font-size: 0.93rem; line-height: 1.5; }}
  .cm-quote {{
    color: {CREAM}; font-size: 0.97rem; line-height: 1.45;
    border-left: 2px solid {GOLD}; padding-left: 0.6rem; margin: 0.35rem 0 0 0;
  }}
  /* ------- the duel view: two systems, side by side ------------------------ */
  .cm-side {{
    border-radius: 14px; padding: 0.7rem 0.85rem 0.85rem 0.85rem; height: 100%;
    border: 1px solid rgba(215,229,220,0.18); background: rgba(11,58,42,0.55);
  }}
  .cm-side-sa {{ border-top: 3px solid {SERIES['sa']}; }}
  .cm-side-ma {{ border-top: 3px solid {SERIES['ma']}; }}
  .cm-side h3 {{ margin: 0; font-size: 1.05rem; }}
  .cm-side-sa h3 {{ color: {SERIES_ON_FELT['sa']}; }}
  .cm-side-ma h3 {{ color: {SERIES_ON_FELT['ma']}; }}
  .cm-cost {{
    font-size: 0.86rem; color: {SAGE}; letter-spacing: 0.05em; text-transform: uppercase;
  }}
  .cm-pick {{
    margin-top: 0.55rem; padding: 0.5rem 0.65rem; border-radius: 10px;
    background: rgba(242,193,46,0.10); border: 1px solid rgba(242,193,46,0.45);
    font-size: 1.05rem; font-weight: 700; color: {CREAM_BRIGHT};
  }}
  .cm-pick small {{
    display: block; font-weight: 500; font-size: 0.72rem; color: {SAGE};
    text-transform: uppercase; letter-spacing: 0.07em; margin-bottom: 0.18rem;
  }}
  .cm-spec {{
    border-radius: 9px; padding: 0.42rem 0.55rem; margin-bottom: 0.3rem;
    background: rgba(215,229,220,0.07); border-left: 3px solid rgba(215,229,220,0.35);
  }}
  .cm-spec b {{
    color: {CREAM_BRIGHT}; font-size: 0.76rem; text-transform: uppercase;
    letter-spacing: 0.06em;
  }}
  .cm-spec span {{ color: {SAGE}; font-size: 0.8rem; }}
  .cm-arrow {{ text-align: center; color: {GOLD}; font-size: 1.2rem; margin: 0.1rem 0; }}
  .cm-flow {{
    display: flex; align-items: center; gap: 0.35rem; flex-wrap: wrap;
    font-size: 0.76rem; color: {SAGE}; margin: 0.4rem 0 0.15rem 0;
  }}
  .cm-flow b {{
    color: {CREAM_BRIGHT}; background: rgba(215,229,220,0.10); border-radius: 6px;
    padding: 0.16rem 0.44rem; font-weight: 600;
  }}
  .cm-verdict {{
    margin-top: 0.5rem; border-radius: 10px; padding: 0.5rem 0.7rem; font-weight: 700;
    font-size: 1.2rem; text-align: center; letter-spacing: 0.05em;
  }}
  .cm-verdict-win {{
    background: rgba(95,211,160,0.14); color: {RESULT['win']};
    border: 1px solid rgba(95,211,160,0.5);
  }}
  .cm-verdict-loss {{
    background: rgba(255,138,128,0.13); color: {RESULT['loss']};
    border: 1px solid rgba(255,138,128,0.5);
  }}
  .cm-shotchip {{
    display: inline-block; margin: 0.12rem 0.2rem 0.12rem 0; padding: 0.2rem 0.5rem;
    border-radius: 999px; font-size: 0.88rem; border: 1px solid rgba(215,229,220,0.25);
    color: {SAGE}; background: rgba(215,229,220,0.06);
  }}
  .cm-shotchip-sa {{
    border-color: {SERIES_ON_FELT['sa']}; color: {SERIES_ON_FELT['sa']};
    background: rgba(111,177,255,0.16); font-weight: 700;
  }}
  .cm-shotchip-ma {{
    border-color: {SERIES_ON_FELT['ma']}; color: {SERIES_ON_FELT['ma']};
    background: rgba(255,161,74,0.16); font-weight: 700;
  }}
  .cm-lead {{
    font-size: 1.14rem; color: {CREAM}; line-height: 1.55; margin: 0.3rem 0 0.6rem 0;
  }}
  .cm-lead b {{ color: {GOLD}; }}
  /* ---- the decision pipeline, drawn top-down ------------------------------ */
  .cm-flowchart {{ margin: 0.2rem 0 0.4rem 0; }}
  .cm-node {{
    border-radius: 12px; padding: 0.6rem 0.8rem;
    background: rgba(215,229,220,0.08); border: 1px solid rgba(215,229,220,0.22);
    opacity: 0; animation: cmRise 0.5s ease-out forwards;
  }}
  .cm-node-k {{
    font-size: 0.78rem; letter-spacing: 0.08em; text-transform: uppercase;
    color: {SAGE}; margin-bottom: 0.2rem;
  }}
  .cm-node-v {{ font-size: 1.02rem; color: {CREAM_BRIGHT}; line-height: 1.35; }}
  .cm-node-v em {{ color: {SAGE}; font-style: normal; font-size: 0.92rem; }}
  .cm-node-menu {{ border-left: 4px solid {MIST}; }}
  .cm-node-model {{ border-left: 4px solid {GOLD}; background: rgba(242,193,46,0.10); }}
  .cm-node-tool {{ border-left: 4px solid {SKY}; background: rgba(158,207,255,0.10); }}
  .cm-node-out {{
    border-left: 4px solid {GOLD}; background: rgba(242,193,46,0.16);
    border-color: rgba(242,193,46,0.5);
  }}
  .cm-node-sa {{ border-left-color: {SERIES_ON_FELT['sa']}; }}
  .cm-node-ma {{ border-left-color: {SERIES_ON_FELT['ma']}; }}
  /* the connector between two stages, with a pulse that travels down it */
  .cm-pipe {{
    width: 3px; height: 1.5rem; margin: 0 auto; position: relative;
    background: rgba(215,229,220,0.3); border-radius: 2px; overflow: hidden;
  }}
  .cm-pipe::after {{
    content: ""; position: absolute; left: 0; width: 100%; height: 60%;
    background: linear-gradient(180deg, transparent, {GOLD}, transparent);
    animation: cmFlow 2.2s ease-in-out infinite;
  }}
  .cm-fan {{ display: flex; gap: 0.45rem; }}
  /* min-width:0 or a long shot name refuses to shrink and pushes the row past the
     column edge - flex items default to min-width:auto. */
  .cm-fan > * {{ flex: 1 1 0; min-width: 0; padding: 0.5rem 0.55rem; }}
  .cm-flowchart, .cm-node {{ max-width: 100%; box-sizing: border-box; }}
  .cm-node-v, .cm-spec-pick {{ overflow-wrap: anywhere; }}
  .cm-spec-head {{
    font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.07em;
    color: {CREAM_BRIGHT}; font-weight: 700;
  }}
  .cm-spec-why {{ font-size: 0.74rem; color: {SAGE}; margin-bottom: 0.25rem; }}
  .cm-spec-pick {{ font-size: 0.85rem; color: {CREAM}; line-height: 1.5; }}
  .cm-stat {{
    margin-top: 0.45rem; border-radius: 10px; padding: 0.45rem 0.7rem;
    border: 1px dashed rgba(158,207,255,0.6); background: rgba(158,207,255,0.09);
    font-size: 0.95rem; color: {CREAM};
  }}
  .cm-stat b {{ color: {SKY}; }}
  .cm-agree {{ color: {RESULT['win']}; font-weight: 700; }}
  .cm-disagree {{ color: {RESULT['loss']}; font-weight: 700; }}
  @keyframes cmRise {{
    from {{ opacity: 0; transform: translateY(10px); }}
    to   {{ opacity: 1; transform: translateY(0); }}
  }}
  @keyframes cmFlow {{
    0%   {{ top: -60%; opacity: 0; }}
    25%  {{ opacity: 1; }}
    100% {{ top: 100%; opacity: 0; }}
  }}
  @media (prefers-reduced-motion: reduce) {{
    .cm-node {{ animation: none; opacity: 1; }}
    .cm-pipe::after {{ animation: none; opacity: 0.5; }}
  }}
  .cm-rail {{
    height: 6px; border-radius: 3px; margin: 0.2rem 0 0.9rem 0;
    background: linear-gradient(90deg, {RAIL_DARK}, {RAIL}, {RAIL_DARK});
  }}
  /* An upright table is tall, so cap its height against the viewport rather than the
     column: two must sit side by side and both be readable without scrolling, on
     whatever screen the talk is given from. */
  .stApp [data-testid="stImage"] img {{
    /* The binding constraint on how big a table is drawn. The pictures are 560x1130,
       so at this cap they are still being scaled *down* on any screen up to about
       1440 tall - raising it costs no sharpness, only vertical room. Keep the whole
       of a step (heading, lead line, two tables) inside one screen. */
    max-height: 76vh; max-width: 100%;
    /* !important because Streamlit's own rule sets an explicit width, and a width
       alongside a height cap is what stretches a picture out of shape. */
    width: auto !important; height: auto !important; object-fit: contain;
    display: block; margin: 0 auto; border-radius: 8px;
  }}
  .stApp [data-testid="stImage"] {{ display: flex; justify-content: center; }}
  .stApp [data-testid="stMetricValue"] {{ color: {GOLD}; }}
  .stApp [data-testid="stMetricLabel"] {{ color: {SAGE}; }}
  .stTabs [data-baseweb="tab"] {{ color: {SAGE}; }}
  .stTabs [aria-selected="true"] {{ color: {GOLD}; }}
  .stDataFrame {{ border-radius: 8px; overflow: hidden; }}
</style>
"""


def eight_ball(label: str) -> str:
    """The deck's 8-ball eyebrow badge, as inline HTML."""
    return (
        f'<span style="display:inline-flex;align-items:center;gap:0.5rem">'
        f'<span style="width:1.15rem;height:1.15rem;border-radius:50%;background:#111;'
        f'color:#fff;font-size:0.62rem;font-weight:700;display:inline-flex;'
        f'align-items:center;justify-content:center;border:1px solid #333">8</span>'
        f'<span class="cm-eyebrow">{label}</span></span>'
    )


def step(number: int, text: str) -> str:
    """A numbered step in the deck's style (gold numeral, cream text)."""
    return (f'<div style="margin:0.15rem 0 0.35rem 0">'
            f'<span class="cm-step">{number}</span>'
            f'<span style="font-size:0.98rem">{text}</span></div>')
