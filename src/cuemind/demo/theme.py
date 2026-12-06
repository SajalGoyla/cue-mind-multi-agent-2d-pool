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
  .stApp, .stApp p, .stApp li, .stApp label, .stApp span {{
    font-family: Arial, Helvetica, sans-serif;
  }}
  .stApp h1, .stApp h2, .stApp h3, .stApp h4 {{
    color: {CREAM_BRIGHT}; font-family: Arial, Helvetica, sans-serif;
    letter-spacing: -0.01em;
  }}
  .cm-eyebrow {{
    color: {GOLD}; font-weight: 700; font-size: 0.78rem;
    letter-spacing: 0.18em; text-transform: uppercase;
  }}
  .cm-step {{
    color: {GOLD}; font-weight: 700; font-size: 1.45rem;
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
  .cm-muted {{ color: {SAGE}; font-size: 0.82rem; }}
  .cm-quote {{
    color: {CREAM}; font-size: 0.86rem; line-height: 1.35;
    border-left: 2px solid {GOLD}; padding-left: 0.6rem; margin: 0.35rem 0 0 0;
  }}
  .cm-rail {{
    height: 6px; border-radius: 3px; margin: 0.2rem 0 0.9rem 0;
    background: linear-gradient(90deg, {RAIL_DARK}, {RAIL}, {RAIL_DARK});
  }}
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
