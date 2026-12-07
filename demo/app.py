"""CueMind's demo: two duels between a single agent and a team of agents.

    streamlit run demo/app.py

Each tab takes one game, stops at a position late in it that both players reached with
the same balls on the table and the same menu of legal shots, and shows what each of
them did with it - and how differently the game then ended.

Everything on screen is replayed from the per-shot logs archived in
``results/raw_logs_*.zip``, with the tables drawn ahead of time by
``experiments/build_demo_media.py``. Nothing here needs a model, a GPU, a network or
the physics engine, so it cannot stall in front of an audience.

The older exploratory app - live decisions against a local model, game replays and the
full results tables - is still here as ``demo/explore_app.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
# `streamlit run` adds this directory for us; AppTest, used by the tests, does not.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from cuemind.demo import theme as cm  # noqa: E402
from cuemind.demo.moments import DUELS  # noqa: E402

import tab_duel  # noqa: E402

st.set_page_config(page_title="CueMind", layout="wide", page_icon="\U0001F3B1")


def main() -> None:
    st.markdown(cm.css(), unsafe_allow_html=True)
    st.markdown("## CueMind")
    st.markdown(
        '<div class="cm-lead">Can a language model play position in 8-ball? '
        'Code finds the legal shots and simulates them; the model only chooses. '
        'Here are two of those choices, and what they cost.</div>',
        unsafe_allow_html=True)

    tabs = st.tabs([f"{d['title']}  ·  {d['subtitle']}" for d in DUELS.values()])
    for tab, key in zip(tabs, DUELS):
        with tab:
            tab_duel.render(key)


if __name__ == "__main__":
    main()
