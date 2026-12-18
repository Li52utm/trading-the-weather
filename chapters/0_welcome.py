"""The landing page: the story hook, then one circular button into the research.

Playful on purpose; everything after the button is written like a research note.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import streamlit as st  # noqa: E402

import ui  # noqa: E402
from config import COMMODITIES, TRAIN_LABEL  # noqa: E402

C = ui.COLORS

st.html(f"""
<style>
[data-testid="stMainBlockContainer"] {{ max-width: 1150px; padding-top: 4rem; }}
.kicker {{ font-family: 'IBM Plex Sans', sans-serif; letter-spacing: .18em; font-size: .78rem; color: {C['slate']};
  text-transform: uppercase; }}
.hero {{ font-family: 'Libre Caslon Text', Georgia, serif; font-size: clamp(2.6rem, 6vw, 4.8rem); line-height: 1.04;
  color: {C['ink']}; margin: .6rem 0 1.6rem; }}
.hero em {{ color: {C['coffee']}; }}
.story {{ font-family: 'Libre Caslon Text', Georgia, serif; font-size: 1.22rem; line-height: 1.65; color: {C['ink']};
  max-width: 600px; }}
.story p {{ margin: 0 0 1rem; }}
.st-key-circle {{ display: flex; justify-content: center; }}
.st-key-circle button {{
  width: 188px; height: 188px; border-radius: 50% !important; border: 1px solid {C['coffee']} !important;
  background: radial-gradient(circle at 32% 28%, #FFFFFF, {C['paper']} 70%) !important;
  color: {C['ink']} !important; letter-spacing: .16em; font-size: .78rem; transition: all .35s ease;
  animation: pulse 2.8s infinite; }}
.st-key-circle button p {{ font-size: .8rem; letter-spacing: .16em; text-transform: uppercase; }}
.st-key-circle button:hover {{ background: {C['coffee']} !important; color: #FFFFFF !important; transform: scale(1.05); }}
@keyframes pulse {{ 0% {{ box-shadow: 0 0 0 0 rgba(122,74,42,.35); }} 70% {{ box-shadow: 0 0 0 28px rgba(122,74,42,0); }}
  100% {{ box-shadow: 0 0 0 0 rgba(122,74,42,0); }} }}
.subtle {{ color: {C['slate']}; font-size: .92rem; text-align: center; margin-top: 1.4rem; line-height: 1.6; }}
</style>
""")

left, right = st.columns([3, 2], gap="large")
with left:
    st.html("<div class='kicker'>Labeeb Ishfaq / Quantitative Research / 02</div>"
            "<div class='hero'>Could the weather make me a <em>millionaire?</em></div>")
    st.html("""<div class='story'>
<p>At my current job, poor sales are sometimes blamed on the weather. I always found that rather amusing.</p>
<p>But it got me thinking. What if the weather could actually make me money? And I'm talking seven figures.</p>
<p>Twenty-five years of weather over Brazil's coffee farms and America's Corn Belt. One trading rule, written
down before the first backtest. A systematic test of whether the weather gives an edge in commodity futures,
and of when the market prices it in.</p></div>""")
with right:
    st.html("<div style='height:9vh'></div>")
    with st.container(key="circle"):
        if st.button("Explore the research", key="enter"):
            st.switch_page("chapters/00_summary.py")
    names = " · ".join(c.name for c in COMMODITIES.values())
    st.html(f"<div class='subtle'>{names} futures · headline backtest {TRAIN_LABEL}<br>"
            "NASA POWER · Yahoo Finance · FRED · USDA</div>")
