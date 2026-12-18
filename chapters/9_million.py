"""IX. The Million: could the weather make me a millionaire? The hook, answered with the numbers."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

import ui  # noqa: E402
import wording  # noqa: E402
from config import CAPITAL, TEST_LABEL, TEST_YEARS, TRAIN_LABEL  # noqa: E402
from metrics import compound, required_return  # noqa: E402

md, C = ui.md, ui.COLORS
GOAL = 1_000_000.0

ui.apply_theme()
ui.chapter_heading(**ui.CHAPTERS["million"])
ui.question_box("million")

ann, years_needed = ui.million_pace()
h = ui.headline("coffee")

ui.section_heading("i", "What the bot actually earned")
rows = []
for p, lab in (("train", TRAIN_LABEL), ("test", TEST_LABEL)):
    r = h[p]["bot"]["returns"]
    rows.append((lab, r["annual_return"], r["total_pnl"]))
ui.kpi_row([(f"Per year, {lab}", ui.fmt_pct(a, sign=True), None, f"{wording.signed_k(pnl)} on {ui.fmt_money(CAPITAL)}")
            for lab, a, pnl in rows] + [("Per year, all seasons", ui.fmt_pct(ann, sign=True), None, "the pace used below")])
md("Returns are on fixed capital, so they can be compounded only as a thought experiment: in practice you would "
   "resize the account every year, and a losing decade would shrink it.")

ui.section_heading("ii", "The road to a million")
c1, c2 = st.columns([2, 3])
with c1:
    start = st.select_slider("Starting capital", [10_000, 50_000, 100_000, 250_000, 500_000], value=int(ui.MILLION_START),
                             format_func=lambda v: f"${v / 1000:.0f}k")
    rate = st.slider("Annual return (%)", -20, 60, int(round(max(ann, 0.0) * 100)) or 10)
    years = st.slider("Years", 1, 40, 10)
    end = compound(start, rate / 100, years)
    need = required_return(start, GOAL, years)
    ui.kpi_row([("After the years chosen", ui.fmt_money(end), None, f"at {rate}% a year"),
                ("Needed for $1M", ui.fmt_pct(need), None, f"a year for {years} years")])
with c2:
    ys = np.arange(0, years + 1)
    fig = go.Figure()
    fig.add_scatter(x=ys, y=[compound(start, rate / 100, y) for y in ys], name=f"{rate}% a year",
                    line=dict(color=C["slate"], width=1.6, dash="dot"))
    fig.add_scatter(x=ys, y=[compound(start, ann, y) for y in ys], name="The weather bot's pace",
                    line=dict(color=C["coffee"], width=2.2))
    fig.add_hline(y=GOAL, line=dict(color=C["gain"], dash="dash"), annotation_text="$1M",
                  annotation_font_color=C["gain"])
    fig.update_yaxes(tickprefix="$", tickformat="~s")
    fig.update_xaxes(title_text="Years")
    ui.show_chart(fig, "Compounding, hypothetically", 360, "Illustrative constant returns, not a backtest. No taxes or withdrawals.")

ui.section_heading("iii", "The honest answer")
yrs_txt = f"about {years_needed:.0f} years" if np.isfinite(years_needed) else "never"
md(f"At the bot's whole-sample pace ({ui.fmt_pct(ann, sign=True)} a year), {ui.fmt_money(ui.MILLION_START)} reaches "
   f"$1M in {yrs_txt}. But that pace is an average of a losing decade ({wording.signed_k(rows[0][2])}) and the "
   f"{wording.number_word(TEST_YEARS[1] - TEST_YEARS[0] + 1)} seasons since ({wording.signed_k(rows[1][2])}) driven by a frost and two droughts. The rules were never tuned "
   "to hit a million, on purpose: a strategy built backwards from a target is a strategy built to fit the past.")
md("What the research does show: the market prices droughts before the data is public and frosts more slowly, "
   "and a weather signal can be built and tested honestly from free data. Those findings hold up; a curve fitted "
   "to reach a target would not.")

ui.footer()
