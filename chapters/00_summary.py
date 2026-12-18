"""At a glance: the whole case study on one page, every number generated from the committed results."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

import backtest as bt  # noqa: E402
import ui  # noqa: E402
import wording  # noqa: E402
from config import CAPITAL, TEST_LABEL, TEST_YEARS, TRAIN_LABEL  # noqa: E402

md, C = ui.md, ui.COLORS

ui.apply_theme()
ui.chapter_heading(numeral="", title="At a glance", subtitle="The whole case study on one page")

# --------------------------------------------------------------------------- verdict
head, why = ui.chapter_answer("story")
ui.answer_box(ui.QUESTIONS["story"], head, why)

# --------------------------------------------------------------------------- scoreboard
ui.section_heading("i", "The scoreboard")
rows = []
for key in ("coffee", "corn"):
    h = ui.headline(key)
    for period, label in (("train", TRAIN_LABEL), ("test", f"{TEST_LABEL} (unseen)")):
        r, b = h[period]["bot"]["returns"], h[period]["bench"]["returns"]
        rows.append({"Crop": ui.COMMODITIES[key].name, "Seasons": label, "Weather bot": r["total_pnl"],
                     "Sharpe": r["sharpe"], "Worst fall": r["max_dd"], "Just holding": b["total_pnl"],
                     "Placebo p": h[period]["p"], "Verdict": wording.luck_phrase(h[period]["p"]).capitalize()})
board = pd.DataFrame(rows)
st.dataframe(board.style.format({"Weather bot": ui.money_cell, "Just holding": ui.money_cell, "Sharpe": "{:+.2f}",
                                 "Worst fall": "{:.0%}", "Placebo p": "{:.3f}"}),
             hide_index=True, width="stretch")
md(f"Profit and loss on **{ui.fmt_money(CAPITAL)} of fixed capital** each crop year, after commission and slippage, "
   "trading at the close after each signal. *Just holding* is the same sizing, long every season, no weather. "
   "The placebo p-value is the share of 500 fake bots, each reading another season's weather, that did at least "
   "as well: below 0.05 is better than luck.")

# --------------------------------------------------------------------------- one picture
ui.section_heading("ii", "Sixteen seasons in one picture")
tabs = st.tabs([ui.COMMODITIES[k].name for k in ("coffee", "corn")])
for tab, key in zip(tabs, ("coffee", "corn")):
    with tab:
        bot, bench = ui.get_run(key, "all")["daily"], ui.get_benchmark(key, "all")["daily"]
        split = pd.Timestamp(bt.period_bounds(TEST_YEARS, ui.COMMODITIES[key])[0])
        fig = go.Figure()
        fig.add_scatter(x=bench.index, y=bench["equity"], name="Just holding", line=dict(color=C["mist"], width=1.5))
        fig.add_scatter(x=bot.index, y=bot["equity"], name="Weather bot", line=dict(color=ui.PRICE_COLOR[key], width=2))
        fig.add_hline(y=CAPITAL, line=dict(color=C["slate"], dash="dot", width=1))
        fig.add_vline(x=split, line=dict(color=C["slate"], dash="dash", width=1))
        fig.add_annotation(x=split, y=1, yref="paper", text="  unseen seasons start", showarrow=False,
                           xanchor="left", font=dict(size=11, color=C["slate"]))
        fig.update_yaxes(tickprefix="$", tickformat="~s", title_text="Account value")
        ui.show_chart(fig, f"{ui.COMMODITIES[key].name}: account value, {TRAIN_LABEL[:4]}–{TEST_LABEL[-4:]}", 320)
st.page_link("chapters/01_winning.py", label=f"The Winning Years: coffee's {TEST_LABEL} seasons, trade by trade")

# --------------------------------------------------------------------------- what we learned
ui.section_heading("iii", "What we learned")
lessons = []
ev = ui.load_events("coffee")
if ev is not None and len(ev["pvalues"]):
    pv = ev["pvalues"].set_index(["kind", "horizon"])
    if ("Drought/heat shock", "pre 20 days") in pv.index:
        d = pv.loc[("Drought/heat shock", "pre 20 days")]
        lessons.append(f"**The market gets there first.** Coffee moved {d['mean_car']:+.1%} in the 20 trading days "
                       f"*before* drought data was published (p = {d['p_value']:.2f}). Observed weather is old news.")
_, cfit = ui.get_harvest("coffee")
_, nfit = ui.get_harvest("corn")
lessons.append(f"**The weather is real, but blurry.** Season stress and the harvest correlate at {cfit['corr']:+.2f} "
               f"for Brazil's arabica and {nfit['corr']:+.2f} for US corn yield.")
for key_, label in (("research", "Tuning"), ("horses", "Patience")):
    ans = ui.chapter_answer(key_)
    if ans:
        lessons.append(f"**{label}: {ans[0].lower()}.** {ans[1]}")
ans = ui.chapter_answer("options")
if ans:
    lessons.append(f"**Options: {ans[0].lower()}.** {ans[1]}")
for line in lessons:
    md(f"- {line}")

# --------------------------------------------------------------------------- chapter guide
ui.section_heading("iv", "The ten chapters")
files = {"story": "1_story", "weather": "2_weather", "backtest": "3_backtest", "research": "4_research",
         "catch": "5_catch", "options": "6_options", "corn": "7_corn", "trade_idea": "8_trade_idea",
         "million": "9_million", "horses": "10_horses"}
for key_, ch in ui.CHAPTERS.items():
    ans = ui.chapter_answer(key_)
    c1, c2 = st.columns([2, 3])
    c1.page_link(f"chapters/{files[key_]}.py", label=f"{ch['numeral']}. {ch['title']}")
    c2.markdown(ui.escape_dollars(f"{ui.QUESTIONS[key_]} **{ans[0] if ans else 'n/a'}.**"))

with st.expander("Known limitations"):
    st.markdown(ui.escape_dollars(ui.known_limitations()))

ui.footer()
