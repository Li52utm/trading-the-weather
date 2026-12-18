"""I. The Story: the whole case study in plain English, every number generated live."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

import ui  # noqa: E402
import wording  # noqa: E402
from backtest import DEFAULT_STRATEGY  # noqa: E402
from config import CAPITAL, COFFEE, TEST_LABEL, TRAIN_LABEL  # noqa: E402
from signals import DEFAULT_SIGNAL  # noqa: E402

md, C = ui.md, ui.COLORS

ui.apply_theme()
ui.chapter_heading(**ui.CHAPTERS["story"])
ui.question_box("story")

h = ui.headline("coffee")
tr, te = h["train"], h["test"]

# --------------------------------------------------------------------------- #
ui.section_heading("i", "The hunch")
md("At work, a bad sales month is sometimes blamed on the weather. It sounds like an excuse, but for some "
   f"businesses it is literally true. Farming is the obvious one. {COFFEE.story}")
md("So the question writes itself: **if you watch the weather over the farms, can you know before everyone else "
   "whether the harvest will be big or small, and trade the futures on it?** A big harvest means more supply and "
   "a lower price, so good weather is a reason to sell. A drought or a frost means less coffee and a higher "
   "price, so bad weather is a reason to buy.")

ui.section_heading("ii", "The rule, written down before the first backtest")
md(f"Every day the bot reads rain, heat and soil moisture at {len(COFFEE.regions)} points across Brazil's arabica "
   "belt, from NASA's free weather archive. It compares the season so far with every *earlier* season at the "
   "same point, and boils it down to one number, the **Weather Stress Index (WSI)**: above zero is a worse "
   "season than usual, below zero a kinder one.")
md(f"On the first trading day of each month from October to June it looks at the WSI. Above "
   f"+{DEFAULT_STRATEGY.threshold} it buys coffee futures; below -{DEFAULT_STRATEGY.threshold} it sells them; in "
   "between it does nothing. It closes everything when the harvest starts in July. If a frost hits during the "
   "Brazilian winter it buys at once. It only ever sees weather that was published at the time "
   f"({DEFAULT_SIGNAL.lag_days} days late), it pays commission and slippage on every trade, and it starts each "
   f"year with the same {ui.fmt_money(CAPITAL)}.")


def equity_figure(period: str) -> go.Figure:
    bot = ui.get_run("coffee", period)["daily"]
    bench = ui.get_benchmark("coffee", period)["daily"]
    fig = go.Figure()
    fig.add_scatter(x=bench.index, y=bench["equity"], name="Just holding coffee every season",
                    line=dict(color=C["mist"], width=1.5))
    fig.add_scatter(x=bot.index, y=bot["equity"], name="Weather bot", line=dict(color=C["coffee"], width=2))
    fig.add_hline(y=CAPITAL, line=dict(color=C["slate"], width=1, dash="dot"))
    fig.update_yaxes(tickprefix="$", tickformat="~s", title_text="Account value")
    return fig


def period_section(numeral: str, label: str, period: str, res: dict) -> None:
    r = res["bot"]["returns"]
    t = res["bot"]["trades"]
    b = res["bench"]["returns"]
    ui.section_heading(numeral, f"What happened: {label}")
    ui.kpi_row([
        ("Profit or loss", ui.fmt_money(r["total_pnl"]), None, f"on {ui.fmt_money(CAPITAL)}"),
        ("Per year", ui.fmt_pct(r["annual_return"], sign=True), None, "on starting capital"),
        ("Sharpe ratio", ui.fmt_num(r["sharpe"]), None, "return per unit of risk"),
        ("Worst fall", ui.fmt_pct(r["max_dd"]), None, "peak to trough"),
    ])
    ui.show_chart(equity_figure(period), f"The weather bot against simply holding coffee, {label}", 360)
    md(f"The bot traded {t['n_trades']} times and was right {ui.fmt_pct(t['win_rate'], 0)} of the time. It "
       f"{wording.made_or_lost(r['total_pnl'])} {wording.k(r['total_pnl'])}, and {wording.beat_or_trailed(r['total_pnl'], b['total_pnl'])} "
       f"the lazy alternative of holding coffee every season ({wording.signed_k(b['total_pnl'])}). "
       f"Compared with {ui.load_research('coffee')['selected']['placebo_runs'] if ui.load_research('coffee') else 'many'} "
       f"fake bots that read the weather of the wrong year, it was **{wording.luck_phrase(res['p'])}** "
       f"(p = {ui.fmt_num(res['p'])}).")


period_section("iii", TRAIN_LABEL, "train", tr)
period_section("iv", f"{TEST_LABEL}, seasons the bot never saw while it was designed", "test", te)

ui.section_heading("v", "Why: the market usually gets there first")
events = ui.load_events("coffee")
if events is not None and not events["paths"].empty and "Drought/heat shock" in events["paths"]:
    path = events["paths"]["Drought/heat shock"] * 100
    fig = go.Figure(go.Scatter(x=path.index, y=path.values, line=dict(color=C["stress"], width=2), name="Coffee"))
    fig.add_vline(x=0, line=dict(color=C["slate"], dash="dot"), annotation_text="weather data published",
                  annotation_font_color=C["slate"])
    fig.add_hline(y=0, line=dict(color=C["rule"]))
    fig.update_xaxes(title_text="Trading days from the day the data came out")
    fig.update_yaxes(title_text="Coffee price move (%)", ticksuffix="%")
    fig.update_layout(showlegend=False)
    ui.show_chart(fig, "Coffee around a drought or heatwave, average of every one since 2005", 320,
                  "Adjusted for the Brazilian real.")
    pv = events["pvalues"]
    d = pv[pv["kind"] == "Drought/heat shock"].set_index("horizon")
    md(f"Most of the move happens **before** the weather data is even published: {ui.fmt_pct(d.at['pre 20 days', 'mean_car'], sign=True)} "
       f"in the 20 trading days before, then roughly nothing. Traders read forecasts, satellite pictures and reports "
       "from the farms; a bot that waits for yesterday's rain gauge is late. Chapter V has the full study.")

ui.section_heading("vi", "Four lessons")
_, fit = ui.get_harvest("coffee")
res = ui.load_research("coffee")
lessons = [
    f"**The weather is real, but weak.** Across {fit['n']} harvests, a worse season came with a smaller arabica crop, "
    f"but the link is loose (correlation {fit['corr']:+.2f}). Five weather stations can't see everything a farmer sees.",
    f"**The market is fast.** Droughts move the price before the data is public. The edge, if any, is in the rare "
    "shock nobody saw coming, like a frost.",
    f"**One decade can tell the opposite story to the next.** {TRAIN_LABEL}: {wording.signed_k(tr['bot']['returns']['total_pnl'])}; "
    f"{TEST_LABEL}: {wording.signed_k(te['bot']['returns']['total_pnl'])}. Six good seasons are not proof.",
]
if res is not None:
    lessons.append(f"**Tuning doesn't rescue it.** The best of {res['selected']['n_settings']} settings on "
                   f"{TRAIN_LABEL} did not rank the same way afterwards (rank correlation "
                   f"{res['selected']['rank_corr']:+.2f}).")
for line in lessons:
    md(f"- {line}")

ui.section_heading("vii", "Read on")
cols = st.columns(3)
links = [("chapters/2_weather.py", "II. The Weather"), ("chapters/3_backtest.py", "III. The Backtest"),
         ("chapters/4_research.py", "IV. The Research"), ("chapters/5_catch.py", "V. The Catch"),
         ("chapters/6_options.py", "VI. The Options"), ("chapters/7_corn.py", "VII. Corn"),
         ("chapters/8_trade_idea.py", "VIII. The Trade Idea"), ("chapters/9_million.py", "IX. The Million"),
         ("chapters/10_horses.py", "X. Holding Our Horses")]
for i, (page, label) in enumerate(links):
    cols[i % 3].page_link(page, label=label)

ui.footer()
