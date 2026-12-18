"""The Winning Years: coffee 2020-2025, the out-of-sample seasons where the weather bot paid off."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

import ui  # noqa: E402
import wording  # noqa: E402
from config import CAPITAL, TEST_LABEL, TEST_YEARS, TRAIN_LABEL  # noqa: E402
from metrics import season_table  # noqa: E402

md, C = ui.md, ui.COLORS
KEY = "coffee"
N_SEASONS = TEST_YEARS[1] - TEST_YEARS[0] + 1

ui.apply_theme()
ui.chapter_heading(numeral="", title="The Winning Years",
                   subtitle=f"Arabica coffee, {TEST_LABEL}: the seasons the rules had never seen")

run, bench = ui.get_run(KEY, "test"), ui.get_benchmark(KEY, "test")
s, bs = run["summary"], bench["summary"]
r, tr = s["returns"], s["trades"]
p = ui.headline(KEY)["test"]["p"]
trades = run["trades"].copy()
n_open = int(trades["open"].astype(bool).sum())
seasons = season_table(run["daily"], run["trades"])
bseasons = season_table(bench["daily"], bench["trades"])
both = seasons[["net_pnl", "side", "futures_move"]].join(bseasons["net_pnl"].rename("hold_pnl"))
beat = int((both["net_pnl"] > both["hold_pnl"]).sum())

ui.answer_box(f"What did the weather bot do on the {wording.number_word(N_SEASONS)} seasons after the rules were fixed?",
              f"{wording.signed_k(r['total_pnl'])} on {ui.fmt_money(CAPITAL)} a season",
              f"Simply holding coffee made {wording.signed_k(bs['returns']['total_pnl'])}. The bot's Sharpe ratio was "
              f"{r['sharpe']:.2f}, it beat holding in {beat} of {N_SEASONS} "
              f"seasons, and was {wording.luck_phrase(p)} (placebo p = {p:.2f}).",
              labels=("The question", "The result"))

# --------------------------------------------------------------------------- i. one curve
ui.section_heading("i", f"{wording.number_word(N_SEASONS).capitalize()} seasons, one curve")
ui.kpi_row([
    ("Weather bot", wording.signed_k(r["total_pnl"]), None, f"just holding {wording.signed_k(bs['returns']['total_pnl'])}"),
    ("Sharpe ratio", ui.fmt_num(r["sharpe"]), None, f"just holding {ui.fmt_num(bs['returns']['sharpe'])}"),
    ("Trades right", ui.fmt_pct(tr["win_rate"], 0), None,
     f"{tr['n_trades']} closed trades" + (f", {n_open} still open at the end" if n_open else "")),
    ("Worst fall", ui.fmt_pct(r["max_dd"], 0), None, f"just holding {ui.fmt_pct(bs['returns']['max_dd'], 0)}"),
])
d, bd = run["daily"], bench["daily"]
fig = go.Figure()
fig.add_scatter(x=bd.index, y=bd["equity"], name="Just holding coffee", line=dict(color=C["mist"], width=1.5))
fig.add_scatter(x=d.index, y=d["equity"], name="Weather bot", line=dict(color=C["coffee"], width=2.2))
for side, symbol, name in ((1, "triangle-up", "Buy"), (-1, "triangle-down", "Sell")):
    t = trades[(trades["direction"] == side) & trades["entry_date"].isin(d.index)]
    fig.add_scatter(x=t["entry_date"], y=d.loc[t["entry_date"], "equity"], mode="markers", name=name,
                    marker=dict(symbol=symbol, size=11, color=C["gain"] if side > 0 else C["loss"],
                                line=dict(color="white", width=1.5)),
                    customdata=np.c_[t["reason"], t["net_pnl"]],
                    hovertemplate="%{x|%d %b %Y}: " + name.lower() + "<br>%{customdata[0]}<br>"
                                  "trade P&L %{customdata[1]:$,.0f}<extra></extra>")
fig.add_hline(y=CAPITAL, line=dict(color=C["slate"], dash="dot", width=1))
fig.update_yaxes(tickprefix="$", tickformat="~s", title_text="Account value")
ui.show_chart(fig, f"Arabica coffee, {TEST_LABEL}: account value", 380,
              "Triangles mark each entry: up for a buy, down for a sell. Hover for the reason and the trade's profit.")

# --------------------------------------------------------------------------- ii. season by season
ui.section_heading("ii", "Season by season")
labels = both.index.astype(str)
fig = go.Figure()
fig.add_bar(x=labels, y=both["hold_pnl"], name="Just holding coffee", marker_color=C["mist"])
fig.add_bar(x=labels, y=both["net_pnl"], name="Weather bot", marker_color=C["coffee"])
fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.08)
fig.update_yaxes(tickprefix="$", tickformat="~s", title_text="Profit and loss")
fig.update_xaxes(title_text="Crop year (September to August)", type="category")
ui.show_chart(fig, "Profit and loss per season", 340)

falling = both[both["futures_move"] < 0]
lines = [f"The bot beat holding in **{beat} of {N_SEASONS}** seasons and made money in "
         f"**{int((both['net_pnl'] > 0).sum())} of {N_SEASONS}**."]
for cy, row in falling.iterrows():
    lines.append(f"In **{cy}** coffee fell {ui.fmt_pct(-row['futures_move'], 0)}: holding lost "
                 f"{wording.k(row['hold_pnl'])}, while the bot was **{row['side'].lower()}** and "
                 f"{wording.made_or_lost(row['net_pnl'])} {wording.k(row['net_pnl'])}. A bot that is only long "
                 "coffee cannot do that.")
worse = both[both["net_pnl"] <= both["hold_pnl"]]
for cy, row in worse.iterrows():
    lines.append(f"Its weakest season against the market was **{cy}** ({wording.signed_k(row['net_pnl'])} against "
                 f"{wording.signed_k(row['hold_pnl'])} for holding), when coffee rose "
                 f"{ui.fmt_pct(row['futures_move'], 0)} and the bot spent part of the season "
                 f"{'short' if row['side'] == 'Both' else 'out of the market'}.")
md("\n\n".join(lines))

# --------------------------------------------------------------------------- iii. the calls
ui.section_heading("iii", "The calls that made the money")
top = trades.sort_values("net_pnl", ascending=False).head(3)
calls = []
for _, t in top.iterrows():
    why = ("a frost alarm" if str(t["reason"]).startswith("frost") else
           f"a Weather Stress Index of **{t['wsi_at_signal']:+.2f}**")
    held = (f"still open at the end of {TEST_LABEL} after {int(t['holding_days'])} trading days, "
            f"{'up' if t['net_pnl'] >= 0 else 'down'}" if bool(t["open"]) else
            f"held {int(t['holding_days'])} trading days, {wording.made_or_lost(t['net_pnl'])}")
    calls.append(f"- **{ui.day(t['entry_date'], True)}**: {'bought' if t['direction'] > 0 else 'sold'} on {why}, "
                 f"{held} **{wording.k(t['net_pnl'])}**.")
md(f"The three biggest trades made {wording.k(top['net_pnl'].sum())} of the {wording.k(r['total_pnl'])}:\n\n"
   + "\n".join(calls))
short_pnl = trades.loc[trades["direction"] < 0, "net_pnl"].sum()
frost_pnl = trades.loc[trades["reason"].str.startswith("frost"), "net_pnl"].sum()
md(f"Not all of it came from buying: short trades {wording.made_or_lost(short_pnl)} {wording.k(short_pnl)}, and "
   f"frost-alarm trades {wording.made_or_lost(frost_pnl)} {wording.k(frost_pnl)}.")
log = ui.format_trades(run["trades"], KEY)
if "WSI at signal" not in log.columns:
    log.insert(log.columns.get_loc("Why") + 1, "WSI at signal",
               run["trades"]["wsi_at_signal"].astype(float).round(2).values)
with st.expander(f"Every trade, {TEST_LABEL} ({len(log)}" + (f", {n_open} still open at the end)" if n_open else ")")):
    st.dataframe(log.style.format({"WSI at signal": "{:+.2f}", "Net P&L ($)": ui.money_cell}, na_rep="n/a"),
                 hide_index=True, width="stretch")

# --------------------------------------------------------------------------- iv. proportion
ui.section_heading("iv", "In proportion")
train = ui.headline(KEY)["train"]
md(f"These rules were written and frozen before any of these seasons were tested, and none of the settings were "
   f"tuned on them. Against 500 placebo bots that read the weather of the wrong season, the result is "
   f"{wording.luck_phrase(p)} (p = {p:.2f}). The same rules {wording.made_or_lost(train['bot']['returns']['total_pnl'])} "
   f"{wording.k(train['bot']['returns']['total_pnl'])} on {TRAIN_LABEL}, and {wording.number_word(N_SEASONS)} seasons with a frost and "
   "two droughts are a short record: a strong out-of-sample result, not yet proof of a lasting edge.")
c1, c2, c3 = st.columns(3)
c1.page_link("chapters/3_backtest.py", label="III. The Backtest, in full")
c2.page_link("chapters/4_research.py", label="IV. The Research: tuning and the placebo")
c3.page_link("chapters/5_catch.py", label="V. The Catch: when the market moves")

ui.footer()
