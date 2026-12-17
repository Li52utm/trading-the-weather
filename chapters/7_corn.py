"""VII. Corn: the same bot, unchanged, on a different crop (an out-of-commodity test)."""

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
from backtest import DEFAULT_STRATEGY  # noqa: E402
from config import CAPITAL, COFFEE, CORN, TEST_LABEL, TRAIN_LABEL  # noqa: E402
from metrics import season_table  # noqa: E402

md, C = ui.md, ui.COLORS
KEY = "corn"


def months(ms) -> str:
    return ", ".join(pd.Timestamp(2000, m, 1).strftime("%b") for m in ms)


ui.apply_theme()
ui.chapter_heading(**ui.CHAPTERS["corn"])
ui.question_box("corn")

ui.section_heading("i", "Why corn, and what is allowed to change")
md(CORN.story + " If reading the weather is a real skill, it should not only work on one crop.")
md("The **rules are not touched**: the same weather index, the same weights, the same "
   f"±{DEFAULT_STRATEGY.threshold} threshold, the same sizing and costs. Only the facts of the crop change:")
st.dataframe(pd.DataFrame({
    "": ["Futures", "Contract", "Weather points", "Months that make the crop", "Decision months", "Harvest exit",
         "Frost alarm"],
    COFFEE.name: [f"{COFFEE.ticker} ({COFFEE.exchange})", COFFEE.contract_text, ", ".join(COFFEE.regions),
                  months(COFFEE.critical_months), months(COFFEE.decision_months), months([COFFEE.exit_month]), "May–Aug"],
    CORN.name: [f"{CORN.ticker} ({CORN.exchange})", CORN.contract_text, ", ".join(CORN.regions),
                months(CORN.critical_months), months(CORN.decision_months), months([CORN.exit_month]), "none"],
}), hide_index=True, width="stretch")

h = ui.headline(KEY)
for numeral, period, label in (("ii", "train", TRAIN_LABEL), ("iii", "test", f"{TEST_LABEL} (out of sample)")):
    r = h[period]["bot"]["returns"]
    b = h[period]["bench"]["returns"]
    ui.section_heading(numeral, f"Results, {label}")
    ui.kpi_row([("Net P&L", ui.fmt_money(r["total_pnl"]), None, f"on {ui.fmt_money(CAPITAL)}"),
                ("Sharpe", ui.fmt_num(r["sharpe"]), None, f"placebo p = {ui.fmt_num(h[period]['p'], 3)}"),
                ("Max drawdown", ui.fmt_pct(r["max_dd"]), None, ""),
                ("Always long", ui.fmt_money(b["total_pnl"]), None, "same sizing, every season")])
    run = ui.get_run(KEY, period)
    bench = ui.get_benchmark(KEY, period)
    fig = go.Figure()
    fig.add_scatter(x=bench["daily"].index, y=bench["daily"]["equity"], name="Always long in season",
                    line=dict(color=C["mist"], width=1.5))
    fig.add_scatter(x=run["daily"].index, y=run["daily"]["equity"], name="Weather bot", line=dict(color=C["corn"], width=2))
    fig.add_hline(y=CAPITAL, line=dict(color=C["slate"], dash="dot", width=1))
    fig.update_yaxes(tickprefix="$", tickformat="~s")
    ui.show_chart(fig, f"Corn, {label}", 320)
    md(f"The bot {wording.made_or_lost(r['total_pnl'])} {wording.k(r['total_pnl'])} in {run['summary']['trades']['n_trades']} "
       f"trades, {wording.luck_phrase(h[period]['p'])} (placebo p = {ui.fmt_num(h[period]['p'], 3)}).")

ui.section_heading("iv", "Season by season")
both = pd.concat([season_table(ui.get_run(KEY, p)["daily"], ui.get_run(KEY, p)["trades"]) for p in ("train", "test")])
fig = go.Figure(go.Bar(x=both.index.astype(str), y=both["net_pnl"], marker_color=[ui.pnl_color(v) for v in both["net_pnl"]],
                       customdata=np.c_[both["side"], both["futures_move"] * 100],
                       hovertemplate="Crop %{x}<br>%{y:$,.0f}<br>%{customdata[0]}<br>corn %{customdata[1]:+.0f}%<extra></extra>"))
fig.update_yaxes(tickprefix="$", tickformat="~s")
fig.update_layout(showlegend=False, hovermode="closest")
ui.show_chart(fig, "Net P&L by corn crop year", 280)
best = both["net_pnl"].idxmax()
md(f"The best season was {best} ({ui.fmt_money(both.at[best, 'net_pnl'])}, side: {both.at[best, 'side'].lower()}). "
   "Corn's weather shocks are concentrated in a few weeks of July, so a monthly bot gets only three looks a season.")

ui.section_heading("v", "Corn weather explains corn better")
table, fit = ui.get_harvest(KEY)
_, cfit = ui.get_harvest("coffee")
fig = go.Figure(go.Scatter(x=table["wsi"], y=table["surprise"] * 100, mode="markers+text", text=table.index.astype(str),
                           textposition="top center", textfont=dict(color=C["slate"], size=10),
                           marker=dict(size=10, color=C["corn"], line=dict(color="#FFFFFF", width=1.5)),
                           hovertemplate="Crop %{text}<br>WSI %{x:+.2f}<br>yield %{y:+.1f}% vs trend<extra></extra>"))
fig.update_xaxes(title_text="Relative WSI just before harvest")
fig.update_yaxes(title_text="US corn yield vs 10-year trend (%)", ticksuffix="%")
fig.update_layout(showlegend=False, hovermode="closest")
ui.show_chart(fig, "US corn yield against the weather index", 380)
md(f"Correlation {fit['corr']:+.2f} for corn against {cfit['corr']:+.2f} for coffee: five Corn Belt grid points "
   "describe the US crop far better than five points describe Brazil's hilly coffee farms. Yet a better weather "
   "read did not translate into reliable profit, which points back at Chapter V: the market watches the same "
   "weather, and USDA's crop reports every week of summer leave little to discover.")
ev = ui.load_events(KEY)
if ev is not None:
    counts = ev["cars"]["kind"].value_counts()
    n_dry, n_wet = int(counts.get("Drought/heat shock", 0)), int(counts.get("Benign spell", 0))
    md(f"Corn's event study is too thin to read: since 2005 only {n_dry} drought or heat shock"
       f"{'' if n_dry == 1 else 's'} and {n_wet} benign spell{'' if n_wet == 1 else 's'} crossed the same "
       "±1.5 threshold used for coffee in corn's three critical months, so Chapter V stays a coffee chapter.")

ui.section_heading("vi", "Coffee and corn side by side")
c = ui.headline("coffee")
rows = []
for name, hh, f in (("Coffee", c, cfit), ("Corn", h, fit)):
    for p, lab in (("train", TRAIN_LABEL), ("test", TEST_LABEL)):
        rr = hh[p]["bot"]["returns"]
        rows.append({"Crop": name, "Period": lab, "Net P&L": rr["total_pnl"], "Sharpe": rr["sharpe"],
                     "Placebo p": hh[p]["p"], "Always long": hh[p]["bench"]["returns"]["total_pnl"],
                     "Weather vs harvest": f["corr"]})
st.dataframe(pd.DataFrame(rows).style.format({"Net P&L": ui.money_cell, "Sharpe": "{:+.2f}", "Placebo p": "{:.3f}",
                                              "Always long": ui.money_cell, "Weather vs harvest": "{:+.2f}"}),
             hide_index=True, width="stretch")
md("The research grid and placebo test for corn are in Chapter IV (switch the commodity at the top).")

ui.footer()
