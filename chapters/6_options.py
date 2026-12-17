"""VI. The Options: calls, puts and spreads on the same signals (a MODEL ESTIMATE)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

import options as op  # noqa: E402
import ui  # noqa: E402
from config import CAPITAL, COFFEE  # noqa: E402

md, C = ui.md, ui.COLORS
KEY = "coffee"

ui.apply_theme()
ui.chapter_heading(**ui.CHAPTERS["options"])
ui.question_box("options")
ui.note("**Simulated.** Free historical option prices on coffee futures do not exist, so every option here is "
        f"priced with Black-76 using trailing realised volatility × {op.IV_MARKUP:.2f} as implied volatility, and "
        f"bought {op.HALF_SPREAD:.0%} above model. Treat it as a model estimate, not as trades that could have been "
        "executed at these prices.", "warning")

period = st.segmented_control("Period", ["train", "test"], default="train", format_func=ui.PERIOD_LABELS.get) or "train"

ui.section_heading("i", "Three ways to express the same view")
md(f"""Every month the futures bot is long or short, the options book instead:
- **Long options**: buys an at-the-money call (if long) or put (if short), expiring at the next decision date,
  spending {op.PREMIUM_BUDGET:.0%} of capital on premium. The most it can lose in a month is that premium.
- **Vertical spread**: the same option, minus one {op.SPREAD_WIDTH:.0%} further out of the money. Cheaper, so more
  contracts for the same budget, but the gain is capped.""")
fut = ui.get_run(KEY, period)
rows, curves = [], {}
fr = fut["summary"]["returns"]
rows.append({"Instrument": "Futures (Chapter III)", "Net P&L": fr["total_pnl"], "Sharpe": fr["sharpe"],
             "Max drawdown": fr["max_dd"], "Worst month": float((fut["daily"]["net_pnl"].resample("MS").sum()).min())})
curves["Futures"] = fut["daily"]["equity"]
sims = {}
for s in op.STRUCTURES:
    sim = ui.get_options(KEY, period, s)
    sims[s] = sim
    o = op.option_summary(sim)
    rows.append({"Instrument": s + " (simulated)", "Net P&L": o["total_pnl"], "Sharpe": o["sharpe"],
                 "Max drawdown": o["max_dd"], "Worst month": o["worst_month"]})
    curves[s] = op.daily_equity(sim, fut["daily"].index)
st.dataframe(pd.DataFrame(rows).style.format({"Net P&L": ui.money_cell, "Sharpe": "{:+.2f}", "Max drawdown": "{:.1%}",
                                              "Worst month": ui.money_cell}), hide_index=True, width="stretch")
fig = go.Figure()
for (name, eq), color in zip(curves.items(), (C["coffee"], C["rain"], C["amber"])):
    fig.add_scatter(x=eq.index, y=eq, name=name, line=dict(color=color, width=2 if name == "Futures" else 1.6,
                                                             shape="hv" if name != "Futures" else "linear"))
fig.add_hline(y=CAPITAL, line=dict(color=C["slate"], dash="dot", width=1))
fig.update_yaxes(tickprefix="$", tickformat="~s")
ui.show_chart(fig, "Same signals, three instruments", 380, "Option and spread P&L lands on each expiry.")

ui.section_heading("ii", "The months the options were open")
s = st.radio("Structure", op.STRUCTURES, horizontal=True)
sim = sims[s]
live = sim[sim["direction"] != 0].copy()
if len(live):
    live["Side"] = live["direction"].map({1: "Call", -1: "Put"})
    show = live[["date", "expiry", "Side", "strike", "iv", "contracts", "premium", "payoff", "net_pnl"]].copy()
    show["date"], show["expiry"] = show["date"].dt.date, show["expiry"].dt.date
    st.dataframe(show.rename(columns={"date": "Opened", "expiry": "Expiry", "strike": f"Strike ({COFFEE.unit.split()[1]})",
                                      "iv": "Model IV", "contracts": "Contracts", "premium": "Premium ($)",
                                      "payoff": "Payoff ($)", "net_pnl": "Net P&L ($)"})
                 .style.format({"Model IV": "{:.0%}", "Premium ($)": "{:,.0f}", "Payoff ($)": "{:,.0f}",
                                "Net P&L ($)": "{:,.0f}", f"Strike ({COFFEE.unit.split()[1]})": "{:.2f}"}),
                 hide_index=True, width="stretch", height=320)
    md(f"Hit rate {ui.fmt_pct((live['net_pnl'] > 0).mean(), 0)} over {len(live)} positions; total premium "
       f"{ui.fmt_money(live['premium'].sum())}.")

ui.section_heading("iii", "What an option position looks like today")
prices = ui.get_prices(KEY)
F = float(prices["close"].iloc[-1])
vol = float(prices["ret"].iloc[-60:].std() * np.sqrt(252)) * op.IV_MARKUP
T = 30 / 365
c1, c2 = st.columns([2, 3])
with c1:
    K = st.slider("Strike", float(round(F * 0.8)), float(round(F * 1.2)), float(round(F)), 1.0)
    iv = st.slider("Implied volatility", 0.10, 0.80, float(round(vol, 2)), 0.01)
    rows = []
    for call in (True, False):
        g = op.greeks(F, K, T, iv, call)
        rows.append({"Option": "Call" if call else "Put", "Price (c/lb)": op.black76(F, K, T, iv, call),
                     "$ per contract": op.black76(F, K, T, iv, call) * COFFEE.dollars_per_point, "Delta": g["delta"],
                     "Theta ($/day)": g["theta"] / 365 * COFFEE.dollars_per_point,
                     "Vega ($ per vol pt)": g["vega"] / 100 * COFFEE.dollars_per_point})
    st.dataframe(pd.DataFrame(rows).style.format({"Price (c/lb)": "{:.2f}", "$ per contract": ui.money_cell,
                                                  "Delta": "{:+.2f}", "Theta ($/day)": "{:+,.0f}",
                                                  "Vega ($ per vol pt)": "{:,.0f}"}), hide_index=True)
    md(f"Put-call parity check: C − P − (F − K) = {op.parity_gap(F, K, T, iv):+.2e} (zero for a correct pricer).")
with c2:
    xs = np.linspace(F * 0.7, F * 1.3, 80)
    fig = go.Figure()
    for call, color, name in ((True, C["gain"], "Long call"), (False, C["loss"], "Long put")):
        prem = op.black76(F, K, T, iv, call)
        pay = [((max(x - K, 0) if call else max(K - x, 0)) - prem) * COFFEE.dollars_per_point for x in xs]
        fig.add_scatter(x=xs, y=pay, name=name, line=dict(color=color, width=2))
    fig.add_hline(y=0, line=dict(color=C["slate"], dash="dot"))
    fig.add_vline(x=F, line=dict(color=C["rule"]), annotation_text="today", annotation_font_color=C["slate"])
    fig.update_xaxes(title_text=f"Coffee at expiry ({COFFEE.unit})")
    fig.update_yaxes(title_text="Profit per contract at expiry", tickprefix="$", tickformat="~s")
    ui.show_chart(fig, f"One-month options at strike {K:.0f}, futures at {F:.1f}", 340)

ui.footer()
