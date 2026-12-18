"""III. The Backtest: the full history with every setting exposed, and no look-ahead."""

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
from backtest import DEFAULT_STRATEGY, MODES, StrategyParams  # noqa: E402
from config import CAPITAL, COFFEE, COMMISSION_PER_SIDE, MAX_LEVERAGE, SLIPPAGE_TICKS, TARGET_VOL, VOL_WINDOW  # noqa: E402
from data import load_fx  # noqa: E402
from metrics import factor_regression, monthly_returns, rolling_sharpe, season_table, var_table  # noqa: E402
from research import THRESHOLDS, WEIGHTS  # noqa: E402
from tearsheet import build_tearsheet  # noqa: E402

md, C = ui.md, ui.COLORS
KEY = "coffee"

ui.apply_theme()
ui.chapter_heading(**ui.CHAPTERS["backtest"])
ui.question_box("backtest")

# --------------------------------------------------------------------------- #
# Settings (sidebar): defaults are the rules fixed in advance
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.markdown("### Settings")
    period = st.radio("Period", list(ui.PERIOD_LABELS), format_func=ui.PERIOD_LABELS.get)
    threshold = st.select_slider("WSI threshold", THRESHOLDS, value=DEFAULT_STRATEGY.threshold)
    weights = st.selectbox("Weather weights", list(WEIGHTS), format_func=lambda w: f"{w} {WEIGHTS[w]}")
    mode = st.radio("Holding", MODES, format_func={"monthly": "Re-read every month", "hold": "Hold the first call"}.get)
    frost = st.toggle("Frost alarm", value=DEFAULT_STRATEGY.frost_overlay)
    st.markdown("### Execution")
    lag = st.radio("Execution lag (days)", (0, 1, 2), index=1, horizontal=True,
                   help="1 = trade at the close after the signal (default). 0 is an optimistic upper bound.")
    cost_mult = st.select_slider("Costs", (0.0, 1.0, 2.0, 4.0), value=1.0, format_func=lambda m: f"{m:g}x")
    roll = st.toggle("Roll-adjusted", value=True, help="Zero the P&L on estimated contract-roll days (default).")

params = StrategyParams(threshold=threshold, mode=mode, frost_overlay=frost)
kwargs = dict(execution_lag=lag, commission=COMMISSION_PER_SIDE * cost_mult, slippage_ticks=SLIPPAGE_TICKS * cost_mult,
              roll_adjust=roll)
res = ui.get_run(KEY, period, params, weights, **kwargs)
bench = ui.get_run(KEY, period, ui.bt.BENCHMARK, **kwargs)
daily, trades, summary = res["daily"], res["trades"], res["summary"]
r, t = summary["returns"], summary["trades"]
is_default = (params == ui.default_params(KEY) and weights == "balanced" and lag == 1 and cost_mult == 1.0 and roll)
if not is_default:
    ui.note("You are looking at settings other than the defaults fixed before the first backtest. "
            "Chapter IV shows why picking the best-looking settings after the fact is not a test.", "warning")

ui.section_heading("i", f"Results, {ui.PERIOD_LABELS[period]}")
ui.kpi_row([
    ("Net P&L", ui.fmt_money(r["total_pnl"]), None, f"on {ui.fmt_money(CAPITAL)}, after costs"),
    ("Per year", ui.fmt_pct(r["annual_return"], sign=True), None, "on fixed capital"),
    ("Sharpe ratio", ui.fmt_num(r["sharpe"]), None, f"volatility {ui.fmt_pct(r['annual_vol'], 0)}"),
    ("Max drawdown", ui.fmt_pct(r["max_dd"]), None, ui.fmt_money(r["max_dd_usd"])),
])
ui.kpi_row([
    ("Trades", f"{t['n_trades']}", None, f"{t['n_long']} long, {t['n_short']} short"),
    ("Win rate", ui.fmt_pct(t["win_rate"], 0), None,
     f"avg win {ui.fmt_money(t['avg_win'])}, avg loss {ui.fmt_money(t['avg_loss'])}"),
    ("Profit factor", ui.fmt_num(t["profit_factor"]), None, "gross wins / gross losses"),
    ("Costs paid", ui.fmt_money(r["total_costs"]), None, f"time in market {ui.fmt_pct(r['time_in_market'], 0)}"),
])
md(f"Before costs the bot {wording.made_or_lost(r['gross_pnl'])} {wording.k(r['gross_pnl'])}; costs were "
   f"{wording.k(r['total_costs'])}. Holding coffee long every season with the same sizing "
   f"{wording.made_or_lost(bench['summary']['returns']['total_pnl'])} {wording.k(bench['summary']['returns']['total_pnl'])}.")

ui.section_heading("ii", "Equity and drawdown")
fig = go.Figure()
fig.add_scatter(x=bench["daily"].index, y=bench["daily"]["equity"], name="Always long in season",
                line=dict(color=C["mist"], width=1.5))
fig.add_scatter(x=daily.index, y=daily["equity"], name="Weather bot", line=dict(color=C["coffee"], width=2))
fig.add_hline(y=CAPITAL, line=dict(color=C["slate"], width=1, dash="dot"))
fig.update_yaxes(tickprefix="$", tickformat="~s")
ui.show_chart(fig, "Account value (fixed capital, no compounding)", 380)
dd = ui.drawdown(daily["equity"])
fig = go.Figure(go.Scatter(x=dd.index, y=dd, fill="tozeroy", line=dict(color=C["loss"], width=1), name="Drawdown"))
fig.update_yaxes(tickprefix="$", tickformat="~s")
fig.update_layout(showlegend=False)
ui.show_chart(fig, "Drawdown from the running peak", 220)

ui.section_heading("iii", "Every position on the price")
fig = go.Figure()
fig.add_scatter(x=daily.index, y=daily["close"], name="Arabica front month", line=dict(color=C["mist"], width=1.2))
fig.add_scatter(x=daily.index, y=daily["close"].where(daily["position"] > 0), name="Long",
                line=dict(color=C["gain"], width=2.4))
fig.add_scatter(x=daily.index, y=daily["close"].where(daily["position"] < 0), name="Short",
                line=dict(color=C["loss"], width=2.4))
fig.update_yaxes(title_text=COFFEE.unit)
ui.show_chart(fig, "ICE arabica coffee with the bot's positions", 380)

ui.section_heading("iv", "Season by season")
seasons = season_table(daily, trades)
fig = go.Figure(go.Bar(x=seasons.index.astype(str), y=seasons["net_pnl"],
                       marker_color=[ui.pnl_color(v) for v in seasons["net_pnl"]],
                       customdata=np.c_[seasons["side"], seasons["futures_move"] * 100],
                       hovertemplate="Crop %{x}<br>%{y:$,.0f}<br>%{customdata[0]}<br>coffee %{customdata[1]:+.0f}%<extra></extra>"))
fig.update_yaxes(tickprefix="$", tickformat="~s")
fig.update_layout(showlegend=False, hovermode="closest")
ui.show_chart(fig, "Net P&L by crop year", 280)
st.dataframe(seasons.rename_axis("Crop year").rename(columns={"net_pnl": "Net P&L", "days_long": "Days long", "days_short": "Days short",
                                     "futures_move": "Coffee move", "side": "Side"})
             .style.format({"Net P&L": ui.money_cell, "Coffee move": "{:+.1%}"}), width="stretch")

ui.section_heading("v", "Trade log")
log = ui.format_trades(trades, KEY)
if "WSI at signal" not in log.columns:   # defensive: a stale ui module (see app.py) must not crash the page
    log.insert(log.columns.get_loc("Why") + 1, "WSI at signal", trades["wsi_at_signal"].astype(float).round(2).values)
md(f"Every trade with the reading that triggered it. **WSI at signal** is the relative Weather Stress Index "
   f"(a z-score against earlier seasons on the same day) that the bot saw when it decided: above "
   f"+{threshold:g} it buys, below -{threshold:g} it sells. Frost-alarm trades buy whatever the WSI says, and in "
   f"\"hold\" mode a later month can keep the season's first call.")
price_cols = {c: "{:.2f}" for c in log.columns if c.startswith(("Entry (", "Exit ("))}
st.dataframe(log.style.format({"WSI at signal": "{:+.2f}", "Net P&L ($)": ui.money_cell, **price_cols}, na_rep="n/a")
             .map(lambda v: f"color: {C['stress']}" if isinstance(v, float) and v > threshold
                  else (f"color: {C['rain']}" if isinstance(v, float) and v < -threshold else ""),
                  subset=["WSI at signal"]),
             hide_index=True, width="stretch", height=360)
st.download_button("Download the trade log (CSV)", log.to_csv(index=False).encode(), "trades_coffee.csv", "text/csv")

ui.section_heading("vi", "Risk")
mret = monthly_returns(daily, CAPITAL)
fig = go.Figure(go.Heatmap(z=mret.values * 100, x=[pd.Timestamp(2000, m, 1).strftime("%b") for m in mret.columns],
                           y=mret.index.astype(str), colorscale=[[0, C["loss"]], [0.5, "#F2EFE9"], [1, C["gain"]]],
                           zmid=0, colorbar=dict(title="%"),
                           hovertemplate="%{y} %{x}<br>%{z:+.2f}% of capital<extra></extra>"))
fig.update_layout(hovermode="closest")
ui.show_chart(fig, "Monthly returns on capital", 360)
c1, c2 = st.columns(2)
with c1:
    rs = rolling_sharpe(daily, CAPITAL)
    fig = go.Figure(go.Scatter(x=rs.index, y=rs, line=dict(color=C["ink"], width=1.4), name="Rolling Sharpe"))
    fig.add_hline(y=0, line=dict(color=C["slate"], dash="dot"))
    fig.update_layout(showlegend=False)
    ui.show_chart(fig, "Rolling one-year Sharpe ratio", 260)
with c2:
    notional = daily["contracts"].abs() * daily["close"] * COFFEE.dollars_per_point / CAPITAL
    fig = go.Figure(go.Scatter(x=daily.index, y=notional, line=dict(color=C["coffee"], width=1.2, shape="hv"),
                               name="Leverage"))
    fig.update_layout(showlegend=False)
    fig.update_yaxes(title_text="notional / capital")
    ui.show_chart(fig, f"Exposure (sizing targets {TARGET_VOL:.0%} volatility, cap {MAX_LEVERAGE:.0f}x)", 260)
vt = var_table(daily, CAPITAL)
st.dataframe(vt.style.format({"VaR": ui.money_cell, "ES": ui.money_cell}), hide_index=True)
md(f"One-day value at risk and expected shortfall from history. Sizing uses the {VOL_WINDOW}-day realised volatility "
   "known on the signal day, and the size is fixed for the life of each trade.")

ui.section_heading("vii", "Is it just a disguised bet on coffee or the real?")
strategy_ret = daily["net_pnl"] / CAPITAL
fx = np.log(load_fx(KEY)).diff().rename("Brazilian real")
coffee_ret = daily["close"].pct_change().rename("Coffee futures")
reg = factor_regression(strategy_ret, pd.concat([coffee_ret, fx], axis=1, sort=True))
if not reg.empty:
    st.dataframe(reg.style.format({"coef": "{:+.4f}", "t": "{:+.2f}", "p": "{:.3f}"}), width="stretch")
    alpha = reg.loc["alpha (annual)"]
    md(f"Daily returns regressed on coffee's own return and the real, with Newey-West errors (R² "
       f"{reg.attrs['r2']:.2f}, {reg.attrs['n']} days). The annual alpha is {alpha['coef']:+.1%} with p = "
       f"{alpha['p']:.2f}: what is left once the coffee and currency exposure is taken out.")

ui.section_heading("viii", "Execution, costs and contract rolls")
research = ui.load_research(KEY)
if research is not None:
    sens = research["sensitivity"].copy()
    sens["period"] = sens["period"].map({"train": "2010–2019", "test": "2020–2025"})
    piv = sens.pivot_table(index=["test", "value"], columns="period", values="sharpe")
    st.dataframe(piv.style.format("{:+.2f}"), width="stretch")
    md("Sharpe ratio of the default rules as each execution assumption changes. Costs: multiples of "
       f"${COMMISSION_PER_SIDE:.0f} commission and {SLIPPAGE_TICKS} tick slippage per side. Lag 0 trades at the "
       "signal's own close (an optimistic upper bound). Roll adjusted 0 is the raw continuous futures series, "
       "which counts the calendar-spread jump on roll days as profit or loss.")

ui.section_heading("ix", "Tear sheet")
pdf = build_tearsheet("Weather bot: arabica coffee", ui.PERIOD_LABELS[period], summary, daily, seasons,
                      {"Threshold": threshold, "Weights": weights, "Holding": mode, "Frost alarm": "on" if frost else "off",
                       "Execution lag": f"{lag} day", "Costs": f"{cost_mult:g}x", "Roll-adjusted": "yes" if roll else "no"},
                      ui.data.snapshot_date(KEY), CAPITAL)
st.download_button("Download a one-page PDF tear sheet", pdf, "tearsheet_coffee.pdf", "application/pdf")

with st.expander("Data quality"):
    report = ui.load_validation()
    if report:
        rows = [{"Commodity": k.title(), "Check": c["name"], "Status": c["status"], "Result": c["summary"]}
                for k, checks in report["commodities"].items() for c in checks]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        md("Full details in docs/DATA_VALIDATION.md.")
with st.expander("Known limitations"):
    md(ui.known_limitations())

ui.footer()
