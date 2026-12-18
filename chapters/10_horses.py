"""X. Holding Our Horses: trade only on a strong signal, and only once the season has had time to speak."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

import horses  # noqa: E402
import ui  # noqa: E402
import wording  # noqa: E402
from config import CAPITAL, TEST_LABEL, TRAIN_LABEL  # noqa: E402

md, C = ui.md, ui.COLORS

ui.apply_theme()
ui.chapter_heading(**ui.CHAPTERS["horses"])
ui.question_box("horses")

key = st.segmented_control("Commodity", ["coffee", "corn"], default="coffee",
                           format_func=lambda k: ui.COMMODITIES[k].name) or "coffee"
spec = ui.COMMODITIES[key]
hz = ui.load_horses(key)
if hz is None:
    ui.note("Results not found. Run `python src/horses.py` to generate them.", "warning")
    st.stop()
g, sel = hz["grid"], hz["selected"]
default = g[g["is_default"]].iloc[0]
chosen = g[(g["threshold"] == sel["threshold"]) & (g["wait_months"] == sel["wait_months"])].iloc[0]

# --------------------------------------------------------------------------- i. the idea
ui.section_heading("i", "The idea")
train_trades = ui.get_run(key, "train")["trades"]
weather_trades = train_trades[train_trades["reason"].str.startswith("WSI")]
md("The default bot is impatient. From the first decision month of the season it acts on any reading beyond "
   "±0.5, even when the index rests on a few weeks of weather.")
if len(weather_trades):
    worst = weather_trades.loc[weather_trades["net_pnl"].idxmin()]
    md(f"The trade log shows what that can cost. On **{ui.day(worst['signal_date'], True)}** it went "
       f"{'long' if worst['direction'] > 0 else 'short'} on a reading of **{worst['wsi_at_signal']:+.2f}** and "
       f"{wording.made_or_lost(worst['net_pnl'])} **{wording.k(worst['net_pnl'])}**, its worst weather trade of "
       f"{TRAIN_LABEL}.")
md("So: **hold our horses.** Two dials of patience, and every combination is tested:\n\n"
   f"- **How strong:** act only when the reading is beyond ±{', ±'.join(f'{t:g}' for t in horses.THRESHOLDS[1:])} "
   f"instead of ±{horses.THRESHOLDS[0]:g}.\n"
   f"- **How late:** skip the first decision months so the index has more weather behind it "
   f"(start in {', '.join(horses.first_month_label(spec, w) for w in horses.waits(spec))}).\n\n"
   "Everything else is the default rule: monthly re-reads, the harvest exit"
   + (", the frost alarm" if spec.frost_months else "") + ", the same sizing and costs.")

# --------------------------------------------------------------------------- ii. the grid
ui.section_heading("ii", f"Every combination, {TRAIN_LABEL} and {TEST_LABEL}")
months = [horses.first_month_label(spec, w) for w in horses.waits(spec)]


def heat(period: str) -> go.Figure:
    z = g.pivot(index="threshold", columns="wait_months", values=f"{period}_sharpe")
    n = g.pivot(index="threshold", columns="wait_months", values=f"{period}_trades")
    pnl = g.pivot(index="threshold", columns="wait_months", values=f"{period}_pnl")
    text = [[("" if np.isnan(v) else f"{v:+.2f}") for v in row] for row in z.values]
    lim = float(np.nanmax(np.abs(g[["train_sharpe", "test_sharpe"]].values))) or 1.0
    fig = go.Figure(go.Heatmap(
        z=z.values, x=months, y=[f"±{t:g}" for t in z.index], text=text, texttemplate="%{text}",
        colorscale=[[0, C["loss"]], [0.5, "#F2EFE9"], [1, C["gain"]]], zmin=-lim, zmax=lim, zmid=0,
        customdata=np.dstack([n.values, pnl.values]), showscale=False, xgap=2, ygap=2,
        hovertemplate="threshold %{y}, from %{x}<br>Sharpe %{z:.2f}<br>%{customdata[0]} trades, "
                      "%{customdata[1]:$,.0f}<extra></extra>"))
    for row, ring in ((default, C["ink"]), (chosen, C["coffee"])):
        fig.add_shape(type="rect", xref="x", yref="y",
                      x0=months.index(row["first_month"]) - 0.5, x1=months.index(row["first_month"]) + 0.5,
                      y0=list(z.index).index(row["threshold"]) - 0.5, y1=list(z.index).index(row["threshold"]) + 0.5,
                      line=dict(color=ring, width=2.5 if ring == C["coffee"] else 1.5))
    fig.update_xaxes(title_text="First month the bot may trade", type="category")
    fig.update_yaxes(title_text="Signal needed", type="category")
    return fig


left, right = st.columns(2)
with left:
    ui.show_chart(heat("train"), f"Sharpe ratio, {TRAIN_LABEL} (where the choice is made)", 360)
with right:
    ui.show_chart(heat("test"), f"Sharpe ratio, {TEST_LABEL} (never used to choose)", 360)
md(f"Thin black frame: the default rules. Thick brown frame: the best patience on {TRAIN_LABEL} "
   f"(highest Sharpe with at least {horses.MIN_TRADES} trades). Hover a cell for its trades and profit. "
   "A blank cell never traded.")

better_train = int((g["train_sharpe"] > default["train_sharpe"]).sum())
better_test = int((g["test_sharpe"] > default["test_sharpe"]).sum())
md(f"On {TRAIN_LABEL}, **{better_train} of {len(g) - 1}** more patient settings beat the default; on "
   f"{TEST_LABEL}, **{better_test} of {len(g) - 1}** did.")

# --------------------------------------------------------------------------- iii. the honest pick
ui.section_heading("iii", "The honest pick")
is_def = bool(chosen["is_default"])
ui.kpi_row([
    ("Chosen on training", f"±{sel['threshold']:g}, from {sel['first_month']}", None,
     "the default rules" if is_def else "more patient than the default"),
    (f"Sharpe, {TRAIN_LABEL}", ui.fmt_num(chosen["train_sharpe"]), None, f"default {ui.fmt_num(default['train_sharpe'])}"),
    (f"Sharpe, {TEST_LABEL}", ui.fmt_num(chosen["test_sharpe"]), None, f"default {ui.fmt_num(default['test_sharpe'])}"),
    ("Placebo p, test", ui.fmt_num(sel["placebo"]["test"]["p_value"], 3), None,
     wording.luck_phrase(sel["placebo"]["test"]["p_value"])),
])
if is_def:
    md(f"Patience did not pay where the choice is made: the impatient default was already the best of {len(g)} "
       f"settings on {TRAIN_LABEL}. Waiting skips the bad early calls, but it also skips the good ones, and a "
       "stricter threshold leaves the bot flat in the seasons where a moderate reading was right.")
else:
    held = chosen["test_sharpe"] > default["test_sharpe"]
    md(f"On {TRAIN_LABEL} the best patience was **±{sel['threshold']:g} from {sel['first_month']}** "
       f"(Sharpe {chosen['train_sharpe']:.2f} against {default['train_sharpe']:.2f}). On {TEST_LABEL} it "
       + (f"**held up** ({chosen['test_sharpe']:.2f} against {default['test_sharpe']:.2f})."
          if held else f"**did worse than the default** ({chosen['test_sharpe']:.2f} against "
                       f"{default['test_sharpe']:.2f}): the training winner was fitted to a handful of trades."))

hind = g.loc[g["test_sharpe"].idxmax()]
md(f"**The hindsight trap.** Looking at {TEST_LABEL} first, the best cell is ±{hind['threshold']:g} from "
   f"{hind['first_month']} (Sharpe {hind['test_sharpe']:.2f}, {wording.signed_k(hind['test_pnl'])}). The same "
   f"setting scored {hind['train_sharpe']:.2f} on {TRAIN_LABEL}, so nobody choosing honestly in 2019 would have "
   "picked it. Quoting it as the result would be look-ahead.")

# --------------------------------------------------------------------------- iv. try it yourself
ui.section_heading("iv", "Try it yourself")
c1, c2, c3 = st.columns(3)
th = c1.select_slider("Signal needed (±)", horses.THRESHOLDS, value=horses.THRESHOLDS[0])
start = c2.select_slider("First month the bot may trade", months, value=months[0])
period = c3.segmented_control("Period", ["train", "test"], default="train",
                              format_func=lambda p: TRAIN_LABEL if p == "train" else TEST_LABEL) or "train"
p = horses.params(spec, float(th), months.index(start))
mine = ui.get_run(key, period, p)
base = ui.get_run(key, period)
r, b = mine["summary"]["returns"], base["summary"]["returns"]
ui.kpi_row([
    ("Your patience", wording.signed_k(r["total_pnl"]), None, f"Sharpe {ui.fmt_num(r['sharpe'])}"),
    ("Default rules", wording.signed_k(b["total_pnl"]), None, f"Sharpe {ui.fmt_num(b['sharpe'])}"),
    ("Trades", f"{mine['summary']['trades']['n_trades']}", None, f"default {base['summary']['trades']['n_trades']}"),
    ("Worst fall", ui.fmt_pct(r["max_dd"]), None, f"default {ui.fmt_pct(b['max_dd'])}"),
])
fig = go.Figure()
fig.add_scatter(x=base["daily"].index, y=base["daily"]["equity"], name="Default rules",
                line=dict(color=C["mist"], width=1.5))
fig.add_scatter(x=mine["daily"].index, y=mine["daily"]["equity"], name=f"±{th:g}, from {start}",
                line=dict(color=ui.PRICE_COLOR[key], width=2))
fig.add_hline(y=CAPITAL, line=dict(color=C["slate"], dash="dot", width=1))
fig.update_yaxes(tickprefix="$", tickformat="~s", title_text="Account value")
ui.show_chart(fig, f"{spec.name}: your patience against the default", 340)
log = ui.format_trades(mine["trades"], key)
if "WSI at signal" not in log.columns:
    log.insert(log.columns.get_loc("Why") + 1, "WSI at signal",
               mine["trades"]["wsi_at_signal"].astype(float).round(2).values)
with st.expander(f"Trade log for this setting ({len(log)} trades)"):
    st.dataframe(log.style.format({"WSI at signal": "{:+.2f}", "Net P&L ($)": ui.money_cell}, na_rep="n/a"),
                 hide_index=True, width="stretch")
md("Playing with the dials on the test period is exactly the hindsight trap above: useful for intuition, "
   "not evidence.")

ui.footer()
