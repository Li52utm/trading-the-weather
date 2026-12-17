"""V. The Catch: when does the market price the weather in? (event study + price discovery)"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

import ui  # noqa: E402
from config import COMMODITIES, TEST_LABEL, TRAIN_LABEL  # noqa: E402
from events import BETA_WINDOW, COOLDOWN_DAYS, PLACEBO_DRAWS, PRE_WINDOW, SHOCK_Z  # noqa: E402
from signals import DEFAULT_SIGNAL  # noqa: E402

md, C = ui.md, ui.COLORS
KIND_COLORS = {"Drought/heat shock": C["stress"], "Frost": C["rain"], "Benign spell": C["gain"]}

ui.apply_theme()
ui.chapter_heading(**ui.CHAPTERS["catch"])
ui.question_box("catch")

key = st.segmented_control("Commodity", list(COMMODITIES), default="coffee",
                           format_func=lambda k: COMMODITIES[k].name) or "coffee"
spec = COMMODITIES[key]
e = ui.load_events(key)
if e is None:
    ui.note("Event-study results not found. Run `python src/events.py`.", "warning")
    st.stop()

ui.section_heading("i", "The events")
md(f"""Weather shocks the bot itself could have seen:
- **Drought/heat shock**: daily stress crosses above +{SHOCK_Z} during the months that make the crop.
- **Benign spell**: it crosses below -{SHOCK_Z}.""" + ("""
- **Frost**: the first frost day of a cold spell in the Brazilian winter.""" if spec.frost_months else "") + f"""

At most one event of a kind every {COOLDOWN_DAYS} days. **Day 0** is the first trading day after the data was published
({DEFAULT_SIGNAL.lag_days} days after the weather). Returns are futures returns minus their exposure to the
{spec.fx_label} (beta from the previous {BETA_WINDOW} days only), so currency moves are not mistaken for weather news.""")
counts = e["cars"].groupby("kind").size()
ui.kpi_row([(k, f"{counts.get(k, 0)}", None, "events since 2005") for k in KIND_COLORS
            if k in counts.index or (k != "Frost" or spec.frost_months)])

ui.section_heading("ii", "Before or after the news?")
fig = go.Figure()
for kind in e["paths"].columns:
    path = e["paths"][kind] * 100
    fig.add_scatter(x=path.index, y=path.values, name=f"{kind} (n={counts.get(kind, 0)})",
                    line=dict(color=KIND_COLORS.get(kind, C["ink"]), width=2))
fig.add_vline(x=0, line=dict(color=C["slate"], dash="dot"), annotation_text="data published",
              annotation_font_color=C["slate"])
fig.add_hline(y=0, line=dict(color=C["rule"]))
fig.update_xaxes(title_text="Trading days from day 0")
fig.update_yaxes(title_text="Average cumulative abnormal return (%)", ticksuffix="%")
ui.show_chart(fig, f"{spec.name} futures around weather shocks", 420,
              f"Zero on the day before day 0; from {PRE_WINDOW} trading days before to 90 after.")

pv = e["pvalues"]
if not pv.empty:
    cols = st.columns(len(pv["kind"].unique()))
    for col, kind in zip(cols, pv["kind"].unique()):
        t = pv[pv["kind"] == kind][["horizon", "mean_car", "placebo_mean", "p_value", "share_positive"]]
        col.markdown(f"**{kind}**, {int(pv[pv['kind'] == kind]['n_events'].iloc[0])} events")
        col.dataframe(t.rename(columns={"horizon": "Window", "mean_car": "Events", "placebo_mean": "Random dates",
                                        "p_value": "p", "share_positive": "Share up"})
                      .style.format({"Events": "{:+.1%}", "Random dates": "{:+.1%}", "p": "{:.3f}", "Share up": "{:.0%}"}),
                      hide_index=True, width="stretch")
    md(f"p: how often {PLACEBO_DRAWS} sets of random dates in the same calendar months did at least as well "
       "(one-sided, in the direction of the result). Few events means wide uncertainty: read p-values above 0.05 as "
       "'not shown', not as 'shown false'.")

ui.section_heading("iii", "Month by month: is the weather still news?")
d = e["discovery"]
fig = go.Figure()
for period, label, color in (("train", TRAIN_LABEL, C["ink"]), ("test", TEST_LABEL, C["amber"])):
    s = d[d["period"] == period]
    fig.add_scatter(x=s["month"], y=s["corr_so_far"], name=f"{label}: WSI vs the move so far",
                    line=dict(color=color, width=2))
    fig.add_scatter(x=s["month"], y=s["corr_to_come"], name=f"{label}: WSI vs the move still to come",
                    line=dict(color=color, width=2, dash="dot"))
fig.add_hline(y=0, line=dict(color=C["rule"]))
fig.update_yaxes(title_text="Correlation across seasons", range=[-1, 1])
ui.show_chart(fig, "Has the price already moved with the weather?", 400)
md("For each decision month: the correlation, across seasons, between the WSI known that day and the futures move "
   "from the start of the season (solid) or still to come until the harvest exit (dotted). A trader can only "
   "profit from the dotted line. If the solid line is positive and the dotted one is near zero, the weather is "
   f"already in the price. Each point rests on ten ({TRAIN_LABEL}) or six ({TEST_LABEL}) seasons, so treat the "
   "shape, not single points, as the evidence.")

ui.section_heading("iv", "Every event")
cars = e["cars"].copy()
for c in ("weather_date", "published", "event_date"):
    cars[c] = cars[c].dt.date
st.dataframe(cars, hide_index=True, width="stretch", height=320)

ui.footer()
