"""II. The Weather: how rain, heat and soil become one number, and whether it predicts the harvest."""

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
from backtest import DEFAULT_STRATEGY  # noqa: E402
from config import COMMODITIES  # noqa: E402
from data import crop_year, season_day  # noqa: E402
from signals import DEFAULT_SIGNAL as P  # noqa: E402

md, C = ui.md, ui.COLORS

ui.apply_theme()
ui.chapter_heading(**ui.CHAPTERS["weather"])
ui.question_box("weather")

key = st.segmented_control("Commodity", list(COMMODITIES), default="coffee",
                           format_func=lambda k: COMMODITIES[k].name) or "coffee"
spec = COMMODITIES[key]
sig = ui.get_signals(key)

ui.section_heading("i", "Where the bot looks")
r = pd.DataFrame([{"region": n, **v} for n, v in spec.regions.items()])
fig = go.Figure(go.Scattergeo(lat=r["lat"], lon=r["lon"], text=r["region"], mode="markers+text",
                              textposition="top center", customdata=r["weight"],
                              marker=dict(size=r["weight"] * 80, color=ui.PRICE_COLOR[key], opacity=0.85,
                                          line=dict(color="#FFFFFF", width=2)),
                              hovertemplate="%{text}<br>weight %{customdata:.0%}<extra></extra>"))
center = dict(lat=float(r["lat"].mean()), lon=float(r["lon"].mean()))
fig.update_geos(center=center, projection_scale=6 if key == "coffee" else 5, showcountries=True,
                showsubunits=True, landcolor="#EFEBE3", countrycolor="#B9B2A8", subunitcolor="#D7D1C6",
                showocean=True, oceancolor="#F7F5F0", bgcolor="rgba(0,0,0,0)", showframe=False)
fig.update_layout(showlegend=False, hovermode="closest")
c1, c2 = st.columns([3, 2])
with c1:
    ui.show_chart(fig, f"{len(spec.regions)} grid points, sized by their share of output", 380)
with c2:
    md(spec.story)
    md("Each point is a NASA POWER grid cell (about 50 km across) with daily rain, maximum and minimum "
       "temperature, and root-zone soil wetness back to 2000. The weights are rough shares of national output, "
       "fixed before any backtest.")
    st.dataframe(r.rename(columns={"region": "Region", "lat": "Lat", "lon": "Lon", "weight": "Weight"})
                 .style.format({"Weight": "{:.0%}", "Lat": "{:.2f}", "Lon": "{:.2f}"}), hide_index=True)

ui.section_heading("ii", "From weather to one number")
md(f"""For each region and each day:
1. **Rain**: total rainfall over the last {P.rain_window} days. **Soil**: average root-zone wetness over the last
   {P.soil_window} days. **Heat**: number of days above {P.heat_c:.0f}°C in the last {P.heat_window} days.
2. Each is turned into a z-score against **the same days of every earlier season only**, so 2014 is judged
   against 2001–2013, never against the future.
3. **Daily stress** = {P.w_rain:.2f} × (dry rain) + {P.w_soil:.2f} × (dry soil) + {P.w_heat:.2f} × (heat), weighted across
   regions. Above zero is worse than usual.
4. The **season WSI** averages daily stress over the months that make the crop ({', '.join(pd.Timestamp(2000, m, 1).strftime('%b') for m in spec.critical_months)}).
5. The **relative WSI**, which the bot trades, scores this season's WSI against earlier seasons on the same day.
   That removes slow warming: every recent season has more hot days than the 2000s, and without this step the bot
   would be long almost all the time.
6. The bot sees all of this **{P.lag_days} days late**, the delay with which NASA publishes.""")

ui.section_heading("iii", "The index through time")
rel = sig["wsi_rel"]
stress = sig["stress"]["stress"]
first = int(crop_year(rel.dropna().index[:1], spec)[0])
fig = go.Figure()
fig.add_scatter(x=stress.index, y=stress.rolling(7).mean(), name="Daily stress (7-day average)",
                line=dict(color=C["mist"], width=1))
fig.add_scatter(x=rel.index, y=rel, name="Relative WSI (what the bot trades)", line=dict(color=C["ink"], width=1.8))
for y0 in (DEFAULT_STRATEGY.threshold, -DEFAULT_STRATEGY.threshold):
    fig.add_hline(y=y0, line=dict(color=C["slate"], dash="dot", width=1))
fig.update_yaxes(title_text="z-score (above 0 = worse weather)")
fig.update_xaxes(range=[pd.Timestamp(first - 1, 1, 1), rel.index[-1]])
ui.show_chart(fig, f"{spec.name}: weather stress since crop {first}", 380,
              f"Dotted lines: the ±{DEFAULT_STRATEGY.threshold} trading thresholds.")

reg = ui.get_regional(key).resample("MS").mean().loc[f"{first - 1}":]
fig = go.Figure(go.Heatmap(z=reg.T.values, x=reg.index, y=reg.columns, colorscale=ui.DIVERGING, zmid=0, zmin=-2.5,
                           zmax=2.5, colorbar=dict(title="stress"),
                           hovertemplate="%{y}<br>%{x|%b %Y}<br>stress %{z:+.2f}<extra></extra>"))
fig.update_layout(hovermode="closest")
ui.show_chart(fig, "Stress by region and month (red: drier and hotter than earlier seasons; blue: kinder)", 300)

ui.section_heading("iv", "Does bad weather shrink the harvest?")
table, fit = ui.get_harvest(key)
if key == "coffee":
    md("Brazilian arabica alternates big 'on' years and smaller 'off' years, so each harvest is compared with the one "
       "**two years earlier**, the same point in the cycle.")
    ylab = "Arabica output vs two years earlier"
else:
    md("US corn yields rise every year with better seed, so each harvest is compared with a straight-line **trend "
       "fitted on the ten previous years only**.")
    ylab = "Yield vs its 10-year trend"
fig = go.Figure()
for test, name, color in ((table.index <= 2019, "To 2019", C["ink"]), (table.index >= 2020, "2020 onwards", C["amber"])):
    t = table[test]
    fig.add_scatter(x=t["wsi"], y=t["surprise"] * 100, mode="markers+text", text=t.index.astype(str),
                    textposition="top center", name=name, textfont=dict(color=C["slate"], size=10),
                    marker=dict(size=10, color=color, line=dict(color="#FFFFFF", width=1.5)),
                    hovertemplate="Crop %{text}<br>WSI %{x:+.2f}<br>%{y:+.1f}%<extra></extra>")
xs = np.linspace(table["wsi"].min(), table["wsi"].max(), 20)
b = np.polyfit(table["wsi"], table["surprise"] * 100, 1)
fig.add_scatter(x=xs, y=np.polyval(b, xs), mode="lines", name="Straight-line fit",
                line=dict(color=C["slate"], dash="dot", width=1.2))
fig.update_xaxes(title_text="Relative WSI just before the harvest")
fig.update_yaxes(title_text=f"{ylab} (%)", ticksuffix="%")
fig.update_layout(hovermode="closest")
c1, c2 = st.columns([3, 2])
with c1:
    ui.show_chart(fig, f"{spec.usda_label} against the weather index", 420,
                  "USDA figures are final estimates, used only to judge the index, never to trade.")
with c2:
    ui.kpi_row([("Correlation", f"{fit['corr']:+.2f}", None, f"{fit['n']} harvests"),
                ("Slope", f"{fit['slope'] * 100:+.1f}%", None, "per WSI point")])
    usda_fmt = "{:,.0f}" if spec.usda_target == "arabica_production" else "{:,.1f}"
    st.dataframe(table.rename_axis("Crop year").rename(columns={"wsi": "WSI", "surprise": "Surprise", "level": "USDA"})
                 .style.format({"WSI": "{:+.2f}", "Surprise": "{:+.1%}", "USDA": usda_fmt}), height=330)

ui.section_heading("v", "Look at one season")
seasons = sorted(set(crop_year(rel.dropna().index, spec)))
pick = st.select_slider("Crop year", seasons, value=2014 if key == "coffee" and 2014 in seasons else seasons[-2])
w = ui.get_weather(key)
w = w.assign(cy=crop_year(w["date"], spec), day=season_day(w["date"], spec.season_start_month))
belt = w.groupby(["cy", "day"])["rain_mm"].mean().unstack(0).cumsum()
start = pd.Timestamp(pick - spec.harvest_lag, spec.season_start_month, 1)
xs = start + pd.to_timedelta(belt.index, unit="D")
earlier = belt[[c for c in belt.columns if c < pick]]
fig = go.Figure()
fig.add_scatter(x=xs, y=earlier.quantile(0.9, axis=1), line=dict(width=0), showlegend=False, hoverinfo="skip")
fig.add_scatter(x=xs, y=earlier.quantile(0.1, axis=1), fill="tonexty", fillcolor="rgba(185,178,168,0.3)",
                line=dict(width=0), name="Earlier seasons, 10th to 90th percentile")
fig.add_scatter(x=xs, y=earlier.median(axis=1), line=dict(color=C["slate"], dash="dot", width=1.2), name="Earlier median")
fig.add_scatter(x=xs, y=belt[pick], line=dict(color=C["rain"], width=2.2), name=f"Crop {pick}")
fig.update_yaxes(title_text="Cumulative rain since season start (mm, average of regions)")
ui.show_chart(fig, f"Rain in crop {pick} against every earlier season", 380)

ui.footer()
