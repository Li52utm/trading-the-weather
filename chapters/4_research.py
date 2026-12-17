"""IV. The Research: a fixed grid chosen on 2010-2019, judged on 2020-2025, and tested against luck."""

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
from config import TEST_LABEL, TRAIN_LABEL  # noqa: E402
from research import MIN_TRADES, MODES, THRESHOLDS, WEIGHTS  # noqa: E402

md, C = ui.md, ui.COLORS

ui.apply_theme()
ui.chapter_heading(**ui.CHAPTERS["research"])
ui.question_box("research")

key = st.segmented_control("Commodity", ["coffee", "corn"], default="coffee",
                           format_func=lambda k: ui.COMMODITIES[k].name) or "coffee"
res = ui.load_research(key)
if res is None:
    ui.note("Research results not found. Run `python src/research.py` to generate them.", "warning")
    st.stop()
g, sel = res["grid"], res["selected"]
chosen = g[g["combo_id"] == sel["combo_id"]].iloc[0]
default = g[g["is_default"]].iloc[0]
bench_test = ui.get_benchmark(key, "test")["summary"]["returns"]["total_pnl"]

ui.section_heading("i", "The grid, fixed before any result was seen")
md(f"{len(g)} settings: {len(WEIGHTS)} ways to weight rain, soil and heat ({', '.join(WEIGHTS)}), "
   f"{len(THRESHOLDS)} thresholds ({', '.join(str(t) for t in THRESHOLDS)}), {len(MODES)} holding styles (re-read "
   "monthly, or hold the first call to harvest)" + (", frost alarm on or off" if g["frost_overlay"].nunique() > 1 else "") +
   f". Each is ranked on {TRAIN_LABEL} only (at least {MIN_TRADES} trades), the best is chosen, and only then is it "
   f"run once on {TEST_LABEL}.")
ui.kpi_row([
    ("Chosen setting", f"#{int(chosen['combo_id'])}", None,
     f"{chosen['weights']}, threshold {chosen['threshold']}, {chosen['mode']}"),
    ("Training Sharpe", ui.fmt_num(chosen["train_sharpe"]), None, TRAIN_LABEL),
    ("Test Sharpe", ui.fmt_num(chosen["test_sharpe"]), None, TEST_LABEL),
    ("Default, test Sharpe", ui.fmt_num(default["test_sharpe"]), None, "the untuned rules"),
])

fig = go.Figure()
fig.add_scatter(x=g["train_sharpe"], y=g["test_sharpe"], mode="markers", name="Every setting",
                marker=dict(size=8, color=C["mist"], line=dict(color="#FFFFFF", width=1)),
                customdata=np.c_[g["combo_id"], g["weights"], g["threshold"], g["mode"]],
                hovertemplate="#%{customdata[0]} %{customdata[1]}, th %{customdata[2]}, %{customdata[3]}"
                              "<br>train %{x:.2f} / test %{y:.2f}<extra></extra>")
fig.add_scatter(x=[default["train_sharpe"]], y=[default["test_sharpe"]], mode="markers+text", text=["default"],
                textposition="top center", name="Default rules",
                marker=dict(size=12, color=C["ink"], symbol="diamond", line=dict(color="#FFFFFF", width=1.5)))
fig.add_scatter(x=[chosen["train_sharpe"]], y=[chosen["test_sharpe"]], mode="markers+text", text=["chosen"],
                textposition="bottom center", name="Best on training",
                marker=dict(size=12, color=C["coffee"], line=dict(color="#FFFFFF", width=1.5)))
fig.add_hline(y=0, line=dict(color=C["slate"], dash="dot", width=1))
fig.add_vline(x=0, line=dict(color=C["slate"], dash="dot", width=1))
fig.update_xaxes(title_text=f"Sharpe, {TRAIN_LABEL} (training)")
fig.update_yaxes(title_text=f"Sharpe, {TEST_LABEL} (test)")
fig.update_layout(hovermode="closest")
ui.show_chart(fig, "Does a good training score predict a good test score?", 440)

beat_bench = int((g["test_pnl"] > bench_test).sum())
md(f"Spearman rank correlation between training and test Sharpe: **{sel['rank_corr']:+.2f}** (p = "
   f"{sel['rank_p']:.2f}, {sel['rank_n']} settings). {sel['n_positive_test']} of {len(g)} settings made money on the "
   f"test seasons, but only **{beat_bench}** beat simply holding the futures long every season "
   f"({wording.signed_k(bench_test)}): much of the test-period profit came from a rising market, not from reading "
   "the weather.")

nb = g[(g["weights"] == chosen["weights"]) & (g["mode"] == chosen["mode"]) & (g["frost_overlay"] == chosen["frost_overlay"])]
st.dataframe(nb[["threshold", "train_sharpe", "test_sharpe", "train_trades", "test_trades"]]
             .rename(columns={"threshold": "Threshold", "train_sharpe": "Train Sharpe", "test_sharpe": "Test Sharpe",
                              "train_trades": "Train trades", "test_trades": "Test trades"})
             .style.format({"Train Sharpe": "{:+.2f}", "Test Sharpe": "{:+.2f}"}), hide_index=True)
md("The chosen setting's neighbours (same weights and holding style, other thresholds): a lone spike among weak "
   "neighbours is a warning sign of luck.")

ui.section_heading("ii", "The placebo test: the right weather in the wrong year")
md(f"Each placebo gives every season the weather signal (and frost alarms) of a different season from the same "
   f"period, picked at random, and reruns the backtest: {sel['placebo_runs']} times per period. The mix of good and "
   "bad weather is identical; only the link to that year's prices is broken. If the real bot does no better than "
   "most placebos, its profit is not evidence that it read the weather.")
pl = res["placebo"]
cols = st.columns(2)
for col, period, label in zip(cols, ("train", "test"), (TRAIN_LABEL, TEST_LABEL)):
    info = sel["placebo"][f"default_{period}"]
    sims = pl[(pl["strategy"] == "default") & (pl["period"] == period)]["sharpe"]
    fig = go.Figure(go.Histogram(x=sims, nbinsx=40, marker_color=C["mist"], name="Placebos"))
    fig.add_vline(x=info["real_sharpe"], line=dict(color=C["coffee"], width=2.5),
                  annotation_text=f"real bot, p = {info['p_value']:.3f}", annotation_font_color=C["coffee"])
    fig.update_xaxes(title_text="Sharpe ratio")
    fig.update_layout(showlegend=False, bargap=0.05, hovermode="closest")
    with col:
        ui.show_chart(fig, f"Default rules, {label}: {wording.luck_phrase(info['p_value'])}", 300)
rows = [{"Rules": s.title(), "Period": TRAIN_LABEL if p == "train" else TEST_LABEL,
         "Real Sharpe": v["real_sharpe"], "Median placebo": v["median_placebo"], "p-value": v["p_value"],
         "Verdict": wording.luck_phrase(v["p_value"])}
        for s in ("default", "chosen") for p in ("train", "test") for v in [sel["placebo"][f"{s}_{p}"]]]
st.dataframe(pd.DataFrame(rows).style.format({"Real Sharpe": "{:+.2f}", "Median placebo": "{:+.2f}", "p-value": "{:.3f}"}),
             hide_index=True, width="stretch")
md("p-value: the share of placebos that did at least as well as the real bot (one-sided, with the usual +1 "
   "correction so it is never exactly zero).")

ui.section_heading("iii", "The whole grid")
show = g.drop(columns=["is_default"]).sort_values("train_sharpe", ascending=False)
st.dataframe(show, hide_index=True, width="stretch", height=360)
st.download_button("Download the grid (CSV)", show.to_csv(index=False).encode(), f"research_grid_{key}.csv", "text/csv")

ui.footer()
