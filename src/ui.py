"""Shared helpers for the Streamlit dashboard: caching, formatting, theme and page furniture.

This module only caches, formats and plots. Strategy logic lives in the other src modules,
and every verdict sentence comes from wording.py.
"""

from __future__ import annotations

import hashlib
import html
import json
from dataclasses import replace

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

import backtest as bt
import data
import events as ev
import harvest
import horses
import options as op
import research
import trade_idea as ti
import validation
import wording
from config import CAPITAL, COMMODITIES, ROOT, TEST_LABEL, TEST_YEARS, TRAIN_LABEL, TRAIN_YEARS
from metrics import summarise
from signals import DEFAULT_SIGNAL, compute_signals, regional_stress

PERIODS = {"train": TRAIN_YEARS, "test": TEST_YEARS}
PERIOD_LABELS = {"train": f"{TRAIN_LABEL} (headline backtest)", "test": f"{TEST_LABEL} (out of sample)",
                 "all": f"{TRAIN_LABEL[:4]}–{TEST_LABEL[-4:]} (everything)"}
REPO_URL = "https://github.com/Li52utm/trading-the-weather"


# --------------------------------------------------------------------------- #
# Cached data and model runs (snapshots only: nothing here downloads)
# --------------------------------------------------------------------------- #
def _stamp(key: str) -> tuple:
    """Snapshot file versions: part of every cache key, so a refresh is picked up."""
    paths = [data.snapshot_path(k, key) for k in ("weather", "prices")]
    return tuple((p.stat().st_mtime, p.stat().st_size) for p in paths)


@st.cache_data(show_spinner="Loading prices ...")
def _prices(key: str, stamp: tuple) -> pd.DataFrame:
    return data.load_prices(key)


@st.cache_data(show_spinner="Loading weather ...")
def _weather(key: str, stamp: tuple) -> pd.DataFrame:
    return data.load_weather(key)


def get_prices(key: str = "coffee") -> pd.DataFrame:
    return _prices(key, _stamp(key))


def get_weather(key: str = "coffee") -> pd.DataFrame:
    return _weather(key, _stamp(key))


@st.cache_data(show_spinner="Reading the weather ...")
def _signals(key: str, weights: str, stamp: tuple) -> dict:
    p = research.signal_params(weights)
    return compute_signals(get_weather(key), COMMODITIES[key], p)


def get_signals(key: str = "coffee", weights: str = "balanced") -> dict:
    return _signals(key, weights, _stamp(key))


@st.cache_data(show_spinner=False)
def _regional(key: str, stamp: tuple) -> pd.DataFrame:
    return regional_stress(get_weather(key), COMMODITIES[key], DEFAULT_SIGNAL)


def get_regional(key: str = "coffee") -> pd.DataFrame:
    return _regional(key, _stamp(key))


def default_params(key: str) -> bt.StrategyParams:
    """The rules fixed in advance; corn has no frost months, so no frost alarm."""
    return replace(bt.DEFAULT_STRATEGY, frost_overlay=bool(COMMODITIES[key].frost_months))


@st.cache_data(show_spinner="Running the backtest ...")
def _run(key: str, period: str, params: tuple, weights: str, bt_kwargs: tuple, stamp: tuple) -> dict:
    spec = COMMODITIES[key]
    sp = bt.StrategyParams(**dict(params))
    if period == "all":
        start, end = bt.period_bounds(TRAIN_YEARS, spec)[0], bt.period_bounds(TEST_YEARS, spec)[1]
    else:
        start, end = bt.period_bounds(PERIODS[period], spec)
    res = bt.run_strategy(get_prices(key), get_signals(key, weights), spec, sp, start, end, **dict(bt_kwargs))
    res["summary"] = summarise(res["daily"], res["trades"], dict(bt_kwargs).get("capital", CAPITAL))
    return res


def get_run(key: str = "coffee", period: str = "train", params: bt.StrategyParams | None = None,
            weights: str = "balanced", **bt_kwargs) -> dict:
    """{"daily", "trades", "signal", "summary"} for a commodity, period ("train", "test", "all")."""
    params = params or default_params(key)
    return _run(key, period, tuple(sorted(params.as_dict().items())), weights, tuple(sorted(bt_kwargs.items())),
                _stamp(key))


def get_benchmark(key: str = "coffee", period: str = "train", **bt_kwargs) -> dict:
    return get_run(key, period, bt.BENCHMARK, **bt_kwargs)


@st.cache_data(show_spinner="Pricing simulated options ...")
def _options(key: str, period: str, structure: str, stamp: tuple) -> pd.DataFrame:
    spec = COMMODITIES[key]
    res = get_run(key, period)
    start, end = bt.period_bounds(PERIODS[period], spec)
    return op.simulate(get_prices(key), res["signal"], spec, structure, start=start, end=end)


def get_options(key: str, period: str, structure: str) -> pd.DataFrame:
    return _options(key, period, structure, _stamp(key))


@st.cache_data(show_spinner=False)
def _harvest(key: str, stamp: tuple) -> tuple[pd.DataFrame, dict]:
    spec = COMMODITIES[key]
    t = harvest.harvest_table(get_signals(key)["wsi_rel"], data.load_usda(key), spec)
    return t, harvest.harvest_fit(t)


def get_harvest(key: str = "coffee") -> tuple[pd.DataFrame, dict]:
    return _harvest(key, _stamp(key))


@st.cache_data(show_spinner="Reading the latest close ...")
def _trade(key: str, stamp: tuple) -> dict:
    spec = COMMODITIES[key]
    prices, sig = get_prices(key), get_signals(key)
    state = ti.current_state(prices, sig, spec, data.weather_through(key))
    ana = ti.analogues(prices, sig, spec, state)
    n = int(abs(state["position_contracts"])) or ti.contracts_for(state, spec)
    rr = ti.risk_reward(state, ana, spec, n)
    return {"state": state, "analogues": ana, "band": ana.attrs.get("band", ti.ANALOGUE_BAND), "contracts": n,
            "risk_reward": rr, "recommendation": ti.recommendation(state, rr),
            "conviction": ti.conviction(state["wsi"]), "ticket": ti.ticket(state, spec, n),
            "scenarios": ti.scenario_grid(state, spec, n)}


def get_trade(key: str = "coffee") -> dict:
    return _trade(key, _stamp(key))


# --------------------------------------------------------------------------- #
# Precomputed research and event-study results (written by the refresh)
# --------------------------------------------------------------------------- #
def _mtimes(paths: dict) -> tuple:
    return tuple(p.stat().st_mtime if p.exists() else 0 for p in paths.values())


@st.cache_data(show_spinner=False)
def _research(key: str, stamps: tuple) -> dict | None:
    paths = research.research_paths(key)
    if not all(p.exists() for p in paths.values()):
        return None
    return {"grid": pd.read_csv(paths["grid"]), "selected": json.loads(paths["selected"].read_text()),
            "placebo": pd.read_csv(paths["placebo"]), "sensitivity": pd.read_csv(paths["sensitivity"])}


def load_research(key: str = "coffee") -> dict | None:
    return _research(key, _mtimes(research.research_paths(key)))


@st.cache_data(show_spinner=False)
def _events(key: str, stamps: tuple) -> dict | None:
    paths = ev.event_paths(key)
    if not all(p.exists() for p in paths.values()):
        return None
    cars = pd.read_csv(paths["cars"], parse_dates=["weather_date", "published", "event_date"])
    pv = pd.read_csv(paths["pvalues"]) if paths["pvalues"].stat().st_size > 5 else pd.DataFrame()
    pth = pd.read_csv(paths["paths"], index_col=0) if paths["paths"].stat().st_size > 5 else pd.DataFrame()
    return {"cars": cars, "pvalues": pv, "paths": pth, "discovery": pd.read_csv(paths["discovery"])}


def load_events(key: str = "coffee") -> dict | None:
    return _events(key, _mtimes(ev.event_paths(key)))


@st.cache_data(show_spinner=False)
def _horses(key: str, stamps: tuple) -> dict | None:
    return horses.load(key)


def load_horses(key: str = "coffee") -> dict | None:
    return _horses(key, _mtimes(horses.paths(key)))


def load_validation() -> dict | None:
    return validation.load_report()


def placebo_p(key: str, strategy: str, period: str) -> float:
    r = load_research(key)
    if r is None:
        return float("nan")
    return float(r["selected"]["placebo"][f"{strategy}_{period}"]["p_value"])


# --------------------------------------------------------------------------- #
# Headline numbers shared by the Story, the README and the answer boxes
# --------------------------------------------------------------------------- #
def headline(key: str = "coffee") -> dict:
    out = {}
    for period in PERIODS:
        bot = get_run(key, period)["summary"]
        bench = get_benchmark(key, period)["summary"]
        out[period] = {"bot": bot, "bench": bench, "p": placebo_p(key, "default", period)}
    return out


# --------------------------------------------------------------------------- #
# Formatting
# --------------------------------------------------------------------------- #
NA = "n/a"


def _missing(x) -> bool:
    return x is None or (isinstance(x, float) and np.isnan(x))


def fmt_money(x: float) -> str:
    """-$146.9k, $1.12M, $850."""
    if _missing(x):
        return NA
    sign = "-" if x < 0 else ""
    x = abs(x)
    body = f"{x / 1e6:.2f}".removesuffix(".00") + "M" if x >= 1e6 else (f"{x / 1e3:.1f}".removesuffix(".0") + "k" if x >= 1e3 else f"{x:.0f}")
    return f"{sign}${body}"


def money_cell(x: float) -> str:
    """Table cell: -$114,316 (sign before the dollar)."""
    return NA if _missing(x) else f"{'-' if x < 0 else ''}${abs(x):,.0f}"


def fmt_pct(x: float, decimals: int = 1, sign: bool = False) -> str:
    if _missing(x):
        return NA
    return f"{x:+.{decimals}%}" if sign else f"{x:.{decimals}%}"


def fmt_num(x: float, decimals: int = 2) -> str:
    return NA if _missing(x) else f"{x:.{decimals}f}"


def escape_dollars(text: str) -> str:
    """Markdown reads text between two '$' as LaTeX: escape them."""
    return text.replace("$", "\\$")


def md(text: str) -> None:
    st.markdown(escape_dollars(text))


def day(ts, long_month: bool = False) -> str:
    ts = pd.Timestamp(ts)
    return f"{ts.day} {ts:%B %Y}" if long_month else f"{ts.day} {ts:%b %Y}"


# --------------------------------------------------------------------------- #
# Theme tokens: the only place colours and fonts are defined
# (.streamlit/config.toml repeats the page colours; keep the two in step)
# --------------------------------------------------------------------------- #
COLORS = {
    "paper": "#F7F5F0",    # page background (warm)
    "surface": "#FFFFFF",
    "ink": "#1E1B18",      # text and the main series
    "slate": "#6B655E",    # muted text, secondary series
    "mist": "#B9B2A8",     # background series
    "rule": "#E3DED4",     # thin borders
    "coffee": "#7A4A2A",   # ONLY for coffee price series
    "corn": "#B08A12",     # ONLY for corn price series
    "rain": "#2F6690",     # benign weather / the cool pole
    "stress": "#B5462F",   # hostile weather / the warm pole
    "gain": "#1E8A6E",
    "loss": "#8E2C3A",
    "amber": "#C26B1A",    # warnings
}
DIVERGING = [[0.0, "#2F6690"], [0.25, "#8DB3CF"], [0.5, "#EDEAE3"], [0.75, "#DDA08F"], [1.0, "#B5462F"]]
HEADING_FONT = "'Libre Caslon Text', Georgia, serif"
BODY_FONT = "'IBM Plex Sans', 'Helvetica Neue', Arial, sans-serif"
GRID_COLOR = "rgba(107, 101, 94, 0.16)"
PRICE_COLOR = {"coffee": COLORS["coffee"], "corn": COLORS["corn"]}


def pnl_color(x: float) -> str:
    return COLORS["gain"] if x >= 0 else COLORS["loss"]


_AXIS = dict(gridcolor=GRID_COLOR, linecolor=COLORS["rule"], zeroline=False,
             tickfont=dict(color=COLORS["slate"]), title=dict(font=dict(color=COLORS["slate"])))
pio.templates["weather"] = go.layout.Template(layout=dict(
    font=dict(family=BODY_FONT, size=12, color=COLORS["ink"]),
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    colorway=[COLORS["ink"], COLORS["slate"], COLORS["amber"], COLORS["mist"]],
    xaxis=_AXIS, yaxis=_AXIS,
    hoverlabel=dict(bgcolor=COLORS["surface"], bordercolor=COLORS["rule"], font=dict(family=BODY_FONT, color=COLORS["ink"])),
))


def style_figure(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(template="weather", height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family=BODY_FONT, size=12, color=COLORS["ink"]),
                      margin=dict(l=8, r=8, t=40, b=8),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0,
                                  font=dict(color=COLORS["slate"]), bgcolor="rgba(0,0,0,0)"),
                      hovermode="x unified")
    fig.update_xaxes(**_AXIS)
    fig.update_yaxes(**_AXIS)
    return fig


def source_line(extra: str = "") -> str:
    last = data.snapshot_date("coffee")
    src = "NASA POWER, Yahoo Finance, FRED, USDA FAS"
    return f"Source: {src}; project calculations{extra}. Data as of {last.day} {last:%B %Y}."


def show_chart(fig: go.Figure, title: str | None = None, height: int = 380, caption: str = "") -> None:
    """HTML title (wraps on phones), the styled figure, then the source line."""
    if title:
        st.html(f'<div class="chart-title">{html.escape(title)}</div>')
    st.plotly_chart(style_figure(fig, height), width="stretch")
    st.caption(escape_dollars((caption + " " if caption else "") + source_line()))


# --------------------------------------------------------------------------- #
# Chapters
# --------------------------------------------------------------------------- #
SERIES_TITLE = "Trading the Weather: a case study in ten parts"

CHAPTERS = {
    "story": dict(numeral="I", title="The Story", subtitle="Blaming the weather, then trying to trade it"),
    "weather": dict(numeral="II", title="The Weather", subtitle="Turning rain, heat and soil into one number"),
    "backtest": dict(numeral="III", title="The Backtest",
                     subtitle="Every trade, every cost, every setting exposed, and no look-ahead"),
    "research": dict(numeral="IV", title="The Research", subtitle="Choose on 2010–2019, judge on 2020–2025, test against luck"),
    "catch": dict(numeral="V", title="The Catch", subtitle="When does the market price the weather in?"),
    "options": dict(numeral="VI", title="The Options", subtitle="Calls, puts and spreads on the same signals"),
    "corn": dict(numeral="VII", title="Corn", subtitle="The same bot, unchanged, on a different crop"),
    "trade_idea": dict(numeral="VIII", title="The Trade Idea", subtitle="What the bot would do at today's close"),
    "million": dict(numeral="IX", title="The Million", subtitle="Could the weather make me a millionaire?"),
    "horses": dict(numeral="X", title="Holding Our Horses",
                   subtitle="Trade only when the signal is strong and the season has had time to speak"),
}

QUESTIONS = {
    "story": "Can a weather-driven bot make money trading coffee futures?",
    "weather": "Does bad weather actually shrink the harvest?",
    "backtest": "Does it make money after costs?",
    "research": "Does tuning the settings help?",
    "catch": "When does the market price the weather in?",
    "options": "Do options beat futures on the same signals?",
    "corn": "Does the same bot work on corn?",
    "trade_idea": "Is there a trade today?",
    "million": "Could the weather make me a millionaire?",
    "horses": "Does waiting for a stronger, more mature signal help?",
}


def question_box(key: str) -> None:
    """The question and its answer, generated from the numbers by wording.py."""
    ans = chapter_answer(key)
    if ans is not None:
        answer_box(QUESTIONS[key], *ans)


def chapter_answer(key: str) -> tuple[str, str] | None:
    """(short answer, reason) for a chapter's question, or None when its results are missing."""
    h = headline("coffee")
    if key == "story":
        tr, te = h["train"], h["test"]
        ans = wording.story_answer(tr["bot"]["returns"]["total_pnl"], tr["bot"]["returns"]["sharpe"], tr["p"],
                                   te["bot"]["returns"]["total_pnl"], te["bot"]["returns"]["sharpe"], te["p"],
                                   TRAIN_LABEL, TEST_LABEL)
    elif key == "backtest":
        r = h["train"]["bot"]["returns"]
        ans = wording.backtest_answer(r["total_pnl"], r["gross_pnl"], r["total_costs"],
                                      h["train"]["bench"]["returns"]["total_pnl"], TRAIN_LABEL)
    elif key == "weather":
        _, fit = get_harvest("coffee")
        ans = wording.weather_answer(fit["corr"], fit["slope"], fit["n"], COMMODITIES["coffee"].usda_label)
    elif key == "research":
        res = load_research("coffee")
        if res is None:
            return None
        g, sel = res["grid"], res["selected"]
        chosen = g[g["combo_id"] == sel["combo_id"]].iloc[0]
        default = g[g["is_default"]].iloc[0]
        ans = wording.tuning_answer(chosen["train_sharpe"], chosen["test_sharpe"], default["test_sharpe"],
                                    sel["rank_corr"], sel["n_positive_test"], sel["n_settings"])
    elif key == "catch":
        e = load_events("coffee")
        pv = e["pvalues"]
        d = pv[pv["kind"] == "Drought/heat shock"].set_index("horizon")
        ans = wording.catch_answer(d.at["pre 20 days", "mean_car"], d.at["pre 20 days", "p_value"],
                                   d.at["30 days", "mean_car"], d.at["30 days", "p_value"], int(d["n_events"].iloc[0]))
    elif key == "options":
        o = {s: op.option_summary(get_options("coffee", "train", s)) for s in op.STRUCTURES}
        fut = h["train"]["bot"]["returns"]
        ans = wording.options_answer(fut["total_pnl"], o["Long options"]["total_pnl"], o["Vertical spread"]["total_pnl"],
                                     fut["max_dd"], o["Long options"]["max_dd"])
    elif key == "corn":
        c = headline("corn")
        _, fit = get_harvest("corn")
        ans = wording.corn_answer(c["train"]["bot"]["returns"]["total_pnl"], c["test"]["bot"]["returns"]["total_pnl"],
                                  h["test"]["bot"]["returns"]["total_pnl"], fit["corr"], c["train"]["p"], c["test"]["p"])
    elif key == "trade_idea":
        t = get_trade("coffee")
        ans = wording.trade_answer(t["recommendation"], t["state"]["direction"], t["state"]["wsi"], t["conviction"],
                                   COMMODITIES["coffee"].name)
    elif key == "horses":
        hz = load_horses("coffee")
        if hz is None:
            return None
        g, sel = hz["grid"], hz["selected"]
        d = g[g["is_default"]].iloc[0]
        c = g[(g["threshold"] == sel["threshold"]) & (g["wait_months"] == sel["wait_months"])].iloc[0]
        ans = wording.horses_answer(d["train_sharpe"], d["test_sharpe"], c["train_sharpe"], c["test_sharpe"],
                                    bool(c["is_default"]), f"threshold {sel['threshold']:g}, from {sel['first_month']}",
                                    sel["n_settings"], sel["placebo"]["test"]["p_value"])
    elif key == "million":
        ann, years = million_pace()
        ans = wording.million_answer(ann, years, MILLION_START)
    else:
        raise ValueError(key)
    return ans


MILLION_START = 100_000.0


def million_pace() -> tuple[float, float]:
    """The bot's whole-sample annual return on capital (train + test) and the years $100k needs at that pace."""
    pnl, yrs = 0.0, 0.0
    for period in PERIODS:
        r = get_run("coffee", period)["summary"]["returns"]
        pnl += r["total_pnl"]
        yrs += r["years"]
    ann = pnl / CAPITAL / yrs if yrs else float("nan")
    years = np.log(1_000_000 / MILLION_START) / np.log(1 + ann) if ann > 0 else float("inf")
    return float(ann), float(years)


_CSS = f"""
<style>
:root {{ --paper:{COLORS['paper']}; --ink:{COLORS['ink']}; --slate:{COLORS['slate']}; --rule:{COLORS['rule']};
  --amber:{COLORS['amber']}; --loss:{COLORS['loss']}; --coffee:{COLORS['coffee']}; }}
[data-testid="stMainBlockContainer"] {{ max-width: 1100px; padding: 2.5rem 1.5rem 5rem 1.5rem; }}
[data-testid="stMain"] h2 {{ margin-top: 2.75rem; }}
[data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li,
[data-testid="stCaptionContainer"] {{ max-width: 76ch; }}
[data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li {{ line-height: 1.6; }}
h1, h2, h3, h4 {{ font-family: {HEADING_FONT}; color: var(--ink); }}
[data-testid="stMetricValue"], [data-testid="stDataFrame"], .stPlotlyChart {{ font-variant-numeric: tabular-nums; }}
footer, [data-testid="stDecoration"], [data-testid="stStatusWidget"] {{ display: none !important; }}
[data-testid="stMetric"] {{ background: transparent; border: none; border-top: 1px solid var(--ink); border-radius: 0;
  padding: 0.6rem 0 0 0; }}
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] p {{ color: var(--slate); font-size: 0.85rem; }}
[data-testid="stMetricValue"] {{ font-family: {BODY_FONT}; font-weight: 400; color: var(--ink); }}
[class*="st-key-kpis-"] [data-testid="stHorizontalBlock"] {{ flex-wrap: wrap; row-gap: 1.25rem; }}
[class*="st-key-kpis-"] [data-testid="stColumn"] {{ flex: 1 1 10.5rem !important; min-width: 10.5rem !important; }}
[data-testid="stSidebar"] {{ background: #FFFFFF; border-right: 1px solid var(--rule); }}
.chapter-kicker {{ font-family: {BODY_FONT}; color: var(--slate); font-size: 0.85rem; margin-bottom: 0.75rem; }}
.chapter {{ display: flex; flex-wrap: wrap; align-items: baseline; column-gap: 1.25rem; }}
.chapter-numeral {{ font-family: {HEADING_FONT}; color: var(--coffee); font-size: 4.5rem; line-height: 1; }}
.chapter-title {{ font-family: {HEADING_FONT}; color: var(--ink); font-size: 2.6rem; line-height: 1.1; }}
.chapter-subtitle {{ font-family: {BODY_FONT}; color: var(--slate); font-size: 1.05rem; margin: 0.6rem 0 0 0; }}
.chapter-rule {{ border: none; border-top: 1px solid var(--rule); margin: 1.5rem 0 1rem 0; }}
[class*="st-key-note-"] [data-testid="stMarkdownContainer"] {{ border-left: 2px solid var(--slate); padding: 0.15rem 0 0.15rem 1rem; }}
[class*="st-key-note-warning"] [data-testid="stMarkdownContainer"] {{ border-left-color: var(--amber); }}
[class*="st-key-note-error"] [data-testid="stMarkdownContainer"] {{ border-left-color: var(--loss); }}
[class*="st-key-answer-"] {{ border-top: 2px solid var(--ink); border-bottom: 1px solid var(--rule);
  padding: 0.75rem 0 0.5rem 0; margin: 0.5rem 0 1.5rem 0; }}
[class*="st-key-answer-"] p {{ color: var(--ink); margin-bottom: 0.35rem; }}
.section-heading {{ font-family: {HEADING_FONT}; font-weight: 400; font-size: 1.65rem; color: var(--ink);
  margin: 3.25rem 0 0.25rem 0; }}
.section-numeral {{ color: var(--slate); margin-right: 0.35rem; }}
.chart-title {{ font-family: {BODY_FONT}; font-weight: 500; font-size: 0.95rem; color: var(--ink); margin: 0.75rem 0 -0.25rem 0; }}
.desk-title {{ font-family: {HEADING_FONT}; font-size: 1.65rem; color: var(--ink); margin: 0; }}
.desk-meta {{ color: var(--slate); font-size: 0.9rem; margin: 0.2rem 0 0 0; }}
@media (max-width: 640px) {{
  .chapter-numeral {{ font-size: 3.25rem; }} .chapter-title {{ font-size: 2rem; }}
  [data-testid="stMainBlockContainer"] {{ padding: 1.5rem 1rem 4rem 1rem; }}
}}
</style>
"""


def apply_theme() -> None:
    st.html(_CSS)


def chapter_heading(numeral: str, title: str, subtitle: str) -> None:
    num = f'<div class="chapter-numeral">{numeral}</div>' if numeral else ""
    st.html(f'<div class="chapter-kicker">{SERIES_TITLE}</div>'
            f'<div class="chapter">{num}<div class="chapter-title">{title}</div></div>'
            f'<p class="chapter-subtitle">{subtitle}</p><hr class="chapter-rule">')
    data_as_of_note()


def data_as_of_note() -> None:
    last, wx = data.snapshot_date("coffee"), data.weather_through("coffee")
    st.caption(f"Data as of {day(last, True)} (weather to {day(wx, True)}), refreshed automatically each weekday.")
    today = pd.Timestamp.now(tz="America/New_York").tz_localize(None)
    if data.is_stale(last, today):
        note(f"The data may be stale: the last close is {(today.normalize() - last).days} days old. "
             "The scheduled refresh may have failed; see the repository's Actions tab.", "warning")


def _key(prefix: str, *parts) -> str:
    return f"{prefix}-{hashlib.md5(repr(parts).encode()).hexdigest()[:10]}"


def note(text: str, kind: str = "info") -> None:
    if kind not in ("info", "warning", "error"):
        raise ValueError(kind)
    with st.container(key=_key(f"note-{kind}", text)):
        st.markdown(escape_dollars(text))


def answer_box(question: str, answer: str, explanation: str = "",
               labels: tuple[str, str] = ("The question", "The answer")) -> None:
    with st.container(key=_key("answer", question, answer)):
        st.markdown(escape_dollars(f"**{labels[0]}:** {question}"))
        st.markdown(escape_dollars(f"**{labels[1]}: {answer}.** {explanation}".rstrip()))


def kpi_row(items: list[tuple]) -> None:
    """Metric cards: (label, value, delta or None[, caption])."""
    with st.container(key=_key("kpis", items)):
        for col, item in zip(st.columns(len(items)), items):
            col.metric(item[0], item[1], item[2])
            if len(item) > 3:
                col.caption(escape_dollars(item[3]))


def section_heading(numeral: str, title: str) -> None:
    num = f'<span class="section-numeral">{numeral}.</span> ' if numeral else ""
    st.html(f'<h2 class="section-heading">{num}{html.escape(title)}</h2>')


def footer() -> None:
    st.divider()
    st.caption(escape_dollars(f"{validation.summary_line(load_validation())} An educational project: nothing here is "
                              f"investment advice. Code and method: {REPO_URL}"))


def known_limitations() -> str:
    """The 'Known limitations' section of CLAUDE.md, written in one place only."""
    text = (ROOT / "CLAUDE.md").read_text(encoding="utf-8")
    start = text.find("## Known limitations")
    if start == -1:
        return "_Known limitations section not found in CLAUDE.md._"
    body = text[start:].split("\n", 1)[1]
    end = body.find("\n## ")
    return body[:end].strip() if end != -1 else body.strip()


DIRECTION_LABELS = {1: "Long", -1: "Short"}


def format_trades(trades: pd.DataFrame, key: str) -> pd.DataFrame:
    unit = COMMODITIES[key].unit.split()[1] if " " in COMMODITIES[key].unit else ""
    return pd.DataFrame({
        "Crop": trades["crop_year"],
        "Signal": pd.to_datetime(trades["signal_date"]).dt.date,
        "Entry": pd.to_datetime(trades["entry_date"]).dt.date,
        "Exit": pd.to_datetime(trades["exit_date"]).dt.date,
        "Side": trades["direction"].map(DIRECTION_LABELS),
        "Why": trades["reason"],
        "WSI at signal": trades["wsi_at_signal"].astype(float).round(2),
        "Contracts": trades["contracts"].astype(int),
        f"Entry ({unit})": trades["entry_price"].round(2),
        f"Exit ({unit})": trades["exit_price"].round(2),
        "Days": trades["holding_days"],
        "Net P&L ($)": trades["net_pnl"].round(0),
        "Open": trades["open"],
    }).reset_index(drop=True)


def drawdown(equity: pd.Series, capital: float = CAPITAL) -> pd.Series:
    return equity - equity.cummax().clip(lower=capital)
