"""Holding our horses: trade only when the weather signal is strong and the season is mature.

The default bot acts on any relative WSI beyond +-0.5 from the first decision month, even when
the index rests on a few weeks of weather. Two dials of patience:

- threshold: how extreme the reading must be before the bot acts (0.5 .. 2.0)
- wait_months: how many decision months to skip at the start of each season, so the
  index has more weather behind it (coffee: 0 = from October, 3 = from January)

Everything else is the default rule (monthly re-reads, harvest exit, frost alarm for coffee).

Honesty rule: the "optimal" patience is chosen on 2010-2019 ONLY (best training Sharpe with
at least MIN_TRADES trades), then judged once on 2020-2025 and against a placebo. The full
grid is shown for both periods so a reader can see whether patience helps everywhere or only
at a lucky corner. Results are written by `python src/horses.py` (the refresh runs it).
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from backtest import DEFAULT_STRATEGY, StrategyParams, period_bounds, run_strategy
from config import COMMODITIES, RESULTS_DIR, TEST_YEARS, TRAIN_YEARS, Commodity
from metrics import summarise
from research import placebo, placebo_pvalue

THRESHOLDS = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
MAX_WAIT = 3                 # coffee can skip up to 3 of its 9 decision months, corn up to 2 of 3
MIN_TRADES = 3               # patient settings trade less, so the bar is one lower than the research grid
PLACEBO_RUNS = 300


def waits(spec: Commodity) -> range:
    return range(0, min(MAX_WAIT, len(spec.decision_months) - 1) + 1)


def params(spec: Commodity, threshold: float, wait: int) -> StrategyParams:
    return replace(DEFAULT_STRATEGY, threshold=threshold, wait_months=wait, frost_overlay=bool(spec.frost_months))


def first_month_label(spec: Commodity, wait: int) -> str:
    return pd.Timestamp(2000, spec.decision_months[wait], 1).strftime("%b")


def run_period(prices: pd.DataFrame, sig: dict, spec: Commodity, p: StrategyParams, years: tuple[int, int]) -> dict:
    start, end = period_bounds(years, spec)
    res = run_strategy(prices, sig, spec, p, start, end)
    res["summary"] = summarise(res["daily"], res["trades"], 1_000_000.0)
    return res


def run_grid(spec: Commodity, prices: pd.DataFrame, sig: dict) -> pd.DataFrame:
    rows = []
    for th in THRESHOLDS:
        for w in waits(spec):
            rec = {"threshold": th, "wait_months": w, "first_month": first_month_label(spec, w)}
            for label, years in (("train", TRAIN_YEARS), ("test", TEST_YEARS)):
                s = run_period(prices, sig, spec, params(spec, th, w), years)["summary"]
                rec[f"{label}_pnl"] = s["returns"]["total_pnl"]
                rec[f"{label}_sharpe"] = s["returns"]["sharpe"]
                rec[f"{label}_trades"] = s["trades"]["n_trades"]
                rec[f"{label}_win_rate"] = s["trades"]["win_rate"]
                rec[f"{label}_max_dd"] = s["returns"]["max_dd"]
            rec["is_default"] = th == DEFAULT_STRATEGY.threshold and w == 0
            rows.append(rec)
    return pd.DataFrame(rows)


def select(grid: pd.DataFrame, min_trades: int = MIN_TRADES) -> pd.Series:
    """Best TRAINING Sharpe among settings with enough training trades; ties go to the less patient one."""
    ok = grid[grid["train_trades"] >= min_trades].dropna(subset=["train_sharpe"])
    return ok.sort_values(["train_sharpe", "threshold", "wait_months"], ascending=[False, True, True]).iloc[0]


def paths(key: str) -> dict:
    return {"grid": RESULTS_DIR / f"horses_{key}_grid.csv", "selected": RESULTS_DIR / f"horses_{key}_selected.json"}


def run_all(key: str, runs: int = PLACEBO_RUNS) -> dict:
    from data import load_prices, load_weather
    from signals import compute_signals

    spec = COMMODITIES[key]
    prices = load_prices(key)
    sig = compute_signals(load_weather(key), spec)
    grid = run_grid(spec, prices, sig)
    chosen = select(grid)
    p = params(spec, float(chosen["threshold"]), int(chosen["wait_months"]))
    out = {"threshold": float(chosen["threshold"]), "wait_months": int(chosen["wait_months"]),
           "first_month": str(chosen["first_month"]), "min_trades": MIN_TRADES, "placebo_runs": runs,
           "n_settings": len(grid), "placebo": {}}
    for label, years in (("train", TRAIN_YEARS), ("test", TEST_YEARS)):
        real, sims = placebo(spec, prices, sig, p, years, runs)
        out["placebo"][label] = {"real_sharpe": real, "p_value": placebo_pvalue(real, sims),
                                 "median_placebo": float(np.nanmedian(sims))}
    pa = paths(key)
    grid.round({c: 0 if c.endswith("pnl") else 4 for c in grid.columns if c.startswith(("train", "test"))}).to_csv(
        pa["grid"], index=False)
    pa["selected"].write_text(json.dumps(out, indent=2, default=float))
    return out


def load(key: str) -> dict | None:
    pa = paths(key)
    if not all(x.exists() for x in pa.values()):
        return None
    return {"grid": pd.read_csv(pa["grid"]), "selected": json.loads(pa["selected"].read_text())}


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    for k in sys.argv[1:] or list(COMMODITIES):
        print(f"horses: {k}", json.dumps(run_all(k), default=float))
