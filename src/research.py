"""The research: does tuning help, and is the result better than luck?

1. A FIXED grid of settings (written down before any result was seen) is run on the
   training crop years only; the best training Sharpe is chosen and judged ONCE on the
   test crop years. Spearman rank correlation of train vs test Sharpe says whether the
   training ranking means anything.
2. A placebo test: give each season the weather signal of a DIFFERENT, randomly chosen
   season (and its frost alarms), rerun the backtest, repeat. If the real bot beats most
   placebos, the weather carried information; if not, it is indistinguishable from luck.
3. Sensitivity: costs, execution lag and estimated roll days.

Run:  python src/research.py      (writes results/research_<key>_*.csv / .json, a few minutes)
"""

from __future__ import annotations

import itertools
import json
import sys
from dataclasses import replace

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from backtest import DEFAULT_STRATEGY, StrategyParams, period_bounds, run_strategy
from config import COMMISSION_PER_SIDE, COMMODITIES, RESULTS_DIR, SLIPPAGE_TICKS, TEST_YEARS, TRAIN_YEARS, Commodity
from data import crop_year, load_prices, load_weather, season_day
from metrics import summarise
from signals import DEFAULT_SIGNAL, SignalParams, compute_signals

THRESHOLDS = (0.25, 0.5, 0.75, 1.0)
WEIGHTS = {  # (rain, soil, heat)
    "balanced": (0.40, 0.35, 0.25),
    "rain only": (1.0, 0.0, 0.0),
    "soil only": (0.0, 1.0, 0.0),
    "heat heavy": (0.25, 0.25, 0.50),
}
MODES = ("monthly", "hold")
FROST = (True, False)
MIN_TRADES = 4            # a setting needs this many training trades to be chosen
PLACEBO_RUNS = 500
PLACEBO_SEED = 42
COST_MULTIPLIERS = (0.0, 1.0, 2.0, 4.0)
LAGS = (0, 1, 2)


def grid(spec: Commodity) -> list[dict]:
    """Every setting, as a dict. Corn has no frost alarm, so its grid is half the size."""
    frost = FROST if spec.frost_months else (False,)
    rows = []
    for i, (w, th, mode, fr) in enumerate(itertools.product(WEIGHTS, THRESHOLDS, MODES, frost)):
        rows.append({"combo_id": i, "weights": w, "threshold": th, "mode": mode, "frost_overlay": fr})
    return rows


def signal_params(weights: str) -> SignalParams:
    r, s, h = WEIGHTS[weights]
    return replace(DEFAULT_SIGNAL, w_rain=r, w_soil=s, w_heat=h)


def is_default(row: dict, spec: Commodity) -> bool:
    return (row["weights"] == "balanced" and row["threshold"] == DEFAULT_STRATEGY.threshold
            and row["mode"] == DEFAULT_STRATEGY.mode
            and row["frost_overlay"] == (DEFAULT_STRATEGY.frost_overlay and bool(spec.frost_months)))


def run_period(prices, sig, spec, params, years, **kwargs) -> dict:
    start, end = period_bounds(years, spec)
    res = run_strategy(prices, sig, spec, params, start, end, **kwargs)
    return {**res, "summary": summarise(res["daily"], res["trades"], kwargs.get("capital", 1_000_000.0))}


def run_grid(spec: Commodity, prices: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    sigs = {w: compute_signals(weather, spec, signal_params(w)) for w in WEIGHTS}
    out = []
    for row in grid(spec):
        params = StrategyParams(threshold=row["threshold"], mode=row["mode"], frost_overlay=row["frost_overlay"])
        rec = dict(row)
        for label, years in (("train", TRAIN_YEARS), ("test", TEST_YEARS)):
            s = run_period(prices, sigs[row["weights"]], spec, params, years)["summary"]
            rec[f"{label}_sharpe"] = s["returns"]["sharpe"]
            rec[f"{label}_pnl"] = s["returns"]["total_pnl"]
            rec[f"{label}_trades"] = s["trades"]["n_trades"]
            rec[f"{label}_max_dd"] = s["returns"]["max_dd"]
        rec["is_default"] = is_default(row, spec)
        out.append(rec)
    return pd.DataFrame(out)


def select(grid_df: pd.DataFrame, min_trades: int = MIN_TRADES) -> pd.Series:
    """The setting with the best TRAINING Sharpe among those with enough training trades."""
    eligible = grid_df[grid_df["train_trades"] >= min_trades]
    return eligible.sort_values(["train_sharpe", "combo_id"], ascending=[False, True]).iloc[0]


def rank_correlation(grid_df: pd.DataFrame, min_trades: int = MIN_TRADES) -> tuple[float, float, int]:
    """Spearman rank correlation of train vs test Sharpe: (rho, p-value, settings used)."""
    g = grid_df[(grid_df["train_trades"] >= min_trades)].dropna(subset=["train_sharpe", "test_sharpe"])
    if len(g) < 3:
        return float("nan"), float("nan"), len(g)
    rho, p = spearmanr(g["train_sharpe"], g["test_sharpe"])
    return float(rho), float(p), len(g)


def neighbours(grid_df: pd.DataFrame, chosen: pd.Series) -> pd.DataFrame:
    """Settings one threshold step away (same weights, mode and frost): is the choice a lone spike?"""
    th = list(THRESHOLDS)
    i = th.index(chosen["threshold"])
    near = [th[j] for j in (i - 1, i + 1) if 0 <= j < len(th)]
    m = ((grid_df["weights"] == chosen["weights"]) & (grid_df["mode"] == chosen["mode"])
         & (grid_df["frost_overlay"] == chosen["frost_overlay"]) & grid_df["threshold"].isin(near))
    return grid_df[m]


# --------------------------------------------------------------------------- #
# Placebo: shuffle which season's weather each season trades on
# --------------------------------------------------------------------------- #
def shuffled_signal(sig: dict, spec: Commodity, mapping: dict[int, int]) -> dict:
    """Give crop year Y the relative WSI (by season day) and frost alarms of crop year mapping[Y]."""
    w = sig["wsi_rel"].dropna()
    table = pd.DataFrame({"v": w.values, "cy": crop_year(w.index, spec),
                          "day": season_day(w.index, spec.season_start_month)}, index=w.index)
    # (a leap season has two rows on its last slot: keep the first)
    by_year = {cy: g.drop_duplicates("day").set_index("day")["v"] for cy, g in table.groupby("cy")}
    parts = []
    for cy, g in table.groupby("cy"):
        donor = by_year.get(mapping.get(cy, cy))
        if donor is None:
            continue
        vals = donor.reindex(g["day"].values).ffill().bfill().values
        parts.append(pd.Series(vals, index=g.index))
    new_wsi = pd.concat(parts).sort_index() if parts else w
    frost = []
    for d in sig["frost"]:
        cy = int(crop_year(pd.DatetimeIndex([d]), spec)[0])
        for target, donor in mapping.items():
            if donor == cy:
                frost.append(d + pd.DateOffset(years=target - cy))
    return {**sig, "wsi_rel": new_wsi, "frost": pd.DatetimeIndex(sorted(frost))}


def placebo(spec: Commodity, prices: pd.DataFrame, sig: dict, params: StrategyParams, years: tuple[int, int],
            runs: int = PLACEBO_RUNS, seed: int = PLACEBO_SEED) -> tuple[float, np.ndarray]:
    """(real Sharpe, array of placebo Sharpes). Donor seasons come from the same period, so
    the placebo has the same mix of good and bad weather, just in the wrong years."""
    real = run_period(prices, sig, spec, params, years)["summary"]["returns"]["sharpe"]
    seasons = list(range(years[0], years[1] + 1))
    rng = np.random.default_rng(seed)
    sims = np.empty(runs)
    for k in range(runs):
        perm = rng.permutation(seasons)
        while len(seasons) > 1 and np.all(perm == seasons):
            perm = rng.permutation(seasons)
        mapping = dict(zip(seasons, perm.tolist()))
        sims[k] = run_period(prices, shuffled_signal(sig, spec, mapping), spec, params, years)[
            "summary"]["returns"]["sharpe"]
    return float(real), sims


def placebo_pvalue(real: float, sims: np.ndarray) -> float:
    """Share of placebos at least as good as the real bot (one-sided)."""
    sims = sims[np.isfinite(sims)]
    return float((np.sum(sims >= real) + 1) / (len(sims) + 1))


def sensitivity(spec: Commodity, prices: pd.DataFrame, sig: dict, params: StrategyParams) -> pd.DataFrame:
    rows = []
    for label, years in (("train", TRAIN_YEARS), ("test", TEST_YEARS)):
        for mult in COST_MULTIPLIERS:
            s = run_period(prices, sig, spec, params, years, commission=COMMISSION_PER_SIDE * mult,
                           slippage_ticks=SLIPPAGE_TICKS * mult)["summary"]["returns"]
            rows.append({"period": label, "test": "costs", "value": mult, "sharpe": s["sharpe"],
                         "total_pnl": s["total_pnl"]})
        for lag in LAGS:
            s = run_period(prices, sig, spec, params, years, execution_lag=lag)["summary"]["returns"]
            rows.append({"period": label, "test": "execution lag", "value": lag, "sharpe": s["sharpe"],
                         "total_pnl": s["total_pnl"]})
        for adjust in (True, False):
            s = run_period(prices, sig, spec, params, years, roll_adjust=adjust)["summary"]["returns"]
            rows.append({"period": label, "test": "roll adjusted", "value": int(adjust), "sharpe": s["sharpe"],
                         "total_pnl": s["total_pnl"]})
    return pd.DataFrame(rows)


def research_paths(key: str) -> dict:
    return {"grid": RESULTS_DIR / f"research_{key}_grid.csv",
            "selected": RESULTS_DIR / f"research_{key}_selected.json",
            "placebo": RESULTS_DIR / f"research_{key}_placebo.csv",
            "sensitivity": RESULTS_DIR / f"research_{key}_sensitivity.csv"}


def run_all(key: str, runs: int = PLACEBO_RUNS) -> dict:
    spec = COMMODITIES[key]
    prices, weather = load_prices(key), load_weather(key)
    g = run_grid(spec, prices, weather)
    chosen = select(g)
    rho, p, n = rank_correlation(g)
    paths = research_paths(key)
    g.to_csv(paths["grid"], index=False)

    sig = compute_signals(weather, spec)
    placebo_rows = []
    summary = {"combo_id": int(chosen["combo_id"]),
               "chosen": {k: (v.item() if hasattr(v, "item") else v) for k, v in chosen.items()},
               "rank_corr": rho, "rank_p": p, "rank_n": n, "n_settings": len(g),
               "n_positive_test": int((g["test_sharpe"] > 0).sum()), "min_trades": MIN_TRADES,
               "placebo_runs": runs, "placebo": {}}
    chosen_params = StrategyParams(threshold=float(chosen["threshold"]), mode=str(chosen["mode"]),
                                   frost_overlay=bool(chosen["frost_overlay"]))
    chosen_sig = compute_signals(weather, spec, signal_params(str(chosen["weights"])))
    for name, params, s in (("default", replace(DEFAULT_STRATEGY, frost_overlay=bool(spec.frost_months)), sig),
                            ("chosen", chosen_params, chosen_sig)):
        for label, years in (("train", TRAIN_YEARS), ("test", TEST_YEARS)):
            real, sims = placebo(spec, prices, s, params, years, runs)
            summary["placebo"][f"{name}_{label}"] = {"real_sharpe": real, "p_value": placebo_pvalue(real, sims),
                                                     "median_placebo": float(np.nanmedian(sims))}
            placebo_rows += [{"strategy": name, "period": label, "run": i, "sharpe": v} for i, v in enumerate(sims)]
    pd.DataFrame(placebo_rows).to_csv(paths["placebo"], index=False)
    sensitivity(spec, prices, sig, replace(DEFAULT_STRATEGY, frost_overlay=bool(spec.frost_months))).to_csv(
        paths["sensitivity"], index=False)
    paths["selected"].write_text(json.dumps(summary, indent=2, default=float))
    return summary


if __name__ == "__main__":
    keys = sys.argv[1:] or list(COMMODITIES)
    for key in keys:
        print(f"research: {key}")
        s = run_all(key)
        print(json.dumps({k: s[k] for k in ("combo_id", "rank_corr", "n_positive_test")}, default=float),
              {k: round(v["p_value"], 3) for k, v in s["placebo"].items()})
