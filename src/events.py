"""The catch: when does the market price the weather in?

An event study around weather shocks the bot could see:
- Frost: the first frost day of a cold spell in the frost months (coffee only).
- Drought/heat shock: daily stress crosses above +SHOCK_Z in the critical months.
- Benign spell: daily stress crosses below -SHOCK_Z in the critical months.
Day 0 is the first trading day on or after the PUBLICATION date (weather day + lag).

Returns on estimated contract-roll days are zeroed, as in the backtest.
Abnormal return = futures log return - beta x currency factor return, with beta estimated
on the PRIOR BETA_WINDOW days only (the real for coffee, the dollar index for corn): a
weaker real lowers dollar coffee prices on its own, and that is not weather news.

Significance: each mean cumulative abnormal return (CAR) is compared with the CARs of
random dates in the same calendar months (a placebo), which keeps the seasonality and the
overlap between events honest without assuming normal returns.

The price-discovery curve: at each decision month, the correlation across seasons between
the WSI known then and (a) the futures move SO FAR this season, (b) the move STILL TO COME
until the harvest exit. Weather that is already in the price shows up in (a), not (b).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import Commodity
from data import crop_year

HORIZONS = {"1 day": 1, "5 days": 5, "30 days": 30, "90 days": 90}
PRE_WINDOW = 20
SHOCK_Z = 1.5
COOLDOWN_DAYS = 45
FROST_GAP_DAYS = 20
BETA_WINDOW = 250
PLACEBO_DRAWS = 300
EVENT_SEED = 11
FIRST_EVENT_YEAR = 2005
KINDS = ("Drought/heat shock", "Frost", "Benign spell")


def abnormal_returns(prices: pd.DataFrame, fx: pd.Series, spec: Commodity | None = None) -> pd.DataFrame:
    """ret, fx_ret, beta (prior window only), abn. With spec, returns on estimated contract-roll
    days are set to zero, as in the backtest (the continuous series jumps by the calendar spread)."""
    df = prices[["close", "ret"]].copy()
    if spec is not None:
        from data import estimated_roll_days

        df.loc[df.index.isin(estimated_roll_days(df.index, spec)), "ret"] = 0.0
    fx_ret = np.log(fx).diff().rename("fx_ret")
    df = df.join(fx_ret, how="left")
    df["fx_ret"] = df["fx_ret"].fillna(0.0)
    cov = df["ret"].rolling(BETA_WINDOW, min_periods=120).cov(df["fx_ret"])
    var = df["fx_ret"].rolling(BETA_WINDOW, min_periods=120).var()
    df["beta"] = (cov / var).shift(1)      # yesterday's estimate: no look-ahead
    df["abn"] = df["ret"] - df["beta"].fillna(0.0) * df["fx_ret"]
    return df


def detect_events(stress: pd.DataFrame, spec: Commodity, trading_days: pd.DatetimeIndex,
                  lag_days: int) -> pd.DataFrame:
    """One row per event: weather_date, published, event_date (day 0), kind, size, crop_year."""
    rows = []
    if spec.frost_months:
        frost = stress[(stress["frost_regions"] > 0) & stress.index.month.isin(spec.frost_months)]
        last = None
        for d, r in frost.iterrows():
            if last is None or (d - last).days > FROST_GAP_DAYS:
                rows.append({"weather_date": d, "kind": "Frost", "size": float(r["tmin_belt"])})
            last = d
    grow = stress.loc[stress.index.month.isin(spec.critical_months), "stress"].dropna()
    for kind, cond in (("Drought/heat shock", grow > SHOCK_Z), ("Benign spell", grow < -SHOCK_Z)):
        cross = cond & ~cond.shift(1, fill_value=False)
        last = None
        for d in cross[cross].index:
            if last is None or (d - last).days > COOLDOWN_DAYS:
                rows.append({"weather_date": d, "kind": kind, "size": float(grow[d])})
                last = d
    if not rows:
        return pd.DataFrame(columns=["weather_date", "published", "event_date", "kind", "size", "crop_year"])
    e = pd.DataFrame(rows).sort_values("weather_date").reset_index(drop=True)
    e = e[e["weather_date"].dt.year >= FIRST_EVENT_YEAR]
    e["published"] = e["weather_date"] + pd.Timedelta(days=lag_days)
    pos = trading_days.searchsorted(e["published"])
    e = e[pos < len(trading_days)].copy()
    e["event_date"] = trading_days[pos[pos < len(trading_days)]]
    e["crop_year"] = crop_year(pd.DatetimeIndex(e["weather_date"]), spec)
    return e.reset_index(drop=True)


def car(abn: pd.Series, t0: pd.Timestamp, h: int) -> float:
    """Cumulative abnormal return from day 0 over h days (h > 0), or over the h days BEFORE day 0 (h < 0)."""
    i = abn.index.searchsorted(t0)
    seg = abn.iloc[i:i + h] if h > 0 else abn.iloc[max(i + h, 0):i]
    if len(seg) < abs(h):
        return float("nan")
    return float(seg.sum())


def harvest_exit(t0: pd.Timestamp, spec: Commodity) -> pd.Timestamp:
    """First day of the exit month that ends the season t0 belongs to."""
    # Both crops are harvested in their crop year: coffee in May-Aug of Y, corn in Sep-Oct of Y.
    cy = int(crop_year(pd.DatetimeIndex([t0]), spec)[0])
    return pd.Timestamp(cy, spec.exit_month, 1)


def event_cars(events: pd.DataFrame, rets: pd.DataFrame, spec: Commodity) -> pd.DataFrame:
    abn = rets["abn"].fillna(0.0)
    out = events.copy()
    out["pre 20 days"] = [car(abn, t, -PRE_WINDOW) for t in out["event_date"]]
    for name, h in HORIZONS.items():
        out[name] = [car(abn, t, h) for t in out["event_date"]]
    to_h = []
    for t in out["event_date"]:
        end = harvest_exit(t, spec)
        to_h.append(float(abn.loc[t:end].iloc[:-1].sum()) if end > t else float("nan"))
    out["to harvest"] = to_h
    return out


def placebo_table(cars: pd.DataFrame, rets: pd.DataFrame, kind: str, draws: int = PLACEBO_DRAWS,
                  seed: int = EVENT_SEED) -> pd.DataFrame:
    """Mean CAR for one event kind vs the mean CAR of equally many random dates in the same months."""
    sub = cars[cars["kind"] == kind]
    if sub.empty:
        return pd.DataFrame()
    abn = rets["abn"].fillna(0.0)
    months = sub["event_date"].dt.month.unique()
    lo, hi = sub["event_date"].min(), sub["event_date"].max()
    pool = abn.index[abn.index.month.isin(months) & (abn.index >= lo - pd.DateOffset(years=1))
                     & (abn.index <= hi + pd.DateOffset(years=1))]
    rng = np.random.default_rng(seed)
    rows = []
    for name, h in [("pre 20 days", -PRE_WINDOW)] + list(HORIZONS.items()):
        real = float(np.nanmean(sub[name]))
        sims = np.array([np.nanmean([car(abn, d, h) for d in rng.choice(pool, size=len(sub))])
                         for _ in range(draws)])
        sign = 1.0 if real >= 0 else -1.0
        p = float((np.sum(sign * sims >= sign * real) + 1) / (len(sims) + 1))
        rows.append({"horizon": name, "mean_car": real, "placebo_mean": float(np.nanmean(sims)), "p_value": p,
                     "n_events": len(sub), "share_positive": float((sub[name] > 0).mean())})
    return pd.DataFrame(rows)


def average_path(cars: pd.DataFrame, rets: pd.DataFrame, kind: str, after: int = 90) -> pd.Series:
    """Mean cumulative abnormal return from day -PRE_WINDOW to +after, zero at day -1."""
    abn = rets["abn"].fillna(0.0).to_numpy()
    idx = rets.index
    paths = []
    for t in cars.loc[cars["kind"] == kind, "event_date"]:
        i = idx.searchsorted(t)
        if i - PRE_WINDOW < 0 or i + after >= len(idx):
            continue
        c = np.cumsum(abn[i - PRE_WINDOW:i + after + 1])
        paths.append(c - c[PRE_WINDOW - 1])
    if not paths:
        return pd.Series(dtype=float)
    return pd.Series(np.mean(paths, axis=0), index=range(-PRE_WINDOW, after + 1), name=kind).rename_axis("day")


def price_discovery(prices: pd.DataFrame, wsi_rel: pd.Series, spec: Commodity, years: range) -> pd.DataFrame:
    """Per season and decision month: WSI then, the move so far, and the move still to come."""
    close = prices["close"]
    rows = []
    for cy in years:
        season_year = cy - spec.harvest_lag
        start = pd.Timestamp(season_year, spec.season_start_month, 1)
        end = harvest_exit(start, spec)
        if end > close.index[-1]:
            continue
        p0 = close.loc[start:].iloc[0]
        p_end = close.loc[end:].iloc[0]
        for m in spec.decision_months:
            yr = season_year if m >= spec.season_start_month else season_year + 1
            d = close.loc[pd.Timestamp(yr, m, 1):].index[0]
            w = wsi_rel.loc[:d].dropna()
            w = w[crop_year(w.index, spec) == cy]
            rows.append({"crop_year": cy, "month": d.strftime("%b"), "date": d,
                         "wsi": float(w.iloc[-1]) if len(w) else float("nan"),
                         "so_far": float(np.log(close[d] / p0)), "to_come": float(np.log(p_end / close[d]))})
    return pd.DataFrame(rows)


def discovery_curve(pdx: pd.DataFrame) -> pd.DataFrame:
    """Correlation across seasons, per decision month, in calendar order of the season."""
    order = list(dict.fromkeys(pdx["month"]))
    rows = []
    for m in order:
        g = pdx[pdx["month"] == m].dropna()
        rows.append({"month": m, "corr_so_far": g["wsi"].corr(g["so_far"]),
                     "corr_to_come": g["wsi"].corr(g["to_come"]), "n": len(g)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Precomputed results (the refresh writes them; the dashboard only reads)
# --------------------------------------------------------------------------- #
def event_paths(key: str) -> dict:
    from config import RESULTS_DIR

    return {"cars": RESULTS_DIR / f"events_{key}_cars.csv", "pvalues": RESULTS_DIR / f"events_{key}_pvalues.csv",
            "paths": RESULTS_DIR / f"events_{key}_paths.csv", "discovery": RESULTS_DIR / f"events_{key}_discovery.csv"}


def run_all(key: str) -> None:
    from config import COMMODITIES, TEST_YEARS, TRAIN_YEARS
    from data import load_fx, load_prices, load_weather
    from signals import DEFAULT_SIGNAL, compute_signals

    spec = COMMODITIES[key]
    prices = load_prices(key)
    sig = compute_signals(load_weather(key), spec)
    rets = abnormal_returns(prices, load_fx(key), spec)
    events = detect_events(sig["stress"], spec, prices.index, DEFAULT_SIGNAL.lag_days)
    cars = event_cars(events, rets, spec)
    paths = event_paths(key)
    cars.to_csv(paths["cars"], index=False)
    pv = [placebo_table(cars, rets, kind).assign(kind=kind) for kind in KINDS if (cars["kind"] == kind).any()]
    (pd.concat(pv) if pv else pd.DataFrame()).to_csv(paths["pvalues"], index=False)
    avg = [average_path(cars, rets, kind) for kind in KINDS if (cars["kind"] == kind).any()]
    (pd.concat(avg, axis=1) if avg else pd.DataFrame()).to_csv(paths["paths"])
    disc = []
    for label, years in (("train", TRAIN_YEARS), ("test", TEST_YEARS)):
        pdx = price_discovery(prices, sig["wsi_rel"], spec, range(years[0], years[1] + 1))
        disc.append(discovery_curve(pdx).assign(period=label))
    pd.concat(disc).to_csv(paths["discovery"], index=False)


if __name__ == "__main__":
    import sys

    from config import COMMODITIES

    for key in sys.argv[1:] or list(COMMODITIES):
        print(f"events: {key}")
        run_all(key)
