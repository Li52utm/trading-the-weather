"""The Weather Stress Index (WSI): how hostile has this season's weather been, so far?

Positive WSI = drier, hotter, thirstier soils than earlier seasons at the same point
= smaller expected crop = bullish futures. Negative = kinder than usual = bearish.

Point-in-time rules (tested in tests/test_signals.py)
1. Every anomaly is measured against a climatology built ONLY from earlier crop years.
2. Rolling weather windows look backwards only (day d uses days d-W+1 .. d).
3. The bot sees day d's weather only LAG_DAYS later (NASA POWER publishes with a delay).

Steps, per region, then weighted across regions:
  rain   = rainfall over the last RAIN_WINDOW days
  soil   = mean root-zone soil wetness over the last SOIL_WINDOW days
  heat   = number of days above HEAT_C in the last HEAT_WINDOW days
  z_*    = (value - mean of earlier seasons on the same season day) / their std
  stress = W_RAIN * (-z_rain) + W_SOIL * (-z_soil) + W_HEAT * z_heat
The season WSI is the running mean of daily stress over the commodity's critical months.
The relative WSI re-scores it against earlier seasons on the same season day, which removes
the slow warming drift (every recent season has more hot days than the 2000s).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from config import CLIMATE_FIRST_CROP, Commodity
from data import crop_year, season_day


@dataclass(frozen=True)
class SignalParams:
    rain_window: int = 90
    soil_window: int = 30
    heat_window: int = 60
    heat_c: float = 32.0          # grid-cell Tmax above this = a heat-stress day
    frost_c: float = 4.5          # grid-cell Tmin below this ~ frost on exposed slopes (cells are ~50 km)
    w_rain: float = 0.40
    w_soil: float = 0.35
    w_heat: float = 0.25
    lag_days: int = 3             # publication lag
    smooth_days: int = 7          # climatology pools +-7 season days
    min_clim_years: int = 5       # need this many earlier seasons before an anomaly is defined
    min_rel_years: int = 4        # ... and this many earlier season WSIs for the relative score

    def as_dict(self) -> dict:
        return asdict(self)


DEFAULT_SIGNAL = SignalParams()
FEATURES = ("rain", "soil", "heat")


# --------------------------------------------------------------------------- #
# 1. Features
# --------------------------------------------------------------------------- #
def region_features(w: pd.DataFrame, p: SignalParams = DEFAULT_SIGNAL) -> pd.DataFrame:
    """Backward-looking weather features for ONE region (w indexed by date, daily)."""
    f = pd.DataFrame(index=w.index)
    f["rain"] = w["rain_mm"].rolling(p.rain_window, min_periods=int(p.rain_window * 0.7)).sum()
    f["soil"] = w["gwetroot"].rolling(p.soil_window, min_periods=int(p.soil_window * 0.7)).mean()
    f["heat"] = (w["t2m_max"] > p.heat_c).astype(float).rolling(
        p.heat_window, min_periods=int(p.heat_window * 0.7)).sum()
    f["frost"] = (w["t2m_min"] < p.frost_c).astype(int)
    f["tmin"] = w["t2m_min"]
    return f


# --------------------------------------------------------------------------- #
# 2. Anomalies against earlier seasons only
# --------------------------------------------------------------------------- #
def prior_season_z(s: pd.Series, spec: Commodity, p: SignalParams = DEFAULT_SIGNAL,
                   smooth: int | None = None, min_years: int | None = None) -> pd.Series:
    """z-score of each day against the same season day in EARLIER crop years only.

    The climatology for crop year Y pools crop years CLIMATE_FIRST_CROP .. Y-1, and
    +-smooth season days around each day, so each cell has enough samples.
    """
    smooth = p.smooth_days if smooth is None else smooth
    min_years = p.min_clim_years if min_years is None else min_years
    d = s.dropna()
    if d.empty:
        return pd.Series(dtype=float)
    table = pd.DataFrame({"v": d.values, "cy": crop_year(d.index, spec),
                          "day": season_day(d.index, spec.season_start_month)}, index=d.index)
    grid = table.pivot_table(index="cy", columns="day", values="v").reindex(columns=range(365))
    width = 2 * smooth + 1
    mean_cell = grid.T.rolling(width, center=True, min_periods=1).mean().T
    sq_cell = (grid ** 2).T.rolling(width, center=True, min_periods=1).mean().T
    out = pd.Series(np.nan, index=d.index)
    years = grid.index.values
    for y in years:
        prior = years[(years < y) & (years >= CLIMATE_FIRST_CROP)]
        if len(prior) < min_years:
            continue
        mu = mean_cell.loc[prior].mean()
        var = sq_cell.loc[prior].mean() - mu ** 2
        sd = np.sqrt(var.clip(lower=1e-9))
        rows = table["cy"].values == y
        days = table.loc[rows, "day"].values
        out[rows] = (table.loc[rows, "v"].values - mu.values[days]) / sd.values[days]
    return out.clip(-4, 4)


# --------------------------------------------------------------------------- #
# 3. Daily stress, the season WSI and the relative WSI
# --------------------------------------------------------------------------- #
def daily_stress(weather: pd.DataFrame, spec: Commodity, p: SignalParams = DEFAULT_SIGNAL) -> pd.DataFrame:
    """Weighted daily stress across the commodity's regions (dated by WEATHER day, not lagged).

    Columns: z_rain, z_soil, z_heat, stress, frost_regions, tmin_belt, crop_year.
    """
    parts = []
    for name, cfg in spec.regions.items():
        w = weather[weather["region"] == name].set_index("date").sort_index()
        f = region_features(w, p)
        z = pd.DataFrame(index=f.index)
        for feat in FEATURES:
            z[f"z_{feat}"] = prior_season_z(f[feat], spec, p)
        z["stress"] = -p.w_rain * z["z_rain"] - p.w_soil * z["z_soil"] + p.w_heat * z["z_heat"]
        z["frost"] = f["frost"]
        z["tmin"] = f["tmin"]
        z["weight"] = cfg["weight"]
        z["region"] = name
        parts.append(z)
    allr = pd.concat(parts)
    weighted = allr[["z_rain", "z_soil", "z_heat", "stress"]].mul(allr["weight"], axis=0)
    out = weighted.groupby(level=0).sum(min_count=1)
    # A day counts only when every region has a value (otherwise the weights don't add to 1).
    complete = allr.groupby(level=0)["stress"].count() == len(spec.regions)
    out = out.where(complete)
    out["frost_regions"] = allr.groupby(level=0)["frost"].sum()
    out["tmin_belt"] = allr.groupby(level=0)["tmin"].min()
    out["crop_year"] = crop_year(out.index, spec)
    return out


def regional_stress(weather: pd.DataFrame, spec: Commodity, p: SignalParams = DEFAULT_SIGNAL) -> pd.DataFrame:
    """Daily stress per region (columns = regions), for the heatmap."""
    cols = {}
    for name in spec.regions:
        w = weather[weather["region"] == name].set_index("date").sort_index()
        f = region_features(w, p)
        cols[name] = (-p.w_rain * prior_season_z(f["rain"], spec, p) - p.w_soil * prior_season_z(f["soil"], spec, p)
                      + p.w_heat * prior_season_z(f["heat"], spec, p))
    return pd.DataFrame(cols)


def publish(s: pd.Series | pd.DataFrame, lag_days: int) -> pd.Series | pd.DataFrame:
    """Re-date a weather-dated series to the day it could first be known (weather day + lag)."""
    out = s.copy()
    out.index = out.index + pd.Timedelta(days=lag_days)
    return out


def season_wsi(stress: pd.DataFrame, spec: Commodity, p: SignalParams = DEFAULT_SIGNAL) -> pd.Series:
    """Running mean of daily stress over the critical months, within each crop year.

    Before the first critical day of a season the WSI is NaN; after the last one it holds
    the final value until the season ends. Dated by publication day (weather day + lag).
    """
    crit = stress.index.month.isin(spec.critical_months)
    s = stress["stress"].where(crit)
    running = s.groupby(stress["crop_year"]).transform(lambda x: x.expanding().mean())
    running = running.groupby(stress["crop_year"]).ffill()
    out = publish(running.rename("wsi"), p.lag_days)
    # The first lag_days of a season would otherwise show last season's final value.
    same_season = crop_year(out.index, spec) == stress["crop_year"].values
    return out.where(same_season)


def relative_wsi(wsi: pd.Series, spec: Commodity, p: SignalParams = DEFAULT_SIGNAL) -> pd.Series:
    """The season WSI scored against EARLIER seasons' WSI on the same season day."""
    w = wsi.dropna()
    z = prior_season_z(w, spec, p, smooth=0, min_years=p.min_rel_years)
    return z.clip(-3, 3).rename("wsi_rel")


def frost_alarms(stress: pd.DataFrame, spec: Commodity, p: SignalParams = DEFAULT_SIGNAL,
                 gap_days: int = 20) -> pd.DatetimeIndex:
    """Publication dates of the first frost day of each cold spell in the frost months."""
    if not spec.frost_months:
        return pd.DatetimeIndex([])
    frost = stress[(stress["frost_regions"] > 0) & stress.index.month.isin(spec.frost_months)].index
    firsts = [d for i, d in enumerate(frost) if i == 0 or (d - frost[i - 1]).days > gap_days]
    return pd.DatetimeIndex(firsts) + pd.Timedelta(days=p.lag_days)


def compute_signals(weather: pd.DataFrame, spec: Commodity, p: SignalParams = DEFAULT_SIGNAL) -> dict:
    """Everything the strategy and the pages need, in one call.

    Returns {"stress": weather-dated daily stress, "wsi": season WSI (published dates),
    "wsi_rel": relative WSI (published dates), "frost": frost alarm publication dates}.
    """
    stress = daily_stress(weather, spec, p)
    wsi = season_wsi(stress, spec, p)
    return {"stress": stress, "wsi": wsi, "wsi_rel": relative_wsi(wsi, spec, p),
            "frost": frost_alarms(stress, spec, p)}
