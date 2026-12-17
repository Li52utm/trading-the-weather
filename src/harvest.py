"""Does bad weather actually shrink the harvest? (A check on the signal, never traded.)

USDA's numbers are FINAL estimates published long after each harvest, so they are used
only to judge whether the WSI measures something real, never as a trading input.

Outcome per commodity
- Coffee: Brazil arabica output vs TWO years earlier. Arabica alternates big "on" and small
  "off" years, so comparing with the same point in the cycle removes that rhythm.
- Corn: US yield vs its trend, where the trend is a straight line fitted on the TEN previous
  years only (yields rise steadily with better seed, so a raw level says little).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import Commodity
from data import crop_year

TREND_YEARS = 10


def final_wsi(wsi_rel: pd.Series, spec: Commodity) -> pd.Series:
    """The relative WSI on the day before the harvest exit of each crop year."""
    w = wsi_rel.dropna()
    cy = crop_year(w.index, spec)
    out = {}
    for y in np.unique(cy):
        exit_day = pd.Timestamp(int(y), spec.exit_month, 1)
        s = w[(cy == y) & (w.index < exit_day)]
        if len(s):
            out[int(y)] = float(s.iloc[-1])
    return pd.Series(out, name="wsi").rename_axis("crop_year")


def outcome(usda: pd.DataFrame, spec: Commodity) -> pd.Series:
    """Percentage surprise in the harvest (see module docstring)."""
    s = usda[spec.usda_target].dropna().sort_index()
    if spec.key == "coffee":
        return (s / s.shift(2) - 1).rename("surprise")
    out = {}
    for y in s.index:
        prior = s.loc[y - TREND_YEARS:y - 1]
        if len(prior) < TREND_YEARS:
            continue
        b = np.polyfit(prior.index.values, prior.values, 1)
        out[y] = s[y] / np.polyval(b, y) - 1
    return pd.Series(out, name="surprise").rename_axis("crop_year")


def harvest_table(wsi_rel: pd.Series, usda: pd.DataFrame, spec: Commodity) -> pd.DataFrame:
    df = pd.concat([final_wsi(wsi_rel, spec), outcome(usda, spec), usda[spec.usda_target]], axis=1).dropna()
    df.columns = ["wsi", "surprise", "level"]
    return df


def harvest_fit(table: pd.DataFrame) -> dict:
    """Correlation and slope (surprise per WSI point). Negative = worse weather, smaller crop."""
    if len(table) < 3:
        return {"corr": float("nan"), "slope": float("nan"), "n": len(table)}
    slope = float(np.polyfit(table["wsi"], table["surprise"], 1)[0])
    return {"corr": float(table["wsi"].corr(table["surprise"])), "slope": slope, "n": len(table)}
