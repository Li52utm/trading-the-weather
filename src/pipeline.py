"""Checks on fresh downloads before anything is written (scripts/refresh_snapshots.py).

A failed or implausible download raises DataCheckError and the refresh stops: the
dashboard keeps serving the last good snapshot.
"""

from __future__ import annotations

import pandas as pd

from config import Commodity


class DataCheckError(RuntimeError):
    """A download is empty, shorter than the committed snapshot, or has impossible values."""


def check_prices(new: pd.DataFrame, old: pd.DataFrame | None, spec: Commodity) -> None:
    if new is None or new.empty:
        raise DataCheckError(f"{spec.ticker}: empty download")
    if (new["close"].dropna() <= 0).any():
        raise DataCheckError(f"{spec.ticker}: non-positive close")
    if old is not None and len(new) < len(old):
        raise DataCheckError(f"{spec.ticker}: {len(new)} rows, fewer than the committed {len(old)}")
    if old is not None and pd.Timestamp(new["date"].max()) < pd.Timestamp(old["date"].max()):
        raise DataCheckError(f"{spec.ticker}: ends {new['date'].max()}, before the committed snapshot")


def check_weather(new: pd.DataFrame, old: pd.DataFrame | None, spec: Commodity) -> None:
    if new is None or new.empty:
        raise DataCheckError(f"{spec.key} weather: empty download")
    missing = set(spec.regions) - set(new["region"].unique())
    if missing:
        raise DataCheckError(f"{spec.key} weather: regions missing {sorted(missing)}")
    if old is not None and len(new) < len(old):
        raise DataCheckError(f"{spec.key} weather: {len(new)} rows, fewer than the committed {len(old)}")


def check_usda(new: pd.DataFrame, spec: Commodity) -> None:
    if new is None or new.empty or spec.usda_target not in new.columns:
        raise DataCheckError(f"USDA {spec.key}: missing column {spec.usda_target}")


def check_series(new: pd.DataFrame, name: str, old: pd.DataFrame | None = None) -> None:
    if new is None or new.empty or new["value"].dropna().empty:
        raise DataCheckError(f"{name}: empty download")
    if old is not None and len(new) < len(old) * 0.99:
        raise DataCheckError(f"{name}: {len(new)} rows, far fewer than the committed {len(old)}")
