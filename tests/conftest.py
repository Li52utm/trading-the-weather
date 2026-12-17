"""Shared test setup: no test may touch the network.

Every download path (requests for NASA POWER, FRED and USDA, yfinance for Yahoo,
and any outbound socket) raises during tests, so a test that tries to download
fails loudly. Tests that need real data use the committed snapshots in results/,
which makes them deterministic and runnable offline.
"""

from __future__ import annotations

import socket

import numpy as np
import pandas as pd
import pytest
import requests

import data
from config import COFFEE, CORN, RESULTS_DIR
from signals import compute_signals


class NetworkBlocked(RuntimeError):
    """Raised when a test tries to download something."""


def _blocked(*args, **kwargs):
    raise NetworkBlocked("tests must not use the network: use the committed snapshots in results/")


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    import yfinance

    monkeypatch.setattr(yfinance, "download", _blocked)
    monkeypatch.setattr(yfinance, "Ticker", _blocked)
    monkeypatch.setattr(requests, "get", _blocked)
    monkeypatch.setattr(requests.Session, "request", _blocked)
    real_connect = socket.socket.connect

    def local_only(sock, address):
        host = address[0] if isinstance(address, tuple) else address
        if host not in ("127.0.0.1", "localhost", "::1"):
            _blocked()
        return real_connect(sock, address)

    monkeypatch.setattr(socket.socket, "connect", local_only)


@pytest.fixture(scope="session")
def results_dir():
    return RESULTS_DIR


@pytest.fixture(scope="session")
def coffee_prices() -> pd.DataFrame:
    return data.load_prices("coffee")


@pytest.fixture(scope="session")
def coffee_weather() -> pd.DataFrame:
    return data.load_weather("coffee")


@pytest.fixture(scope="session")
def coffee_signals(coffee_weather) -> dict:
    return compute_signals(coffee_weather, COFFEE)


@pytest.fixture(scope="session")
def corn_prices() -> pd.DataFrame:
    return data.load_prices("corn")


@pytest.fixture(scope="session")
def corn_signals() -> dict:
    return compute_signals(data.load_weather("corn"), CORN)


def make_prices(close, start="2015-01-02", volume=100) -> pd.DataFrame:
    """A tiny hand-built futures series on business days, in the shape load_prices returns."""
    idx = pd.bdate_range(start, periods=len(close))
    df = pd.DataFrame({"open": close, "high": close, "low": close, "close": np.asarray(close, dtype=float),
                       "volume": volume}, index=idx).rename_axis("date")
    df["ret"] = np.log(df["close"]).diff()
    return df


def make_weather(spec, start="2001-01-01", end="2016-12-31", seed=0) -> pd.DataFrame:
    """Synthetic daily weather for every region of spec (stationary, so anomalies are ~N(0,1))."""
    rng = np.random.default_rng(seed)
    days = pd.date_range(start, end, freq="D")
    frames = []
    for name in spec.regions:
        n = len(days)
        frames.append(pd.DataFrame({
            "date": days, "region": name, "rain_mm": rng.gamma(0.6, 6.0, n),
            "t2m": 22 + rng.normal(0, 2, n), "t2m_max": 28 + rng.normal(0, 3, n),
            "t2m_min": 15 + rng.normal(0, 3, n), "gwetroot": np.clip(0.6 + rng.normal(0, 0.1, n), 0, 1),
            "gwettop": np.clip(0.6 + rng.normal(0, 0.15, n), 0, 1)}))
    return pd.concat(frames, ignore_index=True)
