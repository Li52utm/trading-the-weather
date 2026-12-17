"""Performance metrics: hand-checked on tiny series."""

import numpy as np
import pandas as pd
import pytest

import metrics as m


def daily_frame(pnl, capital=1e6, position=None):
    idx = pd.bdate_range("2020-01-01", periods=len(pnl))
    pnl = np.asarray(pnl, dtype=float)
    pos = np.ones(len(pnl), dtype=int) if position is None else np.asarray(position)
    return pd.DataFrame({"net_pnl": pnl, "gross_pnl": pnl, "costs": 0.0, "position": pos,
                         "equity": capital + np.cumsum(pnl)}, index=idx)


def test_sharpe_matches_formula():
    r = pd.Series([0.01, -0.005, 0.002, 0.004, -0.001])
    assert m.sharpe(r) == pytest.approx(r.mean() / r.std(ddof=1) * np.sqrt(252))
    assert np.isnan(m.sharpe(pd.Series([0.0, 0.0, 0.0])))


def test_max_drawdown_counts_from_starting_capital():
    eq = pd.Series([1e6, 0.9e6, 1.1e6, 0.88e6, 1.2e6])
    usd, pct = m.max_drawdown(eq, 1e6)
    assert usd == pytest.approx(-0.22e6)
    assert pct == pytest.approx(-0.22)
    # a fall below starting capital before any gain counts from the capital
    usd2, _ = m.max_drawdown(pd.Series([0.95e6, 0.9e6]), 1e6)
    assert usd2 == pytest.approx(-0.1e6)


def test_returns_summary_totals():
    d = daily_frame([1000, -500, 2000, 0] * 63)
    s = m.returns_summary(d, 1e6)
    assert s["total_pnl"] == pytest.approx(2500 * 63)
    assert s["total_return"] == pytest.approx(2500 * 63 / 1e6)
    assert s["time_in_market"] == 1.0


def test_trade_summary_win_rate_and_profit_factor():
    t = pd.DataFrame({"net_pnl": [100.0, -50.0, 300.0, -150.0], "open": [False] * 4, "holding_days": [5, 5, 5, 5],
                      "direction": [1, -1, 1, 1]})
    s = m.trade_summary(t)
    assert s["n_trades"] == 4
    assert s["win_rate"] == 0.5
    assert s["profit_factor"] == pytest.approx(400 / 200)
    assert (s["n_long"], s["n_short"]) == (3, 1)


def test_trade_summary_ignores_open_trades_and_handles_none():
    t = pd.DataFrame({"net_pnl": [100.0, -999.0], "open": [False, True], "holding_days": [5, 2], "direction": [1, 1]})
    assert m.trade_summary(t)["n_trades"] == 1
    empty = m.trade_summary(t.iloc[0:0])
    assert empty["n_trades"] == 0 and np.isnan(empty["win_rate"])


def test_var_es_historical():
    r = pd.Series(np.linspace(-0.10, 0.09, 20))   # -10% .. +9% in 1% steps
    var, es = m.var_es(r, 0.90)
    assert var == pytest.approx(-r.quantile(0.10))
    assert es >= var


def test_var_table_shape():
    d = daily_frame(np.random.default_rng(0).normal(0, 5000, 300), position=[0, 1] * 150)
    t = m.var_table(d, 1e6)
    assert len(t) == 4
    assert set(t["sample"]) == {"Every day", "Days in the market"}
    assert (t.loc[t["sample"] == "Days in the market", "days"] == 150).all()


def test_factor_regression_recovers_beta():
    rng = np.random.default_rng(1)
    idx = pd.bdate_range("2015-01-01", periods=600)
    f = pd.DataFrame({"coffee": rng.normal(0, 0.02, 600)}, index=idx)
    y = 0.5 * f["coffee"] + rng.normal(0, 0.001, 600)
    out = m.factor_regression(y, f)
    assert out.loc["coffee", "coef"] == pytest.approx(0.5, abs=0.02)
    assert out.attrs["n"] == 600


def test_compound_and_required_return_are_inverse():
    r = m.required_return(100_000, 1_000_000, 10)
    assert m.compound(100_000, r, 10) == pytest.approx(1_000_000)
    assert r == pytest.approx(10 ** 0.1 - 1)


def test_season_and_monthly_tables():
    idx = pd.bdate_range("2019-09-02", "2021-08-31")
    d = pd.DataFrame({"net_pnl": 10.0, "gross_pnl": 10.0, "costs": 0.0, "position": 1, "close": 100.0,
                      "crop_year": np.where(idx < "2020-09-01", 2020, 2021)}, index=idx)
    d["equity"] = 1e6 + d["net_pnl"].cumsum()
    trades = pd.DataFrame({"crop_year": [2020, 2021], "net_pnl": [1.0, 2.0], "open": [False, False]})
    st = m.season_table(d, trades)
    assert len(st) == 2 and (st["side"] == "Long").all()
    mr = m.monthly_returns(d, 1e6)
    assert mr.notna().sum().sum() == 24
