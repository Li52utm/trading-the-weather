"""Data validation checks on hand-built data, and the refresh's download checks."""

import numpy as np
import pandas as pd
import pytest

import pipeline
import validation as v
from config import COFFEE, CORN
from conftest import make_prices, make_weather


def test_calendar_fails_on_weekend_dates():
    px = make_prices(np.full(600, 100.0))
    assert v.check_calendar(px)["status"] in (v.PASS, v.WARN)
    bad = px.copy()
    bad.index = bad.index.where(np.arange(len(bad)) != 10, pd.Timestamp("2015-01-17"))  # a Saturday
    assert v.check_calendar(bad.sort_index())["status"] == v.FAIL


def test_big_moves_flags_a_reversed_spike():
    close = np.full(300, 100.0)
    close[150] = 120.0                   # up 18% and straight back: a bad print
    t = v.check_big_moves(make_prices(close), COFFEE)
    assert t["status"] == v.WARN
    assert any(d["suspect"] for d in t["details"])


def test_weather_physics_catches_impossible_values():
    w = make_weather(COFFEE, start="2010-01-01", end="2010-12-31")
    w = w.assign(t2m_min=15.0, t2m=22.0, t2m_max=28.0)    # consistent temperatures
    assert v.check_weather_physics(w, COFFEE)["status"] == v.PASS
    bad = w.copy()
    bad.loc[5, "rain_mm"] = -1.0
    assert v.check_weather_physics(bad, COFFEE)["status"] == v.FAIL
    missing = w[w["region"] != list(COFFEE.regions)[0]]
    assert v.check_weather_physics(missing, COFFEE)["status"] == v.FAIL


def test_second_source_correlation_check():
    idx = pd.bdate_range("2010-01-01", "2015-12-31")
    rng = np.random.default_rng(0)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, len(idx))))
    px = make_prices(close, start="2010-01-01")
    monthly = px["close"].resample("MS").mean()
    assert v.check_second_source(px, monthly * 1.3)["status"] == v.PASS
    noise = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.05, len(monthly)))), index=monthly.index)
    assert v.check_second_source(px, noise)["status"] == v.FAIL


def test_usda_consistency():
    u = pd.DataFrame({"arabica_production": [40.0, 45.0], "robusta_production": [15.0, 16.0],
                      "production": [55.0, 61.0]}, index=[2015, 2016])
    assert v.check_usda(u, COFFEE)["status"] == v.PASS
    u.loc[2016, "production"] = 70
    assert v.check_usda(u, COFFEE)["status"] == v.WARN


def test_overall_and_summary_line():
    r = [v.result("a", v.PASS, ""), v.result("b", v.WARN, "")]
    assert v.overall(r) == v.WARN
    assert v.overall(r + [v.result("c", v.FAIL, "")]) == v.FAIL
    rep = {"as_of": "2026-12-17", "commodities": {"coffee": r}}
    assert v.summary_line(rep) == "Data checks: 1 passed, 1 warnings, as of 17 December 2026."
    assert "not run" in v.summary_line(None)


def test_committed_report_has_no_failures():
    rep = v.load_report()
    assert rep is not None and rep["overall"] != v.FAIL


def test_write_report(tmp_path):
    rep = {"as_of": "2026-12-17", "run_at": "x", "overall": v.PASS,
           "commodities": {"coffee": [v.result("Check", v.PASS, "fine", pd.DataFrame({"a": [1]}), "how")]}}
    v.write_report(rep, tmp_path / "r.json", tmp_path / "R.md")
    text = (tmp_path / "R.md").read_text()
    assert "| Check | PASS | fine |" in text and "Method: how" in text


# --- pipeline: checks on fresh downloads before anything is written ---------------------------
def _prices_frame(n, end="2026-12-17"):
    d = pd.bdate_range(end=end, periods=n)
    return pd.DataFrame({"date": d, "close": 100.0})


def test_pipeline_prices():
    old = _prices_frame(100)
    pipeline.check_prices(_prices_frame(101, "2026-12-18"), old, COFFEE)
    with pytest.raises(pipeline.DataCheckError):
        pipeline.check_prices(_prices_frame(50), old, COFFEE)             # shorter than committed
    with pytest.raises(pipeline.DataCheckError):
        pipeline.check_prices(pd.DataFrame(columns=["date", "close"]), old, COFFEE)
    bad = _prices_frame(101, "2026-12-18")
    bad.loc[3, "close"] = -1
    with pytest.raises(pipeline.DataCheckError):
        pipeline.check_prices(bad, old, COFFEE)


def test_pipeline_weather_needs_every_region():
    w = make_weather(CORN, start="2020-01-01", end="2020-01-31")
    pipeline.check_weather(w, None, CORN)
    with pytest.raises(pipeline.DataCheckError):
        pipeline.check_weather(w[w["region"] != list(CORN.regions)[0]], None, CORN)


def test_pipeline_series_and_usda():
    s = pd.DataFrame({"date": pd.bdate_range("2020-01-01", periods=10), "value": 1.0})
    pipeline.check_series(s, "X")
    with pytest.raises(pipeline.DataCheckError):
        pipeline.check_series(s.iloc[:2], "X", old=s)
    with pytest.raises(pipeline.DataCheckError):
        pipeline.check_usda(pd.DataFrame({"production": [1.0]}), CORN)
