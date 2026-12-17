"""Event study: currency-adjusted abnormal returns, event detection and the CAR windows."""

import numpy as np
import pandas as pd
import pytest

import events as ev
from config import COFFEE, CORN
from conftest import make_prices


def test_abnormal_returns_remove_the_currency_beta_without_look_ahead():
    rng = np.random.default_rng(0)
    n = 600
    fx_ret = rng.normal(0, 0.01, n)
    own = rng.normal(0, 0.002, n)
    close = 100 * np.exp(np.cumsum(-0.8 * fx_ret + own))
    px = make_prices(close)
    fx = pd.Series(np.exp(np.cumsum(fx_ret)), index=px.index)
    a = ev.abnormal_returns(px, fx)
    late = a.iloc[400:]
    assert late["beta"].mean() == pytest.approx(-0.8, abs=0.05)
    assert late["abn"].std() < 0.5 * late["ret"].std()
    # beta on day t uses only days before t: changing the last day leaves the last beta unchanged
    fx2 = fx.copy()
    fx2.iloc[-1] *= 1.5
    assert ev.abnormal_returns(px, fx2)["beta"].iloc[-1] == a["beta"].iloc[-1]


def test_abnormal_returns_zero_roll_days(coffee_prices):
    px = coffee_prices.loc["2018":"2019"]
    fx = pd.Series(1.0, index=px.index)
    a = ev.abnormal_returns(px, fx, COFFEE)
    from data import estimated_roll_days
    rolls = estimated_roll_days(px.index, COFFEE)
    assert (a.loc[a.index.isin(rolls), "ret"] == 0).all()


def test_car_windows():
    abn = pd.Series(np.arange(10, dtype=float), index=pd.bdate_range("2020-01-01", periods=10))
    t0 = abn.index[5]
    assert ev.car(abn, t0, 2) == 5 + 6
    assert ev.car(abn, t0, -3) == 2 + 3 + 4         # the 3 days BEFORE day 0
    assert np.isnan(ev.car(abn, t0, 20))            # not enough data


def test_detect_events_kinds_cooldown_and_publication_lag():
    idx = pd.date_range("2015-09-01", "2016-08-31", freq="D")
    stress = pd.DataFrame({"stress": 0.0, "frost_regions": 0, "tmin_belt": 10.0}, index=idx)
    stress.loc["2015-11-10":"2015-11-15", "stress"] = 2.0     # drought shock
    stress.loc["2015-11-20":"2015-11-22", "stress"] = 2.0     # within the cooldown: not a new event
    stress.loc["2016-02-10":"2016-02-12", "stress"] = -2.0    # benign spell
    stress.loc["2016-07-01", "frost_regions"] = 1
    stress.loc["2016-07-01", "tmin_belt"] = 1.5
    trading = pd.bdate_range("2015-09-01", "2016-09-30")
    e = ev.detect_events(stress, COFFEE, trading, lag_days=3)
    assert sorted(e["kind"]) == ["Benign spell", "Drought/heat shock", "Frost"]
    d = e[e["kind"] == "Drought/heat shock"].iloc[0]
    assert d["published"] == pd.Timestamp("2015-11-13")
    assert d["event_date"] >= d["published"] and d["event_date"] in trading
    assert ev.detect_events(stress, CORN, trading, 3)["kind"].ne("Frost").all()


def test_harvest_exit():
    assert ev.harvest_exit(pd.Timestamp("2015-11-10"), COFFEE) == pd.Timestamp("2016-07-01")
    assert ev.harvest_exit(pd.Timestamp("2015-07-10"), CORN) == pd.Timestamp("2015-10-01")


def test_average_path_is_zero_the_day_before_the_event():
    idx = pd.bdate_range("2015-01-01", periods=400)
    rets = pd.DataFrame({"abn": np.random.default_rng(1).normal(0, 0.01, 400)}, index=idx)
    cars = pd.DataFrame({"kind": ["Frost", "Frost"], "event_date": [idx[100], idx[200]]})
    path = ev.average_path(cars, rets, "Frost", after=30)
    assert path.loc[-1] == pytest.approx(0.0)
    assert path.index[0] == -ev.PRE_WINDOW and path.index[-1] == 30


def test_placebo_table_reports_every_horizon():
    idx = pd.bdate_range("2010-01-01", "2016-12-31")
    rets = pd.DataFrame({"abn": np.random.default_rng(2).normal(0, 0.01, len(idx))}, index=idx)
    dates = [idx[300], idx[700], idx[1100]]
    cars = pd.DataFrame({"kind": "Frost", "event_date": dates})
    abn = rets["abn"]
    cars["pre 20 days"] = [ev.car(abn, t, -20) for t in dates]
    for name, h in ev.HORIZONS.items():
        cars[name] = [ev.car(abn, t, h) for t in dates]
    t = ev.placebo_table(cars, rets, "Frost", draws=50)
    assert list(t["horizon"]) == ["pre 20 days"] + list(ev.HORIZONS)
    assert t["p_value"].between(0, 1).all()


def test_committed_event_files_exist_and_are_consistent(results_dir):
    for key in ("coffee", "corn"):
        p = ev.event_paths(key)
        cars = pd.read_csv(p["cars"])
        assert {"kind", "event_date", "pre 20 days", "to harvest"} <= set(cars.columns)
        assert (pd.to_datetime(cars["event_date"]) >= pd.to_datetime(cars["published"])).all()
