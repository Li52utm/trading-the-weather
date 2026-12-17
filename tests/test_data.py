"""Snapshot loading, crop-year calendar and contract-roll estimates."""

import numpy as np
import pandas as pd
import pytest

import data
from config import COFFEE, CORN, COMMODITIES, STALE_DAYS


@pytest.mark.parametrize("key", list(COMMODITIES))
def test_snapshots_load_and_are_clean(key):
    p = data.load_prices(key)
    assert p.index.is_monotonic_increasing and p.index.is_unique
    assert (p["volume"] > 0).all() and (p["close"] > 0).all()
    assert p.index.min() <= pd.Timestamp("2001-01-31")
    w = data.load_weather(key)
    assert set(w["region"]) == set(COMMODITIES[key].regions)
    assert list(w.columns) == data.WEATHER_COLUMNS
    assert COMMODITIES[key].usda_target in data.load_usda(key).columns
    assert data.load_fx(key).notna().all()


def test_zero_volume_holiday_rows_are_dropped(tmp_path):
    f = tmp_path / "p.csv"
    pd.DataFrame({"date": ["2020-01-02", "2020-01-03", "2020-01-06"], "open": 1, "high": 1, "low": 1,
                  "close": [100.0, 100.0, 101.0], "volume": [10, 0, 12]}).to_csv(f, index=False)
    p = data.load_prices(path=f)
    assert list(p.index) == list(pd.to_datetime(["2020-01-02", "2020-01-06"]))
    assert p["ret"].iloc[1] == pytest.approx(np.log(101 / 100))


def test_crop_year_coffee_and_corn():
    d = pd.to_datetime(["2015-08-31", "2015-09-01", "2016-03-31", "2016-04-01"])
    assert list(data.crop_year(d, COFFEE)) == [2015, 2016, 2016, 2016]   # Sep Y-1 .. Aug Y -> Y
    assert list(data.crop_year(d, CORN)) == [2015, 2015, 2015, 2016]     # Apr Y .. Mar Y+1 -> Y


def test_season_day_range():
    d = pd.date_range("2015-09-01", "2016-08-31")    # a leap season: 366 days
    sd = data.season_day(d, 9)
    assert sd[0] == 0 and sd.max() == 364 and (np.diff(sd) >= 0).all()


def test_last_trading_days_rules():
    kc = data.last_trading_days(COFFEE, "2019-01-01", "2019-12-31")
    assert len(kc) == 5
    # March 2019: last business day is Fri 29th; 8 business days before is Tue 19th
    assert pd.Timestamp("2019-03-19") in kc
    zc = data.last_trading_days(CORN, "2019-01-01", "2019-12-31")
    assert pd.Timestamp("2019-03-14") in zc                 # business day before the 15th


def test_roll_days_are_the_next_trading_day():
    idx = pd.bdate_range("2019-01-01", "2019-12-31")
    rolls = data.estimated_roll_days(idx, COFFEE)
    assert pd.Timestamp("2019-03-20") in rolls
    assert len(rolls) == 5


def test_is_stale():
    t = pd.Timestamp("2026-12-17")
    assert not data.is_stale(t - pd.Timedelta(days=STALE_DAYS - 1), t)
    assert data.is_stale(t - pd.Timedelta(days=STALE_DAYS + 5), t)


def test_downloads_are_blocked_in_tests():
    from conftest import NetworkBlocked
    with pytest.raises(NetworkBlocked):
        data.download_fred("DEXBZUS")
