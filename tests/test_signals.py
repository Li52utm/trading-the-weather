"""The Weather Stress Index: anomalies use earlier seasons only, and nothing looks ahead."""

import numpy as np
import pandas as pd
import pytest

from config import CLIMATE_FIRST_CROP, COFFEE, CORN, TRAIN_YEARS
from conftest import make_weather
from data import crop_year
from signals import (DEFAULT_SIGNAL, compute_signals, daily_stress, frost_alarms, prior_season_z, publish,
                     region_features, season_wsi)


@pytest.fixture(scope="module")
def synth():
    w = make_weather(COFFEE)
    return w, compute_signals(w, COFFEE)


def test_no_look_ahead(synth):
    """Scramble every weather value after a cut-off: nothing published before it may change."""
    w, base = synth
    cut = pd.Timestamp("2012-06-30")
    rng = np.random.default_rng(99)
    w2 = w.copy()
    late = w2["date"] > cut
    for col in ("rain_mm", "t2m_max", "t2m_min", "gwetroot"):
        w2.loc[late, col] = rng.permutation(w2.loc[late, col].values) * 3
    new = compute_signals(w2, COFFEE)
    before = base["wsi_rel"].index <= cut
    pd.testing.assert_series_equal(base["wsi_rel"][before], new["wsi_rel"].reindex(base["wsi_rel"].index)[before])
    s_before = base["stress"].index <= cut
    pd.testing.assert_series_equal(base["stress"]["stress"][s_before], new["stress"]["stress"][s_before])


def test_prior_season_z_uses_only_earlier_years():
    """Changing a later crop year never changes an earlier year's z-scores."""
    idx = pd.date_range("2001-09-01", "2012-08-31", freq="D")
    rng = np.random.default_rng(1)
    s = pd.Series(rng.normal(size=len(idx)), index=idx)
    z1 = prior_season_z(s, COFFEE)
    s2 = s.copy()
    s2[crop_year(idx, COFFEE) == 2012] += 50
    z2 = prior_season_z(s2, COFFEE)
    early = crop_year(idx, COFFEE) < 2012
    pd.testing.assert_series_equal(z1[early], z2[early])
    assert (z2[~early].dropna() > 3).mean() > 0.9   # the shifted year does stand out


def test_prior_season_z_needs_minimum_history():
    idx = pd.date_range("2001-09-01", "2010-08-31", freq="D")
    s = pd.Series(np.random.default_rng(2).normal(size=len(idx)), index=idx)
    z = prior_season_z(s, COFFEE)
    cy = crop_year(idx, COFFEE)
    first_valid = max(CLIMATE_FIRST_CROP, cy.min()) + DEFAULT_SIGNAL.min_clim_years
    assert z[cy < first_valid].isna().all()
    assert z[cy >= first_valid].notna().mean() > 0.9


def test_prior_season_z_is_roughly_standard_on_stationary_data():
    idx = pd.date_range("2001-09-01", "2016-08-31", freq="D")
    s = pd.Series(np.random.default_rng(3).normal(5, 2, size=len(idx)), index=idx)
    z = prior_season_z(s, COFFEE).dropna()
    assert abs(z.mean()) < 0.1
    assert 0.85 < z.std() < 1.15


def test_region_features_windows():
    idx = pd.date_range("2020-01-01", periods=120, freq="D")
    w = pd.DataFrame({"rain_mm": 1.0, "gwetroot": 0.5, "t2m_max": 33.0, "t2m_min": 3.0}, index=idx)
    f = region_features(w)
    assert f["rain"].iloc[-1] == pytest.approx(DEFAULT_SIGNAL.rain_window)
    assert f["soil"].iloc[-1] == pytest.approx(0.5)
    assert f["heat"].iloc[-1] == pytest.approx(DEFAULT_SIGNAL.heat_window)  # every day above 32C
    assert f["frost"].iloc[-1] == 1


def test_stress_sign_convention(synth):
    """Dry, hot and dry-soil all push stress UP."""
    w, _ = synth
    dry = w.copy()
    late = dry["date"].dt.year == 2014
    dry.loc[late, "rain_mm"] = 0.0
    dry.loc[late, "gwetroot"] -= 0.3
    dry.loc[late, "t2m_max"] += 8
    base = daily_stress(w, COFFEE)["stress"]
    hot = daily_stress(dry, COFFEE)["stress"]
    yr = base.index.year == 2014
    assert hot[yr].mean() > base[yr].mean() + 1.0


def test_publish_shifts_dates_by_lag():
    s = pd.Series([1.0, 2.0], index=pd.to_datetime(["2020-01-01", "2020-01-02"]))
    p = publish(s, 3)
    assert list(p.index) == list(pd.to_datetime(["2020-01-04", "2020-01-05"]))


def test_season_wsi_is_published_late_and_stays_in_its_season(synth):
    _, sig = synth
    stress = sig["stress"]
    wsi = season_wsi(stress, COFFEE)
    # Never earlier than weather day + lag: the first value of a season appears lag days after its first critical day.
    cy = 2010
    first_crit = stress[(stress["crop_year"] == cy) & stress.index.month.isin(COFFEE.critical_months)
                        & stress["stress"].notna()].index[0]
    first_pub = wsi[(crop_year(wsi.index, COFFEE) == cy)].dropna().index[0]
    assert first_pub == first_crit + pd.Timedelta(days=DEFAULT_SIGNAL.lag_days)
    # Each published value belongs to the crop year of its publication date.
    w = wsi.dropna()
    s_cy = stress["crop_year"].reindex(w.index - pd.Timedelta(days=DEFAULT_SIGNAL.lag_days)).values
    assert (crop_year(w.index, COFFEE) == s_cy).all()


def test_relative_wsi_is_bounded(synth):
    _, sig = synth
    r = sig["wsi_rel"].dropna()
    assert len(r) > 0
    assert r.between(-3, 3).all()


def test_frost_alarms_only_in_frost_months_and_lagged():
    idx = pd.date_range("2020-05-01", "2020-08-31", freq="D")
    stress = pd.DataFrame({"frost_regions": 0, "stress": 0.0}, index=idx)
    stress.loc["2020-07-10", "frost_regions"] = 2
    stress.loc["2020-07-12", "frost_regions"] = 1          # same cold spell
    stress.loc["2020-08-20", "frost_regions"] = 1          # new spell (> 20 days later)
    alarms = frost_alarms(stress, COFFEE)
    lag = pd.Timedelta(days=DEFAULT_SIGNAL.lag_days)
    assert list(alarms) == [pd.Timestamp("2020-07-10") + lag, pd.Timestamp("2020-08-20") + lag]
    assert len(frost_alarms(stress, CORN)) == 0             # corn has no frost alarm


def test_real_snapshot_signals_are_sane(coffee_signals):
    r = coffee_signals["wsi_rel"].dropna()
    train_start = pd.Timestamp(TRAIN_YEARS[0] - COFFEE.harvest_lag, COFFEE.season_start_month, 1)
    assert r.index.min() <= train_start + pd.Timedelta(days=30)   # ready before the first October decision
    assert r.between(-3, 3).all()
    assert len(coffee_signals["frost"]) >= 5               # 2021 and other cold winters are in the data
