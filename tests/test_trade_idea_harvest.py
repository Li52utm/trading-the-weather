"""Today's trade idea and the weather-to-harvest link."""

import numpy as np
import pandas as pd
import pytest

import harvest
import trade_idea as ti
from config import COFFEE, CORN
from data import weather_through


def test_conviction_levels():
    assert ti.conviction(1.4) == "High" and ti.conviction(-1.0) == "High"
    assert ti.conviction(0.6) == "Medium"
    assert ti.conviction(0.2) == "Low" and ti.conviction(float("nan")) == "Low"


def _state(direction=1, wsi=1.2, in_season=True):
    return {"direction": direction, "wsi": wsi, "in_season": in_season, "price": 300.0, "vol": 0.3,
            "as_of": pd.Timestamp("2026-12-17"), "harvest_exit": pd.Timestamp("2027-07-01")}


def test_recommendation_rules():
    good = {"target_move": 0.05}
    bad = {"target_move": -0.05}
    assert ti.recommendation(_state(), good) == "Recommend"
    assert ti.recommendation(_state(), bad) == "Watch"
    assert ti.recommendation(_state(wsi=0.3), good) == "Avoid"
    assert ti.recommendation(_state(direction=0), good) == "No trade"
    assert ti.recommendation(_state(in_season=False), good) == "No trade"


def test_contracts_and_scenarios():
    s = _state()
    n = ti.contracts_for(s, COFFEE)
    assert n == round(0.20 * 1e6 / (300 * COFFEE.dollars_per_point * 0.3))
    grid = ti.scenario_grid(s, COFFEE, n)
    zero = grid[grid["futures move"] == 0]["P&L"].iloc[0]
    assert zero == 0
    assert grid["P&L"].is_monotonic_increasing                 # long: higher price, more P&L
    short = ti.scenario_grid(_state(direction=-1), COFFEE, n)
    assert short["P&L"].is_monotonic_decreasing


def test_risk_reward_uses_analogues():
    ana = pd.DataFrame({"crop_year": [2012, 2015], "wsi_then": [1.0, 1.3], "move_to_harvest": [0.10, -0.02]})
    rr = ti.risk_reward(_state(), ana, COFFEE, 2)
    assert rr["target_move"] == pytest.approx(0.04)
    assert rr["win_rate"] == 0.5 and rr["stop_move"] < 0 and rr["n_analogues"] == 2


def test_ticket():
    t = ti.ticket(_state(direction=-1), COFFEE, 4)
    assert t["side"] == "Sell" and t["notional"] == pytest.approx(4 * 300 * COFFEE.dollars_per_point)


def test_live_trade_idea_from_snapshot(coffee_prices, coffee_signals):
    state = ti.current_state(coffee_prices, coffee_signals, COFFEE, weather_through("coffee"))
    assert state["as_of"] == coffee_prices.index[-1]
    ana = ti.analogues(coffee_prices, coffee_signals, COFFEE, state)
    assert (ana["crop_year"] < state["crop_year"]).all()          # only earlier seasons
    assert ana.attrs["band"] <= ti.MAX_BAND


def test_harvest_outcome_definitions():
    u = pd.DataFrame({"arabica_production": [40.0, 50.0, 44.0]}, index=[2014, 2015, 2016])
    out = harvest.outcome(u, COFFEE)
    assert out.loc[2016] == pytest.approx(44 / 40 - 1)            # vs two years earlier (biennial cycle)
    years = np.arange(2000, 2016)
    corn = pd.DataFrame({"yield": 100 + 2.0 * (years - 2000)}, index=years)
    corn.loc[2015, "yield"] = 0.9 * (100 + 2.0 * 15)
    assert harvest.outcome(corn, CORN).loc[2015] == pytest.approx(-0.10, abs=1e-6)   # vs the 10-year trend


def test_harvest_fit_needs_three_points():
    t = pd.DataFrame({"wsi": [1.0, -1.0], "surprise": [-0.1, 0.1]})
    assert np.isnan(harvest.harvest_fit(t)["corr"])
    t3 = pd.DataFrame({"wsi": [1.0, 0.0, -1.0], "surprise": [-0.1, 0.0, 0.1]})
    f = harvest.harvest_fit(t3)
    assert f["corr"] == pytest.approx(-1.0) and f["slope"] == pytest.approx(-0.1)
