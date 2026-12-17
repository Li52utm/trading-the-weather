"""Black-76 pricing (known values, parity, implied vol) and the simulated option strategy."""

import math

import numpy as np
import pandas as pd
import pytest

import options as op
from config import COFFEE
from conftest import make_prices


def test_black76_known_value():
    # F=K=100, T=1, sigma=20%: ATM price = F * (2N(0.1) - 1) = 7.9656
    assert op.black76(100, 100, 1.0, 0.20) == pytest.approx(7.965567, abs=1e-5)
    assert op.black76(100, 100, 1.0, 0.20, call=False) == pytest.approx(7.965567, abs=1e-5)


def test_black76_at_expiry_is_intrinsic():
    assert op.black76(110, 100, 0, 0.3) == 10
    assert op.black76(90, 100, 0, 0.3, call=False) == 10
    assert op.black76(90, 100, 0, 0.3) == 0


@pytest.mark.parametrize("F,K,T,s,r", [(100, 90, 0.5, 0.3, 0.0), (150, 170, 0.1, 0.45, 0.04), (80, 80, 2.0, 0.2, 0.02)])
def test_put_call_parity(F, K, T, s, r):
    assert op.parity_gap(F, K, T, s, r) == pytest.approx(0.0, abs=1e-10)


@pytest.mark.parametrize("call", [True, False])
def test_implied_vol_round_trip(call):
    p = op.black76(120, 110, 0.25, 0.37, call)
    assert op.implied_vol(p, 120, 110, 0.25, call) == pytest.approx(0.37, abs=1e-6)


def test_implied_vol_outside_bounds_is_nan():
    assert math.isnan(op.implied_vol(5.0, 120, 110, 0.25, True))     # below intrinsic of 10


def test_greeks_signs_and_delta_against_finite_difference():
    g = op.greeks(100, 100, 0.5, 0.3)
    h = 0.01
    fd = (op.black76(100 + h, 100, 0.5, 0.3) - op.black76(100 - h, 100, 0.5, 0.3)) / (2 * h)
    assert g["delta"] == pytest.approx(fd, abs=1e-5)
    assert g["gamma"] > 0 and g["vega"] > 0 and g["theta"] < 0
    assert op.greeks(100, 100, 0.5, 0.3, call=False)["delta"] == pytest.approx(g["delta"] - 1)


def _signal(px, direction):
    return pd.DataFrame({"signal": direction, "reason": "", "wsi_rel": np.nan}, index=px.index)


def test_simulate_long_call_profits_from_a_rally_and_loses_premium_when_flat():
    up = make_prices(np.r_[np.full(80, 100.0), np.linspace(100, 160, 120)], start="2015-01-01")
    sim_up = op.simulate(up, _signal(up, 1), COFFEE)
    flat = make_prices(100 + np.sin(np.arange(200)) * 0.5, start="2015-01-01")
    sim_flat = op.simulate(flat, _signal(flat, 1), COFFEE)
    late = sim_up["date"] >= up.index[100]
    assert sim_up.loc[late, "net_pnl"].sum() > 0
    live = sim_flat[sim_flat["direction"] != 0]
    assert (live["net_pnl"] <= live["payoff"]).all()             # never more than the payoff
    assert live["net_pnl"].sum() < 0                             # time decay plus spread


def test_simulate_limits_loss_to_premium_and_costs():
    crash = make_prices(np.r_[np.full(80, 100.0), np.linspace(100, 40, 120)], start="2015-01-01")
    sim = op.simulate(crash, _signal(crash, 1), COFFEE)
    live = sim[sim["direction"] != 0]
    assert (live["net_pnl"] >= -(live["premium"] + live["costs"]) - 1e-6).all()


def test_vertical_spread_is_cheaper_than_the_long_option():
    px = make_prices(100 * np.exp(np.cumsum(np.random.default_rng(3).normal(0, 0.02, 250))), start="2015-01-01")
    a = op.simulate(px, _signal(px, 1), COFFEE, "Long options")
    b = op.simulate(px, _signal(px, 1), COFFEE, "Vertical spread")
    la, lb = a[a["direction"] != 0], b[b["direction"] != 0]
    assert ((lb["premium"] / lb["contracts"]) < (la["premium"] / la["contracts"])).all()


def test_simulate_rejects_unknown_structure():
    px = make_prices(np.full(50, 100.0))
    with pytest.raises(ValueError):
        op.simulate(px, _signal(px, 1), COFFEE, "Straddle")


def test_daily_equity_steps_on_expiry():
    sim = pd.DataFrame({"expiry": pd.to_datetime(["2020-02-03", "2020-03-02"]), "net_pnl": [100.0, -50.0]})
    idx = pd.bdate_range("2020-01-01", "2020-03-31")
    eq = op.daily_equity(sim, idx, 1000)
    assert eq.loc["2020-02-03"] == 1100 and eq.loc["2020-01-31"] == 1000 and eq.iloc[-1] == 1050
