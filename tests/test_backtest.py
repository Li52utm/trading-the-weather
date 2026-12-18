"""The futures backtest: hand-checked P&L, execution lag, costs, sizing and roll adjustment."""

import numpy as np
import pandas as pd
import pytest

import backtest as bt
from config import COFFEE, CORN, MAX_LEVERAGE
from conftest import make_prices
from data import crop_year


def signal_frame(prices, values):
    return pd.DataFrame({"signal": values, "reason": ["test"] * len(values), "wsi_rel": np.nan}, index=prices.index)


def per_fill(spec):
    return 5.0 + 1 * spec.tick * spec.dollars_per_point


def test_hand_calculated_pnl_with_one_day_lag():
    px = make_prices([100, 100, 101, 103, 102, 102])
    sig = signal_frame(px, [1, 1, 1, 1, 0, 0])
    daily, trades = bt.run_backtest(px, sig, COFFEE, roll_adjust=False, target_vol=1e-9)  # 1 contract
    # Signal on day 0 is executed at day 1's close; position earns days 2, 3, 4; flat signal on day 4
    # is executed at day 5's close, so day 5's move (0) is also held.
    assert list(daily["contracts"]) == [0, 1, 1, 1, 1, 0]
    expected_gross = (101 - 100 + 103 - 101 + 102 - 103 + 0) * COFFEE.dollars_per_point
    assert daily["gross_pnl"].sum() == pytest.approx(expected_gross)
    assert daily["costs"].sum() == pytest.approx(2 * per_fill(COFFEE))
    assert len(trades) == 1
    t = trades.iloc[0]
    assert t["entry_date"] == px.index[1] and t["exit_date"] == px.index[5]
    assert t["net_pnl"] == pytest.approx(expected_gross - 2 * per_fill(COFFEE))
    assert not t["open"]


def test_short_position_earns_falling_prices():
    px = make_prices([100, 100, 98, 95])
    daily, trades = bt.run_backtest(px, signal_frame(px, [-1, -1, -1, -1]), COFFEE, roll_adjust=False,
                                    target_vol=1e-9)
    assert daily["gross_pnl"].sum() == pytest.approx(5 * COFFEE.dollars_per_point)
    assert trades.iloc[0]["direction"] == -1
    assert bool(trades.iloc[0]["open"])                   # still open at the end
    assert trades.iloc[0]["costs"] == pytest.approx(per_fill(COFFEE))  # entry only


def test_zero_lag_trades_on_the_signal_day():
    px = make_prices([100, 101, 102])
    d0, _ = bt.run_backtest(px, signal_frame(px, [1, 1, 1]), COFFEE, execution_lag=0, roll_adjust=False,
                            target_vol=1e-9)
    d1, _ = bt.run_backtest(px, signal_frame(px, [1, 1, 1]), COFFEE, execution_lag=1, roll_adjust=False,
                            target_vol=1e-9)
    assert d0["gross_pnl"].sum() > d1["gross_pnl"].sum()


def test_flip_closes_then_opens_and_pays_both_fills():
    px = make_prices([100] * 6)
    daily, trades = bt.run_backtest(px, signal_frame(px, [1, 1, -1, -1, -1, -1]), COFFEE, roll_adjust=False,
                                    target_vol=1e-9)
    assert len(trades) == 2
    assert list(trades["direction"]) == [1, -1]
    # entry long (1) + exit long (1) + entry short (1) fills
    assert daily["costs"].sum() == pytest.approx(3 * per_fill(COFFEE))


def test_costs_scale_with_the_cost_settings():
    px = make_prices([100] * 6)
    sig = signal_frame(px, [1, 1, 0, 0, 0, 0])
    _, t1 = bt.run_backtest(px, sig, COFFEE, roll_adjust=False, target_vol=1e-9, commission=5, slippage_ticks=1)
    _, t0 = bt.run_backtest(px, sig, COFFEE, roll_adjust=False, target_vol=1e-9, commission=0, slippage_ticks=0)
    assert t0.iloc[0]["costs"] == 0
    assert t1.iloc[0]["costs"] == pytest.approx(2 * per_fill(COFFEE))


def test_vol_target_sizing_and_leverage_cap():
    rng = np.random.default_rng(0)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, 200)))
    px = make_prices(close)
    sig = signal_frame(px, [0] * 150 + [1] * 50)
    _, trades = bt.run_backtest(px, sig, COFFEE, roll_adjust=False)
    n = trades.iloc[0]["contracts"]
    k = 149
    vol = px["ret"].rolling(60, min_periods=20).std().iloc[k] * np.sqrt(252)
    notional = close[k] * COFFEE.dollars_per_point
    assert n == max(1, round(min(0.20 * 1e6 / (notional * vol), MAX_LEVERAGE * 1e6 / notional)))
    # A near-zero vol would ask for huge size: the leverage cap binds.
    flat = make_prices(np.r_[np.full(150, 100.0), np.full(50, 100.0)] + np.arange(200) * 1e-6)
    _, t2 = bt.run_backtest(flat, signal_frame(flat, [0] * 150 + [1] * 50), COFFEE, roll_adjust=False)
    assert t2.iloc[0]["contracts"] == round(MAX_LEVERAGE * 1e6 / (100 * COFFEE.dollars_per_point))


def test_size_is_fixed_for_the_life_of_a_trade():
    rng = np.random.default_rng(1)
    px = make_prices(100 * np.exp(np.cumsum(rng.normal(0, 0.03, 200))))
    daily, _ = bt.run_backtest(px, signal_frame(px, [0] * 100 + [1] * 100), COFFEE, roll_adjust=False)
    held = daily["contracts"][daily["contracts"] != 0]
    assert held.nunique() == 1


def test_roll_adjustment_zeroes_pnl_on_roll_days(coffee_prices):
    px = coffee_prices.loc["2015-01-01":"2016-12-31"]
    sig = signal_frame(px, [1] * len(px))
    raw, _ = bt.run_backtest(px, sig, COFFEE, roll_adjust=False)
    adj, _ = bt.run_backtest(px, sig, COFFEE, roll_adjust=True)
    from data import estimated_roll_days
    rolls = estimated_roll_days(px.index, COFFEE)
    assert len(rolls) >= 8                                  # five deliveries a year
    assert (adj.loc[adj.index.isin(rolls), "gross_pnl"] == 0).all()
    other = ~adj.index.isin(rolls)
    np.testing.assert_allclose(adj.loc[other, "gross_pnl"], raw.loc[other, "gross_pnl"])


def test_equity_is_capital_plus_cumulative_net():
    px = make_prices([100, 101, 99, 104, 104])
    daily, _ = bt.run_backtest(px, signal_frame(px, [1] * 5), COFFEE, roll_adjust=False, capital=500_000)
    np.testing.assert_allclose(daily["equity"], 500_000 + daily["net_pnl"].cumsum())


def test_make_signal_decides_monthly_and_exits_at_harvest(coffee_prices, coffee_signals):
    sig = bt.make_signal(coffee_prices, coffee_signals["wsi_rel"], pd.DatetimeIndex([]), COFFEE,
                         bt.StrategyParams(frost_overlay=False))
    s = sig.loc["2012-01-01":"2019-12-31", "signal"]
    # The signal only changes on the first trading day of a month.
    changes = s.index[s.diff().fillna(0) != 0]
    firsts = set(bt.first_trading_days(coffee_prices.index))
    assert set(changes) <= firsts
    # Flat through every exit month and the months before the decisions start.
    months = s.index.month
    assert (s[months == COFFEE.exit_month] == 0).all()
    assert (s[(months == 8) | (months == 9)] == 0).all()


def test_make_signal_threshold_rule():
    idx = pd.bdate_range("2014-10-01", "2015-07-31")
    px = make_prices(np.full(len(idx), 100.0), start="2014-10-01")
    wsi = pd.Series(np.nan, index=idx)
    wsi.loc["2014-10-01":"2014-10-31"] = 0.9
    wsi.loc["2014-11-01":"2014-11-30"] = 0.2
    wsi.loc["2014-12-01":] = -0.9
    out = bt.make_signal(px, wsi, pd.DatetimeIndex([]), COFFEE, bt.StrategyParams(frost_overlay=False))["signal"]
    assert out.loc["2014-10-15"] == 1
    assert out.loc["2014-11-14"] == 0
    assert out.loc["2015-01-15"] == -1
    assert out.loc["2015-07-15"] == 0          # harvest exit
    hold = bt.make_signal(px, wsi, pd.DatetimeIndex([]), COFFEE,
                          bt.StrategyParams(frost_overlay=False, mode="hold"))["signal"]
    assert hold.loc["2015-01-15"] == 1         # "hold" keeps the first call of the season


def test_wsi_is_not_carried_into_the_next_season():
    idx = pd.bdate_range("2014-06-01", "2014-11-30")
    px = make_prices(np.full(len(idx), 100.0), start="2014-06-01")
    wsi = pd.Series([2.0], index=[pd.Timestamp("2014-06-10")])      # last season's reading
    out = bt.make_signal(px, wsi, pd.DatetimeIndex([]), COFFEE, bt.StrategyParams(frost_overlay=False))
    assert out.loc["2014-10-15", "signal"] == 0                      # October of the NEW season: no signal yet
    assert np.isnan(out.loc["2014-10-15", "wsi_rel"])


def test_frost_alarm_goes_long_for_frost_hold_days():
    idx = pd.bdate_range("2021-06-01", "2021-10-29")
    px = make_prices(np.full(len(idx), 100.0), start="2021-06-01")
    frost = pd.DatetimeIndex([pd.Timestamp("2021-07-23")])
    out = bt.make_signal(px, pd.Series(dtype=float), frost, COFFEE, bt.StrategyParams(frost_hold=10))
    pos = px.index.searchsorted(frost[0])
    assert (out["signal"].iloc[pos:pos + 10] == 1).all()
    assert out["signal"].iloc[pos + 10] == 0
    assert "frost alarm" in out["reason"].iloc[pos]


def test_always_long_benchmark_ignores_weather():
    idx = pd.bdate_range("2014-10-01", "2015-06-30")
    px = make_prices(np.full(len(idx), 100.0), start="2014-10-01")
    wsi = pd.Series(-3.0, index=idx)
    out = bt.make_signal(px, wsi, pd.DatetimeIndex([]), COFFEE, bt.BENCHMARK)["signal"]
    assert (out.loc["2014-10-01":"2015-06-30"] == 1).all()


@pytest.mark.parametrize("spec", [COFFEE, CORN], ids=["coffee", "corn"])
def test_period_bounds_cover_whole_crop_years(spec):
    start, end = bt.period_bounds((2010, 2019), spec)
    days = pd.date_range(start, end)
    assert set(crop_year(days, spec)) == set(range(2010, 2020))
    assert crop_year(pd.DatetimeIndex([pd.Timestamp(start) - pd.Timedelta(days=1)]), spec)[0] == 2009


def test_run_strategy_starts_flat(coffee_prices, coffee_signals):
    start, end = bt.period_bounds((2020, 2025), COFFEE)
    res = bt.run_strategy(coffee_prices, coffee_signals, COFFEE, bt.DEFAULT_STRATEGY, start, end)
    assert res["daily"]["contracts"].iloc[0] == 0
    assert res["daily"].index[0] >= pd.Timestamp(start)
    assert res["daily"].index[-1] <= pd.Timestamp(end)


def test_trade_log_shows_the_wsi_that_triggered_each_trade(coffee_prices, coffee_signals):
    import ui
    start, end = bt.period_bounds((2010, 2019), COFFEE)
    res = bt.run_strategy(coffee_prices, coffee_signals, COFFEE, bt.DEFAULT_STRATEGY, start, end)
    log = ui.format_trades(res["trades"], "coffee")
    assert "WSI at signal" in log.columns
    weather = res["trades"]["reason"].str.startswith("WSI")
    w = log.loc[weather.values, "WSI at signal"]
    side = log.loc[weather.values, "Side"]
    assert ((w > 0.5) == (side == "Long")).all() and ((w < -0.5) == (side == "Short")).all()


def test_wait_months_skips_the_first_decision_months():
    idx = pd.bdate_range("2014-10-01", "2015-07-31")
    px = make_prices(np.full(len(idx), 100.0), start="2014-10-01")
    wsi = pd.Series(1.5, index=idx)
    out = bt.make_signal(px, wsi, pd.DatetimeIndex([]), COFFEE,
                         bt.StrategyParams(frost_overlay=False, wait_months=2))
    assert out["signal"].loc["2014-10-15"] == 0          # October and November are skipped
    assert out["signal"].loc["2014-11-14"] == 0
    assert out.loc["2014-10-01", "reason"] == "waiting for the season to build"
    assert out["signal"].loc["2014-12-15"] == 1          # December acts on the reading
    default = bt.make_signal(px, wsi, pd.DatetimeIndex([]), COFFEE, bt.StrategyParams(frost_overlay=False))
    assert default["signal"].loc["2014-10-15"] == 1
