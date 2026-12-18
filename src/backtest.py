"""The trading rules and the day-by-day futures simulation.

Rules (the same for every commodity; only the crop calendar comes from config.Commodity):
1. On the first trading day of each decision month, read the relative WSI published so far:
   long if WSI > +threshold, short if WSI < -threshold, otherwise flat.
   mode "monthly": re-read every decision month. mode "hold": keep the first non-flat call
   until the harvest exit.
2. On the first trading day of the exit month (harvest), go flat. Outside the season, flat.
3. Frost alarm (commodities with frost months): the close after a frost is published, go long
   for frost_hold trading days, whatever the monthly call says.
4. The signal is the desired position at day t's CLOSE. It is executed at day t+execution_lag's
   close (default 1): the same convention as the KO/PEP project, so there is no look-ahead.

Sizing: when a trade opens, contracts = TARGET_VOL x capital / (notional x realised vol),
with realised vol from the VOL_WINDOW days before the signal day, capped at MAX_LEVERAGE
and at least 1. The size is fixed until the trade closes or flips. Capital is fixed
(non-compounding), so every season is sized on the same base.
Costs: commission per contract per side plus SLIPPAGE_TICKS ticks per side, on every fill.
Roll adjustment: P&L is zero on estimated contract-roll days (see run_backtest; corrected
2026-12-17, see docs/METHODOLOGY.md).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from config import (CAPITAL, COMMISSION_PER_SIDE, MAX_LEVERAGE, SLIPPAGE_TICKS, TARGET_VOL, VOL_WINDOW,
                    Commodity)
from data import crop_year, estimated_roll_days


@dataclass(frozen=True)
class StrategyParams:
    threshold: float = 0.5
    mode: str = "monthly"          # "monthly" or "hold"
    frost_overlay: bool = True
    frost_hold: int = 40           # trading days
    always_long: bool = False      # benchmark: long every decision month, no weather
    wait_months: int = 0           # skip this many decision months at the start of each season
                                   # ("Holding our horses": let the season's evidence build up first)

    def as_dict(self) -> dict:
        return asdict(self)


DEFAULT_STRATEGY = StrategyParams()
BENCHMARK = StrategyParams(always_long=True, frost_overlay=False)
MODES = ("monthly", "hold")


def first_trading_days(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """First trading day of every calendar month in idx."""
    s = pd.Series(idx, index=idx)
    return pd.DatetimeIndex(s.groupby([idx.year, idx.month]).first().values)


def make_signal(prices: pd.DataFrame, wsi_rel: pd.Series, frost_dates: pd.DatetimeIndex, spec: Commodity,
                params: StrategyParams = DEFAULT_STRATEGY) -> pd.DataFrame:
    """Desired direction at each day's close (+1 long, -1 short, 0 flat), with the reason.

    wsi_rel and frost_dates must already be dated by publication day (signals.py does this).
    """
    idx = prices.index
    # Carry the latest published WSI forward to each trading day, but only within its own
    # crop year, so one season's reading never leaks into the next.
    both = wsi_rel.reindex(idx.union(wsi_rel.index))
    wsi = both.groupby(crop_year(both.index, spec)).ffill().reindex(idx)
    signal = pd.Series(np.nan, index=idx)
    reason = pd.Series("", index=idx, dtype=object)
    held = {}  # crop year -> direction already taken (mode "hold")
    for d in first_trading_days(idx):
        cy = int(crop_year(pd.DatetimeIndex([d]), spec)[0])
        if d.month in spec.decision_months:
            v = wsi.get(d, np.nan)
            if params.always_long:
                signal[d], reason[d] = 1, "always long"
                continue
            if spec.decision_months.index(d.month) < params.wait_months:
                signal[d], reason[d] = 0, "waiting for the season to build"
                continue
            if np.isnan(v):
                signal[d], reason[d] = 0, "no signal yet"
                continue
            call = 1 if v > params.threshold else (-1 if v < -params.threshold else 0)
            if params.mode == "hold":
                if held.get(cy, 0) != 0:
                    call = held[cy]
                elif call != 0:
                    held[cy] = call
            signal[d] = call
            reason[d] = f"WSI {v:+.2f}"
        elif d.month == spec.exit_month:
            signal[d], reason[d] = 0, "harvest exit"
        elif d.month not in spec.decision_months:
            signal[d] = 0
    signal = signal.ffill().fillna(0)

    if params.frost_overlay and len(frost_dates):
        for fd in frost_dates:
            pos = idx.searchsorted(fd)
            if pos >= len(idx):
                continue
            window = idx[pos:pos + params.frost_hold]
            signal[window] = 1
            reason[idx[pos]] = f"frost alarm (published {fd:%d %b %Y})"
    out = pd.DataFrame({"signal": signal.astype(int), "reason": reason, "wsi_rel": wsi})
    return out


def run_backtest(prices: pd.DataFrame, signal: pd.DataFrame, spec: Commodity, capital: float = CAPITAL,
                 execution_lag: int = 1, target_vol: float = TARGET_VOL, max_leverage: float = MAX_LEVERAGE,
                 commission: float = COMMISSION_PER_SIDE, slippage_ticks: float = SLIPPAGE_TICKS,
                 roll_adjust: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Day-by-day futures P&L. Returns (daily, trades).

    daily: close, signal, position (direction held over the day), contracts, gross_pnl, costs,
           net_pnl, equity, crop_year.
    trades: one row per trade (open to close or flip) with entry/exit dates and prices,
            contracts, reason, gross and net P&L, holding days and an open flag.
    roll_adjust: zero the P&L on estimated contract-roll days (default). The continuous front-month
        series jumps by the calendar spread when it switches contracts; a real position that rolls
        does not earn that jump. Set False to see the raw continuous-series result.
    """
    idx = prices.index
    close = prices["close"].to_numpy(dtype=float)
    vol = (prices["ret"].rolling(VOL_WINDOW, min_periods=20).std() * np.sqrt(252)).to_numpy()
    sig = signal["signal"].reindex(idx).fillna(0).to_numpy(dtype=int)
    reasons = signal["reason"].reindex(idx).fillna("").to_numpy(dtype=object)
    target = np.r_[np.zeros(execution_lag, dtype=int), sig[:len(sig) - execution_lag]] if execution_lag else sig
    roll = np.zeros(len(idx), dtype=bool)
    if roll_adjust:
        roll = idx.isin(estimated_roll_days(idx, spec))

    cost_per_contract = commission + slippage_ticks * spec.tick * spec.dollars_per_point
    contracts = np.zeros(len(idx))
    gross = np.zeros(len(idx))
    costs = np.zeros(len(idx))
    trades = []
    cur, open_trade = 0, None
    for i in range(len(idx)):
        if i > 0 and not roll[i]:
            gross[i] = cur * (close[i] - close[i - 1]) * spec.dollars_per_point
        want = int(np.sign(target[i]))
        cur_dir = int(np.sign(cur))
        if want != cur_dir:
            # close the old trade
            if cur != 0:
                costs[i] += abs(cur) * cost_per_contract
                open_trade.update(exit_date=idx[i], exit_price=close[i], open=False)
                trades.append(open_trade)
                open_trade = None
                cur = 0
            # open the new one, sized on vol known at the signal day (i - lag)
            if want != 0:
                k = max(i - execution_lag, 0)
                v = vol[k] if np.isfinite(vol[k]) and vol[k] > 0 else 0.30
                notional = close[k] * spec.dollars_per_point
                n = target_vol * capital / (notional * v)
                n = min(n, max_leverage * capital / notional)
                n = max(1, int(round(n)))
                cur = want * n
                costs[i] += n * cost_per_contract
                signal_day = idx[k]
                open_trade = dict(entry_date=idx[i], signal_date=signal_day, direction=want, contracts=n,
                                  entry_price=close[i], reason=reasons[k] or "frost alarm",
                                  wsi_at_signal=float(signal["wsi_rel"].get(signal_day, np.nan)),
                                  exit_date=pd.NaT, exit_price=np.nan, open=True)
        contracts[i] = cur
    if open_trade is not None:
        open_trade.update(exit_date=idx[-1], exit_price=close[-1], open=True)
        trades.append(open_trade)

    daily = pd.DataFrame({"close": close, "signal": sig, "position": np.sign(contracts).astype(int),
                          "contracts": contracts, "gross_pnl": gross, "costs": costs}, index=idx)
    daily["net_pnl"] = daily["gross_pnl"] - daily["costs"]
    daily["equity"] = capital + daily["net_pnl"].cumsum()
    daily["crop_year"] = crop_year(idx, spec)
    return daily, _trade_table(trades, daily, spec, capital, cost_per_contract)


def _trade_table(trades: list[dict], daily: pd.DataFrame, spec: Commodity, capital: float,
                 per_fill: float) -> pd.DataFrame:
    cols = ["entry_date", "exit_date", "signal_date", "direction", "contracts", "entry_price", "exit_price",
            "reason", "wsi_at_signal", "gross_pnl", "costs", "net_pnl", "holding_days", "return_on_capital",
            "crop_year", "open"]
    if not trades:
        return pd.DataFrame(columns=cols)
    t = pd.DataFrame(trades)
    rows = []
    for _, tr in t.iterrows():
        # P&L accrues from the day after entry to the exit day; costs on both fill days.
        span = daily.loc[tr["entry_date"]:tr["exit_date"]]
        g = float(span["gross_pnl"].iloc[1:].sum())
        rows.append((g, len(span) - 1))
    t["gross_pnl"] = [r[0] for r in rows]
    t["holding_days"] = [r[1] for r in rows]
    t["costs"] = t["contracts"] * per_fill * np.where(t["open"], 1, 2)
    t["net_pnl"] = t["gross_pnl"] - t["costs"]
    t["return_on_capital"] = t["net_pnl"] / capital
    t["crop_year"] = crop_year(pd.DatetimeIndex(t["signal_date"]), spec)
    return t[cols]


def run_strategy(prices: pd.DataFrame, sig: dict, spec: Commodity, params: StrategyParams = DEFAULT_STRATEGY,
                 start: str | None = None, end: str | None = None, **backtest_kwargs) -> dict:
    """make_signal + run_backtest over [start, end], flat at the start of the window.

    sig is signals.compute_signals(...). Returns {"daily", "trades", "signal"}.
    """
    signal = make_signal(prices, sig["wsi_rel"], sig["frost"], spec, params)
    px = prices.loc[start:end]
    daily, trades = run_backtest(px, signal.loc[px.index], spec, **backtest_kwargs)
    return {"daily": daily, "trades": trades, "signal": signal.loc[px.index]}


def period_bounds(years: tuple[int, int], spec: Commodity) -> tuple[str, str]:
    """Calendar dates spanning crop years (first, last) for this commodity."""
    first, last = years
    start = pd.Timestamp(first - spec.harvest_lag, spec.season_start_month, 1)
    end = pd.Timestamp(last - spec.harvest_lag + 1, spec.season_start_month, 1) - pd.Timedelta(days=1)
    return str(start.date()), str(end.date())
