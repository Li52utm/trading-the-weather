"""Options on futures: do calls and puts beat the futures bot? (A MODEL ESTIMATE.)

Free historical option prices on coffee and corn futures do not exist, so every option
here is priced with Black-76 from the futures price, using trailing realised volatility
x IV_MARKUP as the implied volatility, zero interest (option premium is small and rates
were near zero for much of the sample) and a bid/ask haircut. The page labels every
number as simulated; none of it is a historically executable price.

Structures, opened at each decision-month signal and held to the next decision date:
- "Long options": buy an at-the-money call (long signal) or put (short signal).
- "Vertical spread": the same option, minus one struck SPREAD_WIDTH further out of the money.
Premium budget: PREMIUM_BUDGET x capital per position, so the worst case per month is known
in advance (the point of using options).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm

from config import CAPITAL, COMMISSION_PER_SIDE, VOL_WINDOW, Commodity
from backtest import first_trading_days

IV_MARKUP = 1.10           # implied vol tends to sit above realised vol (a variance premium)
HALF_SPREAD = 0.03         # pay 3% above model to buy, receive 3% below to sell
PREMIUM_BUDGET = 0.02      # share of capital spent on premium per position
SPREAD_WIDTH = 0.10        # short leg 10% further out of the money
STRUCTURES = ("Long options", "Vertical spread")


# --------------------------------------------------------------------------- #
# Black-76
# --------------------------------------------------------------------------- #
def _d1d2(F: float, K: float, T: float, sigma: float) -> tuple[float, float]:
    d1 = (math.log(F / K) + 0.5 * sigma ** 2 * T) / (sigma * math.sqrt(T))
    return d1, d1 - sigma * math.sqrt(T)


def black76(F: float, K: float, T: float, sigma: float, call: bool = True, r: float = 0.0) -> float:
    """Price of a European option on a futures contract (per unit of the underlying)."""
    if T <= 0 or sigma <= 0:
        return max(F - K, 0.0) if call else max(K - F, 0.0)
    d1, d2 = _d1d2(F, K, T, sigma)
    disc = math.exp(-r * T)
    if call:
        return disc * (F * norm.cdf(d1) - K * norm.cdf(d2))
    return disc * (K * norm.cdf(-d2) - F * norm.cdf(-d1))


def greeks(F: float, K: float, T: float, sigma: float, call: bool = True, r: float = 0.0) -> dict:
    """Delta, gamma, vega (per 1.00 of vol) and theta (per year) under Black-76."""
    d1, d2 = _d1d2(F, K, T, sigma)
    disc = math.exp(-r * T)
    delta = disc * (norm.cdf(d1) if call else norm.cdf(d1) - 1)
    gamma = disc * norm.pdf(d1) / (F * sigma * math.sqrt(T))
    vega = disc * F * norm.pdf(d1) * math.sqrt(T)
    theta = -disc * F * norm.pdf(d1) * sigma / (2 * math.sqrt(T)) + r * black76(F, K, T, sigma, call, r)
    return {"delta": delta, "gamma": gamma, "vega": vega, "theta": theta}


def implied_vol(price: float, F: float, K: float, T: float, call: bool = True) -> float:
    """Volatility that reproduces price under Black-76 (NaN if price is outside no-arbitrage bounds)."""
    intrinsic = max(F - K, 0.0) if call else max(K - F, 0.0)
    if price <= intrinsic or price >= (F if call else K):
        return float("nan")
    return float(brentq(lambda s: black76(F, K, T, s, call) - price, 1e-4, 5.0))


def parity_gap(F: float, K: float, T: float, sigma: float, r: float = 0.0) -> float:
    """C - P - e^{-rT}(F - K): zero for European options on futures (a check on the pricer)."""
    return black76(F, K, T, sigma, True, r) - black76(F, K, T, sigma, False, r) - math.exp(-r * T) * (F - K)


# --------------------------------------------------------------------------- #
# Historical simulation
# --------------------------------------------------------------------------- #
def simulate(prices: pd.DataFrame, signal: pd.DataFrame, spec: Commodity, structure: str = "Long options",
             capital: float = CAPITAL, budget: float = PREMIUM_BUDGET, start: str | None = None,
             end: str | None = None) -> pd.DataFrame:
    """One row per month: the option position opened at that month's first trading day.

    The signal must be the one from backtest.make_signal (desired direction at the close);
    the option is bought at the NEXT day's close (same one-day execution lag as the futures).
    """
    if structure not in STRUCTURES:
        raise ValueError(f"structure must be one of {STRUCTURES}")
    px = prices.loc[start:end]
    vol = (prices["ret"].rolling(VOL_WINDOW, min_periods=20).std() * np.sqrt(252)).reindex(px.index)
    dates = first_trading_days(px.index)
    rows = []
    for a, b in zip(dates[:-1], dates[1:]):
        direction = int(signal["signal"].get(a, 0))
        i = px.index.get_loc(a)
        if direction == 0 or i + 1 >= len(px) or px.index[i + 1] >= b:
            rows.append({"date": a, "expiry": b, "direction": 0, "net_pnl": 0.0})
            continue
        buy_day = px.index[i + 1]
        F, F_T = float(px.at[buy_day, "close"]), float(px.at[b, "close"])
        T = (b - buy_day).days / 365.0
        iv = float(vol.get(a, np.nan)) * IV_MARKUP
        iv = iv if np.isfinite(iv) and iv > 0 else 0.30
        call = direction > 0
        K1 = F
        long_leg = black76(F, K1, T, iv, call)
        payoff = max(F_T - K1, 0.0) if call else max(K1 - F_T, 0.0)
        premium = long_leg * (1 + HALF_SPREAD)
        n_legs = 1
        K2 = float("nan")
        if structure == "Vertical spread":
            K2 = F * (1 + SPREAD_WIDTH) if call else F * (1 - SPREAD_WIDTH)
            premium -= black76(F, K2, T, iv, call) * (1 - HALF_SPREAD)
            payoff -= max(F_T - K2, 0.0) if call else max(K2 - F_T, 0.0)
            n_legs = 2
        premium_usd = premium * spec.dollars_per_point
        n = max(1, int(budget * capital / premium_usd)) if premium_usd > 0 else 0
        costs = n * n_legs * COMMISSION_PER_SIDE    # options expire or are cash-settled at b: one side
        pnl = n * (payoff - premium) * spec.dollars_per_point - costs
        rows.append({"date": a, "bought": buy_day, "expiry": b, "direction": direction, "strike": K1, "short_strike": K2,
                     "iv": iv, "contracts": n, "premium": premium_usd * n,
                     "payoff": payoff * spec.dollars_per_point * n, "costs": costs, "net_pnl": pnl})
    out = pd.DataFrame(rows)
    out["equity"] = capital + out["net_pnl"].cumsum()
    return out


def daily_equity(sim: pd.DataFrame, index: pd.DatetimeIndex, capital: float = CAPITAL) -> pd.Series:
    """Step equity curve: each month's option P&L lands on its expiry day."""
    pnl = sim.groupby("expiry")["net_pnl"].sum()
    return capital + pnl.reindex(index).fillna(0.0).cumsum()


def option_summary(sim: pd.DataFrame, capital: float = CAPITAL) -> dict:
    live = sim[sim["direction"] != 0]
    monthly = sim.set_index("date")["net_pnl"] / capital
    sd = monthly.std(ddof=1)
    eq = capital + sim["net_pnl"].cumsum()
    peak = eq.cummax().clip(lower=capital)
    return {"total_pnl": float(sim["net_pnl"].sum()), "positions": int(len(live)),
            "hit_rate": float((live["net_pnl"] > 0).mean()) if len(live) else float("nan"),
            "premium_paid": float(live["premium"].sum()) if len(live) else 0.0,
            "worst_month": float(sim["net_pnl"].min()), "best_month": float(sim["net_pnl"].max()),
            "sharpe": float(monthly.mean() / sd * np.sqrt(12)) if sd > 0 else float("nan"),
            "max_dd": float((eq - peak).min() / capital)}
