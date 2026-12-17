"""Performance and risk statistics (pure functions on the backtest output).

Returns are measured on FIXED capital (non-compounding): a day's return is its net P&L
divided by the starting capital, so a $50k day counts the same in 2011 and in 2024.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

TRADING_DAYS = 252


def daily_returns(daily: pd.DataFrame, capital: float) -> pd.Series:
    return daily["net_pnl"] / capital


def sharpe(r: pd.Series) -> float:
    """Annualised Sharpe ratio of daily returns (no risk-free rate: futures are margined)."""
    r = r.dropna()
    sd = r.std(ddof=1)
    return float(r.mean() / sd * np.sqrt(TRADING_DAYS)) if sd > 0 else float("nan")


def max_drawdown(equity: pd.Series, capital: float) -> tuple[float, float]:
    """(largest fall from a peak in $, as a share of starting capital). Starting capital is the first peak."""
    peak = equity.cummax().clip(lower=capital)
    dd = equity - peak
    return float(dd.min()), float(dd.min() / capital)


def returns_summary(daily: pd.DataFrame, capital: float) -> dict:
    r = daily_returns(daily, capital)
    years = len(daily) / TRADING_DAYS
    dd_usd, dd_pct = max_drawdown(daily["equity"], capital)
    total = float(daily["net_pnl"].sum())
    ann = total / capital / years if years > 0 else float("nan")
    return {
        "total_pnl": total,
        "total_return": total / capital,
        "annual_return": ann,
        "annual_vol": float(r.std(ddof=1) * np.sqrt(TRADING_DAYS)),
        "sharpe": sharpe(r),
        "max_dd_usd": dd_usd,
        "max_dd": dd_pct,
        "calmar": ann / abs(dd_pct) if dd_pct < 0 else float("nan"),
        "time_in_market": float((daily["position"] != 0).mean()),
        "total_costs": float(daily["costs"].sum()),
        "gross_pnl": float(daily["gross_pnl"].sum()),
        "years": years,
        "start": daily.index[0],
        "end": daily.index[-1],
    }


def trade_summary(trades: pd.DataFrame) -> dict:
    closed = trades[~trades["open"].astype(bool)] if len(trades) else trades
    n = len(closed)
    if n == 0:
        return {"n_trades": 0, "win_rate": float("nan"), "avg_win": float("nan"), "avg_loss": float("nan"),
                "profit_factor": float("nan"), "avg_holding_days": float("nan"), "best": float("nan"),
                "worst": float("nan"), "n_long": 0, "n_short": 0}
    wins = closed[closed["net_pnl"] > 0]["net_pnl"]
    losses = closed[closed["net_pnl"] <= 0]["net_pnl"]
    return {
        "n_trades": n,
        "win_rate": len(wins) / n,
        "avg_win": float(wins.mean()) if len(wins) else float("nan"),
        "avg_loss": float(losses.mean()) if len(losses) else float("nan"),
        "profit_factor": float(wins.sum() / -losses.sum()) if losses.sum() < 0 else float("inf"),
        "avg_holding_days": float(closed["holding_days"].mean()),
        "best": float(closed["net_pnl"].max()),
        "worst": float(closed["net_pnl"].min()),
        "n_long": int((closed["direction"] > 0).sum()),
        "n_short": int((closed["direction"] < 0).sum()),
    }


def summarise(daily: pd.DataFrame, trades: pd.DataFrame, capital: float) -> dict:
    return {"returns": returns_summary(daily, capital), "trades": trade_summary(trades)}


def season_table(daily: pd.DataFrame, trades: pd.DataFrame) -> pd.DataFrame:
    """One row per crop year: net P&L, the side taken, days in the market and the futures move."""
    g = daily.groupby("crop_year")
    out = pd.DataFrame({
        "net_pnl": g["net_pnl"].sum(),
        "days_long": g["position"].apply(lambda s: int((s > 0).sum())),
        "days_short": g["position"].apply(lambda s: int((s < 0).sum())),
        "futures_move": g["close"].apply(lambda s: s.iloc[-1] / s.iloc[0] - 1),
    })
    out["side"] = np.select([(out.days_long > 0) & (out.days_short > 0), out.days_long > 0, out.days_short > 0],
                            ["Both", "Long", "Short"], "Flat")
    return out


def monthly_returns(daily: pd.DataFrame, capital: float) -> pd.DataFrame:
    """Year x month table of returns on capital."""
    m = (daily["net_pnl"] / capital).groupby([daily.index.year, daily.index.month]).sum().unstack()
    m.index.name, m.columns.name = "year", "month"
    return m


def rolling_sharpe(daily: pd.DataFrame, capital: float, window: int = TRADING_DAYS) -> pd.Series:
    r = daily_returns(daily, capital)
    return r.rolling(window).mean() / r.rolling(window).std() * np.sqrt(TRADING_DAYS)


def var_es(r: pd.Series, level: float = 0.95) -> tuple[float, float]:
    """Historical one-day value at risk and expected shortfall (as positive losses)."""
    r = r.dropna()
    if r.empty:
        return float("nan"), float("nan")
    q = r.quantile(1 - level)
    return float(-q), float(-r[r <= q].mean())


def var_table(daily: pd.DataFrame, capital: float) -> pd.DataFrame:
    """VaR / ES at 95% and 99%, over every day and over in-market days only."""
    r = daily_returns(daily, capital)
    rows = []
    for label, sample in (("Every day", r), ("Days in the market", r[daily["position"] != 0])):
        for level in (0.95, 0.99):
            v, e = var_es(sample, level)
            rows.append({"sample": label, "level": f"{level:.0%}", "VaR": v * capital, "ES": e * capital,
                         "days": len(sample)})
    return pd.DataFrame(rows)


def factor_regression(strategy: pd.Series, factors: pd.DataFrame, lags: int = 5) -> pd.DataFrame:
    """OLS of daily strategy returns on factor returns, Newey-West (HAC) standard errors.

    Answers: is the bot just a disguised long-coffee (or currency) bet?
    """
    df = pd.concat([strategy.rename("y"), factors], axis=1, sort=True).dropna()
    if len(df) < 30:
        return pd.DataFrame()
    x = sm.add_constant(df.drop(columns="y"))
    fit = sm.OLS(df["y"], x).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    out = pd.DataFrame({"coef": fit.params, "t": fit.tvalues, "p": fit.pvalues})
    out.loc["const", "coef"] *= TRADING_DAYS   # annualised alpha
    out.attrs["r2"] = float(fit.rsquared)
    out.attrs["n"] = int(fit.nobs)
    return out.rename(index={"const": "alpha (annual)"})


def compound(start: float, annual_return: float, years: float) -> float:
    return start * (1 + annual_return) ** years


def required_return(start: float, goal: float, years: float) -> float:
    """Annual compounded return that turns start into goal in years."""
    return (goal / start) ** (1 / years) - 1
