"""Is there a trade today? A desk note from the last close (default rules).

Every rule is a constant here and tested in tests/test_trade_idea.py:
- Conviction: |WSI| >= HIGH_CONVICTION is High; >= the strategy threshold is Medium; else Low.
- Analogues: earlier seasons whose WSI on the same season day was within ANALOGUE_BAND of
  today's; what the futures did from that day to the harvest exit, in our trade's direction.
- Recommendation: "Recommend" only if conviction is High AND the analogues made money on
  average in our direction; "Watch" if conviction is Medium, or High with analogues against;
  "No trade" when the rules are flat; otherwise "Avoid".
- Risk/reward: target = the analogues' average favourable move; stop = STOP_SIGMAS x the
  futures' volatility over the days left to harvest.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from backtest import DEFAULT_STRATEGY, first_trading_days, run_strategy
from config import CAPITAL, MAX_LEVERAGE, TARGET_VOL, VOL_WINDOW, Commodity
from data import crop_year, season_day

HIGH_CONVICTION = 1.0
ANALOGUE_BAND = 0.5
MIN_ANALOGUES = 3             # widen the band in steps of BAND_STEP (up to MAX_BAND) to find this many
BAND_STEP = 0.25
MAX_BAND = 1.0
STOP_SIGMAS = 1.5
MARGIN_SHARE = 0.10           # rough initial margin as a share of notional (an estimate)
SCENARIOS = (-0.20, -0.10, -0.05, 0.0, 0.05, 0.10, 0.20)


def current_state(prices: pd.DataFrame, sig: dict, spec: Commodity, weather_through: pd.Timestamp) -> dict:
    res = run_strategy(prices, sig, spec, DEFAULT_STRATEGY)
    daily, signal = res["daily"], res["signal"]
    last = prices.index[-1]
    cy = int(crop_year(pd.DatetimeIndex([last]), spec)[0])
    w = sig["wsi_rel"].dropna()
    w = w[(w.index <= last) & (crop_year(w.index, spec) == cy)]
    wsi = float(w.iloc[-1]) if len(w) else float("nan")
    direction = int(signal["signal"].iloc[-1])
    vol = float(prices["ret"].iloc[-VOL_WINDOW:].std() * np.sqrt(252))
    exit_day = pd.Timestamp(cy, spec.exit_month, 1)
    future_months = [pd.Timestamp(y, m, 1) for y in (last.year, last.year + 1) for m in spec.decision_months]
    next_decision = min([d for d in future_months if d > last], default=pd.NaT)  # month of the next decision
    return {"as_of": last, "weather_through": weather_through, "crop_year": cy, "wsi": wsi,
            "direction": direction, "position_contracts": float(daily["contracts"].iloc[-1]),
            "price": float(prices["close"].iloc[-1]), "vol": vol, "next_decision": next_decision,
            "harvest_exit": exit_day, "in_season": bool(last < exit_day and np.isfinite(wsi)),
            "last_reason": next((r for r in signal["reason"].iloc[::-1] if r), "")}


def conviction(wsi: float, threshold: float = DEFAULT_STRATEGY.threshold) -> str:
    if not np.isfinite(wsi):
        return "Low"
    if abs(wsi) >= HIGH_CONVICTION:
        return "High"
    return "Medium" if abs(wsi) >= threshold else "Low"


def analogues(prices: pd.DataFrame, sig: dict, spec: Commodity, state: dict) -> pd.DataFrame:
    """Earlier seasons with a similar WSI on the same season day (band widened until at least
    MIN_ANALOGUES are found, up to MAX_BAND). attrs["band"] records the band used."""
    band = ANALOGUE_BAND
    found = _analogues(prices, sig, spec, state, band)
    while len(found) < MIN_ANALOGUES and band < MAX_BAND:
        band += BAND_STEP
        found = _analogues(prices, sig, spec, state, band)
    found.attrs["band"] = band
    return found


def _analogues(prices: pd.DataFrame, sig: dict, spec: Commodity, state: dict, band: float) -> pd.DataFrame:
    w = sig["wsi_rel"].dropna()
    today_day = int(season_day(pd.DatetimeIndex([state["as_of"]]), spec.season_start_month)[0])
    close = prices["close"]
    rows = []
    for cy in sorted(set(crop_year(w.index, spec))):
        if cy >= state["crop_year"]:
            continue
        ws = w[crop_year(w.index, spec) == cy]
        days = season_day(ws.index, spec.season_start_month)
        on_day = ws[days <= today_day]
        if on_day.empty:
            continue
        val = float(on_day.iloc[-1])
        if abs(val - state["wsi"]) > band:
            continue
        d = on_day.index[-1]
        exit_day = pd.Timestamp(cy, spec.exit_month, 1)
        p0 = close.loc[d:].iloc[0] if len(close.loc[d:]) else np.nan
        p1 = close.loc[exit_day:].iloc[0] if len(close.loc[exit_day:]) else np.nan
        rows.append({"crop_year": cy, "wsi_then": val, "move_to_harvest": float(p1 / p0 - 1)})
    return pd.DataFrame(rows, columns=["crop_year", "wsi_then", "move_to_harvest"])


def contracts_for(state: dict, spec: Commodity, capital: float = CAPITAL) -> int:
    notional = state["price"] * spec.dollars_per_point
    n = TARGET_VOL * capital / (notional * max(state["vol"], 1e-6))
    return max(1, int(round(min(n, MAX_LEVERAGE * capital / notional))))


def risk_reward(state: dict, ana: pd.DataFrame, spec: Commodity, n: int) -> dict:
    direction = state["direction"] or (1 if state["wsi"] > 0 else -1)
    days_left = max(int(np.busday_count(state["as_of"].date(), state["harvest_exit"].date())), 1)
    sigma_move = state["vol"] * np.sqrt(days_left / 252)
    favourable = ana["move_to_harvest"] * direction if len(ana) else pd.Series(dtype=float)
    target = float(favourable.mean()) if len(favourable) else float("nan")
    per_point = n * spec.dollars_per_point * state["price"]
    stop = -STOP_SIGMAS * sigma_move
    return {"direction": direction, "days_left": days_left, "target_move": target, "stop_move": stop,
            "target_pnl": target * per_point if np.isfinite(target) else float("nan"),
            "stop_pnl": stop * per_point, "win_rate": float((favourable > 0).mean()) if len(favourable) else float("nan"),
            "ratio": abs(target / stop) if np.isfinite(target) and stop != 0 else float("nan"),
            "n_analogues": int(len(ana))}


def recommendation(state: dict, rr: dict) -> str:
    if state["direction"] == 0 or not state["in_season"]:
        return "No trade"
    conv = conviction(state["wsi"])
    agrees = np.isfinite(rr["target_move"]) and rr["target_move"] > 0
    if conv == "High" and agrees:
        return "Recommend"
    if conv in ("High", "Medium"):
        return "Watch"
    return "Avoid"


def scenario_grid(state: dict, spec: Commodity, n: int) -> pd.DataFrame:
    direction = state["direction"] or (1 if state["wsi"] > 0 else -1)
    rows = [{"futures move": m, "price": state["price"] * (1 + m),
             "P&L": direction * n * spec.dollars_per_point * state["price"] * m} for m in SCENARIOS]
    return pd.DataFrame(rows)


def ticket(state: dict, spec: Commodity, n: int) -> dict:
    notional = n * state["price"] * spec.dollars_per_point
    return {"side": {1: "Buy", -1: "Sell", 0: "Flat"}[state["direction"]], "contracts": n,
            "notional": notional, "margin_estimate": notional * MARGIN_SHARE,
            "leverage": notional / CAPITAL, "dollars_per_point": n * spec.dollars_per_point}
