# Methodology

How the numbers in the dashboard and the README are produced, every correction made along the way,
and the effects that are measured and deliberately kept. The full specification of each rule is in
[CLAUDE.md](../CLAUDE.md); this file explains the choices and keeps the record.

## Method in brief

- **One question, fixed rules.** Does observed weather over the growing regions predict where the
  futures go next? The Weather Stress Index, the thresholds, the decision months, the frost alarm,
  the sizing and the costs were written down before the first backtest. The headline results use
  those rules; the research grid shows what tuning would have done.
- **No look-ahead.** Every anomaly is measured against earlier seasons only. Weather is dated by
  when it would have been published (three days late), a signal at day t's close is filled at day
  t+1's close, and position size uses volatility known on the signal day.
  `tests/test_signals.py::test_no_look_ahead` scrambles every weather value after a cut-off and
  checks that nothing published before it changes.
- **Train, then test once.** Crop years 2010–2019 for the headline backtest and for choosing among
  settings; 2020–2025 untouched until the end.
- **Against luck.** A placebo gives each season the weather of a different season from the same
  period, 500 times. If the real bot does no better than most of those, the weather is not what made the money.
- **Realistic costs.** $5 commission plus one tick of slippage per contract per side; a $1M account
  that never compounds; whole contracts only.
- **Validated data.** Every refresh checks the downloads and validates them against independent
  sources before anything is written ([DATA_VALIDATION.md](DATA_VALIDATION.md)).

## Corrections log

### 2026-12-17: Contract-roll jumps counted as profit or loss

**What was wrong.** The backtest ran on Yahoo's continuous front-month series. When that series
switches from an expiring contract to the next one it jumps by the calendar spread between them,
and the backtest booked that jump as if the position had earned it. A real position that rolls
does not.

**How it was found.** The data validation compared absolute daily moves on estimated roll days with
all other days: 1.34× larger for coffee and 2.87× larger for corn. Corn's curve is usually in steep
contango or backwardation around the September and December contracts, so its jumps are large.

**Fix.** `run_backtest(..., roll_adjust=True)` is now the default: P&L on each estimated roll day
(the first trading day after a contract's estimated last trading day) is set to zero. The event study
zeroes the same days in `abnormal_returns`. The raw result is kept as a sensitivity in Chapter III,
and the research grid, placebo and event study were re-run.

**Before → after** (default rules, sum of net P&L on $1M, Sharpe):

| | Raw P&L | Raw Sharpe | Adjusted P&L | Adjusted Sharpe |
|---|---|---|---|---|
| Coffee 2010–2019 | −$143.8k | −0.12 | −$114.3k | −0.09 |
| Coffee 2020–2025 | +$1.12M | 0.98 | +$966.1k | 0.85 |
| Corn 2010–2019 | +$280.9k | 0.34 | +$78.6k | 0.13 |
| Corn 2020–2025 | −$228.8k | −0.40 | +$58.4k | 0.15 |

The always-long benchmark moved too: coffee +$82k → +$197k (2010–2019) and +$501k → +$503k
(2020–2025); corn −$422k → −$444k and −$77k → +$154k. Corn was the most affected: without the
adjustment its sign flipped between the two periods purely because of roll jumps.

### 2026-12-17: Trade log costs ignored the cost settings

**What was wrong.** The daily P&L used the commission and slippage passed to `run_backtest`, but the
per-trade table recomputed costs from the default constants. Running the cost sensitivity (0×, 2×, 4×)
therefore showed default costs in the trade log.

**Fix.** `_trade_table` now receives the same per-fill cost as the daily P&L. A test checks that zero
costs give zero trade costs. No headline number changed (the summaries are computed from the daily P&L).

### 2026-12-17: Raw WSI drifted with the warming climate (found in the first version)

**What was wrong.** The first version traded the season WSI directly. Because each season is scored
against earlier seasons only, and the growing regions have warmed, recent seasons scored as
"stressed" more and more often, so the bot drifted towards being long every year.

**Fix.** The bot now trades the **relative WSI**: the season WSI scored against earlier seasons'
WSI on the same season day. A neutral season reads about zero whatever the trend.

### 2026-12-17: Exchange holidays treated as trading days (found in the first version)

**What was wrong.** Yahoo repeats the previous close with zero volume on some exchange holidays.
Those rows added flat "trading days" that diluted volatility and shifted the first trading day of some months.

**Fix.** `load_prices` drops rows with zero volume. The calendar check in the data validation counts
trading days per year.

## Known effects (measured, not bugs)

### Execution lag

The default fills one day after the signal. Filling at the signal close (lag 0) or two days late
changes the result more than costs do, and not in a consistent direction: for coffee, lag 0 did
*worse* than lag 1 in both periods (2010–2019 −$323.5k vs −$114.3k; 2020–2025 +$867.0k vs +$966.1k),
and lag 2 was worse again. With only one or two fills a month, a day's timing on a few large trades
dominates. The lag is kept at one day because that is what could really be traded, and the
sensitivity table in Chapter III shows all three.

### Costs barely matter

Doubling or quadrupling costs moves the coffee Sharpe by about 0.01–0.02. The bot trades a few
times a season, so the result is about direction, not execution.

### The market moves before the data

The event study shows coffee rising about 6–7% in the 20 trading days before a drought shock is
published, then roughly nothing (p ≈ 0.02 for the run-up). This is not a flaw in the backtest: it is
the main finding. Observed weather is public, and traders act on forecasts before it is observed.

### Frost is under-priced, but rare

Coffee kept rising for weeks after frost alarms (about +10% at 90 days, net of the real), but there
are only nine frost events since 2005, so the p-value is weak (about 0.2). The frost overlay is kept because it was
in the rules from the start, not because of this result.

### Patience does not help (chapter X)

Asking for a stronger reading or waiting for the season to build was tested as a fixed grid,
chosen on 2010–2019 only. On coffee the impatient default was already the best of 24 settings, so
the rules are unchanged. On corn the best patient setting (±1.0 from July) beat the default on
training, but scored worse on 2020–2025 (Sharpe 0.05 against 0.15, placebo p 0.80). The best cell
on the test period is shown on the page as the hindsight trap, never quoted as a result.

## Design choices

- **Five fixed grid points per crop.** Weighted by rough share of national output, chosen from
  public production statistics, never fitted to prices.
- **Relative, not absolute, stress.** Scoring against earlier seasons only keeps the signal honest
  but makes the first seasons noisy; the backtest starts in crop year 2010 so every season has at
  least eight years of history behind it.
- **Monthly decisions.** Agricultural weather moves slowly, and monthly decisions keep the trade
  count low, so costs are small and each trade can be explained.
- **Corn without changes.** Corn uses the same weights, thresholds and sizing. Only the calendar
  (critical, decision and exit months) follows the crop, and there is no frost alarm. Any tuning for
  corn would defeat the purpose of the test.
- **Options as a model.** Black-76 with realised vol × 1.10 and a 3% half-spread is a conservative
  stand-in for real option prices, which have no free history.
