# Trading the Weather

Does watching the weather over the farms give an edge in agricultural futures and options?
A weather-driven bot for Brazilian arabica coffee (ICE KC), the same bot unchanged on US corn
(CBOT ZC), an event study of when the market prices the weather in, and a Streamlit dashboard.
Built as a portfolio project for a sales and trading role, so results must be honest (no
look-ahead, realistic costs, rules fixed before the first backtest) and the code must be easy
to walk through in an interview.

## Layout

- `src/` – library code (config, data, signals, backtest, metrics, research, events, horses, harvest,
  options, trade_idea, validation, pipeline, readme_block, tearsheet, wording, ui)
- `app.py` + `chapters/` – Streamlit dashboard (router, the welcome page and one file per chapter)
- `scripts/` – `refresh_snapshots.py` (the data pipeline), `validate_data.py`, `update_readme.py`
- `results/` – committed data snapshots and research output (the dashboard and the tests read only these)
- `tests/` – pytest suite, offline (`tests/conftest.py` blocks every download)
- `docs/` – METHODOLOGY.md (with the corrections log), DATA_VALIDATION.md, screenshots
- `data/` – download cache (git-ignored, safe to delete)

## Calendar (`src/data.py`, `src/config.py`)

- **Crop year.** Coffee: September Y-1 to August Y is crop year Y (`season_start_month=9`,
  `harvest_lag=1`). Corn: April Y to March Y+1 is crop year Y (`season_start_month=4`, `harvest_lag=0`).
- **Season day.** Days since the season began, 0..364 (day 366 of a leap season shares slot 364).
- **Train / test.** Crop years 2010–2019 (headline backtest and the research sample) and 2020–2025
  (untouched out-of-sample test). `backtest.period_bounds` turns crop years into calendar dates.
- **Contract rolls.** `last_trading_days` estimates each contract's last trading day (KC: eight
  business days before the last business day of the delivery month; ZC: the business day before the
  15th; holidays ignored). `estimated_roll_days` = the first trading day after each of them.

## Signal (`src/signals.py`)

Weather per region from NASA POWER (daily, ~50 km grid): rain, Tmax, Tmin, root-zone soil wetness.
Five fixed grid points per commodity, weighted by rough share of national output (not fitted).

1. **Features** per region, backward-looking only: 90-day rain sum, 30-day mean root-zone soil
   wetness, count of days with Tmax above 32°C in the last 60 days.
2. **Anomalies against earlier seasons only** (`prior_season_z`). For crop year Y the climatology
   pools crop years 2001..Y-1 (at least 5 of them) and ±7 season days around each day. z is clipped to ±4.
3. **Daily stress** = 0.40·(−z_rain) + 0.35·(−z_soil) + 0.25·z_heat per region, then the
   production-weighted mean (a day counts only when every region has data). Above zero = worse than usual.
4. **Season WSI** = running mean of daily stress over the critical months (coffee Sep–Mar, corn
   Jun–Aug), within each crop year, **published 3 days after the weather day** and masked so it
   can never cross into the next season.
5. **Relative WSI** = the season WSI as a z-score against earlier seasons' WSI on the same season day
   (at least 4 earlier seasons), clipped to ±3. This removes the slow warming drift in the raw WSI.
6. **Frost alarms** (coffee only, May–Aug): the first day of a cold spell (a new spell needs a gap of
   more than 20 days) on which any grid point's Tmin is below 4.5°C, published 3 days later.

`compute_signals(weather, spec)` returns `stress` (weather-dated), `wsi`, `wsi_rel` and `frost`
(publication-dated).

## Strategy and backtest (`src/backtest.py`)

- **Decisions** on the first trading day of each decision month (coffee Oct–Jun, corn Jul–Sep):
  relative WSI above +0.5 → long, below −0.5 → short, otherwise flat. The WSI is carried forward
  only within its own crop year. Mode `monthly` re-decides every month; `hold` keeps the first
  non-flat call of the season.
- **Harvest exit:** flat from the first trading day of the exit month (coffee July, corn October).
- **Frost overlay:** long for 40 trading days from the first trading day on or after the alarm's
  publication date, overriding the WSI.
- **Execution:** signal at the close of day t, filled at the close of day t+1 (`execution_lag=1`).
- **Sizing:** contracts = 20% target vol × $1M / (notional × 60-day realised vol on the signal day),
  capped at 3× notional leverage, at least 1, fixed for the life of the trade. Fixed capital, no compounding.
- **Costs:** $5 commission plus 1 tick of slippage per contract per side, on every fill.
- **Roll adjustment (default on):** P&L on estimated roll days is set to zero, because the
  continuous front-month series jumps by the calendar spread when it switches contracts.
- **Benchmark:** long every decision month (no weather), frost overlay off.

## Research (`src/research.py`)

- Fixed grid, written before any result: 4 weightings (balanced 0.40/0.35/0.25, rain only, soil only,
  heat heavy 0.25/0.25/0.50) × 4 thresholds (0.25, 0.5, 0.75, 1.0) × 2 modes × frost on/off. 64 settings for
  coffee, 32 for corn (no frost).
- Selection: best **training** Sharpe among settings with at least 4 training trades; ties to the
  lowest combo id. The test column is never read by `select`.
- Spearman rank correlation of train vs test Sharpe; neighbours one threshold step away.
- **Placebo:** 500 runs that give each season the relative WSI (by season day) and frost alarms of
  another season from the same period. p = (count of placebo Sharpes ≥ real + 1) / (runs + 1).
- Sensitivity of the default rules to costs (0×, 1×, 2×, 4×), execution lag (0, 1, 2) and roll adjustment.

## Holding our horses (`src/horses.py`), chapter X

- Two patience dials on top of the default rules: WSI threshold (0.5, 0.75, 1.0, 1.25, 1.5, 2.0) ×
  months skipped at the start of the season (`StrategyParams.wait_months`, 0–3 for coffee, 0–2 for
  corn so at least one decision month is left). 24 settings for coffee, 18 for corn. Fixed in advance.
- Selection: best **training** Sharpe with at least 3 training trades (patient settings trade less);
  ties go to the less patient setting. The test column is never read by `select`.
- Placebo (300 shuffled-season runs) on the chosen setting for both periods.
- Results: `results/horses_{coffee,corn}_grid.csv` and `_selected.json`, rebuilt by the refresh.

## Event study (`src/events.py`)

- Abnormal return = futures log return − β × currency return (coffee: BRL per USD, corn: broad
  dollar index), β from the previous 250 days only. Roll days are zeroed.
- Events from 2005: drought/heat shocks (daily stress crossing above +1.5 in the critical months,
  45-day cooldown), benign spells (below −1.5) and frosts. Day 0 = first trading day on or after publication.
- CARs over the 20 days before day 0, and 1, 5, 30 and 90 days after, and to the harvest exit.
  p-values against 300 draws of equally many random dates in the same months.
- Price discovery: per season and decision month, correlation of the WSI with the move so far and the move still to come.

## Options (`src/options.py`), a model estimate

Black-76, implied vol = 60-day realised vol × 1.10, 3% half-spread against the buyer, $5 commission per
leg. Each month with a non-flat signal buys at-the-money options expiring at the next month's first
trading day (calls if long, puts if short), spending 2% of capital on premium, or a 10%-wide vertical
spread. There is no free history of coffee option prices, so this is a simulation and is labelled so.

## Trade idea (`src/trade_idea.py`)

Current state from the latest close; conviction High (|WSI| ≥ 1), Medium (≥ threshold), Low.
Analogues: earlier seasons with a relative WSI within ±0.5 on the same season day (widened in 0.25
steps up to ±1.0 until 3 are found). Stop = 1.5 σ of the move to harvest. Recommend only when
conviction is High and the analogues moved the right way on average; Watch for High/Medium otherwise;
Avoid for Low; No trade when flat or out of season.

## Corrections log

Every correction is recorded in [docs/METHODOLOGY.md](docs/METHODOLOGY.md) with the date, what was
wrong, why, the fix and before/after numbers. Do not change a rule without adding an entry there.

## Known limitations

- **Six test seasons.** The 2020–2025 result rests on six crop years, two of them with extreme
  weather (the July 2021 frost and the 2023–24 droughts). A good placebo p-value over six seasons is a lead, not proof.
- **Weather, not forecasts.** The bot reads observed weather published three days late. Traders
  read forecasts, satellite imagery and field reports, which is why droughts are usually priced in
  before the bot can see them. An archive of past forecasts would be the next step.
- **Grid-cell temperatures.** NASA POWER cells are about 50 km wide, so a 4.5°C cell minimum stands in for
  frost on exposed slopes; it will miss some local frosts and flag some cold nights that did no damage.
- **Continuous futures.** Yahoo's front-month series is not a tradable contract. Roll days are
  estimated (holidays ignored) and their P&L is zeroed; the raw result is shown as a sensitivity.
- **Options are simulated.** No free history of coffee or corn option prices exists, so option
  results use Black-76 with an assumed volatility mark-up and spread.
- **USDA is a final estimate.** Harvest numbers are revised long after each season, so they are
  used only to check that the WSI measures something real, never as a trading input.
- **CONAB not used.** Brazil's crop agency moved its data to a site the build environment could
  not reach; USDA's Brazil numbers stand in.
- **Corn has few trades.** Three decision months a year give 6 trades in 2010–2019 and 3 in
  2020–2025, too few to judge corn on its own.

## Data

| Series | Source | File |
|---|---|---|
| Daily weather, 5 grid points per crop | NASA POWER (AG community, daily point API) | `results/weather_{coffee,corn}.csv.gz` |
| Front-month futures KC=F, ZC=F | Yahoo Finance | `results/prices_{coffee,corn}.csv` |
| BRL per USD (DEXBZUS), broad dollar index (DTWEXBGS) | FRED | `results/fx_{coffee,corn}.csv` |
| IMF other mild arabicas price (PCOFFOTMUSDM) | FRED | `results/imf_coffee.csv` |
| BRL=X (validation only) | Yahoo Finance | `results/fx_coffee_yahoo.csv` |
| Production, yield, stocks | USDA FAS PSD | `results/usda_{coffee,corn}.csv` |

## Data pipeline

`scripts/refresh_snapshots.py` (run by `.github/workflows/refresh-data.yml` at 22:30 UTC on weekdays):
download everything into a temporary folder → `src/pipeline.py` checks (not empty, not shorter than
the committed snapshot, no impossible values, every region present) → `src/validation.py` (any FAIL
stops the refresh before anything is written) → copy into `results/` → re-run `src/research.py`
and `src/events.py` → `scripts/update_readme.py` → offline tests → commit.

## Data validation (`src/validation.py`)

Coffee futures against the IMF physical price (monthly returns), the trading calendar, every daily
move above 8% (and whether it reversed the next day), roll-day moves, weather physics (rain ≥ 0,
Tmin ≤ mean ≤ Tmax, soil in 0..1, no gaps), known historical weather events (July 2021 frost,
2014 Brazil drought, 2012 US drought), FRED vs Yahoo for the real, and USDA internal consistency.
Report: `docs/DATA_VALIDATION.md`.

## Run the dashboard

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt     # Windows
.venv\Scripts\streamlit run app.py
```

The welcome page opens first; its circular button leads to At a glance (the summary page), then the ten chapters. Pages read only
`results/`. Every chapter opens with its question and an answer generated by `src/wording.py` from
the current data, so a sentence can never disagree with its number.

## Environment

Python 3.13, versions pinned in `requirements.txt`. Tests: `python -m pytest` (offline).

## Code style

Small pure functions in `src/`, no strategy logic in `chapters/` or `ui.py`, every parameter a named
constant at the top of its module, every verdict sentence in `wording.py`.
