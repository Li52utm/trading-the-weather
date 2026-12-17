"""Project-wide constants: the one place every setting is written down.

Pages, scripts and tests import these instead of typing numbers in, so a change
here flows everywhere (and the README auto-block states the same values).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
DATA_DIR = ROOT / "data"          # download cache, git-ignored


@dataclass(frozen=True)
class Commodity:
    """Everything that differs between commodities. The trading RULES do not live here:
    the same rules (signals.py, backtest.py) run on every commodity unchanged."""

    key: str
    name: str
    ticker: str                    # Yahoo continuous front month
    exchange: str
    unit: str                      # price quote unit
    dollars_per_point: float       # $ per 1.0 move in the quoted price, per contract
    tick: float
    contract_text: str
    regions: dict                  # name -> lat, lon, weight (fixed in advance, not fitted)
    season_start_month: int        # first month of a crop year
    harvest_lag: int               # crop year = season year + harvest_lag
    critical_months: tuple         # months whose weather drives the crop
    decision_months: tuple         # first trading day of each: re-read the signal
    exit_month: int                # first trading day of this month: flat (harvest)
    frost_months: tuple = ()       # empty: no frost alarm
    delivery_months: tuple = (3, 5, 7, 9, 12)
    fx_series: str = ""            # FRED series used as a currency factor in the event study
    fx_label: str = ""
    usda_target: str = ""          # USDA column the weather should explain
    usda_label: str = ""
    story: str = ""


# The arabica belt: five NASA POWER grid points and their rough share of Brazil's arabica
# output (Minas Gerais about 70%, Espírito Santo about 15%, São Paulo about 10%).
COFFEE = Commodity(
    key="coffee", name="Arabica coffee", ticker="KC=F", exchange="ICE US", unit="US cents/lb",
    dollars_per_point=375.0, tick=0.05, contract_text="37,500 lb",
    regions={
        "Sul de Minas":    {"lat": -21.55, "lon": -45.43, "weight": 0.35},
        "Cerrado Mineiro": {"lat": -18.94, "lon": -46.99, "weight": 0.20},
        "Matas de Minas":  {"lat": -20.26, "lon": -42.03, "weight": 0.20},
        "Mogiana":         {"lat": -20.54, "lon": -47.40, "weight": 0.10},
        "Espírito Santo":  {"lat": -20.33, "lon": -41.13, "weight": 0.15},
    },
    season_start_month=9, harvest_lag=1,
    critical_months=(9, 10, 11, 12, 1, 2, 3),          # flowering and fruit fill
    decision_months=(10, 11, 12, 1, 2, 3, 4, 5, 6),
    exit_month=7, frost_months=(5, 6, 7, 8),
    fx_series="DEXBZUS", fx_label="Brazilian real",
    usda_target="arabica_production", usda_label="Brazil arabica output",
    story="Brazil grows about a third of the world's coffee. Arabica flowers in September to November and "
          "fills its cherries through March, so rain and heat then decide the size of the harvest in May to August.",
)

# The US Corn Belt: five grid points weighted by rough share of US corn output.
CORN = Commodity(
    key="corn", name="Corn", ticker="ZC=F", exchange="CBOT", unit="US cents/bushel",
    dollars_per_point=50.0, tick=0.25, contract_text="5,000 bushels",
    regions={
        "Iowa":      {"lat": 42.03, "lon": -93.62, "weight": 0.30},
        "Illinois":  {"lat": 40.11, "lon": -88.24, "weight": 0.25},
        "Nebraska":  {"lat": 40.92, "lon": -98.34, "weight": 0.20},
        "Minnesota": {"lat": 44.16, "lon": -94.00, "weight": 0.15},
        "Indiana":   {"lat": 40.42, "lon": -86.90, "weight": 0.10},
    },
    season_start_month=4, harvest_lag=0,
    critical_months=(6, 7, 8),                          # pollination and grain fill
    decision_months=(7, 8, 9),
    exit_month=10, frost_months=(),
    fx_series="DTWEXBGS", fx_label="US dollar index",
    usda_target="yield", usda_label="US corn yield",
    story="The US grows about a third of the world's corn. It is planted in April and May, pollinates in July "
          "and fills its grain in August, so a hot, dry July can cut the harvest in September and October.",
)

COMMODITIES = {c.key: c for c in (COFFEE, CORN)}

WEATHER_START = "2000-01-01"
PRICE_START = "2000-01-01"

# --------------------------------------------------------------------------- #
# Research periods, by crop year. Coffee: 1 Sep of Y-1 to 31 Aug of Y, so "crop 2014" is the
# harvest of mid-2014. Corn: 1 Apr of Y to 31 Mar of Y+1 (harvested in autumn of Y).
# --------------------------------------------------------------------------- #
CLIMATE_FIRST_CROP = 2001          # first crop year that may enter a climatology
TRAIN_YEARS = (2010, 2019)        # crop years: the headline backtest and the research sample
TEST_YEARS = (2020, 2025)         # crop years: untouched out-of-sample test
TRAIN_LABEL, TEST_LABEL = "2010–2019", "2020–2025"

# --------------------------------------------------------------------------- #
# Execution, costs and sizing (shared by every commodity)
# --------------------------------------------------------------------------- #
COMMISSION_PER_SIDE = 5.0              # $ per contract per side (exchange + broker)
SLIPPAGE_TICKS = 1                     # ticks per side
CAPITAL = 1_000_000.0                  # fixed, non-compounding capital
TARGET_VOL = 0.20                      # annualised volatility the sizing aims for
MAX_LEVERAGE = 3.0                     # notional / capital cap
VOL_WINDOW = 60                        # trading days of realised vol for sizing

STALE_DAYS = 10   # the dashboard warns when the snapshot is older than this
