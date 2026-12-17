"""Data: committed snapshots for the dashboard, downloads for the refresh only.

The dashboard and the tests read ONLY the snapshots in results/ (load_* functions).
The download_* functions are called by scripts/refresh_snapshots.py and nothing else,
so a page load never touches the network.

Snapshots, per commodity key (coffee, corn)
- weather_<key>.csv.gz    daily NASA POWER weather per growing region
- prices_<key>.csv        front-month futures from Yahoo (KC=F, ZC=F)
- usda_<key>.csv          USDA FAS PSD balance sheet by crop year
- fx_<key>.csv            the currency factor used in the event study (FRED)
Shared
- imf_coffee.csv          IMF "other mild arabicas" monthly price (FRED): second price source
"""

from __future__ import annotations

import io
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from config import CLIMATE_FIRST_CROP, COMMODITIES, PRICE_START, RESULTS_DIR, STALE_DAYS, WEATHER_START, Commodity

POWER_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"
POWER_PARAMS = "PRECTOTCORR,T2M,T2M_MAX,T2M_MIN,GWETROOT,GWETTOP"
POWER_MISSING = -999.0
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"
USDA_URLS = {
    "coffee": "https://apps.fas.usda.gov/psdonline/downloads/psd_coffee_csv.zip",
    "corn": "https://apps.fas.usda.gov/psdonline/downloads/psd_grains_pulses_csv.zip",
}
WEATHER_COLUMNS = ["date", "region", "rain_mm", "t2m", "t2m_max", "t2m_min", "gwetroot", "gwettop"]
PRICE_COLUMNS = ["date", "open", "high", "low", "close", "volume"]


def snapshot_path(kind: str, key: str = "coffee", root: Path = RESULTS_DIR) -> Path:
    names = {"weather": f"weather_{key}.csv.gz", "prices": f"prices_{key}.csv", "usda": f"usda_{key}.csv",
             "fx": f"fx_{key}.csv", "imf": "imf_coffee.csv"}
    return root / names[kind]


# --------------------------------------------------------------------------- #
# Calendar helpers
# --------------------------------------------------------------------------- #
def season_year(dates, start_month: int) -> np.ndarray:
    """Calendar year in which each date's season began."""
    d = pd.DatetimeIndex(dates)
    return np.where(d.month >= start_month, d.year, d.year - 1)


def crop_year(dates, spec: Commodity = COMMODITIES["coffee"]) -> np.ndarray:
    """The harvest year each date belongs to (coffee: Sep Y-1..Aug Y -> Y; corn: Apr Y..Mar Y+1 -> Y)."""
    return season_year(dates, spec.season_start_month) + spec.harvest_lag


def season_start(dates, start_month: int) -> pd.DatetimeIndex:
    years = season_year(dates, start_month)
    return pd.DatetimeIndex(pd.to_datetime(pd.DataFrame({"year": years, "month": start_month, "day": 1})))


def season_day(dates, start_month: int) -> np.ndarray:
    """Days since the season began (0 .. 364; the 366th day of a leap season shares slot 364)."""
    d = pd.DatetimeIndex(dates)
    return np.minimum((d - season_start(d, start_month)).days.values, 364)


def last_trading_days(spec: Commodity, start, end) -> pd.DatetimeIndex:
    """Approximate last trading day of each contract between start and end.

    KC (ICE): eight business days before the last business day of the delivery month.
    ZC (CBOT): the business day before the 15th of the delivery month.
    Exchange holidays are ignored, so a date can be a day or so off.
    """
    bday = pd.offsets.BDay()
    out = []
    for year in range(pd.Timestamp(start).year, pd.Timestamp(end).year + 1):
        for month in spec.delivery_months:
            if spec.key == "corn":
                out.append(pd.Timestamp(year, month, 15) - bday)
            else:
                out.append(pd.Timestamp(year, month, 1) + pd.offsets.BMonthEnd(0) - 8 * bday)
    days = pd.DatetimeIndex(out)
    return days[(days >= pd.Timestamp(start)) & (days <= pd.Timestamp(end))]


def estimated_roll_days(trading_days: pd.DatetimeIndex, spec: Commodity) -> pd.DatetimeIndex:
    """First trading day after each contract's last trading day: by then a continuous
    front-month series must have switched contracts, so that day's return can include the
    calendar spread rather than a real price move."""
    ltd = last_trading_days(spec, trading_days[0], trading_days[-1])
    pos = trading_days.searchsorted(ltd, side="right")
    pos = pos[pos < len(trading_days)]
    return trading_days[np.unique(pos)]


def is_stale(last: pd.Timestamp, today: pd.Timestamp, max_days: int = STALE_DAYS) -> bool:
    """True when the last data point is more than max_days calendar days old."""
    return (pd.Timestamp(today).normalize() - pd.Timestamp(last).normalize()).days > max_days


# --------------------------------------------------------------------------- #
# Snapshot reads (the dashboard and the tests use only these)
# --------------------------------------------------------------------------- #
def load_weather(key: str = "coffee", path: Path | None = None) -> pd.DataFrame:
    """Daily weather per region: date, region, rain_mm, t2m, t2m_max, t2m_min, gwetroot, gwettop."""
    df = pd.read_csv(path or snapshot_path("weather", key), parse_dates=["date"])
    return df[WEATHER_COLUMNS].sort_values(["region", "date"]).reset_index(drop=True)


def load_prices(key: str = "coffee", path: Path | None = None) -> pd.DataFrame:
    """Front-month futures indexed by date: open, high, low, close, volume, ret (log return)."""
    c = pd.read_csv(path or snapshot_path("prices", key), parse_dates=["date"]).set_index("date").sort_index()
    # Yahoo repeats the last price with zero volume on some exchange holidays: not a trading day.
    c = c[(c["volume"] > 0) & (c["close"] > 0)].copy()
    c["ret"] = np.log(c["close"]).diff()
    c.attrs["snapshot_date"] = c.index[-1]
    return c


def load_fx(key: str = "coffee", path: Path | None = None) -> pd.Series:
    """The currency factor (BRL per USD for coffee, broad dollar index for corn)."""
    s = pd.read_csv(path or snapshot_path("fx", key), parse_dates=["date"]).set_index("date")["value"]
    return s.dropna().sort_index()


def load_usda(key: str = "coffee", path: Path | None = None) -> pd.DataFrame:
    """USDA balance sheet by crop year."""
    return pd.read_csv(path or snapshot_path("usda", key)).set_index("crop_year").sort_index()


def load_imf(path: Path | None = None) -> pd.Series:
    """IMF 'other mild arabicas' monthly price, US cents/lb: a second source for coffee."""
    s = pd.read_csv(path or snapshot_path("imf"), parse_dates=["date"]).set_index("date")["value"]
    return s.dropna().sort_index()


def snapshot_date(key: str = "coffee") -> pd.Timestamp:
    """The as-of date: the last futures close in the snapshot."""
    return load_prices(key).attrs["snapshot_date"]


def weather_through(key: str = "coffee") -> pd.Timestamp:
    """Last day with weather for every region."""
    w = load_weather(key)
    return w.dropna(subset=["rain_mm"]).groupby("region")["date"].max().min()


# --------------------------------------------------------------------------- #
# Downloads (scripts/refresh_snapshots.py only)
# --------------------------------------------------------------------------- #
def _get(url: str, params: dict | None = None, timeout: int = 180, tries: int = 4) -> requests.Response:
    """GET with a few polite retries (NASA POWER sometimes answers 429 or 503)."""
    last: Exception | None = None
    for attempt in range(tries):
        try:
            r = requests.get(url, params=params, timeout=timeout)
            if r.ok:
                return r
            last = RuntimeError(f"{url} answered HTTP {r.status_code}")
        except requests.RequestException as exc:  # network blip: retry
            last = exc
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"download failed: {url}") from last


def download_weather(spec: Commodity, end: pd.Timestamp | None = None) -> pd.DataFrame:
    end = end or pd.Timestamp.today().normalize()
    frames = []
    for name, r in spec.regions.items():
        q = dict(parameters=POWER_PARAMS, community="AG", latitude=r["lat"], longitude=r["lon"],
                 start=pd.Timestamp(WEATHER_START).strftime("%Y%m%d"), end=end.strftime("%Y%m%d"), format="JSON")
        p = _get(POWER_URL, q).json()["properties"]["parameter"]
        df = pd.DataFrame(p)
        df.index = pd.to_datetime(df.index, format="%Y%m%d")
        df = df.astype(float).replace(POWER_MISSING, np.nan)
        # NASA publishes with a lag of a few days: drop the not-yet-published tail.
        df = df.loc[: df.dropna(how="any").index.max()]
        df.columns = [c.lower() for c in df.columns]
        df = df.rename(columns={"prectotcorr": "rain_mm"}).rename_axis("date").reset_index()
        df["region"] = name
        frames.append(df)
    return pd.concat(frames)[WEATHER_COLUMNS]


def download_prices(spec: Commodity) -> pd.DataFrame:
    import yfinance as yf

    d = yf.download(spec.ticker, start=PRICE_START, progress=False, auto_adjust=False)
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = [c[0] for c in d.columns]
    d.columns = [c.lower().replace(" ", "_") for c in d.columns]
    return d.rename_axis("date").reset_index()[PRICE_COLUMNS]


def download_yahoo_close(ticker: str) -> pd.Series:
    """One Yahoo close series (validation only, e.g. BRL=X)."""
    import yfinance as yf

    d = yf.download(ticker, start=PRICE_START, progress=False, auto_adjust=False)
    close = d["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    return close.rename(ticker).dropna()


def download_fred(series: str) -> pd.DataFrame:
    df = pd.read_csv(io.StringIO(_get(FRED_URL, {"id": series}, timeout=60).text))
    df.columns = ["date", "value"]
    df["date"] = pd.to_datetime(df["date"])
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    return df.dropna()


def download_usda(spec: Commodity) -> pd.DataFrame:
    raw = _get(USDA_URLS[spec.key], timeout=180).content
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        d = pd.read_csv(z.open(z.namelist()[0]), dtype=str)
    if spec.key == "coffee":
        rows = d[d["Country_Name"] == "Brazil"]
        keep = ["Arabica Production", "Robusta Production", "Production", "Ending Stocks", "Exports"]
    else:
        rows = d[(d["Country_Name"] == "United States") & (d["Commodity_Description"] == "Corn")]
        keep = ["Production", "Yield", "Area Harvested", "Ending Stocks", "Exports"]
    b = rows[rows["Attribute_Description"].isin(keep)].copy()
    b["Value"] = b["Value"].astype(float)
    b["Market_Year"] = b["Market_Year"].astype(int)
    w = b.pivot_table(index="Market_Year", columns="Attribute_Description", values="Value").reset_index()
    w.columns = [c.lower().replace(" ", "_") for c in w.columns]
    w = w.rename(columns={"market_year": "crop_year"})
    return w[w["crop_year"] >= CLIMATE_FIRST_CROP - 5]
