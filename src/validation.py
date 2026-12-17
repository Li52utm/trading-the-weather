"""Data validation: checks against independent references, PASS / WARN / FAIL.

PASS  the data agrees with the reference.
WARN  a documented difference with no material effect on the results.
FAIL  the data is wrong: the scheduled refresh stops before writing anything.

Every check is a pure function on DataFrames (tests/test_validation.py feeds them
hand-built examples). Thresholds are constants here, so they are written once.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from config import COMMODITIES, ROOT, RESULTS_DIR, Commodity
from data import estimated_roll_days

PASS, WARN, FAIL = "PASS", "WARN", "FAIL"
ORDER = {PASS: 0, WARN: 1, FAIL: 2}

SECOND_SOURCE_MIN_CORR = 0.80      # monthly returns, futures vs IMF physical price
BIG_MOVE = 0.08                    # daily log move worth a look
REVERSAL_SHARE = 0.75              # a move undone by >= 75% the next day is "suspect"
MIN_DAYS_PER_YEAR, MAX_DAYS_PER_YEAR = 235, 256
MAX_GAP_BDAYS = 5
FX_MIN_CORR = 0.95                 # 20-day returns, FRED vs Yahoo
USDA_TOLERANCE = 0.02
VALIDATION_PATH = RESULTS_DIR / "data_validation.json"
DOC_PATH = ROOT / "docs" / "DATA_VALIDATION.md"

# Weather that history says MUST show up in the data (spot checks).
SPOT_CHECKS = {
    "coffee": [
        {"what": "July 2021 frost in the arabica belt", "start": "2021-07-18", "end": "2021-07-23",
         "test": "frost"},
        {"what": "Jan-Feb 2014 drought in Sul de Minas", "start": "2014-01-01", "end": "2014-02-28",
         "test": "dry", "region": "Sul de Minas"},
    ],
    "corn": [
        {"what": "June-July 2012 Corn Belt drought (Iowa)", "start": "2012-06-01", "end": "2012-07-31",
         "test": "dry", "region": "Iowa"},
        {"what": "July 2012 heat (Illinois)", "start": "2012-07-01", "end": "2012-07-31",
         "test": "hot", "region": "Illinois"},
    ],
}
FROST_SPOT_C = 4.5


def result(name: str, status: str, summary: str, details: pd.DataFrame | None = None, method: str = "") -> dict:
    return {"name": name, "status": status, "summary": summary, "method": method,
            "details": [] if details is None else details.to_dict(orient="records")}


# --------------------------------------------------------------------------- #
# Prices
# --------------------------------------------------------------------------- #
def check_second_source(prices: pd.DataFrame, imf: pd.Series) -> dict:
    """Coffee futures vs the IMF 'other mild arabicas' physical price, monthly."""
    fut = prices["close"].resample("MS").mean()
    df = pd.concat([fut.rename("futures"), imf.rename("imf")], axis=1).dropna()
    if len(df) < 24:
        return result("Second price source (IMF)", WARN, "Too few overlapping months to compare.")
    r = np.log(df).diff().dropna()
    corr = float(r["futures"].corr(r["imf"]))
    ratio = (df["imf"] / df["futures"])
    status = PASS if corr >= SECOND_SOURCE_MIN_CORR else FAIL
    worst = r.assign(gap=(r["futures"] - r["imf"]).abs()).nlargest(5, "gap").reset_index()
    worst["date"] = worst["date"].dt.strftime("%Y-%m")
    return result("Second price source (IMF)", status,
                  f"{len(df)} months from {df.index[0]:%Y-%m}: monthly returns of the futures and the IMF physical "
                  f"price correlate at {corr:.3f}; the physical price sits at a median {ratio.median():.2f}x the "
                  f"futures (a quality premium, not an error).",
                  worst.round(4), "Monthly average futures close vs FRED PCOFFOTMUSDM; returns compared, not levels.")


def check_calendar(prices: pd.DataFrame) -> dict:
    idx = prices.index
    weekend = int((idx.dayofweek >= 5).sum())
    per_year = pd.Series(1, index=idx).groupby(idx.year).sum()
    full = per_year.iloc[1:-1]   # first and last years are partial
    bad_years = full[(full < MIN_DAYS_PER_YEAR) | (full > MAX_DAYS_PER_YEAR)]
    gaps = pd.Series(np.busday_count(idx[:-1].values.astype("datetime64[D]"), idx[1:].values.astype("datetime64[D]")),
                     index=idx[1:])
    long_gaps = gaps[gaps > MAX_GAP_BDAYS]
    status = FAIL if weekend else (WARN if len(bad_years) or len(long_gaps) else PASS)
    detail = pd.DataFrame({"year": full.index, "trading_days": full.values})
    return result("Trading calendar", status,
                  f"{weekend} weekend dates; {len(bad_years)} full years outside {MIN_DAYS_PER_YEAR}-{MAX_DAYS_PER_YEAR} "
                  f"trading days; {len(long_gaps)} gaps longer than {MAX_GAP_BDAYS} business days.",
                  detail, "Days with a traded volume; exchange holidays make 250-253 a normal year.")


def check_big_moves(prices: pd.DataFrame, spec: Commodity) -> dict:
    r = prices["ret"].dropna()
    rolls = set(estimated_roll_days(prices.index, spec))
    big = r[r.abs() > BIG_MOVE]
    rows = []
    for d, v in big.items():
        i = r.index.get_loc(d)
        nxt = float(r.iloc[i + 1]) if i + 1 < len(r) else 0.0
        reversed_ = np.sign(nxt) == -np.sign(v) and abs(nxt) >= REVERSAL_SHARE * abs(v)
        rows.append({"date": d.strftime("%Y-%m-%d"), "move": round(float(v), 4), "next_day": round(nxt, 4),
                     "roll_day": d in rolls, "suspect": bool(reversed_)})
    t = pd.DataFrame(rows)
    n_sus = int(t["suspect"].sum()) if len(t) else 0
    status = WARN if n_sus else PASS
    return result(f"Daily moves above {BIG_MOVE:.0%}", status,
                  f"{len(t)} moves above {BIG_MOVE:.0%}: {n_sus} reversed by at least {REVERSAL_SHARE:.0%} the next "
                  f"day (suspect), {int(t['roll_day'].sum()) if len(t) else 0} on an estimated roll day.",
                  t, "A move that is undone the next day is more likely a bad print than news.")


def check_roll_days(prices: pd.DataFrame, spec: Commodity) -> dict:
    r = prices["ret"].dropna().abs()
    rolls = estimated_roll_days(prices.index, spec)
    on = r[r.index.isin(rolls)]
    off = r[~r.index.isin(rolls)]
    ratio = float(on.mean() / off.mean())
    return result("Contract roll days", WARN,
                  f"{len(on)} estimated roll days: average absolute move {on.mean():.2%} vs {off.mean():.2%} on other "
                  f"days ({ratio:.2f}x). The continuous series includes the calendar spread on roll days, so the "
                  f"backtest and the event study set returns on those days to zero (raw results: Chapter III, sensitivity).",
                  None, "Roll day = first trading day after each contract's estimated last trading day.")


# --------------------------------------------------------------------------- #
# Weather
# --------------------------------------------------------------------------- #
def check_weather_physics(weather: pd.DataFrame, spec: Commodity) -> dict:
    w = weather
    problems = {
        "negative rain": int((w["rain_mm"] < 0).sum()),
        "Tmin above Tmax": int((w["t2m_min"] > w["t2m_max"] + 1e-9).sum()),
        "mean outside min..max": int(((w["t2m"] < w["t2m_min"] - 0.05) | (w["t2m"] > w["t2m_max"] + 0.05)).sum()),
        "soil wetness outside 0..1": int(((w["gwetroot"] < 0) | (w["gwetroot"] > 1)).sum()),
        "missing values": int(w[["rain_mm", "t2m", "t2m_max", "t2m_min", "gwetroot"]].isna().sum().sum()),
    }
    regions = set(w["region"].unique())
    missing_regions = sorted(set(spec.regions) - regions)
    gaps = 0
    for _, g in w.groupby("region"):
        d = g["date"].sort_values()
        gaps += int((d.diff().dt.days > 1).sum())
    problems["calendar gaps"] = gaps
    bad = {k_: v for k_, v in problems.items() if v}
    status = FAIL if bad or missing_regions else PASS
    detail = pd.DataFrame([{"check": k_, "rows": v} for k_, v in problems.items()])
    return result("Weather: physical ranges and completeness", status,
                  (f"{len(w):,} region-days for {len(regions)} regions: " +
                   ("every value in range and no gaps." if status == PASS else f"problems {bad}; missing {missing_regions}.")),
                  detail, "Rain >= 0, Tmin <= mean <= Tmax, soil wetness in 0..1, one row per region per day.")


def check_spot_events(weather: pd.DataFrame, spec: Commodity) -> dict:
    rows = []
    for c in SPOT_CHECKS.get(spec.key, []):
        w = weather
        if "region" in c:
            w = w[w["region"] == c["region"]]
        win = w[(w["date"] >= c["start"]) & (w["date"] <= c["end"])]
        if c["test"] == "frost":
            val = float(win["t2m_min"].min())
            ok = val < FROST_SPOT_C
            note = f"lowest grid Tmin {val:.1f}C (needs < {FROST_SPOT_C}C)"
        else:
            # compare with the same calendar window in every other year
            md = (pd.Timestamp(c["start"]).strftime("%m-%d"), pd.Timestamp(c["end"]).strftime("%m-%d"))
            ww = w.assign(md=w["date"].dt.strftime("%m-%d"), yr=w["date"].dt.year)
            ww = ww[(ww["md"] >= md[0]) & (ww["md"] <= md[1])]
            if c["test"] == "dry":
                per = ww.groupby("yr")["rain_mm"].sum()
                val = float(per[pd.Timestamp(c["start"]).year])
                rank = float((per < val).mean())
                ok = rank <= 0.25
                note = f"rain {val:.0f} mm, drier than {1 - rank:.0%} of years"
            else:
                per = ww.groupby("yr")["t2m_max"].mean()
                val = float(per[pd.Timestamp(c["start"]).year])
                rank = float((per < val).mean())
                ok = rank >= 0.75
                note = f"mean Tmax {val:.1f}C, hotter than {rank:.0%} of years"
        rows.append({"event": c["what"], "found": bool(ok), "evidence": note})
    t = pd.DataFrame(rows)
    status = PASS if len(t) and t["found"].all() else FAIL
    return result("Weather: known historical events", status,
                  f"{int(t['found'].sum())} of {len(t)} well-documented weather events show up in the data.", t,
                  "A dry spell must rank in the driest quarter of years, a hot one in the hottest quarter.")


# --------------------------------------------------------------------------- #
# Currency and USDA
# --------------------------------------------------------------------------- #
def check_fx(fred: pd.Series, yahoo: pd.Series | None) -> dict:
    if yahoo is None or yahoo.empty:
        return result("Brazilian real: FRED vs Yahoo", WARN, "No Yahoo series available to compare.")
    df = pd.concat([fred.rename("fred"), yahoo.rename("yahoo")], axis=1).dropna()
    r20 = np.log(df).diff(20).dropna()
    corr = float(r20["fred"].corr(r20["yahoo"]))
    gap = float((df["yahoo"] / df["fred"] - 1).abs().median())
    status = PASS if corr >= FX_MIN_CORR else FAIL
    return result("Brazilian real: FRED vs Yahoo", status,
                  f"{len(df)} common days: 20-day returns correlate at {corr:.3f}; median level gap {gap:.2%} "
                  f"(FRED is the noon New York rate, Yahoo a later quote).", None,
                  "FRED DEXBZUS vs Yahoo BRL=X; 20-day returns so the quote-time offset does not dominate.")


def check_usda(usda: pd.DataFrame, spec: Commodity) -> dict:
    if spec.key == "coffee":
        implied = usda["arabica_production"] + usda["robusta_production"]
        actual = usda["production"]
        what = "arabica + robusta = total production"
    else:
        implied = usda["area_harvested"] * usda["yield"]
        actual = usda["production"]
        what = "area harvested x yield = production"
    err = (implied / actual - 1).abs().dropna()
    bad = err[err > USDA_TOLERANCE]
    status = PASS if bad.empty else WARN
    return result(f"USDA {spec.name.lower()} balance sheet", status,
                  f"{len(err)} crop years: {what} within {USDA_TOLERANCE:.0%} in {len(err) - len(bad)} of them "
                  f"(largest gap {err.max():.2%}).", None, "Internal consistency of the USDA FAS PSD table.")


# --------------------------------------------------------------------------- #
# Run everything
# --------------------------------------------------------------------------- #
def overall(results: list[dict]) -> str:
    return max((r["status"] for r in results), key=lambda s: ORDER[s]) if results else PASS


def summary_line(report: dict | None) -> str:
    if not report:
        return "Data checks: not run yet."
    counts = {s: sum(r["status"] == s for c in report["commodities"].values() for r in c) for s in (PASS, WARN, FAIL)}
    as_of = pd.Timestamp(report["as_of"])
    fail = f", {counts[FAIL]} failed" if counts[FAIL] else ""
    return (f"Data checks: {counts[PASS]} passed, {counts[WARN]} warnings{fail}, as of "
            f"{as_of.day} {as_of:%B %Y}.")


def run_checks(snap: dict) -> dict:
    """snap: {key: {"prices", "weather", "usda", "fx"}, "imf": Series, "yahoo_brl": Series or None}."""
    out = {}
    for key, spec in COMMODITIES.items():
        s = snap[key]
        checks = [check_calendar(s["prices"]), check_big_moves(s["prices"], spec), check_roll_days(s["prices"], spec),
                  check_weather_physics(s["weather"], spec), check_spot_events(s["weather"], spec),
                  check_usda(s["usda"], spec)]
        if key == "coffee":
            checks.insert(0, check_second_source(s["prices"], snap["imf"]))
            checks.append(check_fx(s["fx"], snap.get("yahoo_brl")))
        out[key] = checks
    as_of = max(snap[k]["prices"].index[-1] for k in COMMODITIES)
    return {"as_of": str(as_of.date()), "run_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "overall": overall([r for c in out.values() for r in c]), "commodities": out}


def write_report(report: dict, json_path: Path = VALIDATION_PATH, doc_path: Path = DOC_PATH) -> None:
    json_path.write_text(json.dumps(report, indent=2, default=str))
    lines = ["# Data validation", "",
             f"Generated by `scripts/validate_data.py` from the data as of **{report['as_of']}** (run {report['run_at']}). "
             f"Overall: **{report['overall']}**. {summary_line(report)}", "",
             "PASS: the data agrees with the reference. WARN: a documented difference with no material effect on the "
             "results. FAIL: the data is wrong, and the scheduled refresh stops before writing anything.", ""]
    for key, checks in report["commodities"].items():
        lines += [f"## {COMMODITIES[key].name}", "", "| Check | Status | Result |", "|---|---|---|"]
        lines += [f"| {c['name']} | {c['status']} | {c['summary']} |" for c in checks]
        lines.append("")
        for c in checks:
            lines += [f"### {c['name']}: {c['status']}", "", c["summary"], ""]
            if c["method"]:
                lines += [f"Method: {c['method']}", ""]
            if c["details"]:
                d = pd.DataFrame(c["details"]).head(40)
                lines += ["| " + " | ".join(map(str, d.columns)) + " |", "|" + "---|" * len(d.columns)]
                lines += ["| " + " | ".join(map(str, row)) + " |" for row in d.itertuples(index=False)]
                lines.append("")
    doc_path.parent.mkdir(parents=True, exist_ok=True)
    doc_path.write_text("\n".join(lines), encoding="utf-8")


def load_report(path: Path = VALIDATION_PATH) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None
