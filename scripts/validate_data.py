"""Run the data validation on the committed snapshots and write the report.

    .venv\\Scripts\\python scripts\\validate_data.py      (Windows)
    .venv/bin/python scripts/validate_data.py           (macOS / Linux)

Writes results/data_validation.json and docs/DATA_VALIDATION.md. Exit code 1 if any check FAILs.
refresh_snapshots.py calls run() on the FRESH downloads before writing anything.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

import data  # noqa: E402
import validation  # noqa: E402
from config import COMMODITIES, RESULTS_DIR  # noqa: E402

YAHOO_BRL = RESULTS_DIR / "fx_coffee_yahoo.csv"


def committed_snapshot() -> dict:
    snap = {k: {"prices": data.load_prices(k), "weather": data.load_weather(k), "usda": data.load_usda(k),
                "fx": data.load_fx(k)} for k in COMMODITIES}
    snap["imf"] = data.load_imf()
    snap["yahoo_brl"] = (pd.read_csv(YAHOO_BRL, parse_dates=["date"]).set_index("date")["value"]
                         if YAHOO_BRL.exists() else None)
    return snap


def run(snap: dict, write: bool = True) -> dict:
    report = validation.run_checks(snap)
    if write:
        validation.write_report(report)
    return report


if __name__ == "__main__":
    rep = run(committed_snapshot())
    print(validation.summary_line(rep), "overall:", rep["overall"])
    sys.exit(1 if rep["overall"] == validation.FAIL else 0)
