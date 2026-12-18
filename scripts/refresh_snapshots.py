"""Refresh every committed snapshot and result file (the scheduled data pipeline).

Run from the project root:
    .venv\\Scripts\\python scripts\\refresh_snapshots.py      (Windows)
    .venv/bin/python scripts/refresh_snapshots.py           (macOS / Linux)
The GitHub Action .github/workflows/refresh-data.yml runs it each weekday at 22:30 UTC.

Steps:
    1. Download, into a fresh temporary folder so nothing stale is reused: NASA POWER
       weather for every growing region, Yahoo front-month futures (KC=F, ZC=F),
       the FRED currency factors and the IMF coffee price, Yahoo BRL=X, USDA PSD.
    2. Check every download (src/pipeline.py): not empty, not shorter than the committed
       snapshot, no impossible values, every region present. If ANY download or check
       fails, stop with an error and write nothing.
    3. Validate the downloads against independent sources (src/validation.py). Any FAIL
       stops the refresh here, again before anything is written.
    4. Copy the new snapshots into results/, write results/data_validation.json and
       docs/DATA_VALIDATION.md, re-run the research grid (src/research.py), the event
       study (src/events.py) and the patience grid (src/horses.py) on the new data, and regenerate the README auto-block.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import pandas as pd  # noqa: E402

import data  # noqa: E402
import pipeline  # noqa: E402
import validate_data  # noqa: E402
import validation  # noqa: E402
from config import COMMODITIES, RESULTS_DIR  # noqa: E402

YAHOO_FX = ("BRL=X", "fx_coffee_yahoo.csv")
IMF_SERIES = "PCOFFOTMUSDM"


def old(path: Path) -> pd.DataFrame | None:
    return pd.read_csv(path) if path.exists() else None


def download_all(tmp: Path) -> list[Path]:
    """Download everything into tmp, checking each file. Returns the files written."""
    written: list[Path] = []
    for key, spec in COMMODITIES.items():
        print(f"-- {spec.name}")
        w = data.download_weather(spec)
        pipeline.check_weather(w, old(data.snapshot_path("weather", key)), spec)
        written.append(tmp / data.snapshot_path("weather", key).name)
        w.to_csv(written[-1], index=False, compression="gzip")
        print(f"   weather to {w['date'].max():%Y-%m-%d}, {len(w):,} rows")

        p = data.download_prices(spec)
        pipeline.check_prices(p, old(data.snapshot_path("prices", key)), spec)
        written.append(tmp / data.snapshot_path("prices", key).name)
        p.to_csv(written[-1], index=False)
        print(f"   {spec.ticker} to {p['date'].max():%Y-%m-%d}")

        fx = data.download_fred(spec.fx_series)
        pipeline.check_series(fx, spec.fx_series, old(data.snapshot_path("fx", key)))
        written.append(tmp / data.snapshot_path("fx", key).name)
        fx.to_csv(written[-1], index=False)

        u = data.download_usda(spec)
        pipeline.check_usda(u, spec)
        written.append(tmp / data.snapshot_path("usda", key).name)
        u.to_csv(written[-1], index=False)

    imf = data.download_fred(IMF_SERIES)
    pipeline.check_series(imf, IMF_SERIES, old(data.snapshot_path("imf")))
    written.append(tmp / data.snapshot_path("imf").name)
    imf.to_csv(written[-1], index=False)

    yahoo = data.download_yahoo_close(YAHOO_FX[0]).rename("value").rename_axis("date").reset_index()
    pipeline.check_series(yahoo, YAHOO_FX[0])
    written.append(tmp / YAHOO_FX[1])
    yahoo.to_csv(written[-1], index=False)
    return written


def snapshot_from(tmp: Path) -> dict:
    snap = {k: {"prices": data.load_prices(k, data.snapshot_path("prices", k, tmp)),
                "weather": data.load_weather(k, data.snapshot_path("weather", k, tmp)),
                "usda": data.load_usda(k, data.snapshot_path("usda", k, tmp)),
                "fx": data.load_fx(k, data.snapshot_path("fx", k, tmp))} for k in COMMODITIES}
    snap["imf"] = data.load_imf(data.snapshot_path("imf", root=tmp))
    snap["yahoo_brl"] = pd.read_csv(tmp / YAHOO_FX[1], parse_dates=["date"]).set_index("date")["value"]
    return snap


def run(cmd: list[str]) -> None:
    print("$", " ".join(cmd))
    subprocess.run([sys.executable, *cmd], cwd=ROOT, check=True)


def main() -> None:
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        files = download_all(tmp)
        report = validate_data.run(snapshot_from(tmp), write=False)
        print(validation.summary_line(report), "overall:", report["overall"])
        if report["overall"] == validation.FAIL:
            sys.exit("Validation FAILED: nothing written. See the checks above.")
        for f in files:
            shutil.copy2(f, RESULTS_DIR / f.name)
        validation.write_report(report)
    run(["src/research.py"])
    run(["src/events.py"])
    run(["src/horses.py"])
    run(["scripts/update_readme.py"])
    print("Refresh complete.")


if __name__ == "__main__":
    main()
