"""Regenerate the README's auto-block (key findings, as-of date, test count).

Run from the project root (refresh_snapshots.py calls it after every refresh):
    .venv\\Scripts\\python scripts\\update_readme.py      (Windows)
    .venv/bin/python scripts/update_readme.py           (macOS / Linux)

Every number comes from the committed snapshots and results files, computed with
the same src/ functions the dashboard uses. Only the text between
<!-- AUTO:START --> and <!-- AUTO:END --> in README.md is rewritten.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from readme_block import collect_facts, render_block, replace_auto_block  # noqa: E402

README = ROOT / "README.md"


def count_tests() -> int:
    """Number of tests pytest collects (collection is offline)."""
    out = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider"],
                         cwd=ROOT, capture_output=True, text=True, check=True).stdout
    match = re.search(r"(\d+) tests? collected", out)
    if not match:
        raise RuntimeError(f"could not read the test count from pytest:\n{out[-500:]}")
    return int(match.group(1))


def main() -> None:
    facts = collect_facts(count_tests())
    text = README.read_text(encoding="utf-8")
    README.write_text(replace_auto_block(text, render_block(facts)), encoding="utf-8")
    print(f"README auto-block updated: data as of {facts['as_of'].date()}, {facts['n_tests']} tests")


if __name__ == "__main__":
    main()
