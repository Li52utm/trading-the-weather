"""Router for "Trading the Weather": a case study in ten parts.

Run with:  .venv\\Scripts\\streamlit run app.py   (Windows)
           .venv/bin/streamlit run app.py          (macOS / Linux)

This file only sets up the page and the navigation. The landing page (the story hook and
the circular button) is the default; each chapter lives in chapters/. Titles and numerals
come from ui.CHAPTERS so they are written once.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import hashlib  # noqa: E402
import importlib  # noqa: E402

import streamlit as st  # noqa: E402

# Streamlit re-runs the pages after a `git pull` (Streamlit Cloud redeploys this way) but keeps
# already-imported src/ modules in memory, so a page could call a newer function than the
# module it gets. Reload src/ whenever its code changes. Order: dependencies first.
SRC_MODULES = ("config", "data", "signals", "backtest", "metrics", "research", "events", "harvest", "options",
               "trade_idea", "validation", "pipeline", "wording", "horses", "readme_block", "tearsheet", "ui")


def _src_hash() -> str:
    h = hashlib.sha1()
    for p in sorted((ROOT / "src").glob("*.py")):
        h.update(p.read_bytes())
    return h.hexdigest()


def _reload_if_changed() -> None:
    current = _src_hash()
    previous = getattr(sys, "_ttw_src_hash", None)   # survives reruns: sys lives for the whole process
    sys._ttw_src_hash = current
    if previous == current or (previous is None and "ui" not in sys.modules):
        return   # unchanged, or a fresh process that has imported nothing yet
    for name in SRC_MODULES:
        if name in sys.modules:
            importlib.reload(sys.modules[name])
    st.cache_data.clear()


_reload_if_changed()

import ui  # noqa: E402

PAGE_FILES = {
    "story": "chapters/1_story.py",
    "weather": "chapters/2_weather.py",
    "backtest": "chapters/3_backtest.py",
    "research": "chapters/4_research.py",
    "catch": "chapters/5_catch.py",
    "options": "chapters/6_options.py",
    "corn": "chapters/7_corn.py",
    "trade_idea": "chapters/8_trade_idea.py",
    "million": "chapters/9_million.py",
    "horses": "chapters/10_horses.py",
}

st.set_page_config(page_title="Trading the Weather", page_icon="☕", layout="wide")

pages = [st.Page("chapters/0_welcome.py", title="Welcome", url_path="welcome", default=True),
         st.Page("chapters/00_summary.py", title="At a glance", url_path="summary"),
         st.Page("chapters/01_winning.py", title="The Winning Years", url_path="winning-years")] + [
    st.Page(PAGE_FILES[key], title=f"{c['numeral']}. {c['title']}", url_path=key.replace("_", "-"))
    for key, c in ui.CHAPTERS.items()
]
st.navigation(pages).run()
