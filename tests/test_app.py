"""Every dashboard page runs end to end on the committed snapshots, through the real router."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
PAGES = sorted(p.name for p in (ROOT / "chapters").glob("*.py"))


def test_every_chapter_is_listed():
    assert len(PAGES) == 13            # welcome, "At a glance", "The Winning Years" and ten chapters


@pytest.mark.parametrize("page", PAGES)
def test_page_runs_without_errors(page):
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300)
    at.run()
    assert not at.exception, at.exception
    if page != "0_welcome.py":
        at.switch_page(f"chapters/{page}")
        at.run()
        assert not at.exception, f"{page}: {at.exception}"
    assert len(at.markdown) + len(at.get("html")) > 0
