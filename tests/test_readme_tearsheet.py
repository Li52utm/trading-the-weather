"""The README auto-block (pure functions) and the PDF tear sheet."""

import pandas as pd
import pytest

import backtest as bt
from config import COFFEE, CAPITAL
from metrics import season_table, summarise
from readme_block import END, START, render_block, replace_auto_block
from tearsheet import build_tearsheet


def test_replace_auto_block_keeps_everything_outside():
    text = f"# Title\n\nintro\n{START}\nold\n{END}\n\n## After\nkept\n"
    out = replace_auto_block(text, "new block")
    assert out == f"# Title\n\nintro\n{START}\nnew block\n{END}\n\n## After\nkept\n"


@pytest.mark.parametrize("bad", ["no markers", f"{END}\nx\n{START}", f"{START}{START}{END}"])
def test_replace_auto_block_rejects_bad_markers(bad):
    with pytest.raises(ValueError):
        replace_auto_block(bad, "x")


def _facts(coffee_train=-100_000.0, corn_train=50_000.0, corn_test=60_000.0):
    def per(pnl):
        return {"pnl": pnl, "sharpe": 0.1 if pnl > 0 else -0.1, "n_trades": 10, "win_rate": 0.5, "max_dd": -0.3}

    def commodity(train, test, name):
        return {"name": name, "train": per(train), "test": per(test), "train_bench": per(20_000.0),
                "test_bench": per(30_000.0), "placebo_train": 0.6, "placebo_test": 0.02, "n_settings": 64,
                "n_positive": 50, "rank_corr": -0.06, "chosen_train_sharpe": 0.1, "chosen_test_sharpe": 0.3,
                "harvest_corr": -0.13, "harvest_n": 17,
                "events": [{"kind": "Drought/heat shock", "horizon": "pre 20 days", "mean_car": 0.066,
                            "p_value": 0.02, "n_events": 13},
                           {"kind": "Frost", "horizon": "90 days", "mean_car": 0.11, "p_value": 0.17,
                            "n_events": 9}]}

    return {"as_of": pd.Timestamp("2026-12-17"), "weather_to": pd.Timestamp("2026-12-14"), "n_tests": 123,
            "coffee": commodity(coffee_train, 900_000.0, "Arabica coffee"),
            "corn": commodity(corn_train, corn_test, "Corn")}


def test_render_block_numbers_and_signs():
    text = render_block(_facts())
    assert "17 December 2026" in text and "**123**" in text
    assert "coffee weather bot lost money" in text and "lost $100.0k" in text
    assert "+6.6%" in text and "+11.0%" in text
    assert "Small and consistent" in text and "loose for coffee" in text


def test_render_block_flips_with_the_data():
    text = render_block(_facts(coffee_train=100_000.0, corn_test=-60_000.0))
    assert "coffee weather bot made money" in text
    assert "The two periods disagree" in text


def test_readme_has_one_auto_block():
    from config import ROOT
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert text.count(START) == 1 and text.count(END) == 1


def test_tearsheet_is_a_pdf(coffee_prices, coffee_signals):
    start, end = bt.period_bounds((2010, 2019), COFFEE)
    res = bt.run_strategy(coffee_prices, coffee_signals, COFFEE, bt.DEFAULT_STRATEGY, start, end)
    s = summarise(res["daily"], res["trades"], CAPITAL)
    pdf = build_tearsheet("Weather bot", "2010–2019", s, res["daily"], season_table(res["daily"], res["trades"]),
                          {"Threshold": 0.5, "Costs": "1x"}, coffee_prices.index[-1], CAPITAL)
    assert bytes(pdf[:5]) == b"%PDF-" and len(pdf) > 5_000
