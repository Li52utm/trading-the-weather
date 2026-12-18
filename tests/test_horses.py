"""Chapter X, Holding Our Horses: the patience grid is fixed, chosen on training data only, and committed."""

import json

import pandas as pd
import pytest

import horses
from config import COFFEE, CORN


def test_grid_dimensions_are_fixed_in_advance():
    assert list(horses.waits(COFFEE)) == [0, 1, 2, 3]
    assert list(horses.waits(CORN)) == [0, 1, 2]           # corn has three decision months: keep one
    assert horses.THRESHOLDS[0] == 0.5                       # the default threshold is in the grid
    assert horses.first_month_label(COFFEE, 0) == pd.Timestamp(2000, COFFEE.decision_months[0], 1).strftime("%b")


def test_params_only_change_the_two_dials():
    p = horses.params(COFFEE, 1.25, 2)
    assert (p.threshold, p.wait_months, p.frost_overlay) == (1.25, 2, True)
    assert horses.params(CORN, 0.5, 0).frost_overlay is False


def toy_grid(test_sharpes):
    return pd.DataFrame({"threshold": [0.5, 1.0, 1.5], "wait_months": [0, 1, 2],
                         "train_sharpe": [0.1, 0.4, 0.9], "train_trades": [10, 6, 2],
                         "test_sharpe": test_sharpes, "is_default": [True, False, False]})


def test_select_uses_training_sharpe_and_needs_enough_trades():
    sel = horses.select(toy_grid([0.0, 0.0, 0.0]))
    assert (sel["threshold"], sel["wait_months"]) == (1.0, 1)   # 0.9 is skipped: only 2 training trades


def test_select_is_blind_to_the_test_column():
    a = horses.select(toy_grid([5.0, -5.0, 0.0]))
    b = horses.select(toy_grid([-5.0, 5.0, 9.0]))
    assert (a["threshold"], a["wait_months"]) == (b["threshold"], b["wait_months"])


def test_select_breaks_ties_towards_less_patience():
    g = toy_grid([0, 0, 0]).assign(train_sharpe=[0.4, 0.4, 0.1], train_trades=[10, 10, 10])
    assert horses.select(g)["threshold"] == 0.5


@pytest.mark.parametrize("key, spec", [("coffee", COFFEE), ("corn", CORN)])
def test_committed_horses_files_agree_with_the_grid(key, spec):
    p = horses.paths(key)
    grid = pd.read_csv(p["grid"])
    assert len(grid) == len(horses.THRESHOLDS) * len(horses.waits(spec))
    assert grid["is_default"].sum() == 1
    sel = json.loads(p["selected"].read_text())
    best = horses.select(grid)
    assert (sel["threshold"], sel["wait_months"]) == (best["threshold"], best["wait_months"])
    assert 0 < sel["placebo"]["test"]["p_value"] <= 1
