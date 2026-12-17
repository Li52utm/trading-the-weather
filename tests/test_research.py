"""Research: the fixed grid, selection on training data only, rank correlation and the placebo."""

import json

import numpy as np
import pandas as pd
import pytest

import research
from config import COFFEE, CORN
from data import crop_year


def test_grid_is_fixed_and_complete():
    g = research.grid(COFFEE)
    assert len(g) == len(research.WEIGHTS) * len(research.THRESHOLDS) * len(research.MODES) * 2 == 64
    assert len(research.grid(CORN)) == 32                       # corn has no frost alarm
    assert all(not r["frost_overlay"] for r in research.grid(CORN))
    assert [r["combo_id"] for r in g] == list(range(64))
    assert sum(research.is_default(r, COFFEE) for r in g) == 1
    assert sum(research.is_default(r, CORN) for r in research.grid(CORN)) == 1


def test_signal_params_weights_sum_to_one():
    for name in research.WEIGHTS:
        p = research.signal_params(name)
        assert p.w_rain + p.w_soil + p.w_heat == pytest.approx(1.0)


def _toy_grid():
    return pd.DataFrame({"combo_id": [0, 1, 2, 3], "train_sharpe": [0.5, 0.9, 0.9, 1.5],
                         "test_sharpe": [0.1, 0.2, -0.3, 2.0], "train_trades": [10, 10, 10, 2],
                         "threshold": [0.25, 0.5, 0.75, 1.0], "weights": "balanced", "mode": "monthly",
                         "frost_overlay": True})


def test_select_uses_training_sharpe_only_and_needs_enough_trades():
    chosen = research.select(_toy_grid())
    assert chosen["combo_id"] == 1                              # ties broken by combo_id; id 3 has too few trades


def test_selection_is_blind_to_the_test_column():
    g = _toy_grid()
    g2 = g.assign(test_sharpe=[-9.0, -9.0, 9.0, 9.0])
    assert research.select(g)["combo_id"] == research.select(g2)["combo_id"]


def test_rank_correlation():
    g = pd.DataFrame({"train_sharpe": [1, 2, 3, 4, 5], "test_sharpe": [5, 4, 3, 2, 1], "train_trades": 10})
    rho, _, n = research.rank_correlation(g)
    assert rho == pytest.approx(-1.0) and n == 5


def test_neighbours_are_one_threshold_step_away():
    g = _toy_grid()
    near = research.neighbours(g, g.iloc[1])
    assert set(near["threshold"]) == {0.25, 0.75}


def test_placebo_pvalue_is_plus_one_corrected():
    sims = np.array([0.1, 0.2, 0.3, np.nan])
    assert research.placebo_pvalue(0.25, sims) == pytest.approx((1 + 1) / (3 + 1))
    assert research.placebo_pvalue(9.0, sims) == pytest.approx(1 / 4)    # never exactly zero


def test_shuffled_signal_moves_whole_seasons(coffee_signals):
    sig = coffee_signals
    mapping = {2012: 2015, 2015: 2012}
    out = research.shuffled_signal(sig, COFFEE, mapping)
    w, new = sig["wsi_rel"].dropna(), out["wsi_rel"]
    cy_new = crop_year(new.index, COFFEE)
    # an unmapped season is unchanged
    keep = crop_year(w.index, COFFEE) == 2016
    np.testing.assert_allclose(new[cy_new == 2016].values, w[keep].values)
    # the swapped season now carries the donor's values (same season days)
    a = new[cy_new == 2012].values[:100]
    b = w[crop_year(w.index, COFFEE) == 2015].values[:100]
    np.testing.assert_allclose(a, b)


def test_committed_research_files_agree_with_the_grid(results_dir):
    for key, n in (("coffee", 64), ("corn", 32)):
        paths = research.research_paths(key)
        g = pd.read_csv(paths["grid"])
        sel = json.loads(paths["selected"].read_text())
        assert len(g) == n == sel["n_settings"]
        assert sel["combo_id"] == int(research.select(g)["combo_id"])
        assert sel["n_positive_test"] == int((g["test_sharpe"] > 0).sum())
        assert 0 < sel["placebo"]["default_train"]["p_value"] <= 1
        assert g["is_default"].sum() == 1
