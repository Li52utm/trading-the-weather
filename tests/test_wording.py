"""Every sentence that states a verdict must flip with the sign of its number."""

import math

import pytest

import wording as w


def test_money_formatting():
    assert w.k(-143848) == "$143.8k"
    assert w.k(1_120_000) == "$1.12M"
    assert w.signed_k(-5000) == "-$5k" and w.signed_k(5000) == "+$5k"
    assert w.number_word(6) == "six" and w.number_word(20) == "20"


@pytest.mark.parametrize("p,phrase", [(0.005, "far better than luck"), (0.03, "better than luck"),
                                      (0.07, "only weakly better than luck"), (0.5, "no better than luck"),
                                      (float("nan"), "could not be tested")])
def test_luck_phrase(p, phrase):
    assert w.luck_phrase(p) == phrase


def test_story_answer_flips():
    args = dict(train_label="2010–2019", test_label="2020–2025")
    assert w.story_answer(1, 1, 0.01, 1, 1, 0.01, **args)[0] == "Yes"
    assert w.story_answer(-1, -1, 0.5, -1, -1, 0.5, **args)[0] == "No"
    head, why = w.story_answer(-114_300, -0.09, 0.64, 966_100, 0.85, 0.01, **args)
    assert head == "Only sometimes" and "lost $114.3k" in why and "made $966.1k" in why


def test_backtest_answer_flips():
    assert w.backtest_answer(10, 20, 10, 5, "x")[0] == "Yes"
    head, why = w.backtest_answer(-10_000, 5_000, 15_000, 20_000, "x")
    assert head == "No" and "lost" in why and "trailed" in why


def test_weather_answer_strength():
    assert w.weather_answer(-0.5, -0.05, 17, "crop")[0] == "Yes, clearly"
    assert w.weather_answer(-0.2, -0.05, 17, "crop")[0] == "Yes, but weakly"
    assert w.weather_answer(-0.1, -0.05, 17, "crop")[0] == "Barely"
    assert w.weather_answer(0.3, 0.05, 17, "crop")[0] == "No"
    assert "larger" in w.weather_answer(0.3, 0.05, 17, "crop")[1]


def test_catch_answer():
    assert w.catch_answer(0.066, 0.02, -0.004, 0.4, 13)[0] == "Before the bot can see it"
    assert w.catch_answer(0.0, 0.5, 0.05, 0.01, 13)[0] == "After the data is out, slowly"
    assert w.catch_answer(0.0, 0.5, 0.0, 0.5, 13)[0] == "No clear pattern"


def test_options_and_corn_answers():
    assert w.options_answer(10, 5, 1, -0.2, -0.1)[0] == "No"
    assert w.options_answer(1, 5, 10, -0.2, -0.1)[0] == "Yes: vertical spreads"
    assert w.corn_answer(1, 1, 1, -0.5, 0.01, 0.02)[0] == "Yes"
    assert w.corn_answer(1, 1, 1, -0.5, 0.27, 0.63)[0] == "A little, but not beyond luck"
    assert w.corn_answer(-1, -1, 1, -0.5)[0] == "No"
    assert w.corn_answer(1, -1, 1, -0.5)[0] == "Not reliably"


def test_tuning_and_trade_answers():
    assert w.tuning_answer(1.0, 0.1, 0.5, -0.1, 3, 64)[0] == "No"
    assert w.tuning_answer(1.0, 0.9, 0.5, 0.6, 50, 64)[0] == "Yes"
    assert w.trade_answer("No trade", 0, 0.1, "Low", "Coffee")[0] == "No"
    assert w.trade_answer("Recommend", 1, 1.4, "High", "Coffee")[0] == "Yes"
    assert "short" in w.trade_answer("Watch", -1, -0.8, "Medium", "Coffee")[1]


def test_million_answer():
    assert w.million_answer(-0.01, math.inf, 100_000)[0] == "No"
    assert w.million_answer(0.20, 12.6, 100_000)[0] == "Possibly"
    assert w.million_answer(0.05, 47, 100_000)[0] == "In theory"


def test_horses_answer_flips():
    head, why = w.horses_answer(-0.09, 0.85, -0.09, 0.85, True, "threshold 0.5, from Oct", 24, 0.02)
    assert head == "No" and "Of 23 ways" in why
    assert w.horses_answer(0.1, 0.2, 0.4, 0.9, False, "x", 24, 0.01)[0] == "Yes"
    assert w.horses_answer(0.1, 0.2, 0.4, 0.3, False, "x", 24, 0.40)[0] == "A little, but not beyond luck"
    assert w.horses_answer(0.13, 0.15, 0.38, 0.05, False, "x", 24, 0.80)[0].startswith("No: it looked better")
