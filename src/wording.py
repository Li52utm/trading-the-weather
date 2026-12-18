"""Every sentence that states a verdict is built here, from the numbers.

"made" vs "lost", "beat" vs "trailed", "better than luck" only when the placebo says so.
No page types a conclusion: it calls one of these. tests/test_wording.py flips each sign.
"""

from __future__ import annotations

import math


# --------------------------------------------------------------------------- #
# Building blocks
# --------------------------------------------------------------------------- #
def k(x: float) -> str:
    """-143848 -> '$143.8k' (sign handled by the sentence); 1.12e6 -> '$1.12M'."""
    x = abs(x)
    return f"${x / 1e6:.2f}M" if x >= 1e6 else "$" + f"{x / 1e3:.1f}".removesuffix(".0") + "k"


def signed_k(x: float) -> str:
    return ("-" if x < 0 else "+") + k(x)


def made_or_lost(x: float) -> str:
    return "lost" if x < 0 else "made"


def beat_or_trailed(a: float, b: float) -> str:
    return "beat" if a > b else "trailed"


def is_significant(p: float, alpha: float = 0.05) -> bool:
    return bool(p == p and p < alpha)


def luck_phrase(p: float) -> str:
    """Placebo p-value in words."""
    if not p == p:
        return "could not be tested"
    if p < 0.01:
        return "far better than luck"
    if p < 0.05:
        return "better than luck"
    if p < 0.10:
        return "only weakly better than luck"
    return "no better than luck"


def number_word(n: int) -> str:
    """Small counts in words, as in prose: 6 -> 'six'."""
    words = "zero one two three four five six seven eight nine ten eleven twelve".split()
    return words[n] if 0 <= n < len(words) else str(n)


def side_word(direction: int) -> str:
    return {1: "long", -1: "short", 0: "flat"}[int(direction)]


# --------------------------------------------------------------------------- #
# Chapter answers: (short answer, one or two sentences of reason)
# --------------------------------------------------------------------------- #
def story_answer(train_pnl: float, train_sharpe: float, train_p: float, test_pnl: float, test_sharpe: float,
                 test_p: float, train_label: str, test_label: str) -> tuple[str, str]:
    if train_pnl > 0 and test_pnl > 0 and is_significant(train_p) and is_significant(test_p):
        head = "Yes"
    elif train_pnl < 0 and test_pnl < 0:
        head = "No"
    else:
        head = "Only sometimes"
    why = (f"On {train_label} the weather bot {made_or_lost(train_pnl)} {k(train_pnl)} on $1M (Sharpe "
           f"{train_sharpe:.2f}, {luck_phrase(train_p)}); on the untouched {test_label} seasons it "
           f"{made_or_lost(test_pnl)} {k(test_pnl)} (Sharpe {test_sharpe:.2f}, {luck_phrase(test_p)}).")
    return head, why


def backtest_answer(net: float, gross: float, costs: float, bench: float, period: str) -> tuple[str, str]:
    head = "Yes" if net > 0 else "No"
    rel = beat_or_trailed(net, bench)
    why = (f"Over {period} it {made_or_lost(net)} {k(net)} after {k(costs)} of costs (before costs: "
           f"{signed_k(gross)}), and {rel} simply holding the futures long every season ({signed_k(bench)}).")
    return head, why


def weather_answer(corr: float, slope: float, n: int, label: str) -> tuple[str, str]:
    strength = abs(corr)
    if corr < 0 and strength >= 0.4:
        head = "Yes, clearly"
    elif corr < 0 and strength >= 0.15:
        head = "Yes, but weakly"
    elif corr < 0:
        head = "Barely"
    else:
        head = "No"
    direction = "smaller" if slope < 0 else "larger"
    why = (f"Across {n} harvests, a worse-weather season came with a {direction} {label} "
           f"({slope * 100:+.1f}% per WSI point, correlation {corr:+.2f}).")
    return head, why


def tuning_answer(train_sharpe: float, test_sharpe: float, default_test: float, rho: float, n_positive: int,
                  n_settings: int) -> tuple[str, str]:
    helped = test_sharpe > default_test
    head = "No" if not helped else ("Somewhat" if rho < 0.3 else "Yes")
    side = "above" if helped else "below"
    why = (f"The best of {n_settings} settings on 2010–2019 had a Sharpe of {train_sharpe:.2f} there and "
           f"{test_sharpe:.2f} on the test seasons, {side} the untuned default's {default_test:.2f}. Training rank "
           f"and test rank correlate at {rho:+.2f}; {n_positive} of {n_settings} settings made money on the test "
           "seasons.")
    return head, why


def catch_answer(pre_car: float, pre_p: float, post_car: float, post_p: float, n: int) -> tuple[str, str]:
    """For drought/heat shocks: is the move before or after the data is published?"""
    before = pre_car > 0 and is_significant(pre_p)
    after = post_car > 0 and is_significant(post_p)
    if before and not after:
        head = "Before the bot can see it"
    elif after:
        head = "After the data is out, slowly"
    else:
        head = "No clear pattern"
    why = (f"Around {n} drought and heat shocks, coffee moved {pre_car * 100:+.1f}% in the 20 trading days BEFORE "
           f"the weather data was published (p = {pre_p:.2f}) and {post_car * 100:+.1f}% in the 30 days after "
           f"(p = {post_p:.2f}).")
    return head, why


def options_answer(fut_pnl: float, opt_pnl: float, spread_pnl: float, fut_dd: float, opt_dd: float) -> tuple[str, str]:
    best = max(("futures", fut_pnl), ("long options", opt_pnl), ("vertical spreads", spread_pnl), key=lambda x: x[1])
    head = "No" if best[0] == "futures" else f"Yes: {best[0]}"
    why = (f"Same signals: futures {made_or_lost(fut_pnl)} {k(fut_pnl)}, long options {made_or_lost(opt_pnl)} "
           f"{k(opt_pnl)} and vertical spreads {made_or_lost(spread_pnl)} {k(spread_pnl)} (a model estimate). "
           f"Worst drawdown: futures {fut_dd:.0%}, options {opt_dd:.0%}.")
    return head, why


def corn_answer(train_pnl: float, test_pnl: float, coffee_test_pnl: float, corr: float,
                train_p: float = float("nan"), test_p: float = float("nan")) -> tuple[str, str]:
    if train_pnl > 0 and test_pnl > 0:
        head = "Yes" if is_significant(train_p) and is_significant(test_p) else "A little, but not beyond luck"
    elif train_pnl < 0 and test_pnl < 0:
        head = "No"
    else:
        head = "Not reliably"
    luck = ""
    if train_p == train_p and test_p == test_p:
        luck = f" (placebo p = {train_p:.2f} and {test_p:.2f})"
    why = (f"Unchanged rules on corn {made_or_lost(train_pnl)} {k(train_pnl)} on 2010–2019 and "
           f"{made_or_lost(test_pnl)} {k(test_pnl)} on 2020–2025{luck}, against {signed_k(coffee_test_pnl)} for "
           f"coffee on 2020–2025, even though corn weather explains its harvest better (correlation {corr:+.2f}).")
    return head, why


def horses_answer(default_train: float, default_test: float, chosen_train: float, chosen_test: float,
                  chosen_is_default: bool, chosen_label: str, n_settings: int, test_p: float) -> tuple[str, str]:
    """Sharpe ratios of the default rules and of the most profitable patience on 2010-2019."""
    if chosen_is_default:
        head = "No"
        why = (f"Of {n_settings - 1} ways to be more patient, none beat the impatient default on 2010–2019 "
               f"(Sharpe {default_train:.2f}); every stricter threshold or later start did worse. The rules stay "
               f"as they are (2020–2025: {default_test:.2f}).")
        return head, why
    helped = chosen_test > default_test
    if helped and is_significant(test_p):
        head = "Yes"
    elif helped:
        head = "A little, but not beyond luck"
    else:
        head = "No: it looked better only in hindsight"
    why = (f"The best patience on 2010–2019 ({chosen_label}) scored a Sharpe of {chosen_train:.2f} against "
           f"{default_train:.2f} for the default; on the untouched 2020–2025 seasons it scored {chosen_test:.2f} "
           f"against {default_test:.2f} ({luck_phrase(test_p)}).")
    return head, why


def trade_answer(rec: str, direction: int, wsi: float, conviction: str, name: str) -> tuple[str, str]:
    if rec == "No trade":
        return "No", f"The rules are flat on {name.lower()} today (WSI {wsi:+.2f})."
    why = (f"The rules are {side_word(direction)} {name.lower()} (WSI {wsi:+.2f}, {conviction.lower()} conviction); "
           f"recommendation: {rec}.")
    return ("Yes" if rec == "Recommend" else "Not yet"), why


def million_answer(annual_return: float, years_needed: float, start: float) -> tuple[str, str]:
    if annual_return <= 0 or not math.isfinite(years_needed):
        return "No", (f"At the bot's pace ({annual_return:+.1%} a year on its capital) {k(start)} never reaches $1M.")
    head = "In theory" if years_needed > 15 else "Possibly"
    why = (f"At the bot's whole-sample pace ({annual_return:+.1%} a year, compounded), {k(start)} would need about "
           f"{years_needed:.0f} years to reach $1M, and that pace came mostly from a few extreme seasons.")
    return head, why
