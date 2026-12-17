"""VIII. The Trade Idea: a desk note from the last close, built from the default rules."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

import trade_idea as ti  # noqa: E402
import ui  # noqa: E402
import wording  # noqa: E402
from backtest import DEFAULT_STRATEGY  # noqa: E402
from signals import DEFAULT_SIGNAL  # noqa: E402
from config import CAPITAL, COMMODITIES  # noqa: E402

md, C = ui.md, ui.COLORS

ui.apply_theme()
ui.chapter_heading(**ui.CHAPTERS["trade_idea"])
ui.question_box("trade_idea")

key = st.segmented_control("Commodity", list(COMMODITIES), default="coffee",
                           format_func=lambda k: COMMODITIES[k].name) or "coffee"
spec = COMMODITIES[key]
t = ui.get_trade(key)
s, rr, tk = t["state"], t["risk_reward"], t["ticket"]
side = wording.side_word(s["direction"])
note_lines: list[str] = []


def say(text: str) -> None:
    md(text)
    note_lines.append(text)


st.html(f'<p class="desk-title">Desk note: {spec.name}, {spec.ticker}</p>'
        f'<p class="desk-meta">Close of {ui.day(s["as_of"], True)} · weather published to {ui.day(s["weather_through"], True)}'
        f' · crop {s["crop_year"]}</p>')
note_lines.append(f"# Desk note: {spec.name}, close of {ui.day(s['as_of'], True)}")
rec_text = {"Recommend": "The rules and the history agree.", "Watch": "The rules have a view, but the evidence is thin.",
            "Avoid": "The signal is too weak to act on.", "No trade": "The rules are flat."}[t["recommendation"]]
ui.answer_box(f"{side.title()} {spec.name.lower()}" if s["direction"] else f"No {spec.name.lower()} position",
              t["recommendation"], rec_text, labels=("The call", "Recommendation"))
note_lines.append(f"**Recommendation: {t['recommendation']}.** {rec_text}")

ui.section_heading("i", "Key points")
points = [f"The relative WSI for crop {s['crop_year']} stands at **{s['wsi']:+.2f}** "
          f"({'worse' if s['wsi'] > 0 else 'kinder'} weather than earlier seasons at this point), "
          f"{t['conviction'].lower()} conviction.",
          f"The rules are **{side}** {spec.name.lower()} at the close (last decision: {s['last_reason'] or 'none'}).",
          (f"{rr['n_analogues']} earlier seasons looked like this one (WSI within ±{t['band']:.2f}); in our direction they "
           f"moved {ui.fmt_pct(rr['target_move'], sign=True)} on average to the harvest, right "
           f"{ui.fmt_pct(rr['win_rate'], 0)} of the time.") if rr["n_analogues"] else "No earlier season looked like this one."]
if not s["in_season"]:
    points.append(f"The {spec.name.lower()} season is over; the next decision is in {s['next_decision']:%B %Y}.")
for p in points:
    say(f"- {p}")

if s["direction"] != 0:
    ui.section_heading("ii", "The trade")
    ticket = pd.DataFrame([
        ("Side", tk["side"]), ("Contracts", f"{tk['contracts']} × {spec.contract_text}"),
        ("Price", f"{s['price']:.2f} {spec.unit}"), ("Notional", ui.fmt_money(tk["notional"])),
        ("Leverage", f"{tk['leverage']:.2f}x of {ui.fmt_money(CAPITAL)}"),
        ("Initial margin (estimate)", ui.fmt_money(tk["margin_estimate"])),
        ("P&L per 1 point", ui.fmt_money(tk["dollars_per_point"])),
        ("Exit", f"first trading day of {s['harvest_exit']:%B %Y} (harvest), or earlier on a rule change"),
    ], columns=["", "Detail"])
    st.dataframe(ticket, hide_index=True, width="stretch")
    note_lines += ["", "## The trade"] + [f"- {a}: {b}" for a, b in ticket.itertuples(index=False)]

    ui.section_heading("iii", "Risk and reward")
    ui.kpi_row([("Target (analogues)", ui.fmt_money(rr["target_pnl"]), None, ui.fmt_pct(rr["target_move"], sign=True)),
                ("Stop", ui.fmt_money(rr["stop_pnl"]), None,
                 f"{ti.STOP_SIGMAS}σ over {rr['days_left']} trading days ({ui.fmt_pct(rr['stop_move'], sign=True)})"),
                ("Reward / risk", ui.fmt_num(rr["ratio"]), None, ""),
                ("Analogue hit rate", ui.fmt_pct(rr["win_rate"], 0), None, f"{rr['n_analogues']} seasons")])
    note_lines.append(f"\nTarget {ui.fmt_money(rr['target_pnl'])}, stop {ui.fmt_money(rr['stop_pnl'])}, "
                      f"reward/risk {ui.fmt_num(rr['ratio'])}.")
    sc = t["scenarios"]
    st.dataframe(sc.rename(columns={"futures move": "Futures move", "price": "Price", "P&L": "P&L"})
                 .style.format({"Futures move": "{:+.0%}", "Price": "{:.2f}", "P&L": ui.money_cell}),
                 hide_index=True, width="stretch")

ui.section_heading("iv", "Earlier seasons that looked like this one")
ana = t["analogues"]
if len(ana):
    st.dataframe(ana.rename(columns={"crop_year": "Crop", "wsi_then": "WSI then", "move_to_harvest": "Move to harvest"})
                 .style.format({"WSI then": "{:+.2f}", "Move to harvest": "{:+.1%}"}), hide_index=True)
md(f"Seasons whose relative WSI on the same day of the season was within ±{ti.ANALOGUE_BAND} of today's, widened "
   f"in steps of {ti.BAND_STEP} (up to ±{ti.MAX_BAND}) until at least {ti.MIN_ANALOGUES} are found. Band used: ±{t['band']:.2f}.")

ui.section_heading("v", "Dates and catalysts")
cat = [("Next rule check", f"first trading day of {s['next_decision']:%B %Y}"),
       ("Harvest exit", f"first trading day of {s['harvest_exit']:%B %Y}"),
       ("Weather data", f"NASA POWER, published to {ui.day(s['weather_through'], True)} (the bot assumes a {DEFAULT_SIGNAL.lag_days}-day lag)")]
if spec.frost_months:
    cat.append(("Frost window", "May to August: a frost alarm overrides the monthly call with a long position"))
st.dataframe(pd.DataFrame(cat, columns=["What", "When"]), hide_index=True, width="stretch")

ui.section_heading("vi", "Risks, and what would change my view")
risks = ["The market may already price this season's weather (Chapter V: droughts moved coffee before the data).",
         f"A {'frost' if spec.frost_months else 'July heatwave'} can flip the picture within days.",
         f"Currency: a move in the {spec.fx_label} moves the futures regardless of weather.",
         f"Volatility: realised {ui.fmt_pct(s['vol'], 0)} a year; sizing targets 20%."]
for r_ in risks:
    say(f"- {r_}")
say(f"I would change my view if the WSI crossed back inside ±{DEFAULT_STRATEGY.threshold} at the next monthly check, or "
    "if a frost or drought shock hit the belt.")

ui.section_heading("vii", "Disclosures")
disc = ("Generated mechanically from the default rules and the committed data snapshot. Backtested and simulated "
        "results; not investment advice. The author holds no position.")
say(disc)
st.download_button("Download this note (Markdown)", "\n".join(note_lines).encode(), f"desk_note_{key}.md", "text/markdown")

ui.footer()
