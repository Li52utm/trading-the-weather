"""A one-page PDF tear sheet of a backtest (fpdf2, pure Python: no browser or image engine).

The equity curve is drawn with fpdf's own vector lines, so the PDF builds anywhere,
including the offline tests.
"""

from __future__ import annotations

import pandas as pd
from fpdf import FPDF

INK = (30, 27, 24)
SLATE = (107, 101, 94)
COFFEE = (122, 74, 42)
RULE = (227, 222, 212)
GAIN = (30, 138, 110)
LOSS = (142, 44, 58)


def _money(x: float) -> str:
    sign = "-" if x < 0 else ""
    x = abs(x)
    return f"{sign}${x / 1e6:.2f}M" if x >= 1e6 else f"{sign}${x / 1e3:.1f}k"


def _ascii(text: str) -> str:
    """Core PDF fonts are Latin-1: replace the few typographic characters we use."""
    return (text.replace("–", "-").replace("—", "-").replace("’", "'").replace("“", '"').replace("”", '"')
            .replace("≥", ">=").replace("×", "x").replace("í", "i").replace("°", " deg"))


def build_tearsheet(title: str, subtitle: str, summary: dict, daily: pd.DataFrame, seasons: pd.DataFrame,
                    settings: dict, as_of: pd.Timestamp, capital: float) -> bytes:
    r, t = summary["returns"], summary["trades"]
    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(False)
    pdf.add_page()
    pdf.set_margins(15, 15, 15)

    pdf.set_text_color(*SLATE)
    pdf.set_font("Helvetica", "", 8)
    pdf.cell(0, 5, _ascii("TRADING THE WEATHER - BACKTEST TEAR SHEET"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(*INK)
    pdf.set_font("Times", "", 20)
    pdf.cell(0, 10, _ascii(title), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(*SLATE)
    pdf.cell(0, 5, _ascii(f"{subtitle}  |  data as of {as_of:%d %b %Y}"), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)

    # KPI grid
    kpis = [("Net P&L", _money(r["total_pnl"])), ("Per year", f"{r['annual_return']:+.1%}"),
            ("Sharpe", f"{r['sharpe']:.2f}"), ("Max drawdown", f"{r['max_dd']:.1%}"),
            ("Trades", f"{t['n_trades']}"), ("Win rate", f"{t['win_rate']:.0%}" if t["n_trades"] else "n/a"),
            ("Costs", _money(r["total_costs"])), ("Time in market", f"{r['time_in_market']:.0%}")]
    w = 45
    for i, (lab, val) in enumerate(kpis):
        x = 15 + (i % 4) * w
        y = pdf.get_y() if i % 4 == 0 else y
        pdf.set_draw_color(*INK)
        pdf.line(x, y, x + w - 4, y)
        pdf.set_xy(x, y + 1)
        pdf.set_font("Helvetica", "", 7)
        pdf.set_text_color(*SLATE)
        pdf.cell(w - 4, 4, lab.upper())
        pdf.set_xy(x, y + 5)
        pdf.set_font("Helvetica", "", 13)
        pdf.set_text_color(*INK)
        pdf.cell(w - 4, 7, val)
        if i % 4 == 3:
            pdf.set_y(y + 15)
    pdf.ln(2)

    # Equity curve (vector)
    x0, y0, cw, ch = 15, pdf.get_y() + 4, 180, 62
    eq = daily["equity"]
    lo, hi = min(eq.min(), capital), max(eq.max(), capital)
    pad = (hi - lo) * 0.05 or 1
    lo, hi = lo - pad, hi + pad
    pdf.set_font("Helvetica", "B", 9)
    pdf.set_text_color(*INK)
    pdf.set_xy(x0, y0 - 5)
    pdf.cell(0, 4, "Equity (fixed capital, after costs)")
    pdf.set_draw_color(*RULE)
    pdf.rect(x0, y0, cw, ch)

    def xy(i: int, v: float) -> tuple[float, float]:
        return x0 + cw * i / max(len(eq) - 1, 1), y0 + ch * (1 - (v - lo) / (hi - lo))

    pdf.set_draw_color(*SLATE)
    pdf.set_line_width(0.2)
    pdf.line(*xy(0, capital), *xy(len(eq) - 1, capital))
    pdf.set_draw_color(*COFFEE)
    pdf.set_line_width(0.5)
    step = max(1, len(eq) // 600)
    pts = [xy(i, v) for i, v in enumerate(eq.values)][::step]
    for a, b in zip(pts[:-1], pts[1:]):
        pdf.line(*a, *b)
    pdf.set_line_width(0.2)
    pdf.set_font("Helvetica", "", 7)
    pdf.set_text_color(*SLATE)
    pdf.set_xy(x0, y0 + ch + 1)
    pdf.cell(90, 4, f"{eq.index[0]:%b %Y}")
    pdf.set_xy(x0 + cw - 30, y0 + ch + 1)
    pdf.cell(30, 4, f"{eq.index[-1]:%b %Y}", align="R")
    pdf.set_xy(x0 + 1, y0 + 1)
    pdf.cell(40, 4, _money(hi))
    pdf.set_xy(x0 + 1, y0 + ch - 5)
    pdf.cell(40, 4, _money(lo))
    pdf.set_y(y0 + ch + 8)

    # Season table
    pdf.set_font("Helvetica", "B", 9)
    pdf.set_text_color(*INK)
    pdf.cell(0, 5, "Season by season", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 8)
    cols = [("Crop", 20), ("Side", 25), ("Net P&L", 35), ("Futures move", 35)]
    for name, cw_ in cols:
        pdf.set_text_color(*SLATE)
        pdf.cell(cw_, 5, name)
    pdf.ln(5)
    for cy, row in seasons.iterrows():
        pdf.set_text_color(*INK)
        pdf.cell(20, 4.6, str(cy))
        pdf.cell(25, 4.6, str(row["side"]))
        pdf.set_text_color(*(GAIN if row["net_pnl"] >= 0 else LOSS))
        pdf.cell(35, 4.6, _money(row["net_pnl"]))
        pdf.set_text_color(*INK)
        pdf.cell(35, 4.6, f"{row['futures_move']:+.1%}")
        pdf.ln(4.6)

    # Settings and disclaimer
    pdf.set_xy(135, y0 + ch + 8)
    pdf.set_font("Helvetica", "B", 9)
    pdf.cell(60, 5, "Settings", new_x="LEFT", new_y="NEXT")
    pdf.set_font("Helvetica", "", 8)
    for k_, v in settings.items():
        pdf.set_x(135)
        pdf.set_text_color(*SLATE)
        pdf.cell(32, 4.6, _ascii(str(k_)))
        pdf.set_text_color(*INK)
        pdf.cell(28, 4.6, _ascii(str(v)), new_x="LEFT", new_y="NEXT")
    pdf.set_xy(15, 282)
    pdf.set_font("Helvetica", "", 6.5)
    pdf.set_text_color(*SLATE)
    pdf.multi_cell(180, 3, _ascii("Educational project, not investment advice. Futures P&L on fixed capital, one-day "
                                  "execution lag, commission and slippage on every fill, estimated contract-roll days "
                                  "excluded. Sources: NASA POWER, Yahoo Finance, FRED, USDA FAS."))
    return bytes(pdf.output())
