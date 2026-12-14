"""Quantman-style statistics from a finished run.

Everything is computed from three plain lists the runner produces:
  day_rows   [{date, net, equity_close, equity_min, trades}]  (stitched, in order)
  cycle_rows [{label, expiry, net, realized, fees, legs, days}]
  trades     [{cycle, ..., pnl}]

The win/loss UNIT is a day for INTRADAY specs and a cycle for POSITIONAL —
matching how the user journals both strategy families.
"""

from __future__ import annotations

from datetime import date
from typing import Any

WEEKDAYS = ("Mon", "Tue", "Wed", "Thu", "Fri")


def _streaks(nets: list[float]) -> dict[str, int]:
    best_w = best_l = cur_w = cur_l = 0
    for n in nets:
        if n > 0:
            cur_w, cur_l = cur_w + 1, 0
        elif n < 0:
            cur_l, cur_w = cur_l + 1, 0
        else:
            cur_w = cur_l = 0
        best_w, best_l = max(best_w, cur_w), max(best_l, cur_l)
    return {"max_win_streak": best_w, "max_loss_streak": best_l}


def compute(*, product: str, capital: float, day_rows: list[dict],
            cycle_rows: list[dict], trades: list[dict]) -> dict[str, Any]:
    intraday = product == "INTRADAY"

    # ---- unit rows (win-rate basis) -----------------------------------------
    if intraday:
        units = [{"label": d["date"], "net": d["net"]} for d in day_rows if d["trades"] > 0]
    else:
        units = [{"label": c["label"], "net": c["net"]} for c in cycle_rows]
    nets = [u["net"] for u in units]
    wins = [n for n in nets if n > 0]
    losses = [n for n in nets if n < 0]

    net_total = sum(c["net"] for c in cycle_rows)
    fees = sum(c["fees"] for c in cycle_rows)

    # ---- drawdown on the stitched equity curve (day closes + intraday lows) --
    peak, mdd_r, mdd_p = capital, 0.0, 0.0
    for d in day_rows:
        peak = max(peak, d["equity_close"])
        dd = peak - min(d["equity_min"], d["equity_close"])
        if dd > mdd_r:
            mdd_r = dd
            mdd_p = 100.0 * dd / peak if peak else 0.0

    # ---- monthly grid + weekday breakdown -----------------------------------
    monthly: dict[str, dict[str, float]] = {}
    for u in units:
        if intraday:
            y, m = u["label"][:4], u["label"][5:7]
        else:
            exp = next(c["expiry"] for c in cycle_rows if c["label"] == u["label"])
            y, m = exp[:4], exp[5:7]
        monthly.setdefault(y, {})[m] = round(monthly.get(y, {}).get(m, 0.0) + u["net"], 2)

    weekday = [{"day": w, "net": 0.0, "count": 0, "wins": 0} for w in WEEKDAYS]
    for d in day_rows:
        if d["trades"] == 0:
            continue
        wd = date.fromisoformat(d["date"]).weekday()
        if wd < 5:
            weekday[wd]["net"] = round(weekday[wd]["net"] + d["net"], 2)
            weekday[wd]["count"] += 1
            weekday[wd]["wins"] += 1 if d["net"] > 0 else 0

    best = max(units, key=lambda u: u["net"], default=None)
    worst = min(units, key=lambda u: u["net"], default=None)

    return {
        "unit": "day" if intraday else "cycle",
        "net": round(net_total, 2),
        "fees": round(fees, 2),
        "gross": round(net_total + fees, 2),
        "return_pct": round(100.0 * net_total / capital, 2) if capital else 0.0,
        "units": len(units),
        "wins": len(wins),
        "losses": len(losses),
        "win_rate_pct": round(100.0 * len(wins) / len(units), 1) if units else 0.0,
        "avg_win": round(sum(wins) / len(wins), 2) if wins else 0.0,
        "avg_loss": round(sum(losses) / len(losses), 2) if losses else 0.0,
        "profit_factor": round(sum(wins) / abs(sum(losses)), 2) if losses and sum(losses) else None,
        "expectancy": round(sum(nets) / len(nets), 2) if nets else 0.0,
        "best": best, "worst": worst,
        **_streaks(nets),
        "max_drawdown": round(mdd_r, 2),
        "max_drawdown_pct": round(mdd_p, 2),
        "trades": len(trades),
        "trade_wins": sum(1 for t in trades if t["pnl"] > 0),
        "monthly": monthly,
        "weekday": weekday,
    }
