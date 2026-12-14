"""Run a real trading strategy on generated markets; measure the loss tail.

The strategy is not reimplemented. QuantLab's `SpecStrategy` — the executor
that was parity-tested against Quantman — runs unchanged on the engine's own
`Backtester`, `Portfolio`, `CostModel` and `ExecutionModel`. Only the feed
differs: snapshots built by `rs.scenario_feed` from either a real session's
fitted smiles or a generated one.

Every option price here is a model price (a fitted or generated smile through
Black-Scholes), never a traded quote, so every fill is charged the engine's
model-price slippage (1%) rather than its near-the-money 0.25%. Conservative on
purpose, and identical for real and generated sessions.

Risk is reported as the loss tail of per-session P&L:

    VaR_a  = the a-quantile of losses           (a = 0.95, 0.99)
    ES_a   = the mean loss beyond VaR_a         (expected shortfall)

computed on rupee P&L per session for the stated lot count, after costs.
"""

from __future__ import annotations

import os
import sys
from datetime import date
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from engine import Backtester, Context, CostModel, Portfolio, calendar
from engine.execution import ExecutionModel

_VENDORED_QUANTLAB = Path(__file__).resolve().parent.parent / "vendor" / "quantlab"


def _quantlab_dir() -> Path:
    """A real QuantLab checkout if there is one, else the vendored copy.

    `/stress` needs QuantLab's executor and a spec. QuantLab is a separate
    project, so a plain clone of this repository would not have it; `vendor/`
    carries the pieces the service names by default. An explicit
    RS_QUANTLAB_DIR, or an existing ~/quantlab, still wins — edit strategies
    there, not in vendor/.
    """
    chosen = Path(os.environ.get("RS_QUANTLAB_DIR", Path.home() / "quantlab"))
    return chosen if (chosen / "qm").is_dir() else _VENDORED_QUANTLAB


QUANTLAB_DIR = _quantlab_dir()
MODEL_PRICE_SLIP = 0.010


def _qm():
    if str(QUANTLAB_DIR) not in sys.path:
        sys.path.insert(0, str(QUANTLAB_DIR))
    from qm.executor import SpecStrategy
    from qm.runner import ListFeed
    from qm.spec import StrategySpec
    return StrategySpec, SpecStrategy, ListFeed


def load_spec(name_or_path: str):
    StrategySpec, _, _ = _qm()
    path = Path(name_or_path)
    if not path.exists():
        path = QUANTLAB_DIR / "specs" / f"{name_or_path}.json"
    return StrategySpec.load(path)


def spec_variant(spec, **changes):
    """A copy of a spec with leg-level parameters changed on every leg.

    `premium` sets a PREMIUM_NEAREST target, `sl_pct` the per-leg stop.
    """
    StrategySpec, _, _ = _qm()
    d = spec.to_dict()
    for leg in d["legs"]:
        if "premium" in changes:
            leg["strike"] = {"mode": "PREMIUM_NEAREST", "value": float(changes["premium"])}
        if "sl_pct" in changes:
            leg["sl_pct"] = float(changes["sl_pct"])
    tag = "".join(f"_{'p' if k == 'premium' else 'sl'}{int(v)}" for k, v in changes.items())
    d["name"] = (d["name"][:60 - len(tag)] + tag)
    return StrategySpec.from_dict(d)


def run_session(spec, snapshots: Sequence, capital: float = 200_000.0,
                lot_size: Optional[int] = None) -> dict:
    """One session through the unmodified executor. Rupee P&L after costs."""
    _, SpecStrategy, ListFeed = _qm()
    if not snapshots:
        return {"net": float("nan"), "legs": 0, "open_at_close": 0, "ok": False}
    day = snapshots[0].ts.date()
    lot = lot_size or calendar.lot_size(spec.underlying, day)
    execution = ExecutionModel(base_slip_pct=MODEL_PRICE_SLIP, itm_slip_pct=MODEL_PRICE_SLIP,
                               synthetic_slip_pct=MODEL_PRICE_SLIP)
    pf = Portfolio(CostModel(), initial_capital=capital, execution=execution)
    Backtester(ListFeed(list(snapshots)), SpecStrategy(spec),
               Context(portfolio=pf, lot_size=lot)).run()
    # Expiry-day smiles stop being fittable 20-30 minutes before the close, so a
    # session can end before the spec's exit time. Whatever is still open is
    # squared off at the last priceable minute — identically for real and
    # generated sessions, which share the same clock.
    forced = len(pf.open_legs)
    if forced:
        pf.exit_all(snapshots[-1])
    return {"net": float(pf.realized_pnl - pf.total_fees), "fees": float(pf.total_fees),
            "legs": len(pf.closed_legs), "forced_exit": forced,
            "exit_time": snapshots[-1].ts.strftime("%H:%M"), "unpriceable": len(pf.open_legs),
            "lot": int(lot), "ok": not pf.open_legs}


def var_es(pnl: Sequence[float], alpha: float) -> tuple:
    """(VaR, ES) of losses at confidence `alpha`; both positive numbers for losses."""
    x = np.asarray([v for v in pnl if np.isfinite(v)], dtype=float)
    if x.size == 0:
        return float("nan"), float("nan")
    losses = -x
    var = float(np.quantile(losses, alpha))
    tail = losses[losses >= var]
    return var, float(tail.mean()) if tail.size else var


def risk_summary(pnl: Sequence[float]) -> dict:
    x = np.asarray([v for v in pnl if np.isfinite(v)], dtype=float)
    if x.size == 0:
        return {"n": 0}
    v95, e95 = var_es(x, 0.95)
    v99, e99 = var_es(x, 0.99)
    sd = float(x.std(ddof=1)) if x.size > 1 else float("nan")
    return {"n": int(x.size), "mean": float(x.mean()), "median": float(np.median(x)),
            "sd": sd, "win_rate": float(np.mean(x > 0)), "worst": float(x.min()),
            "best": float(x.max()), "var95": v95, "es95": e95, "var99": v99, "es99": e99,
            "sharpe_per_session": float(x.mean() / sd) if sd and sd > 0 else float("nan")}
