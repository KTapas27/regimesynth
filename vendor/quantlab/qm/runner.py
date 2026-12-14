"""Run a StrategySpec over a date range -> one JSON-ready result dict.

Per cycle: fresh Portfolio (capital resets, like report.run_cycles and the
journal), correct historical lot size from engine.calendar, snapshots trimmed
to the requested range. Cycles without cached data are fetched when allowed,
otherwise skipped with a warning — the result always says what it covered.
"""

from __future__ import annotations

import json
import time
from datetime import date
from pathlib import Path
from typing import Iterator, Optional

from engine import Backtester, Context, CostModel, MarketSnapshot, Portfolio, calendar
from engine.cache import CachedFeed
from engine.execution import ExecutionModel
from engine.feed import CandleFeed

from . import RUNS_DIR
from .data import Cycle, ProgressCB, cycles_for, fetch_cycle
from .executor import SpecStrategy
from .observe import EventLog, ObservingExecution, review_cycle, scan_feed, summarize
from .spec import StrategySpec
from .stats import compute


class RunError(RuntimeError):
    """User-facing failure (bad range, no data at all, ...)."""


class ListFeed(CandleFeed):
    def __init__(self, snaps: list[MarketSnapshot]):
        self.snaps = snaps

    def __iter__(self) -> Iterator[MarketSnapshot]:
        return iter(self.snaps)


def _day_rows(equity_curve, offset: float) -> list[dict]:
    """Minute equity curve -> per-day {close, min}, shifted by the stitching offset."""
    days: dict[str, dict] = {}
    for ts, eq in equity_curve:
        d = ts.date().isoformat()
        row = days.setdefault(d, {"min": eq, "close": eq})
        row["min"] = min(row["min"], eq)
        row["close"] = eq
    return [{"date": d, "equity_close": v["close"] + offset, "equity_min": v["min"] + offset}
            for d, v in sorted(days.items())]


def run_spec(spec: StrategySpec, start: date, end: date, *,
             capital: float = 200_000.0, liquidity: bool = True,
             base_override: Optional[float] = None, fetch_missing: bool = True,
             progress: Optional[ProgressCB] = None) -> dict:
    spec.validate()
    if start > end:
        raise RunError("start date is after end date")
    if end > date.today():
        end = date.today()

    def report(**kw) -> None:
        if progress:
            progress(kw)

    cycles = cycles_for(spec.underlying, spec.expiry, start, end)
    if not cycles:
        raise RunError("no expiry cycles in that range")
    warnings: list[str] = []

    for c in cycles:
        if not c.cached and fetch_missing:
            try:
                fetch_cycle(c, spec.step, progress)
            except Exception as e:                       # no sub / offline / no data
                warnings.append(f"{c.label}: fetch failed — {e}")
    runnable = [c for c in cycles if c.cached]
    skipped = [c for c in cycles if not c.cached]
    if skipped:
        warnings.append("no cached data, skipped: " + ", ".join(c.label for c in skipped))
    if not runnable:
        raise RunError("no cached data for any cycle in the range — "
                       "fetch first (needs the Dhan Data API subscription). " +
                       "; ".join(warnings))

    log = EventLog()
    cycle_rows, day_rows, trades = [], [], []
    offset = 0.0                                        # stitches per-cycle curves into one
    for i, c in enumerate(runnable):
        report(phase="run", current=i + 1, total=len(runnable), cycle=c.label)
        lo = max(start, c.start)                     # trim to the cycle's own window
        snaps = [s for s in CachedFeed(c.path)
                 if lo <= s.ts.date() <= end and s.ts.date() <= c.expiry]
        if not snaps:
            warnings.append(f"{c.label}: cache has no bars inside the range")
            continue
        lot = calendar.lot_size(spec.underlying, c.start)
        log.cycle = c.label
        scan_feed(snaps, c.label, log)               # flag data gaps / spikes up front
        execu = ObservingExecution(log) if liquidity else None
        pf = Portfolio(CostModel(), initial_capital=capital, execution=execu)
        strat = SpecStrategy(spec, base_override=base_override, events=log)
        res = Backtester(ListFeed(snaps), strat, Context(portfolio=pf, lot_size=lot)).run()

        if pf.open_legs:                             # exit couldn't price a leg (no data, no IV)
            warnings.append(f"{c.label}: {len(pf.open_legs)} leg(s) unpriceable at close — "
                            "cycle P&L is incomplete, treat with suspicion")
        rows = _day_rows(res.equity_curve, offset)
        # post-cycle pattern review: whipsaws (dip-then-recover) and cost drag
        net_c = pf.realized_pnl - pf.total_fees
        slip_c = execu.slip_rupees * (lot) if execu else 0.0   # rough scale to position qty
        mtm_path = [(ts, eq - (capital + offset)) for ts, eq in res.equity_curve]
        review_cycle(cycle=c.label, log=log, mtm_path=mtm_path,
                     base=(base_override or capital), net=net_c,
                     fees=pf.total_fees, slip=slip_c, legs=len(pf.closed_legs))
        trades_by_day = {}
        for leg in pf.closed_legs:
            d = leg.entry_ts.date().isoformat()
            trades_by_day[d] = trades_by_day.get(d, 0) + 1
        prev_close = capital + offset
        for r in rows:
            r["net"] = round(r["equity_close"] - prev_close, 2)
            r["trades"] = trades_by_day.get(r["date"], 0)
            prev_close = r["equity_close"]
        day_rows += rows

        net = pf.realized_pnl - pf.total_fees
        cycle_rows.append({
            "label": c.label, "expiry": c.expiry.isoformat(), "lot": lot,
            "realized": round(pf.realized_pnl, 2), "fees": round(pf.total_fees, 2),
            "net": round(net, 2), "legs": len(pf.closed_legs),
            "days": len(rows),
            "return_pct": round(100.0 * net / (base_override or capital), 2),
            "data": execu.tier_summary() if execu else None,
        })
        for leg in pf.closed_legs:
            trades.append({
                "cycle": c.label, "tag": leg.tag, "side": leg.side,
                "opt_type": leg.opt_type, "strike": leg.strike, "qty": leg.qty,
                "entry_ts": leg.entry_ts.isoformat(), "entry": leg.entry_price,
                "exit_ts": leg.exit_ts.isoformat() if leg.exit_ts else None,
                "exit": leg.exit_price, "pnl": round(leg.realized(), 2),
            })
        offset += net

    if not cycle_rows:
        raise RunError("cached cycles had no bars inside the requested range. " + "; ".join(warnings))

    # roll the per-cycle data tiers up into one coverage figure
    tiers = [c["data"] for c in cycle_rows if c.get("data")]
    coverage = None
    if tiers:
        fills = sum(t["fills"] for t in tiers)
        modeled = sum(t["modeled"] for t in tiers)
        coverage = {"fills": fills, "modeled": modeled, "real": fills - modeled,
                    "modeled_pct": round(100.0 * modeled / fills, 1) if fills else 0.0}

    run_id = time.strftime("r%Y%m%d-%H%M%S")
    return {
        "run_id": run_id,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "spec": spec.to_dict(),
        "range": {"from": start.isoformat(), "to": end.isoformat()},
        "capital": capital, "liquidity": liquidity, "base_override": base_override,
        "cycles": cycle_rows, "days": day_rows, "trades": trades,
        "stats": compute(product=spec.product, capital=capital, day_rows=day_rows,
                         cycle_rows=cycle_rows, trades=trades),
        "coverage": coverage,               # % real-data vs BS-modeled fills
        "events": summarize(log),           # digest: counts + the WARN 'read me' flags
        "event_log": log.to_list(),         # full narration, for deep review
        "warnings": warnings,
    }


# ------------------------------------------------------------- persistence
def save_run(result: dict) -> Path:
    RUNS_DIR.mkdir(exist_ok=True)
    path = RUNS_DIR / f"{result['run_id']}.json"
    path.write_text(json.dumps(result))
    idx_path = RUNS_DIR / "index.json"
    idx = json.loads(idx_path.read_text()) if idx_path.exists() else []
    idx = [e for e in idx if e["run_id"] != result["run_id"]]
    idx.insert(0, {"run_id": result["run_id"], "created": result["created"],
                   "name": result["spec"]["name"], "range": result["range"],
                   "net": result["stats"]["net"],
                   "return_pct": result["stats"]["return_pct"]})
    idx_path.write_text(json.dumps(idx[:200], indent=1))
    return path


def load_run(run_id: str) -> dict:
    return json.loads((RUNS_DIR / f"{run_id}.json").read_text())
