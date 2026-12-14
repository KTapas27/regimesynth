"""The DATA stage, on its own — inspect what we have before running anything.

The pipeline is three inspectable stages: DATA → STRATEGY → RESULTS. This module
is the first: point it at a symbol + range and it tells you which cycles are
cached, how many bars each holds, and what looks off in the raw data (gaps,
spikes) — all without touching a strategy.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from engine.cache import CachedFeed

from .data import cycles_for
from .observe import EventLog, scan_feed


@dataclass
class CycleData:
    label: str
    expiry: str
    start: str
    cached: bool
    bars: int
    sessions: int
    spot_lo: float
    spot_hi: float
    warns: int


def inspect(symbol: str, kind: str, start: date, end: date) -> dict:
    """Data-quality report for a range — the DATA stage output."""
    log = EventLog()
    rows: list[CycleData] = []
    for c in cycles_for(symbol, kind, start, end):
        if not c.cached:
            rows.append(CycleData(c.label, c.expiry.isoformat(), c.start.isoformat(),
                                  False, 0, 0, 0.0, 0.0, 0))
            continue
        lo = max(start, c.start)
        snaps = [s for s in CachedFeed(c.path)
                 if lo <= s.ts.date() <= end and s.ts.date() <= c.expiry]
        log.cycle = c.label
        before = len(log.events)
        scan_feed(snaps, c.label, log)
        spots = [s.spot for s in snaps]
        rows.append(CycleData(
            c.label, c.expiry.isoformat(), c.start.isoformat(), True,
            len(snaps), len({s.ts.date() for s in snaps}),
            round(min(spots), 1) if spots else 0.0, round(max(spots), 1) if spots else 0.0,
            len(log.events) - before))
    cached = [r for r in rows if r.cached]
    return {
        "symbol": symbol, "kind": kind,
        "range": {"from": start.isoformat(), "to": end.isoformat()},
        "cycles": len(rows), "cached": len(cached),
        "missing": [r.label for r in rows if not r.cached],
        "total_bars": sum(r.bars for r in cached),
        "rows": [r.__dict__ for r in rows],
        "data_flags": log.flags(),
    }


def print_report(rep: dict) -> None:
    print(f"{rep['symbol']} {rep['kind']}  {rep['range']['from']} → {rep['range']['to']}")
    print(f"  {rep['cached']}/{rep['cycles']} cycles cached, {rep['total_bars']:,} bars"
          + (f"  |  MISSING: {', '.join(rep['missing'])}" if rep['missing'] else ""))
    print(f"  {'cycle':11}{'bars':>7}{'sess':>6}{'spot range':>20}{'flags':>7}")
    for r in rep["rows"]:
        if not r["cached"]:
            print(f"  {r['label']:11}{'—':>7}{'—':>6}{'not cached':>20}{'—':>7}")
            continue
        rng = f"{r['spot_lo']:.0f}–{r['spot_hi']:.0f}"
        print(f"  {r['label']:11}{r['bars']:>7}{r['sessions']:>6}{rng:>20}{r['warns']:>7}")
    if rep["data_flags"]:
        print(f"\n  data flags ({len(rep['data_flags'])}):")
        for f in rep["data_flags"][:20]:
            print(f"    ⚠ [{f['cycle']}] {f['message']}")
