"""Cycle enumeration, cache coverage, and fetch-missing.

A backtest range is split into expiry CYCLES (one cached feed per cycle):
  MONTH -> one cycle per monthly expiry;  WEEK -> one per weekly expiry.

Expiry dates come from, in order of trust:
  1. the on-disk index (data/expiries_{SYMBOL}_{KIND}.json) — dates detected
     from real Dhan data (premium-collapse + roll-jump, the fetch_year.py way);
  2. engine.calendar rules as the fallback for un-indexed ranges.

Cache files: {SYMBOL}_{expiry}.jsonl.gz for MONTH (the existing 36 BankNifty
files follow this), {SYMBOL}_W_{expiry}.jsonl.gz for WEEK. A monthly cache is
NEVER reused for a weekly cycle — the rolling monthly contract's premiums are
not the weekly contract's.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Optional

from engine import calendar

from . import CACHE_DIR, ENGINE_DIR, ROOT

DATA_DIR = ROOT / "data"

ProgressCB = Callable[[dict], None]


@dataclass
class Cycle:
    label: str
    symbol: str
    kind: str                   # WEEK | MONTH
    expiry: date
    start: date                 # first day of the cycle (day after previous expiry)
    path: Path

    @property
    def cached(self) -> bool:
        return self.path.exists() and self.path.stat().st_size > 5000


# ------------------------------------------------------------- expiry index
def _index_file(symbol: str, kind: str) -> Path:
    return DATA_DIR / f"expiries_{symbol}_{kind}.json"


def _legacy_banknifty_monthlies() -> set[date]:
    """The already-detected expiries from ~/banknifty-backtest/out/expiries_*.json."""
    out = set()
    for p in (ENGINE_DIR / "out").glob("expiries_*.json"):
        try:
            out |= {date.fromisoformat(v) for v in json.loads(p.read_text()).values()}
        except (ValueError, json.JSONDecodeError):
            pass
    return out


def known_expiries(symbol: str, kind: str) -> set[date]:
    known: set[date] = set()
    if symbol == "BANKNIFTY" and kind == "MONTH":
        known |= _legacy_banknifty_monthlies()
    f = _index_file(symbol, kind)
    if f.exists():
        known |= {date.fromisoformat(s) for s in json.loads(f.read_text())}
    return known


def save_expiries(symbol: str, kind: str, dates: set[date]) -> None:
    DATA_DIR.mkdir(exist_ok=True)
    merged = known_expiries(symbol, kind) | set(dates)
    _index_file(symbol, kind).write_text(json.dumps(sorted(d.isoformat() for d in merged), indent=1))


# --------------------------------------------------------------- enumeration
def _calendar_expiries(symbol: str, kind: str, start: date, end: date) -> list[date]:
    out, d = [], start
    while d <= end:
        exp = calendar.expiry_on(symbol, d, kind)
        if exp not in out:
            out.append(exp)
        d = exp + timedelta(days=1)
    return out


def cycle_expiries(symbol: str, kind: str, start: date, end: date) -> list[date]:
    """Expiries whose cycle overlaps [start, end]: calendar skeleton, corrected by
    the known (data-detected) expiries. A monthly expiry is unique per month, so
    MONTH matches on (year, month) — immune to NSE's weekday changes; WEEK
    matches within +/-3 days (holiday shifts)."""
    known = sorted(known_expiries(symbol, kind))
    out = []
    for exp in _calendar_expiries(symbol, kind, start - timedelta(days=4), end + timedelta(days=4)):
        if kind == "MONTH":
            near = [k for k in known if (k.year, k.month) == (exp.year, exp.month)]
        else:
            near = [k for k in known if abs((k - exp).days) <= 3]
        out.append(near[0] if near else exp)
    return sorted(set(e for e in out if e >= start))


def cache_path(symbol: str, kind: str, expiry: date) -> Path:
    tag = "_W_" if kind == "WEEK" else "_"
    return CACHE_DIR / f"{symbol}{tag}{expiry}.jsonl.gz"


def cycles_for(symbol: str, kind: str, start: date, end: date) -> list[Cycle]:
    exps = cycle_expiries(symbol, kind, start, end)
    cycles, prev = [], None
    for exp in exps:
        if kind == "MONTH":
            # month-start window: matches the user's journals (entry on the 1st)
            # and how every cache file was fetched (fetch_year.py did the same)
            c_start = date(exp.year, exp.month, 1)
        else:
            c_start = calendar.next_trading_day(prev) if prev else exp - timedelta(days=6)
        prev = exp
        if c_start > end:                            # cycle starts after the range: overshoot, drop it
            continue
        label = exp.strftime("%b %Y") if kind == "MONTH" else exp.strftime("%d %b %Y")
        cycles.append(Cycle(label=label, symbol=symbol, kind=kind, expiry=exp,
                            start=c_start, path=cache_path(symbol, kind, exp)))
    return cycles


# ------------------------------------------------------------ fetch missing
def detect_expiries_in_range(symbol: str, kind: str, start: date, end: date,
                             client=None) -> list[date]:
    """Find real expiry dates from data: a day whose closing ATM premium collapses
    vs the recent norm AND after which the rolling series jumps (contract rolled).
    Generalizes fetch_year.detect_expiry to any symbol/flag/range."""
    from engine.dhan import DHAN_SECURITY_ID, DhanClient, _chunks

    client = client or DhanClient()
    # probe well before `start` so the rolling-median baseline has context by the
    # time candidate days are scored (a collapse is judged vs the recent norm).
    # Dhan rejects long windows -> request in 30-day chunks and merge.
    probe_start = start - timedelta(days=25)
    ts, close = [], []
    for f, t in _chunks(probe_start.isoformat(), (end + timedelta(days=8)).isoformat()):
        d = client.rolling_option(DHAN_SECURITY_ID[symbol], kind, 1, "ATM", "CALL", f, t)
        ts += d.get("timestamp") or []
        close += d.get("close") or []
    days: dict[date, list[float]] = {}
    for e, c in zip(ts, close):
        dt = datetime.fromtimestamp(e, tz=timezone.utc).astimezone().date()
        days.setdefault(dt, []).append(c)
    ds = sorted(days)
    found: list[date] = []
    for i, dd in enumerate(ds):
        endp = days[dd][-1]
        recent = [days[x][-1] for x in ds[max(0, i - 12):i + 1]]
        med = sorted(recent)[len(recent) // 2] if recent else 0.0
        nxt_open = days[ds[i + 1]][0] if i + 1 < len(ds) else None
        if endp < max(60.0, 0.25 * med) and (nxt_open is None or nxt_open > 3 * endp):
            if start <= dd <= end:
                found.append(dd)
    return found


def fetch_cycle(cycle: Cycle, step: int, progress: Optional[ProgressCB] = None) -> None:
    """Pull one cycle from Dhan into the cache (needs the Data API subscription).
    Verifies the expiry against the data first; renames the cycle if it differs."""
    from engine.cache import save_snapshots
    from engine.dhan import DhanClient, DhanFeed

    client = DhanClient()
    if progress:
        progress({"phase": "detect", "cycle": cycle.label,
                  "message": f"verifying expiry near {cycle.expiry}"})
    real = detect_expiries_in_range(cycle.symbol, cycle.kind,
                                    cycle.expiry - timedelta(days=6),
                                    cycle.expiry + timedelta(days=6), client=client)
    if not real:
        # never fetch blind: a wrongly-labeled cache silently corrupts backtests
        raise RuntimeError(f"could not verify an expiry near {cycle.expiry} from the "
                           "data — skipping this cycle instead of caching a guess")
    if real[0] != cycle.expiry:
        cycle.expiry = real[0]
        cycle.path = cache_path(cycle.symbol, cycle.kind, real[0])
    save_expiries(cycle.symbol, cycle.kind, {real[0]})
    if cycle.cached:
        return
    if progress:
        progress({"phase": "fetch", "cycle": cycle.label,
                  "message": f"fetching {cycle.symbol} {cycle.kind} {cycle.expiry}"})
    feed = DhanFeed(symbol=cycle.symbol, expiry=cycle.expiry, expiry_code=1,
                    from_date=cycle.start.isoformat(),
                    to_date=(cycle.expiry + timedelta(days=1)).isoformat(),
                    expiry_flag=cycle.kind, step=step, client=client)
    n = save_snapshots(feed, cycle.path)
    if n == 0:
        cycle.path.unlink(missing_ok=True)
        raise RuntimeError(f"Dhan returned no data for {cycle.symbol} {cycle.expiry}")
