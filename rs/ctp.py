"""Loader for contract-wise 1-minute option CSVs.

The format is one file per contract, with a header and explicit strike and
option_type columns:

    timestamp,open,high,low,close,volume,oi,strike,option_type
    2020-02-07 10:06:00,1744.4,1744.4,1744.4,1744.4,76,0,10150.0,CE

Output is `MarketSnapshot` objects, the same type the rest of the pipeline
already consumes, so features, the filter, the metrics and the protocol all
work unchanged. That was the point of keeping the engine feed-agnostic.

Three things this loader has to do that a naive reader would not.

**Recover the underlying.** These files carry no index series. It is recovered
from the options themselves by put-call parity: for any strike quoted as both a
call and a put, F = K + C - P, and the median across strikes is the forward.
Validated against the COVID crash — the recovered forward goes 12,241 in
January 2020 to 8,263 on 19 March to 10,289 by late June, which is what NIFTY
actually did. The forward is also the *more* correct input for implied
volatility than a spot index, since it embeds dividends and carry.

**Repair the strike field.** Two expiries in the sample store the strike with a
leading "20" — 6100 as 206100, 13050 as 2013050 — a year fragment bleeding into
the column. 98.7% of those repair deterministically: strip the prefix, keep the
result only if it lands inside that expiry's own valid strike range. Rows that
fail that test are dropped rather than guessed at.

**Refuse a bad delivery.** One expiry out of sixteen in an earlier sample was
~49% corrupt, with strikes up to 1,912,000. `validate_expiry` catches that
before it can reach training: if the recovered forward is implausible, or too
few minutes are usable, the expiry is rejected with a reason. A vendor file is
not trusted because it was paid for.
"""

from __future__ import annotations

import csv
import statistics
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Iterable, Optional, Sequence

from engine.feed import MarketSnapshot

# A strike this far from the expiry's median is not a strike for this underlying.
IMPLAUSIBLE_RATIO = 5.0
# Minimum strikes quoted as both call and put before a forward is trusted.
MIN_PARITY_PAIRS = 3
# Minimum premium for a row to carry usable information.
MIN_PREMIUM = 1.0


@dataclass
class ExpiryReport:
    """What a delivered expiry actually contained."""
    name: str
    files: int = 0
    rows: int = 0
    bad_type: int = 0
    repaired: int = 0
    dropped_strike: int = 0
    minutes: int = 0
    minutes_with_forward: int = 0
    forward_median: float = float("nan")
    forward_first: float = float("nan")
    forward_last: float = float("nan")
    ok: bool = True
    reasons: list = field(default_factory=list)

    def summary(self) -> str:
        flag = "OK  " if self.ok else "FAIL"
        return (f"{flag} {self.name:10s} rows {self.rows:8,d}  minutes {self.minutes_with_forward:6,d}"
                f"  fwd {self.forward_median:8.0f}  repaired {self.repaired:6,d}"
                f"  dropped {self.dropped_strike:5,d}"
                + (f"  [{'; '.join(self.reasons)}]" if self.reasons else ""))


def _repair_strike(value: float, lo: float, hi: float) -> Optional[float]:
    """Strip a leading '20' year fragment, keeping the result only if it is a
    plausible strike for this expiry. Returns None when it cannot be repaired."""
    text = str(int(value))
    if len(text) <= 2:
        return None
    stripped = text[2:].lstrip("0")
    if not stripped:
        return None
    candidate = float(stripped)
    return candidate if lo <= candidate <= hi else None


def load_expiry(folder: Path, symbol: str = "NIFTY",
                rate: float = 0.065) -> tuple:
    """Read one expiry folder. Returns (snapshots, ExpiryReport)."""
    folder = Path(folder)
    report = ExpiryReport(name=folder.name)
    files = sorted(folder.glob("*.csv"))
    report.files = len(files)
    if not files:
        report.ok = False
        report.reasons.append("no csv files")
        return [], report

    raw: list = []
    strikes: list = []
    for f in files:
        with f.open() as fh:
            reader = csv.reader(fh)
            next(reader, None)                       # header
            for row in reader:
                if len(row) < 9:
                    continue
                report.rows += 1
                opt_type = row[8].strip().upper()
                if opt_type not in ("CE", "PE"):
                    report.bad_type += 1
                    continue
                try:
                    close = float(row[4])
                    strike = float(row[7])
                except ValueError:
                    report.bad_type += 1
                    continue
                if strike <= 0 or close <= 0:
                    continue
                raw.append((row[0], opt_type, strike, close))
                strikes.append(strike)

    if not strikes:
        report.ok = False
        report.reasons.append("no usable rows")
        return [], report

    # Plausible band from the bulk of the data, which the corruption cannot move
    # as long as it is a minority — and the validation below catches it when not.
    median = statistics.median(strikes)
    lo, hi = median / IMPLAUSIBLE_RATIO, median * IMPLAUSIBLE_RATIO
    clean = [k for k in strikes if lo <= k <= hi]
    if not clean:
        report.ok = False
        report.reasons.append("no strikes inside the plausible band")
        return [], report
    k_lo, k_hi = min(clean), max(clean)

    chains: dict = {}
    for ts, opt_type, strike, close in raw:
        if not (lo <= strike <= hi):
            fixed = _repair_strike(strike, k_lo, k_hi)
            if fixed is None:
                report.dropped_strike += 1
                continue
            strike = fixed
            report.repaired += 1
        chains.setdefault(ts, {})[(opt_type, int(strike))] = close

    report.minutes = len(chains)
    expiry_date = _expiry_from_name(folder.name)
    snapshots: list = []
    forwards: list = []
    for ts in sorted(chains):
        chain = chains[ts]
        fwd = forward_by_parity(chain)
        if fwd is None:
            continue
        forwards.append(fwd)
        snapshots.append(MarketSnapshot(
            ts=datetime.fromisoformat(ts),
            symbol=symbol,
            spot=round(fwd, 2),
            expiry=expiry_date,
            chain={k: v for k, v in chain.items() if v >= MIN_PREMIUM},
            rate=rate,
        ))

    report.minutes_with_forward = len(snapshots)
    if forwards:
        report.forward_median = float(statistics.median(forwards))
        report.forward_first, report.forward_last = forwards[0], forwards[-1]
    _validate(report, k_lo, k_hi)
    return snapshots, report


def forward_by_parity(chain: dict) -> Optional[float]:
    """F = K + C - P, median across every strike quoted on both sides.

    Undiscounted: at one-minute granularity over a few weeks to expiry the
    discount factor moves the forward by less than a tick, and introducing a
    rate assumption here would be a worse error than omitting one.
    """
    pairs = [strike + chain[("CE", strike)] - chain[("PE", strike)]
             for (opt_type, strike) in chain
             if opt_type == "CE" and ("PE", strike) in chain]
    if len(pairs) < MIN_PARITY_PAIRS:
        return None
    return float(statistics.median(pairs))


def _expiry_from_name(name: str) -> date:
    digits = "".join(c for c in name if c.isdigit())[:8]
    return datetime.strptime(digits, "%Y%m%d").date()


def _validate(report: ExpiryReport, k_lo: float, k_hi: float) -> None:
    """Reject a delivery that cannot be trusted, with the reason stated."""
    if report.minutes_with_forward < 100:
        report.ok = False
        report.reasons.append(f"only {report.minutes_with_forward} minutes with a forward")
    fwd = report.forward_median
    if not fwd == fwd:                                   # NaN
        report.ok = False
        report.reasons.append("no forward recovered")
        return
    # The forward must sit inside the strike range the market actually quoted.
    # A corrupt expiry fails this immediately: the 2019 sample recovered a
    # forward of 1.9 million against strikes topping out near 12,000.
    if not (k_lo <= fwd <= k_hi):
        report.ok = False
        report.reasons.append(f"forward {fwd:.0f} outside strike range {k_lo:.0f}..{k_hi:.0f}")
    share_bad = (report.dropped_strike / report.rows) if report.rows else 0.0
    if share_bad > 0.10:
        report.ok = False
        report.reasons.append(f"{100*share_bad:.1f}% of rows had unrepairable strikes")


def load_tree(root: Path, symbol: str = "NIFTY",
              verbose: bool = True) -> tuple:
    """Load every expiry folder under `root`, skipping any that fail validation.

    Accepts either a directory of expiry folders or a directory of month
    folders each containing expiry folders.
    """
    root = Path(root)
    folders = sorted(p for p in root.rglob("*") if p.is_dir()
                     and any(p.glob("*.csv")))
    by_expiry: dict = {}
    reports: list = []
    for folder in folders:
        snaps, report = load_expiry(folder, symbol=symbol)
        reports.append(report)
        if verbose:
            print(report.summary(), flush=True)
        if report.ok:
            by_expiry[folder.name] = snaps
    return by_expiry, reports


# --------------------------------------------------------------------------- #
# Front-month sessions, for training sets
# --------------------------------------------------------------------------- #

def expiry_folders(root: Path) -> dict:
    """Every expiry folder under `root`, keyed by its YYYYMMDD name."""
    root = Path(root)
    return {p.name: p for p in sorted(root.rglob("*"))
            if p.is_dir() and len(p.name) == 8 and p.name.isdigit()
            and any(p.glob("*.csv"))}


def monthly_expiries(names: Iterable[str]) -> list:
    """The last expiry in each calendar month — the monthly contract.

    Weekly contracts sit beside them in the same delivery. The monthly series
    is used so that a "cycle" means what it means in the BankNifty dataset: one
    contract from the day after the previous monthly expiry to its own.
    """
    by_month: dict = {}
    for name in sorted(names):
        by_month[name[:6]] = name            # sorted, so the last one wins
    return [by_month[m] for m in sorted(by_month)]


def front_month_rows(root: Path, symbol: str = "NIFTY",
                     verbose: bool = True) -> dict:
    """Feature rows for each monthly contract, front-month sessions only.

    A session belongs to the monthly contract that expires next: from the day
    after the previous monthly expiry up to and including its own. The first
    contract's window opens 35 calendar days before its expiry, which covers
    the gap from the previous month's expiry without depending on a file that
    was not delivered.

    Returns {expiry_name: (rows, ExpiryReport)}. Expiries that fail validation
    are reported and skipped.
    """
    from datetime import timedelta
    from .features import extract_features

    folders = expiry_folders(root)
    monthly = monthly_expiries(folders)
    out: dict = {}
    prev: Optional[date] = None
    for name in monthly:
        expiry = _expiry_from_name(name)
        start = (prev + timedelta(days=1)) if prev else expiry - timedelta(days=35)
        snaps, report = load_expiry(folders[name], symbol=symbol)
        if verbose:
            print(report.summary(), flush=True)
        prev = expiry
        if not report.ok:
            continue
        snaps = [s for s in snaps if start <= s.ts.date() <= expiry]
        rows = extract_features(snaps)
        out[name] = (rows, report)
        if verbose:
            days = len({r.ts.date() for r in rows})
            print(f"    front month {start} .. {expiry}: {len(snaps):,d} minutes with a "
                  f"forward, {len(rows):,d} with a fitted smile, {days} sessions", flush=True)
    return out
