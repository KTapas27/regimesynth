"""Observability: what the strategy did, and what looked out of pattern.

Every backtest emits a stream of Events so a run can be understood AFTER the
fact without re-reading the trade log. Three sources feed the log:

  * the strategy    — entries, exits (and WHY), rolls, restarts, re-entries;
  * the fills       — which were on real Dhan prices vs BS-modelled, slippage tier;
  * the data + P&L  — session gaps, spot spikes, intraday whipsaws, cost drag.

Severity: INFO (normal), NOTICE (worth knowing — a roll, a modelled fill), WARN
(out of pattern — a whipsaw, a deep-ITM buyback, a data gap, a stop on a spike).

Nothing here touches the core engine; ObservingExecution just subclasses the
engine's ExecutionModel so fills can be tallied.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional

from engine.execution import ExecutionModel

INFO, NOTICE, WARN = "info", "notice", "warn"


@dataclass
class Event:
    ts: Optional[datetime]
    cycle: str
    kind: str                 # dotted: strat.exit_sl, data.spot_spike, exec.modeled_fill ...
    severity: str
    message: str
    data: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"ts": self.ts.isoformat() if self.ts else None, "cycle": self.cycle,
                "kind": self.kind, "severity": self.severity, "message": self.message,
                "data": self.data}


class EventLog:
    def __init__(self) -> None:
        self.events: list[Event] = []
        self.cycle = ""                       # runner sets this per cycle

    def emit(self, kind: str, severity: str, message: str, *,
             ts: Optional[datetime] = None, **data: Any) -> None:
        self.events.append(Event(ts=ts, cycle=self.cycle, kind=kind,
                                 severity=severity, message=message, data=data))

    # convenience
    def info(self, kind, msg, **kw):   self.emit(kind, INFO, msg, **kw)
    def notice(self, kind, msg, **kw): self.emit(kind, NOTICE, msg, **kw)
    def warn(self, kind, msg, **kw):   self.emit(kind, WARN, msg, **kw)

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for e in self.events:
            out[e.severity] = out.get(e.severity, 0) + 1
        return out

    def by_kind(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for e in self.events:
            out[e.kind] = out.get(e.kind, 0) + 1
        return out

    def to_list(self) -> list[dict]:
        return [e.to_dict() for e in self.events]

    def flags(self) -> list[dict]:
        """Just the WARN events — the 'read me' list when reviewing a run."""
        return [e.to_dict() for e in self.events if e.severity == WARN]


class ObservingExecution(ExecutionModel):
    """Same fills as ExecutionModel, but tallies each one by data tier + slippage
    and pushes NOTICE/WARN events for the out-of-pattern ones."""

    def __init__(self, log: EventLog, warn_synthetic: bool = True, **kw):
        super().__init__(**kw)
        self.log = log
        self.warn_synthetic = warn_synthetic
        self.n = 0
        self.n_synthetic = 0
        self.n_itm = 0
        self.slip_rupees = 0.0
        self.premium_rupees = 0.0

    def fill_option(self, side, price, *, spot, strike, opt_type, synthetic):
        filled = super().fill_option(side, price, spot=spot, strike=strike,
                                     opt_type=opt_type, synthetic=synthetic)
        self.n += 1
        intrinsic = max(spot - strike, 0.0) if opt_type == "CE" else max(strike - spot, 0.0)
        itm = (not synthetic) and price > 0 and intrinsic / price > 0.5
        self.n_synthetic += synthetic
        self.n_itm += itm
        self.slip_rupees += abs(filled - price)          # per contract; qty applied by caller scale
        self.premium_rupees += price
        if synthetic and self.warn_synthetic:
            self.log.notice("exec.modeled_fill",
                            f"{side} {opt_type} {int(strike)} priced by BS model "
                            f"(outside Dhan ATM±10 window) @ {filled}")
        elif itm:
            self.log.notice("exec.deep_itm_fill",
                            f"{side} {opt_type} {int(strike)} is intrinsic-heavy "
                            f"(wide book, 0.75% slip) @ {filled}")
        return filled

    def tier_summary(self) -> dict:
        return {"fills": self.n, "modeled": self.n_synthetic, "itm": self.n_itm,
                "real": self.n - self.n_synthetic,
                "modeled_pct": round(100.0 * self.n_synthetic / self.n, 1) if self.n else 0.0,
                "slip_per_contract_pct": round(100.0 * self.slip_rupees / self.premium_rupees, 2)
                if self.premium_rupees else 0.0}


# --------------------------------------------------------------- data scan
def scan_feed(snaps: list, cycle: str, log: EventLog, *,
              spike_pct: float = 2.0, gap_minutes: int = 5) -> None:
    """Flag data oddities BEFORE the strategy trusts the bars: intraday session
    gaps and single-minute spot spikes (candidates for bad ticks or real gaps)."""
    prev = None
    for s in snaps:
        if prev is not None:
            same_day = s.ts.date() == prev.ts.date()
            dm = (s.ts - prev.ts).total_seconds() / 60.0
            if same_day and dm > gap_minutes:
                log.warn("data.session_gap",
                         f"{int(dm)}-min gap in bars ({prev.ts:%d-%b %H:%M} → {s.ts:%H:%M})",
                         ts=s.ts, minutes=int(dm))
            if prev.spot and abs(s.spot / prev.spot - 1.0) * 100 >= spike_pct:
                log.warn("data.spot_spike",
                         f"spot moved {100*(s.spot/prev.spot-1):+.1f}% in one bar "
                         f"({prev.spot:.0f} → {s.spot:.0f})",
                         ts=s.ts, pct=round(100*(s.spot/prev.spot-1), 2))
        prev = s


def review_cycle(*, cycle: str, log: EventLog, mtm_path: list[tuple], base: float,
                 net: float, fees: float, slip: float, legs: int,
                 whipsaw_pct: float = 4.0) -> None:
    """Post-cycle pattern check on the MTM path and the cost drag."""
    if mtm_path:
        lo = min(m for _, m in mtm_path)
        last = mtm_path[-1][1]
        lo_pct = 100.0 * lo / base if base else 0.0
        # whipsaw: dipped past -whipsaw_pct then finished green (a stop here would have hurt)
        if lo_pct <= -whipsaw_pct and last > 0:
            when = next((t for t, m in mtm_path if m == lo), None)
            log.warn("risk.whipsaw",
                     f"MTM dipped to {lo_pct:.1f}% of base"
                     + (f" (~{when:%d-%b})" if when else "")
                     + f" then recovered to +₹{last:,.0f} — an intraday stop here would have cut a winner",
                     low_pct=round(lo_pct, 1), recovered_to=round(last, 0))
    friction = fees + slip
    if net != 0 and friction > 0.5 * abs(net):
        log.warn("acct.high_friction",
                 f"fees+slippage ₹{friction:,.0f} on {legs} legs — "
                 f"{100*friction/abs(net):.0f}% the size of the ₹{net:,.0f} net result",
                 friction=round(friction), net=round(net), legs=legs)


def summarize(log: EventLog) -> dict:
    """Compact digest for the top of a results view."""
    return {"total": len(log.events), "by_severity": log.counts(),
            "by_kind": log.by_kind(), "flags": log.flags()}
