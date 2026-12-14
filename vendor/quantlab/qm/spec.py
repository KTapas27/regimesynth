"""Declarative strategy model — the JSON a UI-built strategy compiles to.

A StrategySpec is plain data, round-trippable to JSON, validated with friendly
messages. The executor (qm.executor.SpecStrategy) interprets it bar by bar; this
module knows nothing about feeds or portfolios.

Semantics follow Quantman where they overlap (verified against the hand-coded
strategies in ~/banknifty-backtest/strategies/):
  * per-leg SL/TP are % of that leg's ENTRY PREMIUM;
  * re-entry re-applies the leg's strike rule IMMEDIATELY on its SL (REAPPLY),
    budget = original + count;
  * overall target/stoploss are ₹, % of base (capital/margin) or % of credit;
  * trailing = lock-profit at `activate`, then raise the lock `step_raise` for
    every further `step_gain` of peak profit.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

STRIKE_STEP = {"NIFTY": 50, "BANKNIFTY": 100, "SENSEX": 100}

PRODUCTS = ("INTRADAY", "POSITIONAL")
EXPIRIES = ("WEEK", "MONTH")
OPT_TYPES = ("CE", "PE")
ACTIONS = ("BUY", "SELL")
STRIKE_MODES = ("ATM_OFFSET", "PREMIUM_NEAREST", "PREMIUM_GE", "PREMIUM_LE", "PCT_OTM", "DELTA")
ADJUST_TYPES = ("REBALANCE_ROLL",)
ON_STRADDLE = ("RESTART", "EXIT")
REENTRY_MODES = ("REAPPLY", "SAME_STRIKE")
RISK_TYPES = ("rupees", "pct_of_base", "pct_of_credit")
TRAIL_TYPES = ("rupees", "pct_of_base")

_TIME_RE = re.compile(r"^([01]?\d|2[0-3]):([0-5]\d)$")
_NAME_RE = re.compile(r"^[A-Za-z0-9_\- ]{1,60}$")


class SpecError(ValueError):
    """Validation failure with a user-facing message."""


def parse_hm(s: str, what: str = "time") -> tuple[int, int]:
    m = _TIME_RE.match(s.strip())
    if not m:
        raise SpecError(f"{what} must be HH:MM (24h), got {s!r}")
    return int(m.group(1)), int(m.group(2))


# --------------------------------------------------------------------- pieces
@dataclass
class StrikeRule:
    mode: str = "ATM_OFFSET"
    value: float = 0.0          # ATM_OFFSET: signed strikes (+ = higher strike);
                                # PREMIUM_*: ₹; PCT_OTM: % of spot away from ATM (+ = OTM)

    def validate(self, where: str) -> None:
        if self.mode not in STRIKE_MODES:
            raise SpecError(f"{where}: strike mode must be one of {STRIKE_MODES}, got {self.mode!r}")
        if self.mode.startswith("PREMIUM") and self.value <= 0:
            raise SpecError(f"{where}: premium target must be > 0")
        if self.mode == "ATM_OFFSET" and abs(self.value) > 30:
            raise SpecError(f"{where}: ATM offset beyond ±30 strikes is surely a mistake")
        if self.mode == "DELTA" and not 0.01 <= self.value <= 0.95:
            raise SpecError(f"{where}: delta target must be 0.01-0.95 (e.g. 0.20)")


@dataclass
class ReEntryRule:
    count: int = 0              # extra entries allowed after the leg's SL
    mode: str = "REAPPLY"

    def validate(self, where: str) -> None:
        if self.mode not in REENTRY_MODES:
            raise SpecError(f"{where}: re-entry mode must be one of {REENTRY_MODES}")
        if not 0 <= int(self.count) <= 10:
            raise SpecError(f"{where}: re-entry count must be 0-10")


@dataclass
class LegSpec:
    opt_type: str = "CE"
    action: str = "SELL"
    lots: int = 1
    strike: StrikeRule = field(default_factory=StrikeRule)
    sl_pct: Optional[float] = None      # % of entry premium (50 = exit short at 1.5x)
    tp_pct: Optional[float] = None      # % of entry premium
    reentry: ReEntryRule = field(default_factory=ReEntryRule)

    def validate(self, i: int) -> None:
        where = f"leg {i + 1}"
        if self.opt_type not in OPT_TYPES:
            raise SpecError(f"{where}: opt_type must be CE or PE")
        if self.action not in ACTIONS:
            raise SpecError(f"{where}: action must be BUY or SELL")
        if not 1 <= int(self.lots) <= 100:
            raise SpecError(f"{where}: lots must be 1-100")
        self.strike.validate(where)
        for label, v in (("sl_pct", self.sl_pct), ("tp_pct", self.tp_pct)):
            if v is not None and not 0 < v <= 1000:
                raise SpecError(f"{where}: {label} must be in (0, 1000]")
        if self.action == "BUY" and self.tp_pct is not None and self.tp_pct > 10000:
            raise SpecError(f"{where}: tp_pct too large")
        self.reentry.validate(where)
        if self.reentry.count and self.sl_pct is None:
            raise SpecError(f"{where}: re-entry needs a per-leg SL (it re-enters on that SL)")


@dataclass
class RiskRule:
    type: str = "rupees"
    value: float = 0.0

    def validate(self, where: str) -> None:
        if self.type not in RISK_TYPES:
            raise SpecError(f"{where}: type must be one of {RISK_TYPES}")
        if self.value <= 0:
            raise SpecError(f"{where}: value must be > 0")


@dataclass
class TrailRule:
    type: str = "rupees"        # units for all four numbers
    activate: float = 0.0       # profit level that arms the trail
    lock: float = 0.0           # profit locked once armed
    step_gain: Optional[float] = None    # every further `step_gain` of peak profit…
    step_raise: Optional[float] = None   # …raises the lock by `step_raise`

    def validate(self) -> None:
        if self.type not in TRAIL_TYPES:
            raise SpecError(f"overall trail: type must be one of {TRAIL_TYPES}")
        if self.activate <= 0 or self.lock < 0:
            raise SpecError("overall trail: activate must be > 0 and lock >= 0")
        if self.lock > self.activate:
            raise SpecError("overall trail: lock cannot exceed activate")
        if (self.step_gain is None) != (self.step_raise is None):
            raise SpecError("overall trail: step_gain and step_raise go together")
        if self.step_gain is not None and (self.step_gain <= 0 or self.step_raise <= 0):
            raise SpecError("overall trail: step values must be > 0")


@dataclass
class OverallRule:
    target: Optional[RiskRule] = None
    stoploss: Optional[RiskRule] = None
    trail: Optional[TrailRule] = None
    move_sl_to_cost: bool = False

    def validate(self) -> None:
        if self.target:
            self.target.validate("overall target")
        if self.stoploss:
            self.stoploss.validate("overall stoploss")
            if self.stoploss.type == "pct_of_credit":
                raise SpecError("overall stoploss: pct_of_credit only makes sense for the target")
        if self.trail:
            self.trail.validate()


@dataclass
class AdjustRule:
    """Strangle rebalance (the PDF rule, as practiced): when one short's premium
    decays to `trigger_ratio` of the other's, roll it to the strike whose premium
    is `target_frac` of the richer side. The roll may land ON the other short's
    strike (forming a straddle, which is held). When a trigger would need to roll
    BEYOND the other strike — i.e. the position is already a straddle and premiums
    diverge again — the trade is exited and, with on_straddle=RESTART, a fresh
    strangle is opened by the original entry rules (roll budget resets)."""
    type: str = "REBALANCE_ROLL"
    trigger_ratio: float = 0.25
    target_frac: float = 0.50
    on_straddle: str = "RESTART"
    max_rolls: int = 12              # per position (resets on restart)
    max_restarts: int = 3            # fresh strangles per cycle after straddle exits
    min_high_premium: float = 20.0   # don't roll noise when both legs are pennies

    def validate(self) -> None:
        if self.type not in ADJUST_TYPES:
            raise SpecError(f"adjust: type must be one of {ADJUST_TYPES}")
        if not 0.05 <= self.trigger_ratio < 1:
            raise SpecError("adjust: trigger_ratio must be in [0.05, 1)")
        if not 0.05 <= self.target_frac <= 1:
            raise SpecError("adjust: target_frac must be in [0.05, 1]")
        if self.trigger_ratio >= self.target_frac:
            raise SpecError("adjust: trigger_ratio must be below target_frac "
                            "(roll the decayed leg back UP toward balance)")
        if self.on_straddle not in ON_STRADDLE:
            raise SpecError(f"adjust: on_straddle must be one of {ON_STRADDLE}")
        if not 0 <= int(self.max_rolls) <= 30 or not 0 <= int(self.max_restarts) <= 10:
            raise SpecError("adjust: max_rolls 0-30, max_restarts 0-10")


@dataclass
class EntryRule:
    time: str = "09:20"
    dte: Optional[list[int]] = None      # trade/enter only on these days-to-expiry
    weekdays: Optional[list[int]] = None  # 0=Mon .. 4=Fri

    def validate(self) -> None:
        parse_hm(self.time, "entry time")
        if self.dte is not None and (not self.dte or any(not 0 <= int(d) <= 40 for d in self.dte)):
            raise SpecError("entry dte filter: values must be 0-40 (empty list not allowed)")
        if self.weekdays is not None and (not self.weekdays or any(not 0 <= int(w) <= 4 for w in self.weekdays)):
            raise SpecError("entry weekdays: values must be 0 (Mon) - 4 (Fri)")


@dataclass
class ExitRule:
    time: str = "15:20"

    def validate(self) -> None:
        parse_hm(self.time, "exit time")


# ----------------------------------------------------------------- the spec
@dataclass
class StrategySpec:
    name: str = "untitled"
    underlying: str = "NIFTY"
    product: str = "INTRADAY"
    expiry: str = "WEEK"
    entry: EntryRule = field(default_factory=EntryRule)
    exit: ExitRule = field(default_factory=ExitRule)
    overall: OverallRule = field(default_factory=OverallRule)
    adjust: Optional[AdjustRule] = None
    legs: list[LegSpec] = field(default_factory=list)
    version: int = 1

    @property
    def step(self) -> int:
        return STRIKE_STEP[self.underlying]

    def validate(self) -> "StrategySpec":
        if not _NAME_RE.match(self.name or ""):
            raise SpecError("name: 1-60 chars, letters/digits/space/_/- only")
        if self.underlying not in STRIKE_STEP:
            raise SpecError(f"underlying must be one of {tuple(STRIKE_STEP)}")
        if self.product not in PRODUCTS:
            raise SpecError(f"product must be one of {PRODUCTS}")
        if self.expiry not in EXPIRIES:
            raise SpecError(f"expiry must be one of {EXPIRIES}")
        self.entry.validate()
        self.exit.validate()
        if parse_hm(self.entry.time) >= parse_hm(self.exit.time):
            raise SpecError("entry time must be before exit time")
        self.overall.validate()
        if not self.legs:
            raise SpecError("add at least one leg")
        if len(self.legs) > 8:
            raise SpecError("max 8 legs")
        for i, leg in enumerate(self.legs):
            leg.validate(i)
        if self.overall.target and self.overall.target.type == "pct_of_credit" \
                and all(l.action == "BUY" for l in self.legs):
            raise SpecError("pct_of_credit target needs at least one SELL leg (net credit)")
        if self.adjust:
            self.adjust.validate()
            shorts = [(l.opt_type) for l in self.legs if l.action == "SELL"]
            if sorted(shorts) != ["CE", "PE"]:
                raise SpecError("adjust (rebalance roll) needs exactly one SELL CE and one "
                                "SELL PE leg — it rolls between the two shorts")
            if self.product != "POSITIONAL":
                raise SpecError("adjust (rebalance roll) is for POSITIONAL strategies")
        return self

    # ------------------------------------------------------------- serialization
    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "StrategySpec":
        def opt(klass, v):
            return klass(**v) if v else None

        try:
            overall = d.get("overall") or {}
            spec = cls(
                name=d.get("name", "untitled"),
                underlying=d.get("underlying", "NIFTY"),
                product=d.get("product", "INTRADAY"),
                expiry=d.get("expiry", "WEEK"),
                entry=EntryRule(**(d.get("entry") or {})),
                exit=ExitRule(**(d.get("exit") or {})),
                overall=OverallRule(
                    target=opt(RiskRule, overall.get("target")),
                    stoploss=opt(RiskRule, overall.get("stoploss")),
                    trail=opt(TrailRule, overall.get("trail")),
                    move_sl_to_cost=bool(overall.get("move_sl_to_cost", False)),
                ),
                adjust=opt(AdjustRule, d.get("adjust")),
                legs=[
                    LegSpec(
                        opt_type=l.get("opt_type", "CE"),
                        action=l.get("action", "SELL"),
                        lots=int(l.get("lots", 1)),
                        strike=StrikeRule(**(l.get("strike") or {})),
                        sl_pct=l.get("sl_pct"),
                        tp_pct=l.get("tp_pct"),
                        reentry=ReEntryRule(**(l.get("reentry") or {})),
                    )
                    for l in (d.get("legs") or [])
                ],
                version=int(d.get("version", 1)),
            )
        except TypeError as e:                       # unknown key etc.
            raise SpecError(f"malformed spec: {e}")
        return spec.validate()

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "StrategySpec":
        return cls.from_dict(json.loads(Path(path).read_text()))
