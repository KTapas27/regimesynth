"""SpecStrategy — interprets a StrategySpec bar by bar.

One generic engine.Strategy that reproduces what the hand-coded classes do,
driven purely by data. Semantics are parity-tested against Nifty0DTE (intraday,
per-leg SL + immediate re-entry) and MonthlyStrangle fork A (positional,
overall TP % of credit + SL % of base) in test_parity.py.

Per-bar order of checks (matches the hand-coded strategies):
  1. day/expiry square-off at exit time
  2. entry (once per day for INTRADAY, once per cycle for POSITIONAL)
  3. overall target -> overall stoploss -> trailing lock
  4. rebalance-roll adjustment (spec.adjust), which may restart the strangle
  5. per-leg SL/TP, immediate re-entry on SL while budget remains

Overall SL semantics with restarts: the stoploss is measured on the CYCLE's
cumulative P&L (first entry onward, across restarts) so a bad month's total
loss stays bounded; the target is measured on the CURRENT position vs its own
credit. With a single entry the two are identical, which is what the parity
tests pin down.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

from engine import Context, Leg, MarketSnapshot, Strategy

from .spec import LegSpec, StrategySpec, parse_hm


def bs_delta(spot: float, strike: float, t_years: float, rate: float,
             iv: float, opt_type: str) -> float:
    """Black-Scholes delta (ATM-IV approximation — no skew). PE returned as
    a positive magnitude so 'target delta 0.20' reads the same on both sides."""
    if t_years <= 0 or iv <= 0 or spot <= 0 or strike <= 0:
        if opt_type == "CE":
            return 1.0 if spot > strike else 0.0
        return 1.0 if spot < strike else 0.0
    d1 = (math.log(spot / strike) + (rate + iv * iv / 2) * t_years) / (iv * math.sqrt(t_years))
    n = 0.5 * (1 + math.erf(d1 / math.sqrt(2)))
    return n if opt_type == "CE" else 1.0 - n


@dataclass
class _Slot:
    """Runtime state for one LegSpec."""
    spec: LegSpec
    idx: int
    leg: Optional[Leg] = None
    entries_used: int = 0
    last_strike: Optional[int] = None
    cost_sl: bool = False               # move-SL-to-cost applied to this leg
    awaiting: bool = False              # SAME_STRIKE re-entry armed, waiting for premium to return
    await_price: float = 0.0           # re-sell the strike when its premium <= this (the entry level)


class SpecStrategy(Strategy):
    def __init__(self, spec: StrategySpec, base_override: Optional[float] = None, events=None):
        self.spec = spec.validate()
        self.name = spec.name
        self.entry_hm = parse_hm(spec.entry.time)
        self.exit_hm = parse_hm(spec.exit.time)
        self.intraday = spec.product == "INTRADAY"
        self.base_override = base_override
        self.events = events            # optional EventLog; strategy narrates itself into it
        self.day = None
        self._reset_position()

    def _log(self, kind: str, severity: str, msg: str, snap=None, **data) -> None:
        if self.events is not None:
            self.events.emit(kind, severity, msg, ts=(snap.ts if snap else None), **data)

    # ------------------------------------------------------------------ state
    def _reset_position(self) -> None:
        self.entered = False
        self.done = False
        self.slots = [_Slot(spec=l, idx=i) for i, l in enumerate(self.spec.legs)]
        self.credit = 0.0                # net premium received at entry (sells - buys)
        self.base = 0.0
        self.realized_at_entry = 0.0
        self.peak = 0.0                  # peak overall MTM since entry (for trailing)
        self.locked: Optional[float] = None   # armed trail lock (₹), None until activate
        self.month_anchor: Optional[float] = None   # realized P&L at FIRST entry of the cycle
        self.rolls_done = 0
        self.restarts_done = 0

    # ---------------------------------------------------------------- filters
    def _passes_filters(self, snap: MarketSnapshot) -> bool:
        e = self.spec.entry
        if e.dte is not None and snap.dte() not in e.dte:
            return False
        if e.weekdays is not None and snap.ts.weekday() not in e.weekdays:
            return False
        return True

    # ----------------------------------------------------------------- strikes
    def _resolve_strike(self, snap: MarketSnapshot, leg: LegSpec) -> Optional[int]:
        mode, v, step = leg.strike.mode, leg.strike.value, self.spec.step
        if mode == "ATM_OFFSET":
            return snap.atm(step) + int(v) * step
        if mode == "PREMIUM_NEAREST":
            return snap.nearest_by_premium(leg.opt_type, v)
        if mode in ("PREMIUM_GE", "PREMIUM_LE"):
            cands = [(k, p) for (ot, k), p in snap.chain.items() if ot == leg.opt_type]
            if mode == "PREMIUM_GE":
                cands = [c for c in cands if c[1] >= v]
                return min(cands, key=lambda c: c[1])[0] if cands else None
            cands = [c for c in cands if c[1] <= v]
            return max(cands, key=lambda c: c[1])[0] if cands else None
        if mode == "PCT_OTM":
            away = 1 + v / 100.0 if leg.opt_type == "CE" else 1 - v / 100.0
            return int(round(snap.spot * away / step) * step)
        if mode == "DELTA":
            iv = snap.atm_iv or 0.15
            t = snap._t_years()
            atm = snap.atm(step)
            best, best_err = None, None
            for i in range(-40, 41):
                k = atm + i * step
                if k <= 0:
                    continue
                err = abs(bs_delta(snap.spot, k, t, snap.rate, iv, leg.opt_type) - v)
                if best_err is None or err < best_err:
                    best, best_err = k, err
            return best
        return None

    # ------------------------------------------------------------------- entry
    def _enter_slot(self, ctx: Context, snap: MarketSnapshot, slot: _Slot) -> Optional[Leg]:
        ls = slot.spec
        if ls.reentry.mode == "SAME_STRIKE" and slot.last_strike is not None:
            strike = slot.last_strike
        else:
            strike = self._resolve_strike(snap, ls)
        if strike is None:
            return None
        leg = ctx.portfolio.enter(snap, ls.opt_type, strike, ls.action, ctx.qty(ls.lots),
                                  tag=f"{ls.action.lower()}_{ls.opt_type.lower()}{slot.idx}#{slot.entries_used}")
        if leg is not None:
            slot.leg = leg
            slot.entries_used += 1
            slot.last_strike = strike
        return leg

    def _enter_all(self, ctx: Context, snap: MarketSnapshot) -> None:
        for slot in self.slots:
            self._enter_slot(ctx, snap, slot)
        sgn = {"SELL": 1, "BUY": -1}
        self.credit = sum(sgn[s.leg.side] * s.leg.entry_price * s.leg.qty
                          for s in self.slots if s.leg is not None)
        self.base = self.base_override or ctx.portfolio.initial_capital
        self.realized_at_entry = ctx.portfolio.realized_pnl
        first = self.month_anchor is None
        if first:
            self.month_anchor = self.realized_at_entry
        self.peak = 0.0
        self.locked = None
        self.entered = True
        opened = [(s.leg.side, s.leg.opt_type, s.leg.strike, round(s.leg.entry_price, 2))
                  for s in self.slots if s.leg is not None]
        missing = [s.spec.opt_type for s in self.slots if s.leg is None]
        self._log("strat.entry", "info",
                  f"{'entered' if first else 're-entered'} {len(opened)} legs, "
                  f"net credit ₹{self.credit:,.0f}: " +
                  ", ".join(f"{sd} {ot} {k}@{p}" for sd, ot, k, p in opened),
                  snap=snap, legs=opened, credit=round(self.credit))
        if missing:
            self._log("strat.leg_unpriceable", "warn",
                      f"could not open {missing} — no price at those strikes "
                      "(outside data, no IV for fallback)", snap=snap, sides=missing)
        # structural check: a short CE+PE meant as a strangle should sit OTM and
        # not cross. If the CE strike is below the PE strike it is an inverted
        # 'guts' (both legs ITM) — a very different risk profile; flag it.
        ce = next((s.leg for s in self.slots if s.leg and s.leg.side == "SELL"
                   and s.leg.opt_type == "CE"), None)
        pe = next((s.leg for s in self.slots if s.leg and s.leg.side == "SELL"
                   and s.leg.opt_type == "PE"), None)
        if ce and pe and ce.strike < pe.strike:
            self._log("strat.inverted_strangle", "warn",
                      f"short legs are INVERTED (guts): CE {ce.strike} < PE {pe.strike} — "
                      f"both ITM at spot {snap.spot:.0f}; max profit is capped at "
                      f"credit − width ({ce.strike}–{pe.strike})", snap=snap,
                      ce=ce.strike, pe=pe.strike, spot=round(snap.spot))

    # ----------------------------------------------------------------- overall
    def _amount(self, rtype: str, value: float) -> float:
        if rtype == "rupees":
            return value
        if rtype == "pct_of_base":
            return value / 100.0 * self.base
        return value / 100.0 * self.credit           # pct_of_credit

    def _overall_checks(self, ctx: Context, snap: MarketSnapshot) -> bool:
        """Target / stoploss / trailing on the position's combined MTM.
        Returns True if the position was closed."""
        o = self.spec.overall
        if not (o.target or o.stoploss or o.trail):
            return False
        pnl = (ctx.portfolio.realized_pnl - self.realized_at_entry) + ctx.portfolio.unrealized(snap)

        if o.target:
            amt = self._amount(o.target.type, o.target.value)
            if amt > 0 and pnl >= amt:
                self._log("strat.exit_target", "info",
                          f"overall target hit: MTM +₹{pnl:,.0f} ≥ {o.target.value}"
                          f"% {'of credit' if o.target.type=='pct_of_credit' else 'of base'}",
                          snap=snap, pnl=round(pnl))
                self._close(ctx, snap)
                return True
        if o.stoploss:
            # measured on the cycle's CUMULATIVE P&L so restarts can't reset the
            # loss budget (identical to `pnl` when there was a single entry)
            cum = (ctx.portfolio.realized_pnl - (self.month_anchor or self.realized_at_entry)) \
                + ctx.portfolio.unrealized(snap)
            if cum <= -self._amount(o.stoploss.type, o.stoploss.value):
                self._log("strat.exit_stoploss", "warn",
                          f"overall stop hit: cumulative MTM ₹{cum:,.0f} ≤ −{o.stoploss.value}"
                          f"% of base — position closed", snap=snap, pnl=round(cum))
                self._close(ctx, snap)
                return True
        if o.trail:
            t = o.trail
            self.peak = max(self.peak, pnl)
            activate = self._amount(t.type, t.activate)
            if self.locked is None and self.peak >= activate:
                self.locked = self._amount(t.type, t.lock)
            if self.locked is not None:
                lock = self._amount(t.type, t.lock)
                if t.step_gain is not None:
                    gain = self._amount(t.type, t.step_gain)
                    raise_ = self._amount(t.type, t.step_raise)
                    steps = int((self.peak - activate) / gain) if gain > 0 else 0
                    lock += max(steps, 0) * raise_
                self.locked = max(self.locked, lock)
                if pnl <= self.locked:
                    self._log("strat.exit_trail", "info",
                              f"trailing lock hit: MTM +₹{pnl:,.0f} fell to the locked "
                              f"+₹{self.locked:,.0f} (peak was +₹{self.peak:,.0f})",
                              snap=snap, pnl=round(pnl), peak=round(self.peak))
                    self._close(ctx, snap)
                    return True
        return False

    # ---------------------------------------------------------------- per-leg
    def _leg_sl_price(self, slot: _Slot) -> Optional[float]:
        leg, ls = slot.leg, slot.spec
        if slot.cost_sl:                             # moved to cost: breakeven stop
            return leg.entry_price
        if ls.sl_pct is None:
            return None
        f = ls.sl_pct / 100.0
        return leg.entry_price * (1 + f) if leg.side == "SELL" else leg.entry_price * (1 - f)

    def _leg_checks(self, ctx: Context, snap: MarketSnapshot) -> None:
        for slot in self.slots:
            leg, ls = slot.leg, slot.spec
            if leg is None or not leg.is_open:
                continue
            p = snap.price(leg.opt_type, leg.strike)
            if p is None:
                continue
            short = leg.side == "SELL"
            sl = self._leg_sl_price(slot)
            sl_hit = sl is not None and (p >= sl if short else p <= sl)
            tp_hit = False
            if not sl_hit and ls.tp_pct is not None:
                f = ls.tp_pct / 100.0
                tp_hit = p <= leg.entry_price * (1 - f) if short else p >= leg.entry_price * (1 + f)
            if not (sl_hit or tp_hit):
                continue
            ctx.portfolio.exit(snap, leg)
            slot.leg = None
            if sl_hit:
                self._log("strat.leg_sl", "notice",
                          f"{leg.opt_type} {leg.strike} leg stopped: {p} ≥ {leg.entry_price}×"
                          f"(1+{ls.sl_pct}%){' [at-cost]' if slot.cost_sl else ''}",
                          snap=snap, strike=leg.strike, ot=leg.opt_type)
                if self.spec.overall.move_sl_to_cost:
                    for other in self.slots:
                        if other is not slot and other.leg is not None and other.leg.is_open:
                            other.cost_sl = True
                            self._log("strat.move_sl_to_cost", "notice",
                                      f"{other.leg.opt_type} {other.leg.strike} SL tightened to "
                                      "breakeven after the other leg stopped", snap=snap)
                if slot.entries_used <= ls.reentry.count:    # budget = original + count
                    if ls.reentry.mode == "SAME_STRIKE":
                        # Quantman-style: wait, then re-sell the SAME strike once its
                        # premium decays back to the level we first sold it at.
                        slot.awaiting = True
                        slot.await_price = leg.entry_price
                        slot.last_strike = leg.strike
                        self._log("strat.reentry_armed", "notice",
                                  f"{leg.opt_type} {leg.strike} armed for re-entry when its "
                                  f"premium returns to ≤ {leg.entry_price}", snap=snap)
                    else:
                        self._log("strat.reentry", "notice",
                                  f"re-entering {ls.opt_type} leg immediately (#{slot.entries_used} "
                                  f"of {ls.reentry.count})", snap=snap)
                        self._enter_slot(ctx, snap, slot)    # REAPPLY: immediate, re-pick strike
            else:
                self._log("strat.leg_tp", "info",
                          f"{leg.opt_type} {leg.strike} leg took profit: {p} ≤ {leg.entry_price}×"
                          f"(1−{ls.tp_pct}%)", snap=snap)

    def _deferred_reentry(self, ctx: Context, snap: MarketSnapshot) -> None:
        """Fire any armed SAME_STRIKE re-entries whose premium has returned."""
        for slot in self.slots:
            if not slot.awaiting:
                continue
            p = snap.price(slot.spec.opt_type, slot.last_strike)
            if p is not None and p <= slot.await_price:
                slot.awaiting = False
                self._log("strat.reentry", "notice",
                          f"deferred re-entry: {slot.spec.opt_type} {slot.last_strike} premium "
                          f"back to {p} (≤ {slot.await_price}) — re-selling same strike", snap=snap)
                self._enter_slot(ctx, snap, slot)            # SAME_STRIKE uses last_strike

    # -------------------------------------------------- rebalance-roll adjust
    def _open_short(self, ot: str) -> Optional[_Slot]:
        return next((s for s in self.slots
                     if s.spec.action == "SELL" and s.spec.opt_type == ot
                     and s.leg is not None and s.leg.is_open), None)

    def _adjust_checks(self, ctx: Context, snap: MarketSnapshot) -> bool:
        """The PDF rule. Returns True when the position was rolled, restarted
        or closed this bar (skip further checks)."""
        a = self.spec.adjust
        ce, pe = self._open_short("CE"), self._open_short("PE")
        if ce is None or pe is None:
            return False
        p_ce = snap.price("CE", ce.leg.strike)
        p_pe = snap.price("PE", pe.leg.strike)
        if p_ce is None or p_pe is None:
            return False
        if p_ce <= p_pe:
            low, high, p_low, p_high, low_ot = ce, pe, p_ce, p_pe, "CE"
        else:
            low, high, p_low, p_high, low_ot = pe, ce, p_pe, p_ce, "PE"
        if p_high < a.min_high_premium or p_low > a.trigger_ratio * p_high:
            return False
        if self.rolls_done >= a.max_rolls:
            return False

        # strike whose premium is nearest target_frac * p_high, on the decayed side
        target_prem = a.target_frac * p_high
        step, atm = self.spec.step, snap.atm(self.spec.step)
        other = high.leg.strike
        best, best_err = None, None
        for i in range(-40, 41):
            k = atm + i * step
            if k <= 0:
                continue
            p = snap.price(low_ot, k)
            if p is None:
                continue
            err = abs(p - target_prem)
            if best_err is None or err < best_err:
                best, best_err = k, err
        if best is None:
            return False

        # As practiced (verified against the user's AlgoTest snapshots, Oct-2025):
        # a roll may land ON the other short's strike, forming a straddle, and the
        # position is held. Only when a LATER trigger would need to roll BEYOND the
        # other strike — which includes any trigger while already straddled — is
        # the trade exited and (on RESTART) a fresh strangle opened.
        beyond = (best < other) if low_ot == "CE" else (best > other)
        if beyond and low.leg.strike == other:           # straddle already; wants to cross
            self._log("strat.straddle_break", "notice",
                      f"already a straddle at {other} and the {low_ot} wants to roll "
                      f"beyond it (spot {snap.spot:.0f}) — exiting the trade", snap=snap)
            self._close(ctx, snap)
            if a.on_straddle == "RESTART" and self.restarts_done < a.max_restarts:
                self.restarts_done += 1
                self.done = False
                self.rolls_done = 0                      # fresh position, fresh roll budget
                self.slots = [_Slot(spec=l, idx=i, entries_used=self.restarts_done)
                              for i, l in enumerate(self.spec.legs)]
                self._log("strat.restart", "notice",
                          f"restarting a fresh strangle (#{self.restarts_done} of "
                          f"{a.max_restarts}) at the new market", snap=snap)
                self._enter_all(ctx, snap)               # fresh strangle, same rules
            return True
        target = other if beyond else best               # clamp to the straddle strike
        if target == low.leg.strike:
            return False                                 # no better strike exists yet

        from_strike = low.leg.strike
        ctx.portfolio.exit(snap, low.leg)                # book the decayed short...
        self.rolls_done += 1
        leg = ctx.portfolio.enter(snap, low_ot, target, "SELL", low.leg.qty,
                                  tag=f"roll_{low_ot.lower()}#{self.rolls_done}")
        low.leg = leg                                    # ...and re-sell nearer the market
        if leg is not None:
            low.last_strike = target
        is_straddle = target == other
        self._log("strat.roll", "notice",
                  f"rolled the decayed {low_ot} {from_strike} → {target} (target premium "
                  f"~{round(target_prem)}, roll #{self.rolls_done})"
                  + (" — now a SHORT STRADDLE, held" if is_straddle else ""),
                  snap=snap, side=low_ot, frm=from_strike, to=target,
                  roll_no=self.rolls_done, straddle=is_straddle)
        return True

    # ------------------------------------------------------------------- close
    def _close(self, ctx: Context, snap: MarketSnapshot) -> None:
        ctx.portfolio.exit_all(snap)
        for slot in self.slots:
            slot.leg = None
        self.done = True

    # -------------------------------------------------------------------- loop
    def on_bar(self, ctx: Context, snap: MarketSnapshot) -> None:
        if self.intraday and snap.ts.date() != self.day:
            if any(l.is_open for l in ctx.portfolio.open_legs):
                ctx.portfolio.exit_all(snap)         # safety: data gap ate the 15:20 bar
            self.day = snap.ts.date()
            self._reset_position()

        if self.done:
            return
        hm = (snap.ts.hour, snap.ts.minute)

        if self.intraday:
            if not self._passes_filters(snap):
                return
            if hm >= self.exit_hm:
                if self.entered:
                    self._log("strat.exit_time", "info",
                              f"intraday square-off at {self.spec.exit.time}", snap=snap)
                self._close(ctx, snap)
                return
        elif self.entered and snap.dte() <= 0 and hm >= self.exit_hm:
            self._log("strat.exit_expiry", "info",
                      f"expiry-day square-off at {self.spec.exit.time}", snap=snap)
            self._close(ctx, snap)                   # positional: expiry-day square-off
            return

        if not self.entered:
            if hm >= self.entry_hm and (self.intraday or self._passes_filters(snap)):
                self._enter_all(ctx, snap)
            return

        if self._overall_checks(ctx, snap):
            return
        if self.spec.adjust and self._adjust_checks(ctx, snap):
            return
        self._leg_checks(ctx, snap)
        self._deferred_reentry(ctx, snap)       # SAME_STRIKE: re-sell when premium returns
