"""4-sub-tick OHLC feed — approximate intra-minute price action from minute bars.

The close-only feed misses intra-minute spikes, so a 0-DTE 50% stop never sees
the tick that would have triggered it (the source of the ~31% capture gap vs
Quantman). This module keeps each strike's O/H/L/C and expands every minute into
FOUR sub-ticks at :14 / :29 / :44 / :59, ordered by the candle's own direction:

    up candle  (close >= open):  Open -> Low  -> High -> Close
    down candle(close <  open):  Open -> High -> Low  -> Close

The strategy then runs 4× per minute, so its stop can fire on the intra-minute
high (shorts) / low (longs) — matching how a tick engine (and Quantman, which
fills at :14) behaves. The OHLC order within the minute is an assumption, not
real ticks, so this recovers most — not all — of the gap.

Cached to NIFTY_W4_<expiry>.jsonl.gz (separate from the close-only cache).
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Optional
from zoneinfo import ZoneInfo

from engine.dhan import DHAN_SECURITY_ID, DhanClient, _chunks
from engine.feed import MarketSnapshot
from engine.pricing import implied_vol

IST = ZoneInfo("Asia/Kolkata")
SUB_SECONDS = (14, 29, 44, 59)


def _offset_labels(window: int) -> list[str]:
    labs = ["ATM"]
    for i in range(1, window + 1):
        labs += [f"ATM+{i}", f"ATM-{i}"]
    return labs


def _ohlc_path(o: float, h: float, l: float, c: float) -> list[float]:
    """The 4 sub-tick prices for one strike's minute, ordered by direction."""
    if None in (o, h, l, c):
        v = c if c is not None else o
        return [v, v, v, v]
    return [o, l, h, c] if c >= o else [o, h, l, c]


def build_4tick(symbol: str, expiry: date, from_date: str, to_date: str, *,
                expiry_flag: str = "WEEK", step: int = 50, window: int = 10,
                client: Optional[DhanClient] = None) -> list[MarketSnapshot]:
    client = client or DhanClient()
    sec = DHAN_SECURITY_ID[symbol.upper()]
    # epoch -> {"spot": float, "iv": float, "legs": {(ot,strike): (o,h,l,c)}}
    bars: dict[int, dict] = {}
    for opt_type, ot in (("CALL", "CE"), ("PUT", "PE")):
        for lab in _offset_labels(window):
            for f, t in _chunks(from_date, to_date):
                d = client.rolling_option(sec, expiry_flag, 1, lab, opt_type, f, t)
                ts = d.get("timestamp") or []
                o, h, l, c = (d.get("open") or [], d.get("high") or [],
                              d.get("low") or [], d.get("close") or [])
                strike, spot, iv = d.get("strike") or [], d.get("spot") or [], d.get("iv") or []
                for i, epoch in enumerate(ts):
                    b = bars.setdefault(epoch, {"spot": None, "iv": None, "legs": {}})
                    if i < len(strike) and i < len(c):
                        b["legs"][(ot, int(strike[i]))] = (
                            o[i] if i < len(o) else None, h[i] if i < len(h) else None,
                            l[i] if i < len(l) else None, c[i])
                    if i < len(spot):
                        b["spot"] = spot[i]
                    if lab == "ATM" and ot == "CE" and i < len(iv) and iv[i]:
                        b["iv"] = (iv[i] / 100.0) if iv[i] > 1 else iv[i]

    snaps: list[MarketSnapshot] = []
    last_iv = 0.15
    for epoch in sorted(bars):
        b = bars[epoch]
        if b["spot"] is None or not b["legs"]:
            continue
        base = datetime.fromtimestamp(epoch, tz=IST).replace(second=0, microsecond=0)
        spot = b["spot"]
        atm = int(round(spot / step) * step)
        # per-minute ATM IV: prefer Dhan's, else invert BS from the ATM CE close
        iv = b["iv"]
        if not iv:
            ce_atm = b["legs"].get(("CE", atm))
            if ce_atm and ce_atm[3]:
                t_years = max((datetime.combine(expiry, datetime.min.time(), IST)
                               .replace(hour=15, minute=30) - base).total_seconds() / 60.0, 0.0) / (365 * 24 * 60)
                got = implied_vol(ce_atm[3], spot, atm, t_years, 0.065, "CE")
                iv = got if got else last_iv
        iv = iv or last_iv
        last_iv = iv
        paths = {k: _ohlc_path(*ohlc) for k, ohlc in b["legs"].items()}
        for si, sec_off in enumerate(SUB_SECONDS):
            chain = {k: round(p[si], 2) for k, p in paths.items() if p[si] is not None}
            snaps.append(MarketSnapshot(ts=base.replace(second=sec_off), symbol=symbol.upper(),
                                        spot=round(spot, 2), expiry=expiry, chain=chain, atm_iv=iv))
    return snaps
