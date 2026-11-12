"""Generated paths -> option chains -> the snapshots a strategy trades on.

The generator emits, per minute, an index return and the shape of the implied
volatility smile (ATM level, slope, curvature). That is enough to price every
strike: read the smile at the strike's log-moneyness, put the volatility into
Black-Scholes. So a generated session becomes an ordinary list of
`MarketSnapshot`s with a full chain — and any strategy the engine can run, it
can run on a market that never happened.

Real sessions go through exactly the same function, priced from their *fitted*
smiles rather than from traded quotes. That is deliberate: comparing a strategy
on generated markets with the same strategy on real quotes would mix two
differences (the market, and the pricing). Smile-priced history against
smile-priced scenarios differs in one thing only.

Black-Scholes is vectorised here for speed; a test pins it to the engine's
scalar `bs_price` so the two cannot drift apart.
"""

from __future__ import annotations

from datetime import date, datetime, time
from typing import Optional, Sequence

import numpy as np
from scipy.special import ndtr

from engine.feed import MarketSnapshot

from .features import IV_FLOOR

_YEAR_MINUTES = 365 * 24 * 60
TICK = 0.05


def bs_vec(spot: float, strikes: np.ndarray, t: float, rate: float,
           sigma: np.ndarray, call: bool) -> np.ndarray:
    """Black-Scholes over a strike vector. Intrinsic value at or after expiry."""
    strikes = np.asarray(strikes, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    if t <= 0:
        return np.maximum(spot - strikes, 0.0) if call else np.maximum(strikes - spot, 0.0)
    sq = sigma * np.sqrt(t)
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = (np.log(spot / strikes) + (rate + 0.5 * sigma ** 2) * t) / sq
    d2 = d1 - sq
    disc = np.exp(-rate * t)
    if call:
        out = spot * ndtr(d1) - strikes * disc * ndtr(d2)
    else:
        out = strikes * disc * ndtr(-d2) - spot * ndtr(-d1)
    bad = ~(sigma > 0)
    if np.any(bad):
        intrinsic = np.maximum(spot - strikes, 0.0) if call else np.maximum(strikes - spot, 0.0)
        out = np.where(bad, intrinsic, out)
    return out


def smile_iv(a: float, b: float, c: float, k: np.ndarray, k_flat: float,
             iv_floor: float = IV_FLOOR) -> np.ndarray:
    """Vectorised `features.iv_flattened`: quadratic inside +/-k_flat, tangent outside."""
    k = np.asarray(k, dtype=float)
    edge = np.where(k > 0, k_flat, -k_flat)
    inside_iv = a + b * k + c * k * k
    tangent = (a + b * edge + c * edge * edge) + (b + 2.0 * c * edge) * (k - edge)
    iv = np.where(np.abs(k) <= k_flat, inside_iv, tangent)
    return np.maximum(iv, iv_floor)


def t_years(ts: datetime, expiry: date) -> float:
    """The engine's clock: calendar minutes to 15:30 on expiry, per 365-day year."""
    close = datetime.combine(expiry, time(15, 30), ts.tzinfo)
    return max((close - ts).total_seconds() / 60.0, 0.0) / _YEAR_MINUTES


def chain_at(spot: float, t: float, a: float, b: float, c: float, *, step: int = 100,
             half_width: float = 0.06, rate: float = 0.065, k_flat: float = 0.021) -> dict:
    """Every strike on the exchange grid within +/-half_width of spot, both types."""
    lo = int(np.floor(spot * (1 - half_width) / step) * step)
    hi = int(np.ceil(spot * (1 + half_width) / step) * step)
    strikes = np.arange(max(lo, step), hi + step, step, dtype=float)
    iv = smile_iv(a, b, c, np.log(strikes / spot), k_flat)
    chain = {}
    for opt, call in (("CE", True), ("PE", False)):
        prices = np.round(bs_vec(spot, strikes, t, rate, iv, call) / TICK) * TICK
        for k, p in zip(strikes.astype(int), prices):
            if p >= TICK:
                chain[(opt, int(k))] = float(p)
    return chain


def session_snapshots(ts: Sequence, spot: Sequence, atm_iv: Sequence, slope: Sequence,
                      curvature: Sequence, expiry: date, symbol: str, *, step: int = 100,
                      half_width: float = 0.06, rate: float = 0.065,
                      k_flat: float = 0.021) -> list:
    """One session's paths -> one MarketSnapshot per minute, chain included."""
    out = []
    for i, stamp in enumerate(ts):
        when = stamp if isinstance(stamp, datetime) else datetime.fromisoformat(str(stamp))
        s = float(spot[i])
        if not (np.isfinite(s) and s > 0):
            continue
        a, b, c = float(atm_iv[i]), float(slope[i]), float(curvature[i])
        t = t_years(when, expiry)
        out.append(MarketSnapshot(
            ts=when, symbol=symbol, spot=round(s, 2), expiry=expiry,
            chain=chain_at(s, t, a, b, c, step=step, half_width=half_width, rate=rate,
                           k_flat=k_flat),
            atm_iv=max(a, IV_FLOOR), rate=rate))
    return out


def spot_path(s0: float, log_return: Sequence) -> np.ndarray:
    """Index levels from a start level and per-minute log returns (first is 0)."""
    r = np.nan_to_num(np.asarray(log_return, dtype=float))
    return float(s0) * np.exp(np.cumsum(r))
