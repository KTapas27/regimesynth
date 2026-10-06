"""Snapshots -> model features.

The generator does not learn raw option premiums. It learns three numbers per
minute, plus the clock:

    log_return   — spot move since the previous minute
    atm_iv       — implied volatility at the money (the "fear" level)
    slope        — first-order skew in log-moneyness
    curvature    — second-order term (bounded; flattens in the wings)
    tau          — time to expiry in years

Those come from fitting a quadratic to the implied-volatility smile at each
minute:  iv(k) = atm_iv + slope*k + curvature*k^2,  k = ln(strike / spot).

Only out-of-the-money options are inverted. Deep in-the-money premiums are
almost entirely intrinsic value, so inverting them amplifies rounding noise
into nonsense volatilities.

Input is any iterable of MarketSnapshot, so this works identically on real
cached data, MockFeed, or generated paths. No vendor appears anywhere here.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, time
from typing import Iterable, Iterator, Optional

import numpy as np

from engine.feed import MarketSnapshot
from engine.pricing import implied_vol

# The engine measures time to expiry in calendar minutes per 365-day year.
# Mirrored here so features line up exactly with how the backtester prices.
_YEAR_MINUTES = 365 * 24 * 60

# Strikes beyond this |log-moneyness| are ignored when fitting. Far strikes are
# thinly traded, and their quotes are dominated by spread rather than by any
# view on volatility.
K_MAX_FIT = 0.10

# A quadratic through fewer points than this is fitting noise.
MIN_STRIKES = 5

# Premiums below this are mostly tick rounding. Inverting them produces
# volatilities that swing wildly for no market reason, and because those
# strikes sit farthest from the money they exert the most leverage on the
# quadratic's curvature term. This bites hardest in the last hours before
# expiry — which is precisely the regime the strategies trade, so the fix is to
# drop the unusable *strikes* rather than the expiry session itself.
MIN_PREMIUM = 1.0

# A fit worse than this is not describing a smile. Dropping the minute is
# honest; keeping it would feed the generator noise dressed up as structure.
MAX_RMSE = 0.02


def iv_quadratic(a: float, b: float, c: float, k: float) -> float:
    """The raw fitted smile at log-moneyness k. Valid only inside the window."""
    return a + b * k + c * k * k


IV_FLOOR = 0.005


def iv_flattened(a: float, b: float, c: float, k: float, k_flat: float,
                 iv_floor: float = IV_FLOOR) -> float:
    """The smile with a linear asymptote past |k_flat|, floored above zero.

    Left unbounded, a quadratic sends implied volatility to infinity in the
    wings, which Lee's moment formula forbids: total implied variance can grow
    at most linearly in |k| at extreme strikes. Beyond the traded window the
    curve therefore continues along its own tangent instead of curling upward.

    The floor matters in the other direction. A real smile slopes downward as
    strikes rise (puts cost more than calls), so a straight tangent extended far
    enough crosses zero and starts quoting negative volatility — an artefact of
    extrapolating a local fit, not a market. Clamping keeps the wing positive.
    SVI, the target formulation, enforces this properly rather than by clamping:
    its wings are linear in total variance with non-negative slopes, so they
    cannot cross zero at all.

    Inside the window none of this changes anything. It matters when a large
    synthetic move drags a held strike out past the window — exactly the stress
    case the generator exists to produce.
    """
    if abs(k) <= k_flat:
        return max(iv_quadratic(a, b, c, k), iv_floor)
    edge = k_flat if k > 0 else -k_flat
    value = iv_quadratic(a, b, c, edge)
    slope = b + 2.0 * c * edge
    return max(value + slope * (k - edge), iv_floor)


@dataclass
class SmileFit:
    """A quadratic fitted to one minute's volatility smile."""
    atm_iv: float
    slope: float
    curvature: float
    n_strikes: int
    rmse: float

    def iv_at(self, k: float) -> float:
        """Implied volatility at log-moneyness k, inside the fitted window."""
        return iv_quadratic(self.atm_iv, self.slope, self.curvature, k)

    def iv_flat(self, k: float, k_flat: float = K_MAX_FIT) -> float:
        """Implied volatility at k, with the wings flattened to a linear tail."""
        return iv_flattened(self.atm_iv, self.slope, self.curvature, k, k_flat)


@dataclass
class FeatureRow:
    """One minute of everything the generator needs to reproduce."""
    ts: datetime
    spot: float
    log_return: float
    tau: float
    atm_iv: float
    slope: float
    curvature: float
    n_strikes: int


def tau_years(snap: MarketSnapshot) -> float:
    """Time to expiry in years, using the engine's own convention."""
    close = datetime.combine(snap.expiry, time(15, 30), snap.ts.tzinfo)
    return max((close - snap.ts).total_seconds() / 60.0, 0.0) / _YEAR_MINUTES


def fit_smile(snap: MarketSnapshot, k_max: float = K_MAX_FIT,
              min_strikes: int = MIN_STRIKES, min_premium: float = MIN_PREMIUM,
              max_rmse: float = MAX_RMSE) -> Optional[SmileFit]:
    """Fit iv(k) = a + b*k + c*k^2 across the out-of-the-money chain.

    Returns None when the minute carries too little information to fit —
    at expiry, when the chain is too thin, or when the surviving points do not
    describe a smile well enough to be worth keeping.
    """
    tau = tau_years(snap)
    if tau <= 0 or snap.spot <= 0:
        return None

    ks: list[float] = []
    ivs: list[float] = []
    for (opt_type, strike), premium in snap.chain.items():
        if strike <= 0 or premium is None or premium < min_premium:
            continue
        k = float(np.log(strike / snap.spot))
        if abs(k) > k_max:
            continue
        # Out-of-the-money only: calls above spot, puts below.
        if (opt_type == "CE" and k < 0) or (opt_type == "PE" and k > 0):
            continue
        iv = implied_vol(premium, snap.spot, strike, tau, snap.rate, opt_type)
        if iv is None:
            continue
        ks.append(k)
        ivs.append(iv)

    if len(ks) < min_strikes:
        return None

    k_arr = np.asarray(ks, dtype=float)
    iv_arr = np.asarray(ivs, dtype=float)
    # polyfit returns highest power first.
    c, b, a = np.polyfit(k_arr, iv_arr, 2)
    resid = iv_arr - (a + b * k_arr + c * k_arr ** 2)
    rmse = float(np.sqrt(np.mean(resid ** 2)))
    if not np.isfinite(rmse) or rmse > max_rmse:
        return None
    return SmileFit(atm_iv=float(a), slope=float(b), curvature=float(c),
                    n_strikes=len(ks), rmse=rmse)


def extract_features(snapshots: Iterable[MarketSnapshot],
                     k_max: float = K_MAX_FIT,
                     min_strikes: int = MIN_STRIKES,
                     min_premium: float = MIN_PREMIUM,
                     max_rmse: float = MAX_RMSE) -> list[FeatureRow]:
    """Turn a snapshot stream into feature rows, one per fittable minute.

    Minutes whose smile cannot be fitted are dropped rather than interpolated;
    a gap is honest, an invented row is not. log_return is measured against the
    previous *kept* row, and is 0.0 for the first.
    """
    rows: list[FeatureRow] = []
    prev_spot: Optional[float] = None
    for snap in snapshots:
        fit = fit_smile(snap, k_max=k_max, min_strikes=min_strikes,
                        min_premium=min_premium, max_rmse=max_rmse)
        if fit is None:
            continue
        log_ret = 0.0 if prev_spot is None else float(np.log(snap.spot / prev_spot))
        rows.append(FeatureRow(
            ts=snap.ts,
            spot=snap.spot,
            log_return=log_ret,
            tau=tau_years(snap),
            atm_iv=fit.atm_iv,
            slope=fit.slope,
            curvature=fit.curvature,
            n_strikes=fit.n_strikes,
        ))
        prev_spot = snap.spot
    return rows


def to_arrays(rows: Iterable[FeatureRow]) -> dict:
    """Feature rows -> column arrays, the shape the model and filter consume."""
    rows = list(rows)
    return {
        "log_return": np.array([r.log_return for r in rows], dtype=float),
        "atm_iv": np.array([r.atm_iv for r in rows], dtype=float),
        "slope": np.array([r.slope for r in rows], dtype=float),
        "curvature": np.array([r.curvature for r in rows], dtype=float),
        "tau": np.array([r.tau for r in rows], dtype=float),
    }


def iter_days(rows: Iterable[FeatureRow]) -> Iterator[tuple]:
    """Group feature rows by session date, in order. Yields (date, rows)."""
    current: list[FeatureRow] = []
    current_day = None
    for row in rows:
        day = row.ts.date()
        if current_day is None:
            current_day = day
        if day != current_day:
            yield current_day, current
            current, current_day = [], day
        current.append(row)
    if current:
        yield current_day, current
