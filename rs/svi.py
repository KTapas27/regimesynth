"""Raw SVI: the smile parameterisation the generator emits.

The quadratic fit it replaces was serviceable for measurement and unusable as a
generator target. Fitted across a window only +/-2.1% wide, its curvature term
had a 99th percentile of 486 — a second-order coefficient with almost nothing
pinning it down — and extrapolating that outward produced volatilities that had
to be clamped after the fact.

Raw SVI works in *total implied variance* rather than volatility:

    w(k) = a + b * ( rho * (k - m) + sqrt((k - m)^2 + sigma^2) )

with w = iv^2 * tau and k = log(strike / spot). Three properties follow from the
form itself rather than from a repair applied afterwards:

* **The wings are linear in k.** w is asymptotically a + b(rho +/- 1)(k - m), so
  total variance grows linearly at extreme strikes. That is the shape Lee's
  moment formula requires; the quadratic only ever approximated it.
* **Lee's bound becomes a parameter constraint.** Each wing's slope is b(1 ± rho)
  in magnitude, so the bound (slope at most 2) is exactly b(1 + |rho|) <= 2 —
  checkable on the parameters, with no need to probe the curve at some arbitrary
  distance from spot.
* **Volatility cannot go negative.** The minimum of w is a + b*sigma*sqrt(1-rho^2),
  so requiring that to be non-negative keeps the whole surface valid. No floor,
  no clamp.

What SVI does *not* fix is identifiability. Five parameters fitted to ~25 points
spanning 2% of spot leaves m and sigma weakly determined, and a form that
guarantees sane extrapolation says nothing about whether the fitted values are
stable minute to minute. That is measured, not assumed — see `fit_stability`.

Butterfly arbitrage is checked numerically, on reconstructed Black-Scholes
prices, rather than through an analytic condition on the parameters. The
analytic version exists and is easy to state subtly wrong; a convexity test on
actual prices is harder to fool oneself with.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
from scipy.optimize import least_squares

from engine.pricing import bs_price

# Lee's moment formula caps the asymptotic growth of total implied variance in
# |k| at this slope. For raw SVI it lands on the parameters directly.
LEE_SLOPE_CAP = 2.0


@dataclass
class SVIParams:
    """One slice of a volatility surface: a single expiry, five parameters."""
    a: float          # vertical level of total variance
    b: float          # overall wing steepness, >= 0
    rho: float        # skew / rotation, |rho| < 1
    m: float          # horizontal shift of the minimum
    sigma: float      # curvature near the minimum, > 0

    def total_variance(self, k) -> np.ndarray:
        k = np.asarray(k, dtype=float)
        d = k - self.m
        return self.a + self.b * (self.rho * d + np.sqrt(d * d + self.sigma ** 2))

    def iv(self, k, tau: float) -> np.ndarray:
        """Implied volatility at log-moneyness k for this expiry."""
        if tau <= 0:
            raise ValueError("tau must be positive")
        w = np.maximum(self.total_variance(k), 0.0)
        return np.sqrt(w / tau)

    def wing_slopes(self) -> tuple:
        """Asymptotic |dw/dk| on the (left, right) wing."""
        return (self.b * (1.0 - self.rho), self.b * (1.0 + self.rho))

    def min_total_variance(self) -> float:
        """The lowest total variance the slice can reach, reached at k = m."""
        return self.a + self.b * self.sigma * np.sqrt(max(1.0 - self.rho ** 2, 0.0))

    def domain_violations(self) -> list:
        """Which validity conditions this parameter set breaks, if any."""
        bad = []
        if not all(np.isfinite([self.a, self.b, self.rho, self.m, self.sigma])):
            return ["finite"]
        if self.b < 0:
            bad.append("b_negative")
        if abs(self.rho) >= 1:
            bad.append("rho_out_of_range")
        if self.sigma <= 0:
            bad.append("sigma_nonpositive")
        if self.min_total_variance() < 0:
            bad.append("negative_variance")
        if max(self.wing_slopes()) > LEE_SLOPE_CAP:
            bad.append("lee_bound")
        return bad

    def ok(self) -> bool:
        return not self.domain_violations()

    def as_tuple(self) -> tuple:
        return (self.a, self.b, self.rho, self.m, self.sigma)


@dataclass
class SVIFit:
    """A fitted slice, with enough diagnostics to distrust it intelligently."""
    params: SVIParams
    rmse_iv: float            # residual in volatility terms, for comparability
    n_strikes: int
    k_min: float
    k_max: float
    converged: bool

    def violations(self) -> list:
        return self.params.domain_violations()


def _residuals(theta, k, w_obs, weights, wing_cap, wing_weight):
    a, b, rho, m, sigma = theta
    d = k - m
    w = a + b * (rho * d + np.sqrt(d * d + sigma ** 2))
    res = (w - w_obs) * weights
    if wing_cap is not None:
        # Soft constraint on the asymptotic wing slope. least_squares takes no
        # nonlinear constraints, so the excess rides along as an extra residual.
        excess = max(0.0, abs(b) * (1.0 + abs(rho)) - wing_cap)
        res = np.append(res, excess * wing_weight)
    return res


def fit_svi(ks: Sequence[float], ivs: Sequence[float], tau: float,
            fix_m: bool = False, wing_cap: Optional[float] = None,
            wing_weight: float = 1e4, max_nfev: int = 400) -> Optional[SVIFit]:
    """Fit raw SVI to one minute's observed smile.

    Fitting happens in total-variance space, which is where SVI is close to
    piecewise linear and therefore well behaved. The residual is reported back
    in volatility terms so it can be compared against the quadratic fit's.

    `fix_m` pins the minimum at the money. On a narrow strike window m and sigma
    trade off against each other almost freely, so pinning m turns an ill-posed
    five-parameter fit into a three-parameter one that still has the wing
    guarantees. Worth preferring unless the window is wide.

    `wing_cap` bounds the asymptotic wing slope b(1 + |rho|), and it exists
    because of a measured fact rather than a preference. Fitted on real data
    over a +/-2.1% window, an unconstrained SVI slice still extrapolates to
    implied volatilities above 200% at k = 0.10 in roughly one minute in a
    hundred. That is not a flaw in the parameterisation — a 2% window simply
    carries no information about a 10% wing, and no choice of functional form
    invents it. Capping the slope means the wing is *imposed* at a stated level
    rather than fitted from data that cannot support it, which is the same
    treatment the execution-friction model gets: an assumption named as one,
    with its range tested by sensitivity. Lee's bound of 2.0 is the outer limit;
    anything useful here is far tighter.
    """
    k = np.asarray(ks, dtype=float)
    iv = np.asarray(ivs, dtype=float)
    if k.size < 5 or tau <= 0:
        return None
    mask = np.isfinite(k) & np.isfinite(iv) & (iv > 0)
    k, iv = k[mask], iv[mask]
    if k.size < 5:
        return None

    w_obs = iv ** 2 * tau
    # Weight by 1/w so a cheap far strike cannot dominate a fit in variance
    # space purely by having a larger absolute value.
    weights = 1.0 / np.maximum(w_obs, 1e-10)

    w_floor = float(w_obs.min())
    theta0 = np.array([w_floor * 0.5, 0.1, -0.5, 0.0 if fix_m else float(k[np.argmin(w_obs)]),
                       0.1])
    lo = np.array([-0.5, 0.0, -0.999, -1e-9 if fix_m else -0.5, 1e-4])
    hi = np.array([0.5, 10.0, 0.999, 1e-9 if fix_m else 0.5, 1.0])
    theta0 = np.clip(theta0, lo + 1e-12, hi - 1e-12)

    try:
        sol = least_squares(_residuals, theta0, bounds=(lo, hi),
                            args=(k, w_obs, weights, wing_cap, wing_weight),
                            max_nfev=max_nfev)
    except (ValueError, RuntimeError):
        return None

    params = SVIParams(*[float(v) for v in sol.x])
    w_model = params.total_variance(k)
    iv_model = np.sqrt(np.maximum(w_model, 0.0) / tau)
    rmse = float(np.sqrt(np.mean((iv_model - iv) ** 2)))
    if not np.isfinite(rmse):
        return None
    return SVIFit(params=params, rmse_iv=rmse, n_strikes=int(k.size),
                  k_min=float(k.min()), k_max=float(k.max()),
                  converged=bool(sol.success))


def butterfly_ok(params: SVIParams, tau: float, spot: float = 1.0,
                 rate: float = 0.065, centres: Sequence[float] = (-0.05, 0.0, 0.05),
                 h: float = 0.01, tol: float = -1e-9) -> bool:
    """Convexity of call prices in strike, on the reconstructed surface.

    This is the executable form of the arbitrage check the design describes:
    parameters -> smile -> Black-Scholes prices -> butterfly convexity. A
    violation is a genuine static arbitrage — buy the wings, sell the body, be
    paid for holding nothing.

    It tests butterfly arbitrage within this one expiry, which is all a
    single-expiry slice can support. Calendar arbitrage across expiries is a
    different test and needs more than one slice.
    """
    if tau <= 0:
        return True
    for centre in centres:
        base = spot * np.exp(centre)
        strikes = [base - h * spot, base, base + h * spot]
        if strikes[0] <= 0:
            continue
        prices = []
        for strike in strikes:
            k = float(np.log(strike / spot))
            iv = float(params.iv(k, tau))
            if not np.isfinite(iv) or iv <= 0:
                return False
            prices.append(bs_price(spot, strike, tau, rate, iv, "CE"))
        if prices[0] - 2 * prices[1] + prices[2] < tol:
            return False
    return True


def fit_stability(fits: Sequence[SVIFit]) -> dict:
    """How much the fitted parameters move between adjacent minutes.

    The quadratic's curvature term was unstable enough to be useless as a
    training target. SVI's guarantees are about the shape of the curve, not
    about the stability of its coefficients, so stability is a measurement.
    Reported as the median absolute change per minute, per parameter.
    """
    usable = [f for f in fits if f is not None]
    if len(usable) < 3:
        return {}
    arr = np.array([f.params.as_tuple() for f in usable], dtype=float)
    names = ("a", "b", "rho", "m", "sigma")
    out = {}
    for i, name in enumerate(names):
        col = arr[:, i]
        out[name] = {
            "median": float(np.median(col)),
            "p1": float(np.percentile(col, 1)),
            "p99": float(np.percentile(col, 99)),
            "median_abs_step": float(np.median(np.abs(np.diff(col)))),
        }
    out["_n"] = len(usable)
    out["_domain_ok_share"] = float(np.mean([f.params.ok() for f in usable]))
    out["_rmse_iv_median"] = float(np.median([f.rmse_iv for f in usable]))
    return out
