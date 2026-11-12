"""The axiomatic filter — rules a real options market never breaks.

A generated path is rejected when it violates something the market itself
cannot do: negative or absurd volatility, a smile that implies free money, a
return series wilder than anything ever recorded, or falling prices arriving
with falling fear.

Two properties this module is built around:

1. **It runs on real data too.** The filter takes the same feature arrays
   produced from cached snapshots, so the first thing to do with it is point it
   at real history. If real paths get rejected, the filter is miscalibrated —
   not the market.

2. **Rejection is path-level.** Kurtosis and correlation are not defined on a
   single timestep, so a path passes or fails as a whole.

The headline number for the hallucination evaluation is the rejection rate on
*raw* generation, measured before anything is filtered out. Measured after, it
is zero by construction and proves nothing.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable, Optional

import numpy as np

from engine.pricing import bs_price

from .features import iv_flattened
from .metrics import excess_kurtosis, leverage_correlation


@dataclass
class AxiomConfig:
    """Thresholds for the filter. Calibrate against real data before use."""

    # Implied volatility outside this band is not a market, it is a bug.
    iv_min: float = 0.02
    iv_max: float = 2.00

    # How the two volatility-level rules are enforced.
    #
    #   "calibrated" (protocol v1) — iv_range uses iv_min/iv_max as loaded from
    #       calibration, and wing_sanity caps wing variance at w_probe_max.
    #   "physical"   (protocol v2) — iv_range uses the fixed bounds below and
    #       wing_sanity only requires a finite, positive wing. The calibrated
    #       bands are still checked, as the soft rules iv_typical and
    #       wing_typical: reported, never used to reject.
    #
    # Why v2 changed it: calibrated on BankNifty 2023-25, the "hard" IV band was
    # [6.5%, 52%]. Real NIFTY implied volatility in March 2020 ran at 80-105%,
    # so the filter rejected 14.2% of genuine 2020 training windows — it called
    # the COVID crash a hallucination. A rule calibrated on what the market did
    # describes what is usual, not what is possible; enforcing it as hard is the
    # novel-versus-impossible confusion the hard/soft split exists to prevent.
    hard_bounds: str = "calibrated"
    iv_hard_min: float = 0.02
    iv_hard_max: float = 2.00

    # Largest believable one-minute move in the index, as a log return. Measured:
    # the 99th percentile of real minute moves is 0.14% and the largest seen
    # across six cycles is 1.76%, so 3% is generous without being meaningless.
    max_abs_log_return: float = 0.03

    # Excess kurtosis of the return series. Real minute returns are fat-tailed,
    # so a Gaussian-looking path (0) is as suspicious as an explosive one. The
    # ceiling is set from measurement, not intuition: pooled real kurtosis is
    # 123 and individual cycles reach 217. An earlier guess of 60 would have
    # rejected the market for being too much like itself.
    kurtosis_min: float = 0.50
    kurtosis_max: float = 400.0

    # Where the quadratic stops and the linear asymptote takes over. This must
    # track the *measured* strike window, not a nominal figure — the cache
    # carries ATM+/-10 strikes, which is only about +/-2.1% of spot.
    k_flat: float = 0.021
    # Log-moneyness at which the extrapolated wing is sanity-checked. Kept to a
    # few times the window: probing at +/-50% asks a curve fitted across 2% to
    # stay sane 24 windows away, which no local fit can promise and which
    # rejected real market data when it was the default.
    k_probe: float = 0.10

    # Lee's moment formula bounds total implied variance to at most linear
    # growth in |k|, with slope at most 2. Anything steeper is not a smile.
    lee_slope_cap: float = 2.0

    # The wing is judged in TOTAL VARIANCE, not in volatility. Measured on real
    # data, total variance at k = 0.10 has a median of 0.0012 and a maximum of
    # 0.0061, with no blow-up anywhere; the implied volatilities above 200% that
    # earlier rejected real sessions came entirely from iv = sqrt(w / tau)
    # dividing by a near-zero tau in the last hour before expiry. Volatility is
    # an unstable rendering there, total variance is the stable quantity, and it
    # is also the quantity SVI actually models. 0.05 is roughly eight times the
    # largest value observed.
    w_probe_max: float = 0.05

    # Below this time to expiry the volatility-level bands are skipped: a
    # premium divided by minutes-to-go carries no information about volatility.
    # The variance-based rules still apply. 5e-4 years is about 4.4 hours, and
    # it retains 97% of real minutes while removing every spurious rejection.
    min_tau_for_iv: float = 5e-4

    # Butterfly convexity probe: strike spacing as a fraction of spot, and how
    # often to run it (every Nth minute — the smile does not change shape
    # meaningfully between adjacent minutes).
    butterfly_h: float = 0.01
    butterfly_stride: int = 25
    butterfly_tol: float = -1e-6

    # How hard to police the leverage effect on a single path.
    #
    #   "off"    — no per-path rule (the calibrated default, see below)
    #   "sign"   — the correlation must be negative
    #   "target" — it must also land within leverage_tol of leverage_target
    #
    # Measured against real data, "sign" rejects 12 of 112 real trading days and
    # "target" rejects far more: per cycle the correlation averages -0.10 with a
    # standard deviation of 0.07, and one cycle of six came out positive. The
    # leverage effect is real in aggregate and unreliable per path, so gating
    # individual paths on it throws away honest markets. Use cohort_leverage()
    # across a batch instead, which is where the effect actually shows up.
    leverage_mode: str = "off"
    leverage_target: Optional[float] = None
    leverage_tol: float = 0.25

    rate: float = 0.065


@dataclass
class Verdict:
    """Why a path was rejected, or that it wasn't."""
    ok: bool
    failures: list = field(default_factory=list)

    def __bool__(self) -> bool:
        return self.ok


def _finite(*arrays: np.ndarray) -> bool:
    return all(np.all(np.isfinite(a)) for a in arrays)


def _butterfly_ok(a: float, b: float, c: float, tau: float, cfg: AxiomConfig) -> bool:
    """Convexity of call prices in strike, on a scale-free spot of 1.0.

    A call spread cannot be worth less than nothing, so C(K-h) - 2C(K) + C(K+h)
    must be non-negative. A violation is an arbitrage: buy the wings, sell the
    body, collect the difference, and the market pays you for holding nothing.
    """
    if tau <= 0:
        return True
    h = cfg.butterfly_h
    for centre in (-0.05, 0.0, 0.05):
        strikes = [np.exp(centre) - h, np.exp(centre), np.exp(centre) + h]
        if strikes[0] <= 0:
            continue
        prices = []
        for strike in strikes:
            k = float(np.log(strike))
            iv = iv_flattened(a, b, c, k, cfg.k_flat)
            if not np.isfinite(iv) or iv <= 0:
                return False
            prices.append(bs_price(1.0, strike, tau, cfg.rate, iv, "CE"))
        if prices[0] - 2 * prices[1] + prices[2] < cfg.butterfly_tol:
            return False
    return True


def _lee_slope(a: float, b: float, c: float, tau: float, k_flat: float) -> float:
    """Asymptotic growth rate of total implied variance past the flattening point.

    Beyond k_flat the smile is linear in k, so total variance w = iv^2 * tau
    grows at a fixed rate. Lee's bound caps that rate at 2.
    """
    iv_edge = iv_flattened(a, b, c, k_flat, k_flat)
    slope_edge = b + 2.0 * c * k_flat
    return abs(2.0 * iv_edge * slope_edge * tau)


def check_path(path: dict, cfg: Optional[AxiomConfig] = None) -> Verdict:
    """Run every rule against one path. Returns the names of any that failed.

    `path` is the column-array dict produced by features.to_arrays().
    """
    cfg = cfg or AxiomConfig()
    ret = np.asarray(path["log_return"], dtype=float)
    iv = np.asarray(path["atm_iv"], dtype=float)
    slope = np.asarray(path["slope"], dtype=float)
    curv = np.asarray(path["curvature"], dtype=float)
    tau = np.asarray(path["tau"], dtype=float)

    failures: list = []

    if not _finite(ret, iv, slope, curv, tau):
        return Verdict(False, ["finite"])          # nothing else is meaningful

    if len(ret) < 3:
        return Verdict(False, ["too_short"])

    # Volatility-level bands apply only where volatility means something. In the
    # last hours before expiry, iv = sqrt(w / tau) amplifies any residual into a
    # meaningless number, so those minutes are judged on variance alone.
    physical = cfg.hard_bounds == "physical"
    live = tau >= cfg.min_tau_for_iv
    if np.any(live):
        iv_live = iv[live]
        if physical:
            if np.any(iv_live < cfg.iv_hard_min) or np.any(iv_live > cfg.iv_hard_max):
                failures.append("iv_range")
            if np.any(iv_live < cfg.iv_min) or np.any(iv_live > cfg.iv_max):
                failures.append("iv_typical")
        elif np.any(iv_live < cfg.iv_min) or np.any(iv_live > cfg.iv_max):
            failures.append("iv_range")

    if np.max(np.abs(ret)) > cfg.max_abs_log_return:
        failures.append("return_magnitude")

    # Wings, judged in total implied variance w = iv^2 * tau. This catches a
    # smile that curves absurdly without punishing a session for sitting close
    # to expiry, which the volatility-space version did.
    probe_iv = np.array([
        [iv_flattened(a_, b_, c_, +cfg.k_probe, cfg.k_flat),
         iv_flattened(a_, b_, c_, -cfg.k_probe, cfg.k_flat)]
        for a_, b_, c_ in zip(iv, slope, curv)
    ])
    probe_w = probe_iv ** 2 * tau[:, None]
    broken_wing = not np.all(np.isfinite(probe_w)) or np.any(probe_iv <= 0)
    if physical:
        if broken_wing:
            failures.append("wing_sanity")
        elif np.any(probe_w > cfg.w_probe_max):
            failures.append("wing_typical")
    elif broken_wing or np.any(probe_w > cfg.w_probe_max):
        failures.append("wing_sanity")

    lee = np.array([_lee_slope(a_, b_, c_, t_, cfg.k_flat)
                    for a_, b_, c_, t_ in zip(iv, slope, curv, tau)])
    if np.any(lee > cfg.lee_slope_cap):
        failures.append("lee_bound")

    stride = max(1, cfg.butterfly_stride)
    for i in range(0, len(iv), stride):
        if not _butterfly_ok(iv[i], slope[i], curv[i], tau[i], cfg):
            failures.append("butterfly")
            break

    kurt = excess_kurtosis(ret)
    if not np.isfinite(kurt) or kurt < cfg.kurtosis_min or kurt > cfg.kurtosis_max:
        failures.append("kurtosis")

    if cfg.leverage_mode != "off":
        lev = leverage_correlation(ret, iv)
        if not np.isfinite(lev) or lev > 0:
            failures.append("leverage_sign")
        elif (cfg.leverage_mode == "target" and cfg.leverage_target is not None
                and abs(lev - cfg.leverage_target) > cfg.leverage_tol):
            failures.append("leverage_magnitude")

    return Verdict(len(failures) == 0, failures)


def cohort_leverage(paths: Iterable[dict], target: Optional[float] = None,
                    tol: float = 0.10) -> dict:
    """The leverage effect judged across a batch rather than path by path.

    This is where the effect is actually measurable. Individual sessions scatter
    either side of zero; the mean over a cohort is stable, so comparing a
    generated batch's mean against the real one is a fair test — and the spread
    matters too. A generator that produced the right average by pinning every
    path to it would have destroyed the variation real markets show, so the
    standard deviation is reported alongside.
    """
    values = []
    for path in paths:
        lev = leverage_correlation(path["log_return"], path["atm_iv"])
        if np.isfinite(lev):
            values.append(lev)
    if not values:
        return {"n": 0, "mean": float("nan"), "sd": float("nan"),
                "share_negative": float("nan"), "ok": False}
    arr = np.asarray(values, dtype=float)
    out = {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "sd": float(arr.std()),
        "share_negative": float((arr < 0).mean()),
    }
    out["ok"] = bool(target is None or abs(out["mean"] - target) <= tol)
    return out


def rejection_rate(paths: Iterable[dict], cfg: Optional[AxiomConfig] = None) -> tuple:
    """Share of paths rejected, plus a breakdown of which rules did the rejecting.

    Feed this RAW generator output. This is the hallucination headline number.
    """
    cfg = cfg or AxiomConfig()
    total = 0
    rejected = 0
    reasons: Counter = Counter()
    for path in paths:
        total += 1
        verdict = check_path(path, cfg)
        if not verdict.ok:
            rejected += 1
            reasons.update(verdict.failures)
    rate = rejected / total if total else 0.0
    return rate, reasons, total


def filter_paths(paths: Iterable[dict], cfg: Optional[AxiomConfig] = None) -> list:
    """Keep only the paths that pass. Nothing downstream should see the rest."""
    cfg = cfg or AxiomConfig()
    return [p for p in paths if check_path(p, cfg).ok]
