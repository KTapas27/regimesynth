"""Effective sample size — how much independent information the data carries.

"How many observations do you actually have?" has no single answer here, and
giving one number invites the wrong one. Three things inflate the apparent count:

1. **Overlapping windows.** 300-minute windows at stride 30 produce ten times as
   many samples as there are independent 300-minute stretches. The overlap is a
   legitimate training device and worthless as evidence.

2. **Serial dependence inside a window.** 300 consecutive minutes are not 300
   independent draws. How far from it depends entirely on *which property* you
   are asking about, which is the part usually skipped.

3. **The unit of independence.** Sessions are close to independent of one
   another. Windows are not. Cycles are more independent still, and there are
   37 of them.

Point 2 is the one that matters and the one that misleads. Returns are very
nearly uncorrelated, so the effective sample size of the return series is close
to its raw length — a number in the tens of thousands, and a flattering answer
to the wrong question. The generator is not learning the return series; it is
learning volatility dynamics, and volatility clustering is strongly and
persistently autocorrelated. The effective sample size of |returns| is therefore
far smaller, and it is the number that bounds what can be claimed about
regime behaviour.

So this module reports effective sample size per functional, and names which one
to quote. The method is the standard integrated autocorrelation time with
Geyer's initial positive sequence: sum the autocorrelation until it first goes
negative, where the estimator stops being trustworthy.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from .metrics import acf


def integrated_autocorrelation_time(x, max_lag: Optional[int] = None) -> float:
    """tau_int = 1 + 2 * sum(rho_k), truncated at the first negative rho.

    This is the factor by which serial dependence deflates a sample. tau_int of
    1 means independent draws; 50 means fifty observations carry the information
    of one.
    """
    arr = np.asarray(x, dtype=float).ravel()
    arr = arr[np.isfinite(arr)]
    n = arr.size
    if n < 16:
        return float("nan")
    if max_lag is None:
        max_lag = max(4, min(n // 4, 2000))
    rho = acf(arr, max_lag)
    if not np.any(np.isfinite(rho)):
        return float("nan")
    total = 0.0
    for r in rho:
        if not np.isfinite(r) or r <= 0:
            break           # Geyer: stop at the first non-positive term
        total += r
    return float(1.0 + 2.0 * total)


def effective_sample_size(x, max_lag: Optional[int] = None) -> float:
    """n / tau_int — the number of independent observations the series is worth."""
    arr = np.asarray(x, dtype=float).ravel()
    arr = arr[np.isfinite(arr)]
    tau = integrated_autocorrelation_time(arr, max_lag)
    if not np.isfinite(tau) or tau <= 0:
        return float("nan")
    return float(arr.size / tau)


def window_inflation(n_minutes: int, length: int, stride: int) -> dict:
    """What overlapping windows do to the apparent sample count.

    `independent_equivalent` is how many non-overlapping stretches of `length`
    the same minutes would yield. The ratio between that and the window count is
    pure bookkeeping, not information.
    """
    if length <= 0 or stride <= 0 or n_minutes < length:
        return {"windows": 0, "independent_equivalent": 0.0, "inflation": float("nan")}
    windows = (n_minutes - length) // stride + 1
    independent = n_minutes / length
    return {
        "windows": int(windows),
        "independent_equivalent": float(independent),
        "inflation": float(windows / independent) if independent > 0 else float("nan"),
    }


def ess_report(log_return, atm_iv=None, *, n_windows: Optional[int] = None,
               n_sessions: Optional[int] = None, n_cycles: Optional[int] = None,
               window_length: Optional[int] = None,
               stride: Optional[int] = None) -> dict:
    """Effective sample size per functional, plus the structural counts.

    `quote` names the figure to use when asked how much data there is. It is the
    effective sample size of |returns| rather than of returns, because
    volatility dependence is what limits this dataset and return dependence
    barely exists.
    """
    ret = np.asarray(log_return, dtype=float).ravel()
    ret = ret[np.isfinite(ret)]

    functionals = {
        "returns": ret,
        "abs_returns": np.abs(ret),
        "squared_returns": ret ** 2,
    }
    if atm_iv is not None:
        iv = np.asarray(atm_iv, dtype=float).ravel()
        iv = iv[np.isfinite(iv) & (iv > 0)]
        if iv.size > 16:
            functionals["log_iv_change"] = np.diff(np.log(iv))

    per_functional = {}
    for name, series in functionals.items():
        tau = integrated_autocorrelation_time(series)
        ess = effective_sample_size(series)
        per_functional[name] = {
            "n": int(series.size),
            "tau_int": tau,
            "ess": ess,
            "deflation": float(series.size / ess) if np.isfinite(ess) and ess > 0 else float("nan"),
        }

    out: dict = {"per_functional": per_functional}

    structural = {}
    if n_windows is not None:
        structural["windows"] = int(n_windows)
    if n_sessions is not None:
        structural["sessions"] = int(n_sessions)
    if n_cycles is not None:
        structural["cycles"] = int(n_cycles)
    if window_length and stride:
        structural["overlap"] = window_inflation(ret.size, window_length, stride)
    if structural:
        out["structural"] = structural

    quote = per_functional.get("abs_returns", {}).get("ess", float("nan"))
    out["quote"] = {
        "value": quote,
        "basis": "effective sample size of |returns|",
        "why": ("volatility clustering is the dependence that limits this dataset; "
                "returns are nearly uncorrelated, so their effective sample size "
                "is close to the raw minute count and answers the wrong question"),
    }
    return out


def format_report(report: dict) -> str:
    """The report as text, for a terminal or an appendix slide."""
    lines = []
    lines.append(f"{'functional':<18}{'n':>10}{'tau_int':>10}{'ESS':>12}{'deflation':>12}")
    for name, rec in report.get("per_functional", {}).items():
        lines.append(f"{name:<18}{rec['n']:>10d}{rec['tau_int']:>10.1f}"
                     f"{rec['ess']:>12.0f}{rec['deflation']:>12.1f}x")
    structural = report.get("structural", {})
    if structural:
        lines.append("")
        for key in ("windows", "sessions", "cycles"):
            if key in structural:
                lines.append(f"{key:<18}{structural[key]:>10d}")
        overlap = structural.get("overlap")
        if overlap:
            lines.append(f"{'overlap inflation':<18}{overlap['inflation']:>10.1f}x"
                         f"   ({overlap['windows']} windows vs "
                         f"{overlap['independent_equivalent']:.0f} independent stretches)")
    quote = report.get("quote", {})
    if quote and np.isfinite(quote.get("value", float("nan"))):
        lines.append("")
        lines.append(f"quote this: {quote['value']:.0f}  ({quote['basis']})")
    return "\n".join(lines)
