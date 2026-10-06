"""Statistics for judging whether generated markets look real.

Three groups:

* **Stylized facts** — the fingerprints every real financial series leaves:
  returns are almost uncorrelated, their magnitudes are strongly correlated
  (calm and stormy stretches cluster), and extreme days are far more common
  than a bell curve allows.

* **Leverage effect** — prices falling and fear rising travel together. In this
  project it is measured from real data and used as a training target, which
  also makes it a number the filter can check.

* **Block bootstrap** — the training windows overlap, so ordinary confidence
  intervals are too narrow. Resampling whole blocks preserves the local
  dependence that makes overlapping samples misleading.
"""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np


def _clean(x) -> np.ndarray:
    arr = np.asarray(x, dtype=float).ravel()
    return arr[np.isfinite(arr)]


def excess_kurtosis(x) -> float:
    """Kurtosis above a normal distribution's. 0 means Gaussian tails."""
    arr = _clean(x)
    if arr.size < 4:
        return float("nan")
    sd = arr.std()
    if sd == 0:
        return float("nan")
    return float(np.mean(((arr - arr.mean()) / sd) ** 4) - 3.0)


def acf(x, max_lag: int = 10) -> np.ndarray:
    """Autocorrelation at lags 1..max_lag."""
    arr = _clean(x)
    n = arr.size
    if n < max_lag + 2:
        return np.full(max_lag, np.nan)
    arr = arr - arr.mean()
    denom = float(np.dot(arr, arr))
    if denom == 0:
        return np.full(max_lag, np.nan)
    return np.array([float(np.dot(arr[:-lag], arr[lag:]) / denom)
                     for lag in range(1, max_lag + 1)])


def leverage_correlation(returns, atm_iv) -> float:
    """Correlation between a return and the change in log volatility beside it.

    Negative in every real equity market: prices fall, fear rises.
    """
    ret = np.asarray(returns, dtype=float).ravel()
    iv = np.asarray(atm_iv, dtype=float).ravel()
    n = min(ret.size, iv.size)
    if n < 3:
        return float("nan")
    ret, iv = ret[:n], iv[:n]
    if np.any(iv <= 0):
        return float("nan")
    d_log_iv = np.diff(np.log(iv))
    ret = ret[1:]
    mask = np.isfinite(ret) & np.isfinite(d_log_iv)
    if mask.sum() < 3:
        return float("nan")
    ret, d_log_iv = ret[mask], d_log_iv[mask]
    if ret.std() == 0 or d_log_iv.std() == 0:
        return float("nan")
    return float(np.corrcoef(ret, d_log_iv)[0, 1])


def stylized_facts(returns, max_lag: int = 10) -> dict:
    """The standard battery, as one dict per path."""
    arr = _clean(returns)
    acf_ret = acf(arr, max_lag)
    acf_abs = acf(np.abs(arr), max_lag)
    acf_sq = acf(arr ** 2, max_lag)
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()) if arr.size else float("nan"),
        "std": float(arr.std()) if arr.size else float("nan"),
        "excess_kurtosis": excess_kurtosis(arr),
        "acf_returns": acf_ret,
        "acf_abs_returns": acf_abs,
        "acf_squared_returns": acf_sq,
        # The asymmetry that matters: returns look like noise, their sizes do not.
        "clustering_gap": float(np.nanmean(acf_abs) - np.nanmean(np.abs(acf_ret))),
    }


def block_bootstrap_ci(x, stat: Callable[[np.ndarray], float], block: int = 60,
                       n_boot: int = 500, alpha: float = 0.05,
                       seed: Optional[int] = 7) -> tuple:
    """Confidence interval for `stat`, resampling contiguous blocks.

    Overlapping training windows make neighbouring observations dependent.
    Resampling single points would pretend that dependence away and report an
    interval far tighter than the data earns.
    """
    arr = _clean(x)
    n = arr.size
    if n < block + 1:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    stats = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        starts = rng.integers(0, n - block + 1, size=n_blocks)
        sample = np.concatenate([arr[s:s + block] for s in starts])[:n]
        stats[i] = stat(sample)
    stats = stats[np.isfinite(stats)]
    if stats.size == 0:
        return (float("nan"), float("nan"))
    lo = float(np.percentile(stats, 100 * alpha / 2))
    hi = float(np.percentile(stats, 100 * (1 - alpha / 2)))
    return (lo, hi)


def compare(real: dict, synthetic: dict) -> dict:
    """Side-by-side of two stylized-fact dicts, for the validation screen."""
    out = {}
    for key in ("excess_kurtosis", "std", "clustering_gap"):
        out[key] = {"real": real.get(key), "synthetic": synthetic.get(key)}
    for key in ("acf_returns", "acf_abs_returns", "acf_squared_returns"):
        r, s = real.get(key), synthetic.get(key)
        if r is not None and s is not None:
            out[key] = {"real": np.asarray(r), "synthetic": np.asarray(s),
                        "max_abs_diff": float(np.nanmax(np.abs(np.asarray(r) - np.asarray(s))))}
    return out
