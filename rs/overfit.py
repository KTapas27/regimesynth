"""How much of a backtest's best result is selection luck?

Two standard measures, both from Marcos López de Prado and co-authors:

* **Deflated Sharpe Ratio (DSR)** — Bailey & López de Prado (2014), "The
  Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting,
  and Non-Normality", Journal of Portfolio Management 40(5). Try N variants and
  keep the best, and the best Sharpe is inflated even if none has an edge. The
  DSR is the probability that the selected strategy's true Sharpe exceeds what
  the best of N skill-less variants would show by chance, corrected for the
  skew and fat tails of its returns.

      SR0 = sqrt(V[SR_n]) * ((1 - g) * Z(1 - 1/N) + g * Z(1 - 1/(N e)))
      DSR = Phi( (SR - SR0) * sqrt(T - 1) / sqrt(1 - skew*SR + (kurt - 1)/4 * SR^2) )

  g is the Euler-Mascheroni constant, Z the standard normal quantile, kurt the
  (non-excess) kurtosis, every Sharpe per period (here: per session).

* **Probability of Backtest Overfitting (PBO)** — Bailey, Borwein, López de
  Prado & Zhu (2017), "The Probability of Backtest Overfitting", Journal of
  Computational Finance 20(4). Combinatorially symmetric cross-validation:
  split the history into S blocks, and for every way of choosing half of them
  as in-sample, pick the best variant in-sample and see where it ranks
  out-of-sample. PBO is the share of splits where the in-sample winner lands in
  the bottom half out-of-sample. 0.5 is what a field of pure-luck variants gives.
"""

from __future__ import annotations

from itertools import combinations
from typing import Optional

import numpy as np
from scipy.stats import kurtosis, norm, skew

EULER_GAMMA = 0.5772156649015329


def sharpe(x) -> float:
    x = np.asarray(x, dtype=float)
    sd = x.std(ddof=1) if x.size > 1 else 0.0
    return float(x.mean() / sd) if sd > 0 else float("nan")


def expected_max_sharpe(n_trials: int, sharpe_variance: float) -> float:
    """SR0: the Sharpe the best of N skill-less trials shows by chance."""
    n = int(n_trials)
    if n < 2 or not sharpe_variance > 0:
        return 0.0
    return float(np.sqrt(sharpe_variance) * ((1 - EULER_GAMMA) * norm.ppf(1 - 1.0 / n)
                                             + EULER_GAMMA * norm.ppf(1 - 1.0 / (n * np.e))))


def probabilistic_sharpe(returns, benchmark: float) -> float:
    """P(true SR > benchmark), corrected for sample length, skew and fat tails."""
    x = np.asarray(returns, dtype=float)
    x = x[np.isfinite(x)]
    t = x.size
    sr = sharpe(x)
    if t < 3 or not np.isfinite(sr):
        return float("nan")
    g3 = float(skew(x))
    g4 = float(kurtosis(x, fisher=False))
    denom = 1.0 - g3 * sr + (g4 - 1.0) / 4.0 * sr ** 2
    if denom <= 0:
        return float("nan")
    return float(norm.cdf((sr - benchmark) * np.sqrt(t - 1) / np.sqrt(denom)))


def deflated_sharpe(matrix, selected: Optional[int] = None) -> dict:
    """DSR of the selected column (default: the best in-sample) of a T x N P&L matrix."""
    m = np.asarray(matrix, dtype=float)
    srs = np.array([sharpe(m[:, j]) for j in range(m.shape[1])])
    sel = int(np.nanargmax(srs)) if selected is None else int(selected)
    sr0 = expected_max_sharpe(m.shape[1], float(np.nanvar(srs, ddof=1)))
    return {"selected": sel, "sharpe": float(srs[sel]), "n_trials": int(m.shape[1]),
            "sharpe_variance": float(np.nanvar(srs, ddof=1)), "sr0": sr0,
            "dsr": probabilistic_sharpe(m[:, sel], sr0),
            "psr_vs_zero": probabilistic_sharpe(m[:, sel], 0.0),
            "sharpes": srs.tolist()}


def pbo(matrix, n_blocks: int = 8, metric=sharpe) -> dict:
    """Probability of backtest overfitting by combinatorially symmetric CV."""
    m = np.asarray(matrix, dtype=float)
    t, n = m.shape
    s = int(n_blocks) - int(n_blocks) % 2
    if s < 2 or t < s or n < 2:
        raise ValueError("need at least 2 blocks, as many rows as blocks, and 2 variants")
    blocks = np.array_split(np.arange(t), s)
    logits, is_best, oos_of_best = [], [], []
    for chosen in combinations(range(s), s // 2):
        ins = np.concatenate([blocks[i] for i in chosen])
        oos = np.concatenate([blocks[i] for i in range(s) if i not in chosen])
        perf_is = np.array([metric(m[ins, j]) for j in range(n)])
        perf_oos = np.array([metric(m[oos, j]) for j in range(n)])
        best = int(np.nanargmax(perf_is))
        rank = float(np.sum(perf_oos < perf_oos[best]) + 0.5 * (np.sum(perf_oos == perf_oos[best]) - 1) + 1)
        w = rank / (n + 1)
        logits.append(float(np.log(w / (1 - w))))
        is_best.append(float(perf_is[best]))
        oos_of_best.append(float(perf_oos[best]))
    logits = np.array(logits)
    slope = (float(np.polyfit(is_best, oos_of_best, 1)[0])
             if len(set(is_best)) > 1 else float("nan"))
    return {"pbo": float(np.mean(logits <= 0)), "n_splits": int(logits.size), "n_blocks": s,
            "median_logit": float(np.median(logits)),
            "prob_oos_loss": float(np.mean(np.array(oos_of_best) < 0)),
            "degradation_slope": slope}
