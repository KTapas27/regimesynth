"""Post-hoc drift calibration for generated returns.

Found while stress-testing: GAN run 2 carries a systematic return drift that
depends on time to expiry — about -8.6e-5 per minute on windows within ~2 days
of expiry (roughly -2.6% over a 300-minute window), slightly positive far from
it, where real data is flat everywhere (|mean| < 2e-6 per minute). The critic
judges minute-by-minute increments, and a drift of 0.002% a minute is invisible
there while compounding over a session. Protocol v2 did not see it either:
every one of its bands demeans the returns first.

The proper fix is in training (a penalty on cumulative drift). This module is
the stop-gap, and it is labelled as one everywhere it is used:

    correction(tau) = E[generated return | tau bin] - E[real return | tau bin]

estimated on TRAINING conditions and TRAINING data only — the evaluation split
plays no part — over quantile bins of log time-to-expiry, then subtracted from
every generated minute according to its own tau. It moves the first moment of
returns and nothing else; what it cannot fix (paths that trend more than real
ones) is measured and reported, not hidden.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np


def fit_drift_calibration(checkpoint: Path, train_ws, bins: int = 16, rounds: int = 3,
                          seed: int = 100) -> dict:
    from .train import generate, windowset_to_tensors
    t = windowset_to_tensors(train_ws)
    real_ret = np.asarray(train_ws.log_return, dtype=float)[:, 1:]
    real_tau = np.asarray(train_ws.tau, dtype=float)[:, 1:]
    log_tau = np.log(np.maximum(real_tau, 1e-7))
    edges = np.unique(np.quantile(log_tau, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    nb = edges.size - 1

    gen_sum, gen_n = np.zeros(nb), np.zeros(nb)
    for r in range(rounds):
        g = generate(checkpoint, t["paths"].shape[0], tau=t["tau"], regime=t["regime"],
                     log_iv0=t["log_iv0"], seed=seed + r)
        idx = np.clip(np.searchsorted(edges, np.log(np.maximum(g["tau"][:, 1:], 1e-7)), "right") - 1, 0, nb - 1)
        np.add.at(gen_sum, idx.ravel(), g["log_return"][:, 1:].ravel())
        np.add.at(gen_n, idx.ravel(), 1)
    ridx = np.clip(np.searchsorted(edges, log_tau, "right") - 1, 0, nb - 1)
    real_sum, real_n = np.zeros(nb), np.zeros(nb)
    np.add.at(real_sum, ridx.ravel(), real_ret.ravel())
    np.add.at(real_n, ridx.ravel(), 1)
    gen_mean = gen_sum / np.maximum(gen_n, 1)
    real_mean = real_sum / np.maximum(real_n, 1)
    return {"edges_log_tau": edges.tolist(), "correction": (gen_mean - real_mean).tolist(),
            "generated_mean": gen_mean.tolist(), "real_mean": real_mean.tolist(),
            "minutes_per_bin": gen_n.tolist(), "fitted_on": "training conditions and data only",
            "checkpoint": str(checkpoint)}


def apply_drift_calibration(log_return: np.ndarray, tau: np.ndarray, cal: dict) -> np.ndarray:
    """Subtract the tau-binned drift from every minute except each path's opening bar."""
    lr = np.array(log_return, dtype=float, copy=True)
    edges = np.asarray(cal["edges_log_tau"], dtype=float)
    corr = np.asarray(cal["correction"], dtype=float)
    tau = np.asarray(tau, dtype=float)
    if tau.shape != lr.shape:
        raise ValueError("tau must align with log_return minute for minute")
    idx = np.clip(np.searchsorted(edges, np.log(np.maximum(tau, 1e-7)), "right") - 1, 0, corr.size - 1)
    lr[..., 1:] -= corr[idx[..., 1:]]
    return lr


def save(cal: dict, path: Path) -> Path:
    path = Path(path)
    path.write_text(json.dumps(cal, indent=1))
    return path


def load(path: Optional[Path]) -> Optional[dict]:
    return json.loads(Path(path).read_text()) if path and Path(path).exists() else None
