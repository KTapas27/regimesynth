"""Is the market still the one the model was trained on?

A generator is only as good as the overlap between today's market and its
training data, so it needs monitoring like any other model in production.
Three signals, each computed on real windows from a monitoring period against
the training split:

* **Distribution shift** per feature — volatility level (mean |r|), ATM implied
  volatility, smile slope and curvature — one value per session. Three views:
  the share of sessions outside the training 1st-99th percentile range (the
  plainest), the median shift in robust training standard deviations, and the
  Population Stability Index over training deciles (quintiles for small
  references). PSI thresholds 0.10 / 0.25 are the conventional model-monitoring
  reading — a convention from credit-risk practice, not a statistical test —
  and PSI saturates quickly when the monitoring sample is small.
* **Regime mix** under the frozen training thresholds: a model trained mostly
  on calm markets being asked about a mostly stressed one.
* **Soft-rule rate** — the share of REAL windows breaking `iv_typical` or
  `wing_typical`, the calibrated "habit" rules. In training it is low by
  construction; when real data starts breaking the habits, the market has
  moved somewhere the model has seldom been. This is the signal that would have
  caught the COVID crash.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from .axioms import AxiomConfig, check_path

PSI_STABLE, PSI_SIGNIFICANT = 0.10, 0.25
# Status comes from the out-of-range share, not PSI: measured on monthly
# samples of 11-22 sessions, PSI saturated and flagged every month alike —
# it could not tell February 2020 (26% out of range) from March (100%).
# These two cut-offs are this project's design choice, stated as such.
OOR_MODERATE, OOR_SIGNIFICANT = 0.10, 0.50
FEATURES = ("vol_level", "atm_iv", "slope", "curvature")


def window_features(ws) -> dict:
    """One value per SESSION (its first window): overlapping windows of one
    session are near-copies and would count a session three times."""
    sess = np.asarray(ws.session)
    keep = np.array([i for i in range(len(sess)) if i == 0 or sess[i] != sess[i - 1]], dtype=int)
    r = np.abs(np.asarray(ws.log_return, dtype=float)[keep, 1:])
    return {"vol_level": r.mean(axis=1),
            "atm_iv": np.asarray(ws.atm_iv, dtype=float)[keep].mean(axis=1),
            "slope": np.asarray(ws.slope, dtype=float)[keep].mean(axis=1),
            "curvature": np.asarray(ws.curvature, dtype=float)[keep].mean(axis=1)}


def out_of_range(reference, current) -> float:
    """Share of current sessions outside the reference's 1st-99th percentile range."""
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    lo, hi = np.percentile(ref, [1, 99])
    return float(np.mean((cur < lo) | (cur > hi))) if cur.size else float("nan")


def shift_z(reference, current) -> float:
    """Median shift in robust reference standard deviations (IQR / 1.349)."""
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    q1, q3 = np.percentile(ref, [25, 75])
    scale = (q3 - q1) / 1.349
    return float((np.median(cur) - np.median(ref)) / scale) if scale > 0 else float("nan")


def psi(reference: Sequence[float], current: Sequence[float], bins: int = 10,
        floor: float = 1e-4) -> float:
    """Population Stability Index over the reference distribution's quantile bins."""
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref, cur = ref[np.isfinite(ref)], cur[np.isfinite(cur)]
    if ref.size < bins or cur.size == 0:
        return float("nan")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / ref.size
    c = np.histogram(cur, edges)[0] / cur.size
    r, c = np.maximum(r, floor), np.maximum(c, floor)
    return float(np.sum((c - r) * np.log(c / r)))


def level(value: float) -> str:
    """PSI reading, by the conventional thresholds."""
    if not np.isfinite(value):
        return "n/a"
    return "stable" if value < PSI_STABLE else ("moderate" if value < PSI_SIGNIFICANT else "significant")


def oor_level(share: float) -> str:
    """Status from the share of sessions outside the training range."""
    if not np.isfinite(share):
        return "n/a"
    return ("stable" if share < OOR_MODERATE
            else "moderate" if share < OOR_SIGNIFICANT else "significant")


def soft_rule_rate(ws, cfg: AxiomConfig) -> float:
    hits = 0
    for p in ws.as_paths():
        f = check_path(p, cfg).failures
        hits += any(name in f for name in ("iv_typical", "wing_typical"))
    return hits / len(ws) if len(ws) else float("nan")


def regime_mix(ws) -> dict:
    reg = np.asarray(ws.regime)
    return {name: float(np.mean(reg == code)) for code, name in
            ((0, "calm"), (1, "normal"), (2, "stressed"))}


def drift_report(reference, current, cfg: AxiomConfig) -> dict:
    ref_f, cur_f = window_features(reference), window_features(current)
    bins = 10 if ref_f["atm_iv"].size >= 200 else 5      # small references: quintiles
    per = {f: psi(ref_f[f], cur_f[f], bins=bins) for f in FEATURES}
    worst = max((v for v in per.values() if np.isfinite(v)), default=float("nan"))
    return {"n_windows": len(current), "n_sessions": int(cur_f["atm_iv"].size),
            "psi": per, "psi_bins": bins, "psi_max": worst, "psi_status": level(worst),
            "out_of_range": {f: out_of_range(ref_f[f], cur_f[f]) for f in FEATURES},
            "status": oor_level(max(out_of_range(ref_f[f], cur_f[f]) for f in FEATURES)),
            "shift_z": {f: shift_z(ref_f[f], cur_f[f]) for f in FEATURES},
            "regime_mix": regime_mix(current), "reference_regime_mix": regime_mix(reference),
            "soft_rule_rate": soft_rule_rate(current, cfg),
            "reference_soft_rule_rate": soft_rule_rate(reference, cfg)}


def subset(ws, mask):
    from .dataset import WindowSet
    mask = np.asarray(mask, dtype=bool)
    return WindowSet(**{k: getattr(ws, k)[mask] for k in
                        ("log_return", "atm_iv", "slope", "curvature", "tau", "regime",
                         "session", "is_member")})
