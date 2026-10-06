"""The frozen evaluation protocol.

Everything about how a generator is judged is declared here, before any
generator exists, so that nothing can be chosen after seeing a result. The
temptation this removes is real and well documented: once you have the
generator's numbers, every threshold and metric definition becomes negotiable
without anyone meaning to negotiate.

Six things the protocol fixes, in the order they can go wrong:

1. **The split, by cycle and chronological.** The last cycles are held out, a
   buffer cycle is discarded between the two, and nothing — architecture,
   hyperparameter, threshold — may be selected by looking at evaluation
   results. Splitting by cycle rather than by window matters: overlapping
   windows straddling a split boundary would leak directly.

2. **Exact metric definitions.** Every number has one implementation with
   stated parameters, so "what do you mean by leverage" has a single answer.

3. **A frozen real-data reference**, computed once on the evaluation split and
   committed to disk. Reference values must not move depending on what is being
   compared against them.

4. **Simultaneous acceptance, not a single headline.** Long-memory persistence
   is the discriminating metric against the baselines, but a generator that
   reached it while destroying leverage or inventing absurd tails has not
   succeeded. Every band must hold at once.

5. **Raw before filtered, always.** Three numbers are mandatory: the raw
   rejection rate on unfiltered output, the accepted sample count, and the
   fidelity of what survived. The filter must never silently improve the
   generator's reported quality.

6. **Identical treatment across architectures.** The GAN and the diffusion model
   get the same split, conditioning, metrics, sample count, filter and seed
   policy, or their comparison is another moving target.

Not immutable — *versioned*. The spec carries a version and a SHA-256, and every
experiment records which it ran under. Finding a genuine bug in the protocol is
not misconduct; silently changing it is. Bump to v2, document the change, rerun
what it affects, and keep the v1 results.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from . import OUT_DIR
from .axioms import AxiomConfig, check_path, cohort_leverage
from .ess import effective_sample_size, integrated_autocorrelation_time
from .metrics import acf, excess_kurtosis, stylized_facts

PROTOCOL_VERSION = "v1"

# Rules whose violation means the path could not exist in any market. These gate
# the feed: nothing downstream sees a path that breaks one.
HARD_RULES = ("finite", "too_short", "iv_range", "wing_sanity", "lee_bound", "butterfly")

# Rules whose violation means the path is unusual rather than impossible. These
# are reported, never used to reject a path on their own — real sessions break
# them at a few percent, and a filter that discards genuine rare events defeats
# the purpose of a tool built to generate rare events.
SOFT_RULES = ("return_magnitude", "kurtosis", "leverage_sign", "leverage_magnitude")

SPEC = {
    "version": PROTOCOL_VERSION,
    "split": {
        "unit": "cycle",
        "method": "chronological",
        "eval_fraction": 0.20,
        "buffer_cycles": 1,
        "rationale": ("the project's own documented failure was an out-of-sample "
                      "failure in time, so time is the axis that matters; a buffer "
                      "cycle prevents adjacency leakage"),
        "privacy_split_scope": "training portion only",
    },
    "window": {"length": 300, "stride": 30, "unit": "one trading session"},
    "metrics": {
        "excess_kurtosis": {
            "definition": "mean(((x - mean) / population_std) ** 4) - 3",
            "series": "pooled log returns",
        },
        "acf_abs_1": {
            "definition": "autocorrelation of |log return| at lag 1",
            "max_lag": 5,
        },
        "clustering_gap": {
            "definition": "mean(acf(|r|, lags 1..5)) - mean(|acf(r, lags 1..5)|)",
            "note": "a project-local statistic, defined here because it has no standard name",
        },
        "leverage": {
            "definition": "pearson corr(log_return[t], diff(log atm_iv)[t]) per path",
            "aggregation": "cohort mean, standard deviation, and share negative",
            "alignment": "contemporaneous",
            "note": ("alignment is stated because it is not neutral: a GARCH-type "
                     "conditional variance responds to the previous return, while "
                     "real implied volatility reacts within the same minute"),
        },
        "tau_int": {
            "definition": "1 + 2 * sum(acf) truncated at the first non-positive term",
            "estimator": "Geyer initial positive sequence",
            "series": "|log return|",
            "max_lag": "min(n // 4, 2000)",
        },
        "ess": {"definition": "n / tau_int", "series": "|log return|"},
        "rejection": {
            "measured_on": "raw generator output, before any filtering",
            "reported": ["raw_rejection_rate", "accepted_count", "post_filter_fidelity"],
            "breakdown": "per rule, split into hard and soft",
        },
    },
    "hard_rules": list(HARD_RULES),
    "soft_rules": list(SOFT_RULES),
    "acceptance": {
        "raw_rejection_rate": {"pass_below": 0.05, "fail_above": 0.20,
                               "basis": "pre-registered engineering criterion, not a literature value"},
        "excess_kurtosis": {"ratio_to_reference": [0.5, 2.0]},
        "acf_abs_1": {"absolute_tolerance": 0.10},
        "clustering_gap": {"min_ratio_to_reference": 0.6},
        "leverage_mean": {"absolute_tolerance": 0.15},
        "leverage_share_negative": {"minimum": 0.75},
        "tau_int": {"min_ratio_to_reference": 0.5,
                    "basis": ("the discriminating metric: the block bootstrap reaches "
                              "at most 26.6 against a real 246.9 even at block = window "
                              "length, so half of reference is a target no resampling "
                              "method can reach")},
        "all_must_hold": True,
    },
    "generation": {
        "n_paths": "equal to the number of real evaluation windows",
        "seed_policy": "fixed seed per architecture, recorded with the result",
        "identical_across_architectures": ["split", "conditioning", "metrics",
                                           "n_paths", "filter", "seed_policy"],
    },
}


def protocol_hash() -> str:
    """SHA-256 of the canonical spec. Recorded with every experiment."""
    canonical = json.dumps(SPEC, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def stamp() -> dict:
    """What an experiment records so its protocol is identifiable later."""
    return {"protocol_version": PROTOCOL_VERSION, "protocol_sha256": protocol_hash()}


def split_cycles(files: Sequence) -> dict:
    """Chronological train / buffer / evaluation split, by cycle.

    Returns the three groups. The buffer is discarded, not assigned.
    """
    ordered = sorted(Path(f) for f in files)
    n = len(ordered)
    if n < 5:
        raise ValueError(f"need at least 5 cycles to split, got {n}")
    n_eval = max(1, int(round(n * SPEC["split"]["eval_fraction"])))
    n_buffer = int(SPEC["split"]["buffer_cycles"])
    n_train = n - n_eval - n_buffer
    if n_train < 2:
        raise ValueError("not enough cycles for a train split")
    return {
        "train": ordered[:n_train],
        "buffer": ordered[n_train:n_train + n_buffer],
        "eval": ordered[n_train + n_buffer:],
    }


def metric_vector(paths: Sequence[dict]) -> dict:
    """The frozen metric set, computed identically for real, baseline and model."""
    paths = list(paths)
    if not paths:
        return {}
    pooled = np.concatenate([np.asarray(p["log_return"], dtype=float) for p in paths])
    facts = stylized_facts(pooled, max_lag=SPEC["metrics"]["acf_abs_1"]["max_lag"])
    cohort = cohort_leverage(paths)
    abs_pooled = np.abs(pooled)
    return {
        "n_paths": len(paths),
        "n_observations": int(pooled.size),
        "excess_kurtosis": float(facts["excess_kurtosis"]),
        "acf_abs_1": float(facts["acf_abs_returns"][0]),
        "acf_1": float(facts["acf_returns"][0]),
        "clustering_gap": float(facts["clustering_gap"]),
        "leverage_mean": float(cohort["mean"]),
        "leverage_sd": float(cohort["sd"]),
        "leverage_share_negative": float(cohort["share_negative"]),
        "tau_int": float(integrated_autocorrelation_time(abs_pooled)),
        "ess": float(effective_sample_size(abs_pooled)),
    }


def generation_report(raw_paths: Sequence[dict],
                      cfg: Optional[AxiomConfig] = None) -> dict:
    """The three mandatory numbers, plus the failure breakdown.

    Raw rejection is measured on everything the generator produced. The filter
    then removes hard violations only, and the surviving paths are measured
    again. Reporting post-filter fidelity without the raw rate would credit the
    filter's work to the generator.
    """
    cfg = cfg or AxiomConfig()
    raw_paths = list(raw_paths)
    hard_fail = soft_fail = 0
    breakdown: dict = {}
    accepted: list = []
    for path in raw_paths:
        failures = check_path(path, cfg).failures
        for name in failures:
            breakdown[name] = breakdown.get(name, 0) + 1
        hard = [f for f in failures if f in HARD_RULES]
        if hard:
            hard_fail += 1
            continue                      # hard violations gate the feed
        if failures:
            soft_fail += 1
        accepted.append(path)

    total = len(raw_paths)
    return {
        **stamp(),
        "total_generated": total,
        "raw_rejection_rate": (hard_fail / total) if total else float("nan"),
        "soft_violation_rate": (soft_fail / total) if total else float("nan"),
        "accepted_count": len(accepted),
        "breakdown": breakdown,
        "breakdown_hard": {k: v for k, v in breakdown.items() if k in HARD_RULES},
        "breakdown_soft": {k: v for k, v in breakdown.items() if k in SOFT_RULES},
        "post_filter_fidelity": metric_vector(accepted) if accepted else {},
    }


def _ratio_ok(value: float, reference: float, bounds) -> bool:
    if not (np.isfinite(value) and np.isfinite(reference)) or reference == 0:
        return False
    ratio = value / reference
    return bounds[0] <= ratio <= bounds[1]


def compare(candidate: dict, reference: dict) -> dict:
    """Candidate metrics against the frozen reference, band by band.

    `passed` is true only when every band holds. Long-memory persistence is the
    discriminating metric, not the definition of success.
    """
    acc = SPEC["acceptance"]
    checks: dict = {}

    checks["excess_kurtosis"] = _ratio_ok(
        candidate.get("excess_kurtosis", float("nan")),
        reference.get("excess_kurtosis", float("nan")),
        acc["excess_kurtosis"]["ratio_to_reference"])

    for key, tol in (("acf_abs_1", acc["acf_abs_1"]["absolute_tolerance"]),
                     ("leverage_mean", acc["leverage_mean"]["absolute_tolerance"])):
        c, r = candidate.get(key, float("nan")), reference.get(key, float("nan"))
        checks[key] = bool(np.isfinite(c) and np.isfinite(r) and abs(c - r) <= tol)

    for key, min_ratio in (("clustering_gap", acc["clustering_gap"]["min_ratio_to_reference"]),
                           ("tau_int", acc["tau_int"]["min_ratio_to_reference"])):
        c, r = candidate.get(key, float("nan")), reference.get(key, float("nan"))
        if not (np.isfinite(c) and np.isfinite(r)):
            checks[key] = False
        elif r > 0:
            checks[key] = bool(c / r >= min_ratio)
        else:
            # A fraction of a non-positive reference is meaningless: 0.6 x a
            # negative number is *larger* than the number, so the ratio test
            # inverts. Fall back to requiring the candidate to at least match.
            # Real evaluation references are positive for both of these, but a
            # protocol that mis-scores its own reference is broken, and that is
            # exactly what this branch was found by.
            checks[key] = bool(c >= r)

    share = candidate.get("leverage_share_negative", float("nan"))
    checks["leverage_share_negative"] = bool(
        np.isfinite(share) and share >= acc["leverage_share_negative"]["minimum"])

    return {**stamp(), "checks": checks, "passed": all(checks.values()),
            "failed": [k for k, v in checks.items() if not v]}


def reference_path(version: str = PROTOCOL_VERSION) -> Path:
    return OUT_DIR / f"reference_{version}.json"


def save_reference(metrics: dict, extra: Optional[dict] = None,
                   version: str = PROTOCOL_VERSION) -> Path:
    path = reference_path(version)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {**stamp(), "metrics": metrics}
    if extra:
        payload.update(extra)
    path.write_text(json.dumps(payload, indent=2, default=float))
    return path


def load_reference(version: str = PROTOCOL_VERSION) -> Optional[dict]:
    path = reference_path(version)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except (ValueError, OSError):
        return None
