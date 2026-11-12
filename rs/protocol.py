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
from typing import Iterable, Optional, Sequence

import numpy as np

from . import OUT_DIR
from .axioms import AxiomConfig, check_path, cohort_leverage
from .ess import effective_sample_size, integrated_autocorrelation_time
from .metrics import acf, excess_kurtosis, stylized_facts  # noqa: F401

PROTOCOL_VERSION = "v2"

# Rules whose violation means the path could not exist in any market. These gate
# the feed: nothing downstream sees a path that breaks one.
HARD_RULES = ("finite", "too_short", "iv_range", "wing_sanity", "lee_bound", "butterfly")

# Rules whose violation means the path is unusual rather than impossible. These
# are reported, never used to reject a path on their own — real sessions break
# them at a few percent, and a filter that discards genuine rare events defeats
# the purpose of a tool built to generate rare events.
SOFT_RULES = ("return_magnitude", "kurtosis", "leverage_sign", "leverage_magnitude")

SPEC_V1 = {
    "version": "v1",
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



# --------------------------------------------------------------------------- #
# v2
# --------------------------------------------------------------------------- #
#
# Why v2 exists, in one paragraph. v1's discriminating metric, tau_int of
# |returns| pooled across concatenated windows, was measured on real evaluation
# data alone — no model involved — in four ways. As the protocol computed it:
# 162.5. Same windows in shuffled order: 22.0. One window per session, in date
# order: 59.2. Inside each window on its own mean: a median of 1.7. So most of
# the reference came from two things that are not volatility memory inside a
# session: the 90% overlap between adjacent real windows (stride 30, length
# 300), and day-to-day adjacency between sessions, which the frozen scope ("a
# within-session generator, not a model of regime transitions") excludes. A
# generator of independent windows cannot reproduce either, so every candidate
# failed that band for a reason unrelated to its quality, and the claim that
# "no resampling method can reach it" rested on the same artefact.

SPEC_V2 = {
    "version": "v2",
    "supersedes": "v1",
    "changes_from_v1": [
        ("tau_int pooled across concatenated windows is withdrawn as an acceptance "
         "band. On real evaluation data alone it is 162.5 as v1 computed it, 22.0 "
         "with the window order shuffled, and a median of 1.7 inside each window. "
         "It measured window overlap and session adjacency, not volatility memory. "
         "Reported as tau_int_pooled_v1 for continuity, with no band."),
        ("Replaced by two order-invariant metrics that separate what the v1 number "
         "conflated: tau_int_within (persistence of |returns| inside a window) and "
         "level_dispersion (how much the volatility level differs between windows)."),
        ("leverage_share_negative is two-sided. v1 had a floor only, so a generator "
         "with 99.7% of paths negative passed a band where real data sits at 93.1%."),
        ("Generation is conditioned on the evaluation windows one-to-one: regime "
         "label, tau schedule and starting volatility, all known before the "
         "window's first return. v1 drew conditioning from the training split and "
         "compared the result with a different period."),
        ("Regime thresholds are fitted on training sessions only and applied "
         "unchanged to evaluation. v1 fitted terciles separately per split, so "
         "'stressed' meant a lower volatility level in evaluation than in training."),
        ("Baselines are conditioned identically: fitted per regime on the training "
         "split, sampled with each evaluation window's tau schedule and starting values."),
        ("raw_rejection_rate enters the verdict when supplied. v1 declared the band "
         "and compare() never checked it."),
        "A per-regime breakdown is reported for every candidate.",
        ("A session is split at any gap longer than 5 minutes and the return across "
         "the gap is dropped — the same contamination as the overnight gap, found in "
         "the 2020 circuit-breaker halts."),
        ("iv_range and wing_sanity enforce fixed bounds written into this spec — "
         "IV within [2%, 200%] while tau allows, wings finite and positive — not "
         "bounds calibrated on BankNifty 2023-25 (IV within [6.5%, 52%], wing "
         "variance at most 0.05). Calibrated, those two 'hard' rules rejected 14.2% "
         "of real 2020 training windows: real March 2020 IV was 80-105%, so the "
         "filter called the COVID crash a hallucination. A calibrated band says what "
         "is usual, not what is possible. Both bands survive as the soft rules "
         "iv_typical and wing_typical: reported, never used to reject."),
        "A second dataset, with a sealed holdout.",
    ],
    "datasets": {
        "bnf_2023": {
            "source": "Dhan /v2/charts/rollingoption cache, BANKNIFTY monthly contracts",
            "split": "identical to v1: 29 train / 1 buffer / 7 eval cycles, chronological",
            "train_windows": "exactly the v1 training windows (what GAN run 2 learned from)",
            "eval_windows": "rebuilt with training-split regime thresholds",
        },
        "nifty_2020": {
            "source": ("CloudTraderPro contract-wise 1-minute NIFTY options; the "
                       "underlying recovered by put-call parity"),
            "contracts": "monthly, front-month sessions only",
            "train": {"from": "2019-12-27", "to": "2020-04-30"},
            "member_split": ("every 5th training session in date order is held out of "
                             "training, as a same-period non-member for the membership test"),
            "buffer": {"from": "2020-05-01", "to": "2020-05-08", "rule": "discarded"},
            "eval": {"from": "2020-05-09", "to": "2020-05-28"},
            "sealed": {"from": "2020-05-29", "to": "2020-06-25"},
        },
    },
    "window": {"length": 300, "stride": 30, "unit": "one trading session",
               "max_gap_minutes": 5},
    "metrics": {
        "excess_kurtosis": SPEC_V1["metrics"]["excess_kurtosis"],
        "acf_abs_1": SPEC_V1["metrics"]["acf_abs_1"],
        "clustering_gap": SPEC_V1["metrics"]["clustering_gap"],
        "leverage": SPEC_V1["metrics"]["leverage"],
        "tau_int_within": {
            "definition": ("1 + 2 * sum(rho_k), Geyer truncation at the first "
                           "non-positive term, where rho_k is the pooled within-path "
                           "autocorrelation: each path demeaned by its own mean, lag-k "
                           "products summed inside paths only, divided by the number "
                           "of within-path pairs, normalised by the lag-0 value"),
            "series": "|log return|, excluding each path's opening bar",
            "max_lag": "path length // 4",
            "invariance": ("unchanged by the order of the paths; never pairs "
                           "observations from different paths"),
        },
        "level_dispersion": {
            "definition": "standard deviation across paths of ln(mean |log return|)",
            "series": "excluding each path's opening bar",
        },
        "tau_int_pooled_v1": {"definition": "the v1 tau_int, unchanged",
                              "acceptance": "none: reported for continuity only"},
        "ess": {"definition": "n / tau_int_within", "series": "|log return|"},
        "per_regime": {
            "reported": ["n_paths", "mean_abs_return", "excess_kurtosis",
                         "leverage_mean", "tau_int_within"],
            "conditioning_response": "mean |r| in stressed windows / mean |r| in calm windows",
            "acceptance": "none: reported, not banded",
        },
        "rejection": SPEC_V1["metrics"]["rejection"],
    },
    "hard_rules": list(HARD_RULES),
    "hard_thresholds": {
        "iv_range": {"min": 0.02, "max": 2.00, "applies_when": "tau >= 5e-4 years",
                     "basis": ("fixed, not calibrated: India VIX's all-time high is about "
                               "86%, so 200% is not a market for a broad index")},
        "wing_sanity": "implied volatility at k = +/-k_probe finite and positive",
        "lee_bound": "total-variance wing slope at most 2 (Lee's moment formula)",
        "butterfly": "call prices convex in strike (no free butterfly)",
    },
    "soft_rules": list(SOFT_RULES) + ["iv_typical", "wing_typical"],
    "soft_thresholds": {
        "iv_typical": "ATM IV inside the BankNifty 2023-25 training p1..p99 band widened 1.5x",
        "wing_typical": "wing total variance at most 0.05",
    },
    "acceptance": {
        "raw_rejection_rate": {"pass_below": 0.05, "fail_above": 0.20,
                               "basis": "pre-registered engineering criterion, not a literature value"},
        "excess_kurtosis": {"ratio_to_reference": [0.5, 2.0]},
        "acf_abs_1": {"absolute_tolerance": 0.10},
        "clustering_gap": {"min_ratio_to_reference": 0.6},
        "leverage_mean": {"absolute_tolerance": 0.15},
        "leverage_share_negative": {
            "minimum": 0.75,
            "two_sided_tolerance": ("2 * sqrt(2 * q * (1 - q) / n_sessions), "
                                    "q = (p * n_sessions + 1) / (n_sessions + 2)"),
            "basis": ("two standard errors of a difference between two proportions; p "
                      "is the reference share and n_sessions the reference's count of "
                      "independent sessions, since overlapping windows are not "
                      "independent. q adds one success and one failure (Laplace) so a "
                      "reference at exactly 0% or 100% does not collapse the band to "
                      "zero width — found when the 2020 evaluation reference came out "
                      "at 100%, before any 2020 model existed"),
        },
        "tau_int_within": {"ratio_to_reference": [0.5, 2.0],
                           "basis": "the same two-sided ratio band kurtosis uses; not tuned"},
        "level_dispersion": {"ratio_to_reference": [0.5, 2.0],
                             "basis": "the same two-sided ratio band kurtosis uses; not tuned"},
        "all_must_hold": True,
    },
    "generation": {
        "n_paths": "one generated path per evaluation window",
        "conditioning": ("paired with each evaluation window: regime label (from the "
                         "previous session), tau schedule and starting ATM volatility "
                         "— the generator's three inputs; baselines receive the same "
                         "three, regime by fitting one model per regime"),
        "seed_policy": "fixed seed per architecture, recorded with the result",
        "identical_across_architectures": ["split", "conditioning", "metrics",
                                           "n_paths", "filter", "seed_policy"],
    },
    "training_budget": {
        "rule": ("epochs chosen so the number of generator updates matches GAN run 2 "
                 "(1,100), fixed before training"),
        "basis": "a smaller dataset gets more epochs, not fewer updates",
    },
    "memorization": {
        "representation": ("the generator's own training representation: per window, "
                           "log_return, d log ATM vol, slope and curvature over 299 "
                           "steps, scaled by the generator's training normaliser, "
                           "flattened"),
        "distance": "Euclidean",
        "copy_rate": ("share of generated windows whose nearest training member is "
                      "closer than the 1st percentile of the nearest-member distances "
                      "of real non-member windows; about 0.01 if nothing is copied"),
        "membership_auc": ("AUC of minus the distance to the nearest generated window, "
                           "separating members from non-members in equal numbers; 0.5 "
                           "means the generator's output carries no trace of which "
                           "sessions it trained on"),
        "attack_sample": ("2,000 generated windows, conditioned on member and non-member "
                          "windows in equal number so conditioning cannot favour either"),
        "non_members": {"nifty_2020": "every 5th training-period session, never trained on",
                        "bnf_2023": ("evaluation windows: a later period, so the test is "
                                     "biased towards finding memorization, not away")},
        "positive_control": ("a generator that returns training members plus Gaussian "
                             "noise at 10% of each channel's scale must be caught — copy "
                             "rate at least 0.5 and AUC at least 0.9 — before any result "
                             "is read; an attack that cannot catch a copier proves nothing"),
        "flag_if": {"copy_rate_above": 0.05, "membership_auc_above": 0.60},
    },
    "sealed_holdout": {
        "dataset": "nifty_2020",
        "rule": ("built and hashed when the protocol is frozen; loaded by no scoring "
                 "path except seal.py, which scores the final model once, records the "
                 "commit, timestamp, checkpoint hash and protocol hash in "
                 "out/sealed/opened.json, and refuses a second opening"),
        "purpose": "the one result nothing was tuned against",
    },
}

SPECS = {"v1": SPEC_V1, "v2": SPEC_V2}
SPEC = SPECS[PROTOCOL_VERSION]


def _spec(version: str) -> dict:
    if version not in SPECS:
        raise ValueError(f"unknown protocol version {version!r}")
    return SPECS[version]


def protocol_hash(version: str = PROTOCOL_VERSION) -> str:
    """SHA-256 of the canonical spec. Recorded with every experiment."""
    canonical = json.dumps(_spec(version), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def stamp(version: str = PROTOCOL_VERSION) -> dict:
    """What an experiment records so its protocol is identifiable later."""
    return {"protocol_version": version, "protocol_sha256": protocol_hash(version)}


def split_cycles(files: Sequence) -> dict:
    """Chronological train / buffer / evaluation split, by cycle (bnf_2023).

    Returns the three groups. The buffer is discarded, not assigned.
    """
    ordered = sorted(Path(f) for f in files)
    n = len(ordered)
    if n < 5:
        raise ValueError(f"need at least 5 cycles to split, got {n}")
    n_eval = max(1, int(round(n * SPEC_V1["split"]["eval_fraction"])))
    n_buffer = int(SPEC_V1["split"]["buffer_cycles"])
    n_train = n - n_eval - n_buffer
    if n_train < 2:
        raise ValueError("not enough cycles for a train split")
    return {
        "train": ordered[:n_train],
        "buffer": ordered[n_train:n_train + n_buffer],
        "eval": ordered[n_train + n_buffer:],
    }


def split_sessions_by_date(sessions: Iterable[str], dataset: str = "nifty_2020") -> dict:
    """Assign ISO session dates to train / buffer / eval / sealed by the spec's ranges.

    Training sessions are further divided into members and non-members: every
    5th training session in date order is a non-member. Sessions outside every
    range are returned under "unassigned".
    """
    spec = SPEC_V2["datasets"][dataset]
    out = {k: [] for k in ("train", "buffer", "eval", "sealed", "unassigned")}
    for s in sorted(set(sessions)):
        for key in ("train", "buffer", "eval", "sealed"):
            if spec[key]["from"] <= s <= spec[key]["to"]:
                out[key].append(s)
                break
        else:
            out["unassigned"].append(s)
    train = out["train"]
    out["nonmember"] = [s for i, s in enumerate(train) if i % 5 == 4]
    out["member"] = [s for i, s in enumerate(train) if i % 5 != 4]
    return out


def _series(paths: Sequence[dict], drop_first: bool) -> list:
    out = []
    for p in paths:
        x = np.asarray(p["log_return"], dtype=float)
        if drop_first:
            x = x[1:]
        x = x[np.isfinite(x)]
        if x.size:
            out.append(x)
    return out


def tau_int_within(paths: Sequence[dict], max_lag: Optional[int] = None) -> float:
    """Integrated autocorrelation time of |r| using within-path pairs only.

    Each path is demeaned by its own mean, so a path's volatility *level* —
    which is a between-path property, measured separately as level_dispersion —
    cannot masquerade as persistence. Products are only ever formed inside one
    path, so the order the paths arrive in cannot change the answer.
    """
    xs = [np.abs(x) for x in _series(paths, drop_first=True) if x.size >= 16]
    if not xs:
        return float("nan")
    if max_lag is None:
        max_lag = max(4, min(x.size for x in xs) // 4)
    num = np.zeros(max_lag + 1)
    pairs = np.zeros(max_lag + 1)
    for x in xs:
        d = x - x.mean()
        n = d.size
        for k in range(min(max_lag, n - 1) + 1):
            num[k] += float(np.dot(d[:n - k], d[k:]))
            pairs[k] += n - k
    with np.errstate(invalid="ignore", divide="ignore"):
        gamma = num / pairs
    if not np.isfinite(gamma[0]) or gamma[0] <= 0:
        return float("nan")
    total = 0.0
    for k in range(1, max_lag + 1):
        rho = gamma[k] / gamma[0]
        if not np.isfinite(rho) or rho <= 0:
            break
        total += rho
    return float(1.0 + 2.0 * total)


def level_dispersion(paths: Sequence[dict]) -> float:
    """Standard deviation across paths of ln(mean |r|)."""
    levels = [float(np.mean(np.abs(x))) for x in _series(paths, drop_first=True)]
    levels = [v for v in levels if v > 0]
    if len(levels) < 2:
        return float("nan")
    return float(np.std(np.log(levels)))


def metric_vector(paths: Sequence[dict], version: str = PROTOCOL_VERSION) -> dict:
    """The frozen metric set, computed identically for real, baseline and model."""
    spec = _spec(version)
    paths = list(paths)
    if not paths:
        return {}
    pooled = np.concatenate([np.asarray(p["log_return"], dtype=float) for p in paths])
    facts = stylized_facts(pooled, max_lag=spec["metrics"]["acf_abs_1"]["max_lag"])
    cohort = cohort_leverage(paths)
    abs_pooled = np.abs(pooled)
    out = {
        "n_paths": len(paths),
        "n_observations": int(pooled.size),
        "excess_kurtosis": float(facts["excess_kurtosis"]),
        "acf_abs_1": float(facts["acf_abs_returns"][0]),
        "acf_1": float(facts["acf_returns"][0]),
        "clustering_gap": float(facts["clustering_gap"]),
        "leverage_mean": float(cohort["mean"]),
        "leverage_sd": float(cohort["sd"]),
        "leverage_share_negative": float(cohort["share_negative"]),
    }
    pooled_tau = float(integrated_autocorrelation_time(abs_pooled))
    if version == "v1":
        out["tau_int"] = pooled_tau
        out["ess"] = float(effective_sample_size(abs_pooled))
        return out
    within = tau_int_within(paths)
    out["tau_int_within"] = within
    out["level_dispersion"] = level_dispersion(paths)
    out["tau_int_pooled_v1"] = pooled_tau
    out["ess"] = (float(abs_pooled.size / within)
                  if np.isfinite(within) and within > 0 else float("nan"))
    return out


REGIME_NAMES = {0: "calm", 1: "normal", 2: "stressed"}


def regime_breakdown(paths: Sequence[dict], regimes: Sequence[int]) -> dict:
    """Per-regime summary, plus how strongly volatility responds to the label."""
    paths = list(paths)
    regimes = np.asarray(list(regimes), dtype=int)
    out: dict = {}
    for code, name in REGIME_NAMES.items():
        group = [p for p, r in zip(paths, regimes) if r == code]
        if not group:
            continue
        rets = np.concatenate([x for x in _series(group, drop_first=True)])
        cohort = cohort_leverage(group)
        out[name] = {
            "n_paths": len(group),
            "mean_abs_return": float(np.mean(np.abs(rets))) if rets.size else float("nan"),
            "excess_kurtosis": float(excess_kurtosis(rets)),
            "leverage_mean": float(cohort["mean"]),
            "tau_int_within": tau_int_within(group),
        }
    if "calm" in out and "stressed" in out and out["calm"]["mean_abs_return"] > 0:
        out["conditioning_response"] = (out["stressed"]["mean_abs_return"]
                                        / out["calm"]["mean_abs_return"])
    return out


def generation_report(raw_paths: Sequence[dict],
                      cfg: Optional[AxiomConfig] = None,
                      version: str = PROTOCOL_VERSION) -> dict:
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
        **stamp(version),
        "total_generated": total,
        "raw_rejection_rate": (hard_fail / total) if total else float("nan"),
        "soft_violation_rate": (soft_fail / total) if total else float("nan"),
        "accepted_count": len(accepted),
        "breakdown": breakdown,
        "breakdown_hard": {k: v for k, v in breakdown.items() if k in HARD_RULES},
        "breakdown_soft": {k: v for k, v in breakdown.items()
                           if k in _spec(version)["soft_rules"]},
        "post_filter_fidelity": metric_vector(accepted, version) if accepted else {},
    }


def _ratio_ok(value: float, reference: float, bounds) -> bool:
    if not (np.isfinite(value) and np.isfinite(reference)) or reference == 0:
        return False
    ratio = value / reference
    return bounds[0] <= ratio <= bounds[1]


def _min_ratio_ok(c: float, r: float, min_ratio: float) -> bool:
    if not (np.isfinite(c) and np.isfinite(r)):
        return False
    if r > 0:
        return bool(c / r >= min_ratio)
    # A fraction of a non-positive reference is meaningless: 0.6 x a negative
    # number is *larger* than the number, so the ratio test inverts. Fall back
    # to requiring the candidate to at least match. Found because the protocol
    # once mis-scored its own reference.
    return bool(c >= r)


def share_tolerance(reference_share: float, n_sessions: float) -> float:
    """Two standard errors of a difference between two proportions.

    The share is Laplace-smoothed first. Unsmoothed, a reference at exactly
    100% gives a standard error of zero and a band no candidate can meet
    unless it is also exactly 100% — the 2020 evaluation reference is.
    """
    p = float(reference_share)
    n = float(n_sessions)
    if not (np.isfinite(p) and np.isfinite(n)) or n <= 0:
        return float("nan")
    q = (p * n + 1.0) / (n + 2.0)
    return float(2.0 * np.sqrt(2.0 * q * (1.0 - q) / n))


def compare(candidate: dict, reference: dict, version: str = PROTOCOL_VERSION,
            raw_rejection_rate: Optional[float] = None) -> dict:
    """Candidate metrics against the frozen reference, band by band.

    `passed` is true only when every band holds.
    """
    acc = _spec(version)["acceptance"]
    checks: dict = {}

    checks["excess_kurtosis"] = _ratio_ok(
        candidate.get("excess_kurtosis", float("nan")),
        reference.get("excess_kurtosis", float("nan")),
        acc["excess_kurtosis"]["ratio_to_reference"])

    for key in ("acf_abs_1", "leverage_mean"):
        tol = acc[key]["absolute_tolerance"]
        c, r = candidate.get(key, float("nan")), reference.get(key, float("nan"))
        checks[key] = bool(np.isfinite(c) and np.isfinite(r) and abs(c - r) <= tol)

    checks["clustering_gap"] = _min_ratio_ok(
        candidate.get("clustering_gap", float("nan")),
        reference.get("clustering_gap", float("nan")),
        acc["clustering_gap"]["min_ratio_to_reference"])

    share = candidate.get("leverage_share_negative", float("nan"))
    floor_ok = bool(np.isfinite(share) and share >= acc["leverage_share_negative"]["minimum"])

    if version == "v1":
        checks["tau_int"] = _min_ratio_ok(
            candidate.get("tau_int", float("nan")),
            reference.get("tau_int", float("nan")),
            acc["tau_int"]["min_ratio_to_reference"])
        checks["leverage_share_negative"] = floor_ok
    else:
        ref_share = reference.get("leverage_share_negative", float("nan"))
        n_sessions = reference.get("n_sessions", reference.get("n_paths", float("nan")))
        tol = share_tolerance(ref_share, n_sessions)
        checks["leverage_share_negative"] = bool(
            floor_ok and np.isfinite(tol) and abs(share - ref_share) <= tol)
        for key in ("tau_int_within", "level_dispersion"):
            checks[key] = _ratio_ok(candidate.get(key, float("nan")),
                                    reference.get(key, float("nan")),
                                    acc[key]["ratio_to_reference"])
        if raw_rejection_rate is not None:
            checks["raw_rejection_rate"] = bool(
                np.isfinite(raw_rejection_rate)
                and raw_rejection_rate < acc["raw_rejection_rate"]["pass_below"])

    return {**stamp(version), "checks": checks, "passed": all(checks.values()),
            "failed": [k for k, v in checks.items() if not v]}


def reference_path(version: str = PROTOCOL_VERSION, dataset: Optional[str] = None) -> Path:
    name = f"reference_{version}" + (f"_{dataset}" if dataset else "")
    return OUT_DIR / f"{name}.json"


def save_reference(metrics: dict, extra: Optional[dict] = None,
                   version: str = PROTOCOL_VERSION, dataset: Optional[str] = None) -> Path:
    path = reference_path(version, dataset)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {**stamp(version), "metrics": metrics}
    if dataset:
        payload["dataset"] = dataset
    if extra:
        payload.update(extra)
    path.write_text(json.dumps(payload, indent=2, default=float))
    return path


def load_reference(version: str = PROTOCOL_VERSION,
                   dataset: Optional[str] = None) -> Optional[dict]:
    path = reference_path(version, dataset)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except (ValueError, OSError):
        return None
