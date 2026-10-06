"""Measure the real market, then set the filter's thresholds from it.

Two Phase-1 jobs in one script:

1. **Measure the leverage correlation** the generator will be trained against.
   The doc is explicit that this must be learned and checked rather than
   injected, which means it first has to be measured.

2. **Calibrate the axiomatic filter.** A filter is only meaningful if real
   market data passes it. Real paths are run through the same rules the
   generator's output will face; a high rejection rate here means the
   thresholds are wrong, not that the market is.

Reads the cached snapshots already on disk. No vendor, no network.

    python3 calibrate.py                 # a sample across years
    python3 calibrate.py --cycles 12     # more cycles, slower
"""

from __future__ import annotations

import argparse
import json
from collections import Counter

import numpy as np

import rs  # noqa: F401
from engine.cache import CachedFeed
from rs import CACHE_DIR, OUT_DIR
from rs.axioms import AxiomConfig, check_path, cohort_leverage
from rs.config import describe
from rs.features import extract_features, iter_days, to_arrays
from rs.metrics import excess_kurtosis, leverage_correlation, stylized_facts


def pick_cycles(n: int) -> list:
    """Spread the sample across the whole cached history, not just one year."""
    files = sorted(CACHE_DIR.glob("BANKNIFTY_*.jsonl.gz"))
    if not files:
        raise SystemExit(f"no cached cycles in {CACHE_DIR}")
    if n >= len(files):
        return files
    idx = np.linspace(0, len(files) - 1, n).round().astype(int)
    return [files[i] for i in sorted(set(idx.tolist()))]


# Strikes farther than this from spot are not contracts, they are bad rows.
# Roughly 0.3% of cached strike entries sit beyond it — some as far as 6x spot.
K_IMPLAUSIBLE = 0.50


def moneyness_span(snapshots) -> tuple:
    """How wide the strike window actually is, in log-moneyness.

    Returns (median per-minute span, share of strike entries that are junk).
    Measured on a plain max, the junk rows dominate and the window looks six
    times wider than the chain really is — which then sets the flattening point
    so far out that the filter rejects every real path. Hence the screen.
    """
    spans = []
    bad = total = 0
    for snap in snapshots[::200]:
        if not snap.chain or snap.spot <= 0:
            continue
        ks = [abs(np.log(strike / snap.spot)) for (_, strike) in snap.chain if strike > 0]
        total += len(ks)
        clean = [k for k in ks if k <= K_IMPLAUSIBLE]
        bad += len(ks) - len(clean)
        if clean:
            spans.append(max(clean))
    if not spans:
        return (float("nan"), float("nan"))
    return (float(np.median(spans)), bad / total if total else 0.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cycles", type=int, default=6)
    ap.add_argument("--k-flat", type=float, default=None,
                    help="flattening point; default: the measured strike window")
    args = ap.parse_args()

    files = pick_cycles(args.cycles)
    print(f"cache      : {CACHE_DIR}")
    print(f"cycles     : {len(files)} of {len(sorted(CACHE_DIR.glob('BANKNIFTY_*.jsonl.gz')))}\n")

    per_cycle = []
    junk = []
    all_returns, all_iv, all_curv, all_slope = [], [], [], []
    spans = []

    for path in files:
        snaps = list(CachedFeed(path))
        rows = extract_features(snaps)
        # Drop each session's first return: it is the overnight gap, which is
        # about ten times a median minute move and belongs to a different
        # distribution. Leaving it in inflates kurtosis by an order of magnitude.
        rows = [r for _, day_rows in iter_days(rows) for r in day_rows[1:]]
        if len(rows) < 100:
            print(f"{path.name:32s} too few fittable minutes ({len(rows)}) — skipped")
            continue
        arrays = to_arrays(rows)
        span_med, junk_share = moneyness_span(snaps)
        spans.append(span_med)
        junk.append(junk_share)
        lev = leverage_correlation(arrays["log_return"], arrays["atm_iv"])
        rec = {
            "cycle": path.stem.replace("BANKNIFTY_", ""),
            "snapshots": len(snaps),
            "rows": len(rows),
            "coverage": len(rows) / len(snaps),
            "atm_iv_median": float(np.median(arrays["atm_iv"])),
            "curvature_median": float(np.median(arrays["curvature"])),
            "leverage_corr": lev,
            "excess_kurtosis": excess_kurtosis(arrays["log_return"]),
            "k_window": span_med,
            "junk_strike_share": junk_share,
        }
        per_cycle.append(rec)
        all_returns.append(arrays["log_return"])
        all_iv.append(arrays["atm_iv"])
        all_curv.append(arrays["curvature"])
        all_slope.append(arrays["slope"])
        print(f"{rec['cycle']:12s} rows {rec['rows']:5d} ({rec['coverage']:5.1%})  "
              f"iv {rec['atm_iv_median']:.3f}  curv {rec['curvature_median']:7.2f}  "
              f"lev {lev:+.3f}  kurt {rec['excess_kurtosis']:7.2f}")

    if not per_cycle:
        raise SystemExit("nothing usable in the cache")

    returns = np.concatenate(all_returns)
    iv = np.concatenate(all_iv)
    curv = np.concatenate(all_curv)
    slope = np.concatenate(all_slope)
    levs = np.array([r["leverage_corr"] for r in per_cycle], dtype=float)
    levs = levs[np.isfinite(levs)]

    k_window = float(np.nanmedian(spans))
    k_flat = args.k_flat if args.k_flat is not None else round(k_window, 3)

    print("\n--- measured ---")
    print(f"strike window (max |log-moneyness|) : {k_window:.4f}  "
          f"({100 * (np.exp(k_window) - 1):.1f}% from spot)")
    print(f"implausible strike rows screened out : {100 * float(np.mean(junk)):.3f}% of chain entries")
    print(f"leverage correlation, per cycle      : mean {levs.mean():+.3f}  "
          f"sd {levs.std():.3f}  min {levs.min():+.3f}  max {levs.max():+.3f}")
    print(f"ATM implied volatility               : median {np.median(iv):.3f}  "
          f"p1 {np.percentile(iv, 1):.3f}  p99 {np.percentile(iv, 99):.3f}")
    print(f"curvature                            : median {np.median(curv):7.2f}  "
          f"p1 {np.percentile(curv, 1):7.2f}  p99 {np.percentile(curv, 99):7.2f}")
    print(f"slope                                : median {np.median(slope):+.3f}  "
          f"p1 {np.percentile(slope, 1):+.3f}  p99 {np.percentile(slope, 99):+.3f}")
    print(f"one-minute |log return|              : p99 {np.percentile(np.abs(returns), 99):.5f}  "
          f"max {np.abs(returns).max():.5f}")
    facts = stylized_facts(returns, max_lag=5)
    print(f"excess kurtosis (pooled)             : {facts['excess_kurtosis']:.2f}")
    print(f"clustering gap (pooled)              : {facts['clustering_gap']:+.3f}")

    print(f"\n--- filter against real data (k_flat = {k_flat}) ---")
    cfg = AxiomConfig(
        k_flat=k_flat,
        k_probe=round(k_flat * 5.0, 4),
        leverage_mode="off",
        leverage_target=float(levs.mean()),
        leverage_tol=max(0.10, float(3 * levs.std())),
        max_abs_log_return=max(0.02, float(np.abs(returns).max() * 1.5)),
        kurtosis_min=0.5,
        kurtosis_max=max(60.0, float(facts["excess_kurtosis"] * 3)),
    )
    print(f"config : {describe(cfg)}")
    checked = rejected = 0
    reasons: Counter = Counter()
    day_paths = []
    for path in files:
        rows = extract_features(CachedFeed(path))
        for _, day_rows in iter_days(rows):
            day_rows = day_rows[1:]          # drop the overnight gap
            if len(day_rows) < 60:
                continue
            checked += 1
            day_arrays = to_arrays(day_rows)
            day_paths.append(day_arrays)
            verdict = check_path(day_arrays, cfg)
            if not verdict.ok:
                rejected += 1
                reasons.update(verdict.failures)
    rate = rejected / checked if checked else float("nan")
    print(f"real daily paths checked : {checked}")
    print(f"rejected                 : {rejected}  ({rate:.1%})")
    print(f"reasons                  : {dict(reasons) or 'none'}")
    if rate > 0.05:
        print("\nREAD THIS: real data should almost all pass. A high rate here means the")
        print("thresholds above are wrong — fix the filter before judging the generator.")

    cohort = cohort_leverage(day_paths, target=float(levs.mean()), tol=0.10)
    print("\n--- leverage across the cohort (not per path) ---")
    print(f"daily paths           : {cohort['n']}")
    print(f"mean correlation      : {cohort['mean']:+.3f}  (sd {cohort['sd']:.3f})")
    print(f"share with right sign : {cohort['share_negative']:.1%}")
    print("This is the number a generated batch has to reproduce. Individual days")
    print("scatter either side of zero, which is why it is not a per-path rule.")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "calibration.json"
    out.write_text(json.dumps({
        "per_cycle": per_cycle,
        "k_window": k_window,
        "junk_strike_share": float(np.mean(junk)),
        "k_flat": k_flat,
        "leverage_target": float(levs.mean()),
        "leverage_sd": float(levs.std()),
        "atm_iv_p1_p99": [float(np.percentile(iv, 1)), float(np.percentile(iv, 99))],
        "curvature_p1_p99": [float(np.percentile(curv, 1)), float(np.percentile(curv, 99))],
        "max_abs_log_return": float(np.abs(returns).max()),
        "pooled_excess_kurtosis": float(facts["excess_kurtosis"]),
        "real_path_rejection_rate": rate,
        "real_path_reasons": dict(reasons),
        "cohort_leverage": cohort,
    }, indent=2, default=float))
    print(f"\nwritten: {out}")


if __name__ == "__main__":
    main()
