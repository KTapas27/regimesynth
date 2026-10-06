"""End-to-end smoke run on MockFeed — no vendor, no subscription, no cache.

Proves the pipeline holds together: snapshots -> smile fit -> features ->
statistics -> axiomatic filter -> member/non-member split.

Worth reading the output rather than just checking it exits 0. MockFeed prices
a Gaussian random walk at constant volatility, so the filter *should* reject it:
no fat tails, and no leverage effect because volatility never moves. That is the
filter doing its job, and a useful reminder that MockFeed exercises the plumbing
but is not a stand-in for real market data.

    python3 run_smoke.py
"""

from __future__ import annotations

import numpy as np

import rs  # noqa: F401  (bootstraps the engine onto sys.path)
from engine.feed import MockFeed
from rs.axioms import AxiomConfig, check_path, rejection_rate
from rs.features import extract_features, iter_days, to_arrays
from rs.metrics import block_bootstrap_ci, leverage_correlation, stylized_facts
from rs.splits import split_days


def rule(title: str) -> None:
    print(f"\n{title}\n" + "-" * len(title))


def main() -> None:
    rule("1. Feed -> features")
    snaps = MockFeed(symbol="NIFTY", start="2024-09-02", days=5, iv=0.14)
    rows = extract_features(snaps)
    print(f"minutes with a fittable smile : {len(rows)}")
    print(f"sessions                      : {len(list(iter_days(rows)))}")
    print(f"recovered ATM vol (first bar) : {rows[0].atm_iv:.4f}  (MockFeed used 0.1400)")
    print(f"strikes used in that fit      : {rows[0].n_strikes}")
    print(f"tau, first -> last            : {rows[0].tau:.5f} -> {rows[-1].tau:.5f}")

    arrays = to_arrays(rows)

    rule("2. Stylized facts")
    facts = stylized_facts(arrays["log_return"], max_lag=5)
    print(f"excess kurtosis   : {facts['excess_kurtosis']:+.3f}   (real markets: strongly positive)")
    print(f"acf of returns    : {np.round(facts['acf_returns'], 3)}")
    print(f"acf of |returns|  : {np.round(facts['acf_abs_returns'], 3)}")
    print(f"clustering gap    : {facts['clustering_gap']:+.3f}   (real markets: positive)")
    lev = leverage_correlation(arrays["log_return"], arrays["atm_iv"])
    print(f"leverage corr     : {lev}   (real markets: negative)")

    lo, hi = block_bootstrap_ci(arrays["log_return"], np.std, block=60, n_boot=200)
    print(f"block-bootstrap 95% CI for return sd: [{lo:.6f}, {hi:.6f}]")

    rule("3. Axiomatic filter")
    verdict = check_path(arrays)
    print(f"verdict  : {'PASS' if verdict.ok else 'REJECT'}")
    print(f"failures : {verdict.failures or 'none'}")
    print("\nExpected. MockFeed is a Gaussian walk at fixed volatility, so it has no")
    print("fat tails and no leverage effect. The filter is supposed to catch that.")

    rule("4. Filter on paths that do look like markets")
    rng = np.random.default_rng(5)
    paths = []
    for _ in range(50):
        n = 375
        ret = rng.standard_t(df=4, size=n) * 0.0006
        iv = np.exp(np.log(0.15) + np.cumsum(-3.0 * ret + rng.normal(0, 0.002, n)) * 0.1)
        paths.append({
            "log_return": ret, "atm_iv": iv,
            "slope": np.full(n, -0.5), "curvature": np.full(n, 0.8),
            "tau": np.linspace(0.08, 0.01, n),
        })
    # Five deliberately broken paths, as a generator early in training would produce.
    for _ in range(5):
        n = 375
        ret = rng.normal(0, 0.0006, n)
        paths.append({
            "log_return": ret, "atm_iv": np.full(n, 0.15),
            "slope": np.full(n, -0.5), "curvature": np.full(n, 900.0),
            "tau": np.linspace(0.08, 0.01, n),
        })
    rate, reasons, total = rejection_rate(paths)
    print(f"paths checked  : {total}")
    print(f"rejection rate : {rate:.1%}   (target at convergence: under 5%)")
    print(f"reasons        : {dict(reasons)}")

    rule("5. Member / non-member split")
    days = [d for d, _ in iter_days(rows)]
    try:
        split = split_days(days, window_days=2, gap_days=1)
        print(split.summary())
    except ValueError as exc:
        print(f"not enough sessions in a 5-day mock run: {exc}")

    rule("Done")
    print("Everything above ran without a data vendor. Swapping the feed changes")
    print("nothing in this file.")


if __name__ == "__main__":
    main()
