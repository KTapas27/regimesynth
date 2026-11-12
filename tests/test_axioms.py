"""The filter must pass plausible paths and catch each specific violation.

A filter that rejects everything looks rigorous and measures nothing, so the
first test here is that a well-behaved path survives. Every other test breaks
exactly one rule and asserts that rule — and ideally only that rule — fires.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rs.axioms import (  # noqa: E402
    AxiomConfig, check_path, cohort_leverage, rejection_rate,
)
from rs.features import iv_flattened  # noqa: E402


def make_path(n: int = 400, seed: int = 3, leverage: float = -3.0,
              slope: float = -0.5, curvature: float = 0.8,
              iv0: float = 0.15) -> dict:
    """A synthetic path built to look like a real intra-cycle stretch.

    Student-t returns give fat tails; log volatility is driven off the returns
    with a negative coefficient so the leverage effect is present by design.
    """
    rng = np.random.default_rng(seed)
    ret = rng.standard_t(df=4, size=n) * 0.0006
    shocks = leverage * ret + rng.normal(0.0, 0.002, size=n)
    log_iv = np.log(iv0) + np.cumsum(shocks) * 0.1
    iv = np.exp(log_iv)
    tau = np.linspace(0.08, 0.01, n)
    return {
        "log_return": ret,
        "atm_iv": iv,
        "slope": np.full(n, slope),
        "curvature": np.full(n, curvature),
        "tau": tau,
    }


class TestPlausiblePathPasses(unittest.TestCase):
    def test_clean_path_survives(self):
        verdict = check_path(make_path())
        self.assertTrue(verdict.ok, f"clean path rejected for {verdict.failures}")

    def test_several_seeds_all_pass(self):
        for seed in range(1, 8):
            verdict = check_path(make_path(seed=seed))
            self.assertTrue(verdict.ok, f"seed {seed} rejected for {verdict.failures}")


class TestViolationsAreCaught(unittest.TestCase):
    def test_negative_volatility(self):
        path = make_path()
        path["atm_iv"] = path["atm_iv"].copy()
        path["atm_iv"][50] = -0.2
        self.assertIn("iv_range", check_path(path).failures)

    def test_absurd_volatility_level(self):
        path = make_path()
        path["atm_iv"] = path["atm_iv"].copy()
        path["atm_iv"][10] = 5.0          # 500% vol
        self.assertIn("iv_range", check_path(path).failures)

    def test_impossible_minute_move(self):
        path = make_path()
        path["log_return"] = path["log_return"].copy()
        path["log_return"][100] = 0.35    # a 35% move in one minute
        self.assertIn("return_magnitude", check_path(path).failures)

    def test_explosive_curvature_breaks_the_wing(self):
        # The window is only +/-2.1%, so it takes a very large curvature to
        # push the extrapolated wing past a believable volatility.
        path = make_path(curvature=2000.0)
        failures = check_path(path).failures
        self.assertTrue({"wing_sanity", "lee_bound"} & set(failures),
                        f"expected a wing failure, got {failures}")

    def test_leverage_sign_must_be_negative_when_enabled(self):
        # Volatility rising with prices: the leverage effect inverted.
        path = make_path(leverage=+3.0)
        cfg = AxiomConfig(leverage_mode="sign")
        self.assertIn("leverage_sign", check_path(path, cfg).failures)

    def test_leverage_is_not_policed_per_path_by_default(self):
        """Deliberate: 12 of 112 real trading days have a positive correlation.

        Gating individual paths on the leverage effect rejects honest markets,
        so the default leaves it to cohort_leverage across a batch. This test
        exists so that turning it back on is a visible decision, not a drift.
        """
        path = make_path(leverage=+3.0)
        self.assertEqual(AxiomConfig().leverage_mode, "off")
        self.assertTrue(check_path(path).ok)

    def test_leverage_magnitude_against_a_target(self):
        path = make_path(leverage=-3.0)
        cfg = AxiomConfig(leverage_mode="target", leverage_target=-0.95,
                          leverage_tol=0.02)
        failures = check_path(path, cfg).failures
        self.assertIn("leverage_magnitude", failures)

    def test_gaussian_path_is_too_well_behaved(self):
        rng = np.random.default_rng(11)
        n = 400
        ret = rng.normal(0.0, 0.0006, size=n)     # no fat tails at all
        iv = np.exp(np.log(0.15) + np.cumsum(-3.0 * ret) * 0.1)
        path = {
            "log_return": ret, "atm_iv": iv,
            "slope": np.full(n, -0.5), "curvature": np.full(n, 0.8),
            "tau": np.linspace(0.08, 0.01, n),
        }
        self.assertIn("kurtosis", check_path(path).failures)

    def test_nan_is_rejected_immediately(self):
        path = make_path()
        path["atm_iv"] = path["atm_iv"].copy()
        path["atm_iv"][5] = np.nan
        self.assertEqual(check_path(path).failures, ["finite"])

    def test_too_short_to_judge(self):
        path = {k: v[:2] for k, v in make_path().items()}
        self.assertIn("too_short", check_path(path).failures)


class TestWingFlattening(unittest.TestCase):
    def test_quadratic_is_untouched_inside_the_window(self):
        a, b, c, k_flat = 0.15, -0.5, 0.8, 0.10
        for k in (-0.08, 0.0, 0.05):
            self.assertAlmostEqual(iv_flattened(a, b, c, k, k_flat),
                                   a + b * k + c * k * k, places=12)

    def test_wing_grows_linearly_not_quadratically(self):
        a, b, c, k_flat = 0.15, -0.5, 400.0, 0.10
        quad = a + b * 0.5 + c * 0.25
        flat = iv_flattened(a, b, c, 0.5, k_flat)
        self.assertLess(flat, quad, "flattened wing should sit below the quadratic")

    def test_wing_never_goes_negative(self):
        # A steep downward skew extrapolated far enough would cross zero.
        for k in (0.5, 1.0, 5.0):
            self.assertGreater(iv_flattened(0.15, -0.5, 0.0, k, 0.10), 0.0)


class TestRejectionRate(unittest.TestCase):
    def test_rate_and_reasons(self):
        good = [make_path(seed=s) for s in range(1, 7)]
        bad = []
        for s in range(20, 24):
            path = make_path(seed=s)
            path["atm_iv"] = path["atm_iv"].copy()
            path["atm_iv"][0] = 9.0          # 900% volatility
            bad.append(path)
        rate, reasons, total = rejection_rate(good + bad)
        self.assertEqual(total, 10)
        self.assertAlmostEqual(rate, 0.4, places=6)
        self.assertEqual(reasons["iv_range"], 4)

    def test_empty_input_is_not_a_crash(self):
        rate, reasons, total = rejection_rate([])
        self.assertEqual((rate, total), (0.0, 0))
        self.assertEqual(len(reasons), 0)




class TestCohortLeverage(unittest.TestCase):
    """The leverage effect belongs to a batch, not to a single path."""

    def test_mean_is_negative_across_a_realistic_cohort(self):
        cohort = cohort_leverage([make_path(seed=s) for s in range(1, 25)])
        self.assertEqual(cohort["n"], 24)
        self.assertLess(cohort["mean"], 0.0)
        self.assertGreater(cohort["share_negative"], 0.8)

    def test_a_cohort_can_pass_while_some_members_would_fail(self):
        paths = [make_path(seed=s) for s in range(1, 20)]
        paths += [make_path(seed=s, leverage=+3.0) for s in range(50, 52)]
        cohort = cohort_leverage(paths)
        self.assertLess(cohort["mean"], 0.0)
        self.assertLess(cohort["share_negative"], 1.0)

    def test_target_comparison(self):
        paths = [make_path(seed=s) for s in range(1, 25)]
        measured = cohort_leverage(paths)["mean"]
        self.assertTrue(cohort_leverage(paths, target=measured, tol=0.01)["ok"])
        self.assertFalse(cohort_leverage(paths, target=measured + 0.5, tol=0.01)["ok"])

    def test_spread_is_reported_not_just_the_mean(self):
        """A generator could hit the mean by pinning every path to it."""
        cohort = cohort_leverage([make_path(seed=s) for s in range(1, 25)])
        self.assertGreater(cohort["sd"], 0.0)

    def test_empty_cohort(self):
        cohort = cohort_leverage([])
        self.assertEqual(cohort["n"], 0)
        self.assertFalse(cohort["ok"])

if __name__ == "__main__":
    unittest.main()


class TestHardVersusCalibrated(unittest.TestCase):
    """Protocol v2: a calibrated band describes the usual, not the possible."""

    def crash_path(self):
        n = 300
        rng = np.random.default_rng(4)
        return {"log_return": rng.standard_t(df=4, size=n) * 1e-3,
                "atm_iv": np.full(n, 0.90),            # March 2020 territory
                "slope": np.full(n, -0.30), "curvature": np.full(n, 3.0),
                "tau": np.linspace(0.03, 0.02, n)}

    def test_crash_volatility_is_unusual_not_impossible_under_v2(self):
        cfg = AxiomConfig(iv_min=0.0645, iv_max=0.524, hard_bounds="physical")
        failures = check_path(self.crash_path(), cfg).failures
        self.assertNotIn("iv_range", failures)
        self.assertIn("iv_typical", failures)

    def test_v1_behaviour_is_reproducible(self):
        cfg = AxiomConfig(iv_min=0.0645, iv_max=0.524, hard_bounds="calibrated")
        failures = check_path(self.crash_path(), cfg).failures
        self.assertIn("iv_range", failures)
        self.assertNotIn("iv_typical", failures)

    def test_physical_bounds_still_reject_nonsense(self):
        path = self.crash_path()
        path["atm_iv"] = np.full(300, 3.5)             # 350%: not a market
        cfg = AxiomConfig(hard_bounds="physical")
        self.assertIn("iv_range", check_path(path, cfg).failures)
