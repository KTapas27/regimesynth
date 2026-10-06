"""SVI tests: the guarantees must hold by construction, not by luck.

The point of moving to SVI is that three things stop being checks applied after
the fact and become properties of the form. Each one gets a test.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import rs  # noqa: F401,E402
from rs.svi import (  # noqa: E402
    LEE_SLOPE_CAP, SVIParams, butterfly_ok, fit_stability, fit_svi,
)

# A plausible BankNifty-like slice: 15% ATM vol, downward skew, one month out.
# Total variance at the money is iv^2 * tau = 0.15^2 * 0.08 = 0.0018, which with
# m = 0 means a + b*sigma must equal 0.0018 — these are not free choices.
TAU = 0.08
TYPICAL = SVIParams(a=0.0002, b=0.040, rho=-0.70, m=0.0, sigma=0.040)


class TestShapeGuarantees(unittest.TestCase):
    def test_wings_are_linear_not_quadratic(self):
        """Total variance must grow linearly in |k|, which is Lee's requirement."""
        k = np.array([2.0, 4.0, 8.0, 16.0])
        w = TYPICAL.total_variance(k)
        steps = np.diff(w) / np.diff(k)
        # Successive slopes converge on a constant rather than growing.
        self.assertAlmostEqual(steps[-1], steps[-2], places=4)

    def test_wing_slopes_match_the_closed_form(self):
        left, right = TYPICAL.wing_slopes()
        self.assertAlmostEqual(right, TYPICAL.b * (1 + TYPICAL.rho), places=12)
        self.assertAlmostEqual(left, TYPICAL.b * (1 - TYPICAL.rho), places=12)
        # And the closed form agrees with the numerical derivative far out.
        k = 5_000.0
        numeric = float(TYPICAL.total_variance(k + 1) - TYPICAL.total_variance(k))
        self.assertAlmostEqual(numeric, right, places=6)

    def test_volatility_stays_positive_everywhere_without_clamping(self):
        k = np.linspace(-20, 20, 4001)
        self.assertTrue(np.all(TYPICAL.iv(k, TAU) > 0))
        self.assertTrue(np.all(np.isfinite(TYPICAL.iv(k, TAU))))

    def test_atm_volatility_is_in_a_sane_range(self):
        self.assertAlmostEqual(float(TYPICAL.iv(0.0, TAU)), 0.15, delta=0.05)

    def test_skew_points_the_right_way(self):
        """Puts cost more than calls: volatility falls as strike rises."""
        self.assertGreater(float(TYPICAL.iv(-0.05, TAU)), float(TYPICAL.iv(+0.05, TAU)))


class TestDomainConditions(unittest.TestCase):
    def test_a_typical_slice_is_valid(self):
        self.assertEqual(TYPICAL.domain_violations(), [])
        self.assertTrue(TYPICAL.ok())

    def test_negative_b_is_caught(self):
        self.assertIn("b_negative", SVIParams(0.001, -0.1, -0.5, 0.0, 0.1).domain_violations())

    def test_rho_outside_the_unit_interval_is_caught(self):
        self.assertIn("rho_out_of_range",
                      SVIParams(0.001, 0.06, -1.2, 0.0, 0.1).domain_violations())

    def test_nonpositive_sigma_is_caught(self):
        self.assertIn("sigma_nonpositive",
                      SVIParams(0.001, 0.06, -0.5, 0.0, 0.0).domain_violations())

    def test_negative_total_variance_is_caught(self):
        # a far below zero drags the minimum of w negative.
        self.assertIn("negative_variance",
                      SVIParams(-0.5, 0.06, -0.5, 0.0, 0.1).domain_violations())

    def test_lee_bound_is_a_parameter_check_now(self):
        """b(1 + |rho|) <= 2 is exactly Lee's bound, read off the parameters."""
        steep = SVIParams(0.001, 1.5, -0.7, 0.0, 0.1)
        self.assertGreater(max(steep.wing_slopes()), LEE_SLOPE_CAP)
        self.assertIn("lee_bound", steep.domain_violations())

    def test_slice_right_at_the_lee_boundary_passes(self):
        ok = SVIParams(0.001, LEE_SLOPE_CAP / 1.7, -0.7, 0.0, 0.1)
        self.assertLessEqual(max(ok.wing_slopes()), LEE_SLOPE_CAP + 1e-12)
        self.assertNotIn("lee_bound", ok.domain_violations())

    def test_nan_short_circuits(self):
        self.assertEqual(SVIParams(float("nan"), 0.06, -0.5, 0.0, 0.1).domain_violations(),
                         ["finite"])


class TestFitting(unittest.TestCase):
    def _sample(self, params: SVIParams, n: int = 25, k_max: float = 0.021):
        k = np.linspace(-k_max, k_max, n)
        return k, np.asarray(params.iv(k, TAU), dtype=float)

    def test_recovers_a_smile_it_generated(self):
        k, iv = self._sample(TYPICAL)
        fit = fit_svi(k, iv, TAU)
        self.assertIsNotNone(fit)
        self.assertLess(fit.rmse_iv, 1e-3)
        np.testing.assert_allclose(fit.params.iv(k, TAU), iv, atol=2e-3)

    def test_the_fit_is_valid_even_when_parameters_differ(self):
        """On a narrow window several parameter sets describe the same curve.

        Recovering the *curve* is the requirement; recovering the exact
        parameters is not achievable from +/-2.1% of spot and is not claimed.
        """
        k, iv = self._sample(TYPICAL)
        fit = fit_svi(k, iv, TAU)
        self.assertEqual(fit.violations(), [])

    def test_fix_m_still_fits_the_curve(self):
        k, iv = self._sample(TYPICAL)
        fit = fit_svi(k, iv, TAU, fix_m=True)
        self.assertIsNotNone(fit)
        self.assertAlmostEqual(fit.params.m, 0.0, places=6)
        self.assertLess(fit.rmse_iv, 5e-3)

    def test_noisy_input_still_yields_a_valid_slice(self):
        rng = np.random.default_rng(4)
        k, iv = self._sample(TYPICAL)
        fit = fit_svi(k, iv + rng.normal(0, 0.002, iv.size), TAU, fix_m=True)
        self.assertIsNotNone(fit)
        self.assertEqual(fit.violations(), [])

    def test_too_few_strikes_returns_none(self):
        self.assertIsNone(fit_svi([0.0, 0.01], [0.15, 0.14], TAU))

    def test_nonpositive_tau_returns_none(self):
        k, iv = self._sample(TYPICAL)
        self.assertIsNone(fit_svi(k, iv, 0.0))

    def test_garbage_volatilities_are_filtered_out(self):
        k, iv = self._sample(TYPICAL)
        iv = iv.copy()
        iv[:20] = -1.0                      # only 5 usable points left
        self.assertIsNotNone(fit_svi(k, iv, TAU))
        iv[:22] = -1.0                      # now fewer than five
        self.assertIsNone(fit_svi(k, iv, TAU))


class TestButterfly(unittest.TestCase):
    def test_a_typical_slice_is_arbitrage_free(self):
        self.assertTrue(butterfly_ok(TYPICAL, TAU))

    def test_expired_slice_is_vacuously_fine(self):
        self.assertTrue(butterfly_ok(TYPICAL, 0.0))

    def test_an_absurd_slice_is_rejected(self):
        """Enormous b with extreme rho bends prices out of convexity."""
        broken = SVIParams(a=-0.02, b=9.0, rho=0.99, m=0.0, sigma=1e-4)
        self.assertFalse(butterfly_ok(broken, TAU))


class TestStability(unittest.TestCase):
    def test_reports_per_parameter_movement(self):
        rng = np.random.default_rng(9)
        fits = []
        for _ in range(40):
            k = np.linspace(-0.021, 0.021, 25)
            iv = np.asarray(TYPICAL.iv(k, TAU)) + rng.normal(0, 0.001, 25)
            fits.append(fit_svi(k, iv, TAU, fix_m=True))
        stats = fit_stability(fits)
        self.assertEqual(stats["_n"], 40)
        self.assertEqual(stats["_domain_ok_share"], 1.0)
        for name in ("a", "b", "rho", "sigma"):
            self.assertIn("median_abs_step", stats[name])

    def test_too_few_fits_reports_nothing(self):
        self.assertEqual(fit_stability([]), {})


if __name__ == "__main__":
    unittest.main()
