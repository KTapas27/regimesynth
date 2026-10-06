"""Effective-sample-size tests, pinned against series with known answers."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import rs  # noqa: F401,E402
from rs.ess import (  # noqa: E402
    effective_sample_size, ess_report, format_report,
    integrated_autocorrelation_time, window_inflation,
)


def ar1(n: int, phi: float, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + rng.normal()
    return x


def garch_like(n: int, seed: int = 2) -> np.ndarray:
    """Uncorrelated returns with strongly correlated magnitudes."""
    rng = np.random.default_rng(seed)
    ret = np.zeros(n)
    var = 1e-4
    for i in range(n):
        var = 1e-6 + 0.1 * ret[i - 1] ** 2 + 0.88 * var
        ret[i] = rng.normal(0.0, np.sqrt(var))
    return ret


class TestAutocorrelationTime(unittest.TestCase):
    def test_white_noise_is_one(self):
        x = np.random.default_rng(3).normal(size=50_000)
        self.assertAlmostEqual(integrated_autocorrelation_time(x), 1.0, delta=0.3)

    def test_ar1_matches_the_closed_form(self):
        """For AR(1), tau_int = (1 + phi) / (1 - phi)."""
        for phi in (0.5, 0.8):
            expected = (1 + phi) / (1 - phi)
            got = integrated_autocorrelation_time(ar1(200_000, phi))
            self.assertAlmostEqual(got, expected, delta=0.25 * expected)

    def test_more_dependence_means_more_deflation(self):
        self.assertGreater(integrated_autocorrelation_time(ar1(100_000, 0.9)),
                           integrated_autocorrelation_time(ar1(100_000, 0.4)))

    def test_short_series_returns_nan(self):
        self.assertTrue(np.isnan(integrated_autocorrelation_time(np.zeros(5))))


class TestEffectiveSampleSize(unittest.TestCase):
    def test_independent_draws_keep_their_count(self):
        x = np.random.default_rng(4).normal(size=20_000)
        self.assertAlmostEqual(effective_sample_size(x) / 20_000, 1.0, delta=0.3)

    def test_dependence_costs_sample_size(self):
        x = ar1(20_000, 0.9)
        self.assertLess(effective_sample_size(x), 20_000 / 5)

    def test_degenerate_input(self):
        self.assertTrue(np.isnan(effective_sample_size(np.zeros(4))))


class TestWindowInflation(unittest.TestCase):
    def test_stride_equal_to_length_is_no_inflation(self):
        got = window_inflation(3000, length=300, stride=300)
        self.assertAlmostEqual(got["inflation"], 1.0, delta=0.15)

    def test_overlap_inflates_by_roughly_length_over_stride(self):
        got = window_inflation(30_000, length=300, stride=30)
        self.assertAlmostEqual(got["inflation"], 10.0, delta=0.5)

    def test_independent_equivalent_is_minutes_over_length(self):
        got = window_inflation(30_000, length=300, stride=30)
        self.assertAlmostEqual(got["independent_equivalent"], 100.0, places=6)

    def test_series_shorter_than_one_window(self):
        got = window_inflation(100, length=300, stride=30)
        self.assertEqual(got["windows"], 0)


class TestReport(unittest.TestCase):
    def test_volatility_dependence_costs_far_more_than_return_dependence(self):
        """The whole point: |returns| has a much smaller ESS than returns.

        Quoting the ESS of returns would flatter the dataset by an order of
        magnitude, because returns are near-white while their magnitudes are not.
        """
        ret = garch_like(40_000)
        report = ess_report(ret)
        ess_ret = report["per_functional"]["returns"]["ess"]
        ess_abs = report["per_functional"]["abs_returns"]["ess"]
        self.assertLess(ess_abs, ess_ret / 2)

    def test_quote_is_the_absolute_return_figure(self):
        report = ess_report(garch_like(20_000))
        self.assertEqual(report["quote"]["value"],
                         report["per_functional"]["abs_returns"]["ess"])

    def test_includes_log_iv_change_when_given_volatility(self):
        ret = garch_like(20_000)
        iv = np.exp(np.log(0.15) + np.cumsum(-3.0 * ret) * 0.1)
        report = ess_report(ret, iv)
        self.assertIn("log_iv_change", report["per_functional"])

    def test_structural_counts_are_carried_through(self):
        report = ess_report(garch_like(30_000), n_windows=300, n_sessions=105,
                            n_cycles=37, window_length=300, stride=30)
        structural = report["structural"]
        self.assertEqual(structural["sessions"], 105)
        self.assertEqual(structural["cycles"], 37)
        self.assertGreater(structural["overlap"]["inflation"], 5.0)

    def test_formats_without_crashing(self):
        text = format_report(ess_report(garch_like(20_000), n_windows=300,
                                        n_sessions=105, window_length=300, stride=30))
        self.assertIn("quote this", text)
        self.assertIn("abs_returns", text)


if __name__ == "__main__":
    unittest.main()
