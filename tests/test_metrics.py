"""Statistics tests — each one pins a property with a known answer."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rs.metrics import (  # noqa: E402
    acf, block_bootstrap_ci, excess_kurtosis, leverage_correlation, stylized_facts,
)


class TestKurtosis(unittest.TestCase):
    def test_gaussian_is_near_zero(self):
        x = np.random.default_rng(1).normal(size=200_000)
        self.assertLess(abs(excess_kurtosis(x)), 0.1)

    def test_student_t_is_fat(self):
        x = np.random.default_rng(2).standard_t(df=4, size=200_000)
        self.assertGreater(excess_kurtosis(x), 1.0)

    def test_degenerate_input(self):
        self.assertTrue(np.isnan(excess_kurtosis([1.0, 1.0, 1.0, 1.0])))
        self.assertTrue(np.isnan(excess_kurtosis([1.0])))


class TestAcf(unittest.TestCase):
    def test_white_noise_has_no_memory(self):
        x = np.random.default_rng(3).normal(size=50_000)
        self.assertLess(np.max(np.abs(acf(x, 5))), 0.05)

    def test_ar1_decays_at_the_right_rate(self):
        rng = np.random.default_rng(4)
        n, phi = 50_000, 0.7
        x = np.zeros(n)
        for i in range(1, n):
            x[i] = phi * x[i - 1] + rng.normal()
        got = acf(x, 3)
        self.assertAlmostEqual(got[0], phi, delta=0.05)
        self.assertAlmostEqual(got[1], phi ** 2, delta=0.05)

    def test_short_series_returns_nan(self):
        self.assertTrue(np.all(np.isnan(acf([1.0, 2.0, 3.0], 10))))


class TestStylizedFacts(unittest.TestCase):
    def test_volatility_clustering_is_detected(self):
        """A GARCH-like series: returns look like noise, their sizes do not."""
        rng = np.random.default_rng(5)
        n = 40_000
        ret = np.zeros(n)
        var = 1e-4
        for i in range(n):
            var = 1e-6 + 0.1 * ret[i - 1] ** 2 + 0.88 * var
            ret[i] = rng.normal(0.0, np.sqrt(var))
        facts = stylized_facts(ret, max_lag=5)
        self.assertLess(np.max(np.abs(facts["acf_returns"])), 0.05)
        self.assertGreater(np.mean(facts["acf_abs_returns"]), 0.1)
        self.assertGreater(facts["clustering_gap"], 0.05)

    def test_plain_noise_shows_no_clustering(self):
        x = np.random.default_rng(6).normal(size=40_000)
        self.assertLess(stylized_facts(x, max_lag=5)["clustering_gap"], 0.05)


class TestLeverage(unittest.TestCase):
    def test_negative_when_volatility_rises_as_prices_fall(self):
        rng = np.random.default_rng(7)
        ret = rng.normal(0.0, 0.001, size=5_000)
        iv = np.exp(np.log(0.15) + np.cumsum(-4.0 * ret))
        self.assertLess(leverage_correlation(ret, iv), -0.5)

    def test_positive_when_the_relationship_is_inverted(self):
        rng = np.random.default_rng(8)
        ret = rng.normal(0.0, 0.001, size=5_000)
        iv = np.exp(np.log(0.15) + np.cumsum(+4.0 * ret))
        self.assertGreater(leverage_correlation(ret, iv), 0.5)

    def test_non_positive_volatility_is_refused(self):
        self.assertTrue(np.isnan(leverage_correlation([0.1, 0.2, 0.3], [0.1, 0.0, 0.2])))


class TestBlockBootstrap(unittest.TestCase):
    def test_interval_brackets_the_sample_statistic(self):
        x = np.random.default_rng(9).normal(loc=0.5, scale=1.0, size=5_000)
        lo, hi = block_bootstrap_ci(x, np.mean, block=50, n_boot=300)
        self.assertLess(lo, 0.5)
        self.assertGreater(hi, 0.5)

    def test_blocks_widen_the_interval_versus_single_points(self):
        """Dependent data: block resampling must not report a tighter interval."""
        rng = np.random.default_rng(10)
        n = 5_000
        x = np.zeros(n)
        for i in range(1, n):
            x[i] = 0.95 * x[i - 1] + rng.normal()
        wide = block_bootstrap_ci(x, np.mean, block=200, n_boot=300)
        narrow = block_bootstrap_ci(x, np.mean, block=1, n_boot=300)
        self.assertGreater(wide[1] - wide[0], narrow[1] - narrow[0])

    def test_series_shorter_than_one_block(self):
        self.assertTrue(np.isnan(block_bootstrap_ci([1.0, 2.0], np.mean, block=60)[0]))


if __name__ == "__main__":
    unittest.main()
