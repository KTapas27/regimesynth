"""Baseline tests.

The property that matters most is interface parity: a baseline must emit paths
indistinguishable in *shape* from the generator's, or the comparison between
them is not a comparison. Every test here runs the baseline output through the
same machinery real data goes through.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import rs  # noqa: F401,E402
from rs.axioms import check_path, cohort_leverage  # noqa: E402
from rs.baselines import BlockBootstrap, GarchComposite  # noqa: E402
from rs.metrics import excess_kurtosis, stylized_facts  # noqa: E402

try:
    import arch  # noqa: F401
    HAVE_ARCH = True
except ImportError:
    HAVE_ARCH = False


def realistic_paths(n: int = 30, length: int = 300, seed: int = 3) -> list:
    """Source material with the properties a baseline should carry through."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        ret = np.zeros(length)
        var = 1e-8
        for i in range(length):
            var = 1e-10 + 0.1 * ret[i - 1] ** 2 + 0.88 * var
            # Student-t innovations: real minute returns are decisively
            # fat-tailed, and a Gaussian fixture leaves every test balanced on
            # the filter's kurtosis floor rather than measuring the baseline.
            ret[i] = rng.standard_t(df=4) * np.sqrt(var) * 0.7
        iv = np.exp(np.log(0.15) + np.cumsum(-3.0 * ret + rng.normal(0, 2e-4, length)))
        out.append({
            "log_return": ret,
            "atm_iv": iv,
            "slope": np.full(length, -0.35) + rng.normal(0, 0.01, length),
            "curvature": np.full(length, 6.0) + rng.normal(0, 0.2, length),
            "tau": np.linspace(0.04, 0.03, length),
        })
    return out


class TestBlockBootstrap(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = realistic_paths()
        cls.boot = BlockBootstrap(block=60, seed=11).fit(cls.source)
        cls.samples = cls.boot.sample(n_paths=40, length=300)

    def test_emits_the_same_shape_as_real_paths(self):
        for key in ("log_return", "atm_iv", "slope", "curvature", "tau"):
            self.assertIn(key, self.samples[0])
            self.assertEqual(self.samples[0][key].shape, (300,))

    def test_passes_the_filter_at_the_same_rate_as_its_source(self):
        """The invariant is parity with the source, not an absolute pass rate.

        A bootstrap is made of real minutes, so it should clear the filter about
        as often as the data it resampled. Asserting a fixed threshold instead
        would be testing the fixture's volatility level, not the bootstrap.
        """
        src_rate = np.mean([check_path(p).ok for p in self.source])
        verdicts = [check_path(p) for p in self.samples]
        got_rate = float(np.mean([v.ok for v in verdicts]))
        self.assertGreater(got_rate, 0.75 * src_rate,
                           f"source {src_rate:.0%} vs bootstrap {got_rate:.0%}; "
                           f"failures: {[v.failures for v in verdicts if not v.ok][:3]}")

    def test_volatility_stays_continuous_across_block_joins(self):
        """Increments are resampled, not levels — so no jump at a join.

        Splicing level blocks would leave a discontinuity every `block` steps.
        The largest single step must stay in the same league as the source's.
        """
        src_step = max(float(np.max(np.abs(np.diff(np.log(p["atm_iv"])))))
                       for p in self.source)
        got_step = max(float(np.max(np.abs(np.diff(np.log(p["atm_iv"])))))
                       for p in self.samples)
        self.assertLess(got_step, src_step * 3)

    def test_volatility_stays_positive(self):
        for p in self.samples:
            self.assertTrue(np.all(p["atm_iv"] > 0))

    def test_carries_fat_tails_through(self):
        pooled = np.concatenate([p["log_return"] for p in self.samples])
        self.assertGreater(excess_kurtosis(pooled), 0.5)

    def test_carries_volatility_clustering_through(self):
        pooled = np.concatenate([p["log_return"] for p in self.samples])
        self.assertGreater(stylized_facts(pooled, max_lag=5)["clustering_gap"], 0.0)

    def test_tau_is_taken_whole_not_resampled(self):
        """The clock is not a random variable: tau must stay monotone."""
        for p in self.samples:
            self.assertTrue(np.all(np.diff(p["tau"]) <= 1e-12))

    def test_blocks_are_drawn_jointly_so_leverage_survives(self):
        """The cross-channel relationship must survive resampling.

        Drawing each channel's blocks independently reproduces marginals and
        clustering perfectly while flattening the return/volatility correlation
        to zero. That failure is invisible in every univariate metric, so it
        gets its own test.
        """
        src = cohort_leverage(self.source)["mean"]
        got = cohort_leverage(self.samples)["mean"]
        self.assertLess(got, 0.0, "leverage effect lost in resampling")
        self.assertGreater(got, src * 2.0, f"source {src:.3f} vs bootstrap {got:.3f}")

    def test_is_deterministic_for_a_seed(self):
        a = BlockBootstrap(seed=5).fit(self.source).sample(3, 300)
        b = BlockBootstrap(seed=5).fit(self.source).sample(3, 300)
        np.testing.assert_allclose(a[0]["log_return"], b[0]["log_return"])

    def test_refuses_an_empty_source(self):
        with self.assertRaises(ValueError):
            BlockBootstrap().fit([])

    def test_refuses_to_sample_before_fitting(self):
        with self.assertRaises(RuntimeError):
            BlockBootstrap().sample(1, 10)


@unittest.skipUnless(HAVE_ARCH, "arch not installed")
class TestGarchComposite(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = realistic_paths(n=20)
        cls.garch = GarchComposite(seed=13).fit(cls.source)
        cls.samples = cls.garch.sample(n_paths=25, length=300)

    def test_emits_the_same_shape(self):
        for key in ("log_return", "atm_iv", "slope", "curvature", "tau"):
            self.assertEqual(self.samples[0][key].shape, (300,))

    def test_fitted_an_asymmetric_model(self):
        """o=1 is the GJR asymmetry term — the leverage effect, by construction."""
        self.assertTrue(any("gamma" in k for k in self.garch.result.params.index))

    def test_reports_the_quality_of_its_own_bridge(self):
        """The volatility-to-IV map is a bridge, so its R-squared is visible."""
        summary = self.garch.summary()
        self.assertIn("iv_map_r2", summary)
        self.assertTrue(np.isfinite(summary["iv_map_r2"]))

    def test_produces_fat_tails(self):
        pooled = np.concatenate([p["log_return"] for p in self.samples])
        self.assertGreater(excess_kurtosis(pooled), 0.3)

    def test_produces_volatility_clustering(self):
        pooled = np.concatenate([p["log_return"] for p in self.samples])
        self.assertGreater(stylized_facts(pooled, max_lag=5)["clustering_gap"], 0.0)

    def test_volatility_stays_positive(self):
        for p in self.samples:
            self.assertTrue(np.all(p["atm_iv"] > 0))

    def test_smile_shape_is_drawn_in_pairs(self):
        """Slope and curvature come from the same real observation, not separately."""
        self.assertEqual(self.garch.shape_pairs.shape[1], 2)

    def test_refuses_to_sample_before_fitting(self):
        with self.assertRaises(RuntimeError):
            GarchComposite().sample(1, 10)

    def test_a_seed_reproduces_and_another_differs(self):
        """arch's simulate() ignored the seed until 2026-11-24."""
        a = self.garch.sample(n_paths=3, length=50, seed=4)
        b = self.garch.sample(n_paths=3, length=50, seed=4)
        c = self.garch.sample(n_paths=3, length=50, seed=5)
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x["log_return"], y["log_return"])
        self.assertFalse(np.array_equal(a[0]["log_return"], c[0]["log_return"]))

    def test_conditioned_sampling_reproduces_for_a_seed(self):
        conds = [{"tau": np.linspace(0.04, 0.035, 60), "log_iv0": np.log(0.15), "regime": 0}] * 3
        a = self.garch.sample_conditioned(conds, seed=9)
        b = self.garch.sample_conditioned(conds, seed=9)
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x["log_return"], y["log_return"])
            np.testing.assert_array_equal(x["atm_iv"], y["atm_iv"])


class TestComparability(unittest.TestCase):
    """Both baselines must be measurable by the same instruments as the generator."""

    def test_cohort_leverage_runs_on_bootstrap_output(self):
        source = realistic_paths()
        samples = BlockBootstrap(seed=2).fit(source).sample(30, 300)
        cohort = cohort_leverage(samples)
        self.assertEqual(cohort["n"], 30)
        self.assertTrue(np.isfinite(cohort["mean"]))

    @unittest.skipUnless(HAVE_ARCH, "arch not installed")
    def test_cohort_leverage_runs_on_garch_output(self):
        source = realistic_paths(n=20)
        samples = GarchComposite(seed=4).fit(source).sample(20, 300)
        cohort = cohort_leverage(samples)
        self.assertEqual(cohort["n"], 20)


if __name__ == "__main__":
    unittest.main()


class TestConditionedSampling(unittest.TestCase):
    """Protocol v2: one path per evaluation window, starting where it started."""

    @classmethod
    def setUpClass(cls):
        cls.source = realistic_paths(n=20)
        cls.conds = [{"tau": np.linspace(0.05, 0.04, 300), "log_iv0": np.log(v)}
                     for v in (0.10, 0.25, 0.40)]

    def test_bootstrap_starts_at_the_given_volatility_and_clock(self):
        out = BlockBootstrap(seed=3).fit(self.source).sample_conditioned(self.conds)
        self.assertEqual(len(out), 3)
        for cond, path in zip(self.conds, out):
            self.assertAlmostEqual(path["atm_iv"][0], np.exp(cond["log_iv0"]), places=12)
            np.testing.assert_array_equal(path["tau"], cond["tau"])
            self.assertEqual(path["log_return"].size, 300)
            self.assertEqual(path["log_return"][0], 0.0)

    @unittest.skipUnless(HAVE_ARCH, "arch not installed")
    def test_garch_starts_at_the_given_volatility(self):
        g = GarchComposite(seed=3).fit(self.source)
        out = g.sample_conditioned(self.conds)
        for cond, path in zip(self.conds, out):
            self.assertAlmostEqual(path["atm_iv"][0], np.exp(cond["log_iv0"]), places=12)
        for path in out:
            self.assertEqual(path["log_return"][0], 0.0)
            self.assertEqual(path["tau"].size, 300)
