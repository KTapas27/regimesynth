"""Overfitting measures: each checked against a case whose answer is known."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import rs  # noqa: F401,E402
from rs.overfit import (deflated_sharpe, expected_max_sharpe, pbo,  # noqa: E402
                        probabilistic_sharpe)


class TestExpectedMax(unittest.TestCase):
    def test_matches_the_maximum_of_standard_normals(self):
        """E[max of N iid N(0,1)] by simulation against the closed form."""
        rng = np.random.default_rng(0)
        for n in (10, 100):
            simulated = rng.standard_normal((20000, n)).max(axis=1).mean()
            self.assertAlmostEqual(expected_max_sharpe(n, 1.0), simulated, delta=0.06)

    def test_grows_with_the_number_of_trials(self):
        self.assertLess(expected_max_sharpe(5, 1.0), expected_max_sharpe(50, 1.0))


class TestDeflatedSharpe(unittest.TestCase):
    def test_a_real_edge_survives_deflation(self):
        rng = np.random.default_rng(1)
        m = rng.normal(0, 1, (500, 20))
        m[:, 3] += 0.4                              # one genuine edge
        out = deflated_sharpe(m)
        self.assertEqual(out["selected"], 3)
        self.assertGreater(out["dsr"], 0.95)

    def test_the_luckiest_of_many_null_strategies_does_not(self):
        """The best of 50 skill-less variants looks significant against zero and
        is not once the selection is accounted for. Its DSR sits near 0.5 by
        construction: SR0 is the expected maximum of exactly such a field."""
        rng = np.random.default_rng(2)
        out = deflated_sharpe(rng.normal(0, 1, (200, 50)))
        self.assertGreater(out["psr_vs_zero"], 0.95)
        self.assertLess(out["dsr"], 0.90)

    def test_psr_is_half_at_the_benchmark(self):
        x = np.random.default_rng(3).normal(0, 1, 10000)
        x = (x - x.mean()) / x.std(ddof=1) * 1.0 + 0.1
        self.assertAlmostEqual(probabilistic_sharpe(x, 0.1), 0.5, delta=0.02)


class TestPBO(unittest.TestCase):
    def test_pure_luck_overfits_about_half_the_time(self):
        rng = np.random.default_rng(4)
        out = pbo(rng.normal(0, 1, (400, 16)), n_blocks=8)
        self.assertEqual(out["n_splits"], 70)
        self.assertGreater(out["pbo"], 0.25)
        self.assertLess(out["pbo"], 0.75)

    def test_a_persistent_edge_does_not_overfit(self):
        rng = np.random.default_rng(5)
        m = rng.normal(0, 1, (400, 16))
        m[:, 7] += 0.5
        self.assertLess(pbo(m, n_blocks=8)["pbo"], 0.05)

    def test_refuses_impossible_splits(self):
        with self.assertRaises(ValueError):
            pbo(np.zeros((4, 3)), n_blocks=8)


if __name__ == "__main__":
    unittest.main()
