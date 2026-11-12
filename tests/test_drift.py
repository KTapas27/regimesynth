"""Drift monitor: quiet on the same market, loud on a different one."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import rs  # noqa: F401,E402
from rs.drift import level, oor_level, out_of_range, psi  # noqa: E402


class TestPSI(unittest.TestCase):
    def test_same_distribution_is_stable(self):
        rng = np.random.default_rng(0)
        self.assertLess(psi(rng.normal(size=5000), rng.normal(size=5000)), 0.02)

    def test_a_shifted_distribution_is_significant(self):
        rng = np.random.default_rng(1)
        value = psi(rng.normal(size=5000), rng.normal(1.0, 1.0, size=2000))
        self.assertGreater(value, 0.25)
        self.assertEqual(level(value), "significant")

    def test_symmetric_in_sign_of_the_shift(self):
        rng = np.random.default_rng(2)
        ref = rng.normal(size=20000)
        up = psi(ref, rng.normal(0.5, 1, 20000))
        down = psi(ref, rng.normal(-0.5, 1, 20000))
        # Approximately: the bins are a sample's deciles, not the true ones.
        self.assertAlmostEqual(up, down, delta=0.06)

    def test_out_of_range_share(self):
        ref = np.linspace(0, 1, 1001)
        self.assertEqual(out_of_range(ref, [0.5, 0.6]), 0.0)
        self.assertEqual(out_of_range(ref, [0.5, 5.0]), 0.5)
        self.assertEqual(oor_level(0.05), "stable")
        self.assertEqual(oor_level(0.26), "moderate")
        self.assertEqual(oor_level(1.0), "significant")

    def test_levels(self):
        self.assertEqual(level(0.05), "stable")
        self.assertEqual(level(0.15), "moderate")
        self.assertEqual(level(float("nan")), "n/a")


if __name__ == "__main__":
    unittest.main()
