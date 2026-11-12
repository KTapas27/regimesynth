"""Memorization tests: the attack must catch a copier and clear an honest sampler."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import rs  # noqa: F401,E402
from rs.memorization import (auc, copying_generator, flagged,  # noqa: E402
                             memorization_report, nearest_distance)

FLAGS = {"copy_rate_above": 0.05, "membership_auc_above": 0.60}


class TestPrimitives(unittest.TestCase):
    def test_auc_extremes_and_ties(self):
        self.assertEqual(auc(np.array([2.0, 3.0]), np.array([0.0, 1.0])), 1.0)
        self.assertEqual(auc(np.array([0.0, 1.0]), np.array([2.0, 3.0])), 0.0)
        self.assertEqual(auc(np.array([1.0, 1.0]), np.array([1.0, 1.0])), 0.5)

    def test_nearest_distance_matches_brute_force(self):
        rng = np.random.default_rng(0)
        a, b = rng.normal(size=(7, 5)), rng.normal(size=(9, 5))
        brute = np.array([min(np.linalg.norm(x - y) for y in b) for x in a])
        np.testing.assert_allclose(nearest_distance(a, b, chunk=3), brute, rtol=1e-9)


class TestAttack(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(1)
        cls.members = rng.normal(size=(120, 40))
        cls.nonmembers = rng.normal(size=(120, 40))

    def test_positive_control_is_caught(self):
        copies = copying_generator(self.members, 500)
        rep = memorization_report(self.members, self.nonmembers, copies)
        self.assertGreaterEqual(rep["copy_rate"], 0.5)
        self.assertGreaterEqual(rep["membership_auc"], 0.9)
        self.assertTrue(flagged(rep, FLAGS))

    def test_an_honest_sampler_is_not_flagged(self):
        fresh = np.random.default_rng(9).normal(size=(500, 40))
        rep = memorization_report(self.members, self.nonmembers, fresh)
        self.assertLess(rep["copy_rate"], 0.05)
        self.assertLess(abs(rep["membership_auc"] - 0.5), 0.1)
        self.assertFalse(flagged(rep, FLAGS))


if __name__ == "__main__":
    unittest.main()
