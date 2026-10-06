"""Feature extraction tests, run against MockFeed — no subscription, no vendor.

MockFeed prices its whole chain at one known volatility, so inverting those
premiums has a correct answer to hit. If the smile fit cannot recover a flat
14% surface from clean synthetic prices, nothing built on top of it is
trustworthy.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import rs  # noqa: F401,E402  (bootstraps the engine onto sys.path)
from engine.feed import MockFeed  # noqa: E402
from rs.features import extract_features, fit_smile, iter_days, to_arrays  # noqa: E402
from rs.splits import split_days  # noqa: E402


class TestSmileFit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.snaps = list(MockFeed(symbol="NIFTY", start="2024-09-02", days=3, iv=0.14))

    def test_feed_produced_minutes(self):
        self.assertGreater(len(self.snaps), 300)

    def test_recovers_the_known_volatility(self):
        fit = fit_smile(self.snaps[0])
        self.assertIsNotNone(fit, "no fit from a full synthetic chain")
        self.assertAlmostEqual(fit.atm_iv, 0.14, delta=0.01)

    def test_flat_surface_has_no_skew(self):
        fit = fit_smile(self.snaps[0])
        self.assertAlmostEqual(fit.slope, 0.0, delta=0.05)

    def test_fit_is_tight_on_clean_prices(self):
        fit = fit_smile(self.snaps[0])
        self.assertLess(fit.rmse, 0.01)
        self.assertGreaterEqual(fit.n_strikes, 5)


class TestFeatureExtraction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        snaps = MockFeed(symbol="NIFTY", start="2024-09-02", days=3, iv=0.14)
        cls.rows = extract_features(snaps)

    def test_rows_were_produced(self):
        self.assertGreater(len(self.rows), 300)

    def test_first_return_is_zero_and_rest_are_small(self):
        self.assertEqual(self.rows[0].log_return, 0.0)
        worst = max(abs(r.log_return) for r in self.rows)
        self.assertLess(worst, 0.05, "minute returns should be small")

    def test_time_to_expiry_decreases(self):
        taus = [r.tau for r in self.rows]
        self.assertTrue(all(b <= a + 1e-12 for a, b in zip(taus, taus[1:])),
                        "tau must be non-increasing through the cycle")
        self.assertGreater(taus[0], taus[-1])

    def test_arrays_line_up(self):
        arrays = to_arrays(self.rows)
        lengths = {len(v) for v in arrays.values()}
        self.assertEqual(len(lengths), 1)
        self.assertEqual(lengths.pop(), len(self.rows))

    def test_grouping_by_day(self):
        days = list(iter_days(self.rows))
        self.assertGreaterEqual(len(days), 2)
        self.assertTrue(all(len(rows) > 100 for _, rows in days))

    def test_premium_guard_drops_mock_expiry_day(self):
        """MockFeed's expiry session has no option worth a rupee, so it goes.

        This is an artefact of the toy feed, not of the guard: MockFeed prices a
        single flat 14% surface, so its final-hours out-of-the-money premiums
        round to nothing. Real BankNifty chains carry premiums two orders of
        magnitude larger — the 5th percentile of a real cycle is around 226
        rupees — so the same guard removes nothing there. Pinned as a test so
        that if the guard ever starts biting real data, this comment is wrong
        and someone finds out.
        """
        snaps = list(MockFeed(symbol="NIFTY", start="2024-09-02", days=3, iv=0.14))
        with_guard = list(iter_days(extract_features(snaps)))
        without_guard = list(iter_days(extract_features(snaps, min_premium=0.0,
                                                       max_rmse=float("inf"))))
        self.assertEqual(len(without_guard), 3)
        self.assertLess(len(with_guard), len(without_guard))


class TestSplits(unittest.TestCase):
    def setUp(self):
        from datetime import date, timedelta
        start = date(2024, 1, 1)
        self.days = [start + timedelta(days=i) for i in range(60)]

    def test_sets_never_touch(self):
        split = split_days(self.days, window_days=5, gap_days=2)
        self.assertFalse(set(split.member_days) & set(split.nonmember_days))

    def test_gap_days_are_dropped_not_assigned(self):
        split = split_days(self.days, window_days=5, gap_days=2)
        assigned = set(split.member_days) | set(split.nonmember_days)
        self.assertTrue(set(split.dropped_days).isdisjoint(assigned))
        self.assertEqual(len(assigned) + len(split.dropped_days), len(self.days))

    def test_blocks_are_contiguous_and_the_right_length(self):
        split = split_days(self.days, window_days=5, gap_days=2)
        for block in split.member_blocks + split.nonmember_blocks:
            self.assertEqual(len(block), 5)
            for a, b in zip(block, block[1:]):
                self.assertEqual((b - a).days, 1)

    def test_both_sets_are_populated(self):
        split = split_days(self.days, window_days=5, gap_days=2, member_fraction=0.6)
        self.assertGreater(len(split.member_blocks), 0)
        self.assertGreater(len(split.nonmember_blocks), 0)

    def test_is_deterministic_for_a_seed(self):
        a = split_days(self.days, seed=42).member_days
        b = split_days(self.days, seed=42).member_days
        self.assertEqual(a, b)

    def test_refuses_an_impossible_split(self):
        with self.assertRaises(ValueError):
            split_days(self.days[:6], window_days=5, gap_days=2)


if __name__ == "__main__":
    unittest.main()
