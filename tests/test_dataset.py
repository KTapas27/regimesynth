"""Windowing and regime-labelling tests.

The properties that matter here are the ones whose violation would be invisible
later: a window straddling an expiry, or a regime label that peeked at the
window it describes.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import rs  # noqa: F401,E402
from rs.dataset import (  # noqa: E402
    CALM, NORMAL, STRESSED, WindowSet, label_regime, realized_volatility,
    regime_thresholds,
)


class TestRealizedVolatility(unittest.TestCase):
    def test_partial_windows_are_nan_not_guessed(self):
        rv = realized_volatility(np.full(100, 0.001), window=50)
        self.assertTrue(np.all(np.isnan(rv[:49])))
        self.assertTrue(np.all(np.isfinite(rv[49:])))

    def test_constant_returns_have_no_volatility(self):
        rv = realized_volatility(np.full(200, 0.001), window=50)
        self.assertAlmostEqual(np.nanmax(rv), 0.0, places=10)

    def test_louder_series_measures_higher(self):
        rng = np.random.default_rng(1)
        quiet = realized_volatility(rng.normal(0, 0.0002, 2000), window=375)
        loud = realized_volatility(rng.normal(0, 0.0020, 2000), window=375)
        self.assertGreater(np.nanmean(loud), 5 * np.nanmean(quiet))

    def test_matches_a_plain_rolling_std(self):
        rng = np.random.default_rng(2)
        ret = rng.normal(0, 0.001, 500)
        rv = realized_volatility(ret, window=100)
        expected = ret[:100].std() * np.sqrt(375 * 250)
        self.assertAlmostEqual(rv[99], expected, places=8)

    def test_series_shorter_than_the_window(self):
        self.assertTrue(np.all(np.isnan(realized_volatility(np.zeros(10), window=50))))


class TestRegimeLabels(unittest.TestCase):
    def test_thresholds_split_the_distribution(self):
        lo, hi = regime_thresholds(np.arange(100.0))
        self.assertLess(lo, hi)
        self.assertAlmostEqual(lo, 32.67, delta=1.0)

    def test_each_bucket_is_reachable(self):
        thresholds = (0.10, 0.20)
        self.assertEqual(label_regime(0.05, thresholds), CALM)
        self.assertEqual(label_regime(0.15, thresholds), NORMAL)
        self.assertEqual(label_regime(0.30, thresholds), STRESSED)

    def test_unknown_volatility_defaults_to_normal(self):
        self.assertEqual(label_regime(float("nan"), (0.1, 0.2)), NORMAL)

    def test_empty_input_does_not_crash(self):
        lo, hi = regime_thresholds([])
        self.assertTrue(np.isnan(lo) and np.isnan(hi))


def fake_windowset(n: int = 6, length: int = 20) -> WindowSet:
    rng = np.random.default_rng(3)
    return WindowSet(
        log_return=rng.normal(0, 0.001, (n, length)),
        atm_iv=np.full((n, length), 0.15),
        slope=np.full((n, length), -0.35),
        curvature=np.full((n, length), 5.0),
        tau=np.tile(np.linspace(0.08, 0.01, length), (n, 1)),
        regime=np.array([CALM, NORMAL, STRESSED] * (n // 3), dtype=np.int8),
        session=np.array(["2024-01-25"] * (n // 2) + ["2024-02-29"] * (n - n // 2)),
        is_member=np.array([True] * (n // 2) + [False] * (n - n // 2)),
    )


class TestWindowSet(unittest.TestCase):
    def test_summary_counts_everything(self):
        ws = fake_windowset()
        summary = ws.summary()
        self.assertEqual(summary["windows"], 6)
        self.assertEqual(summary["length"], 20)
        self.assertEqual(summary["sessions"], 2)
        self.assertEqual(sum(summary["regimes"].values()), 6)
        self.assertEqual(summary["member_windows"] + summary["nonmember_windows"], 6)

    def test_round_trips_through_disk(self):
        ws = fake_windowset()
        with tempfile.TemporaryDirectory() as tmp:
            path = ws.save(Path(tmp) / "windows.npz")
            back = WindowSet.load(path)
        np.testing.assert_allclose(back.log_return, ws.log_return)
        np.testing.assert_array_equal(back.session, ws.session)
        np.testing.assert_array_equal(back.is_member, ws.is_member)
        self.assertEqual(back.summary(), ws.summary())

    def test_as_paths_matches_the_filter_shape(self):
        from rs.axioms import check_path
        paths = fake_windowset().as_paths()
        self.assertEqual(len(paths), 6)
        # The filter must at least run on them and give a verdict, not raise.
        self.assertIsNotNone(check_path(paths[0]).ok)

    def test_member_flags_follow_sessions_not_windows(self):
        """The privacy record is one session: wholly in the training set or out.

        If one session's windows were split across member and non-member, the
        membership attack's labels would be meaningless and DP-SGD would be
        protecting a different unit than the one being tested.
        """
        ws = fake_windowset()
        for session in set(ws.session.tolist()):
            flags = set(ws.is_member[ws.session == session].tolist())
            self.assertEqual(len(flags), 1, f"session {session} is both member and not")


if __name__ == "__main__":
    unittest.main()


class TestSessionSegments(unittest.TestCase):
    """v2 session handling: gaps inside a session, one regime rule across splits."""

    @staticmethod
    def rows(day: str, minutes, vol: float = 1e-3, seed: int = 0):
        from datetime import datetime, timedelta
        from rs.features import FeatureRow
        rng = np.random.default_rng(seed)
        base = datetime.fromisoformat(f"{day}T09:15:00")
        return [FeatureRow(ts=base + timedelta(minutes=int(m)), spot=100.0,
                           log_return=float(rng.normal(0, vol)), tau=0.05, atm_iv=0.2,
                           slope=-0.3, curvature=5.0, n_strikes=10) for m in minutes]

    def test_a_long_gap_splits_the_session_and_drops_its_return(self):
        from rs.dataset import _split_at_gaps
        rows = self.rows("2020-03-13", list(range(0, 50)) + list(range(100, 160)))
        segs = _split_at_gaps(rows, 5)
        self.assertEqual([len(s) for s in segs], [50, 59])
        self.assertEqual(segs[1][0].ts.minute, (9 * 60 + 15 + 101) % 60)

    def test_short_gaps_are_left_alone(self):
        from rs.dataset import _split_at_gaps
        rows = self.rows("2020-03-13", [0, 1, 2, 5, 6, 7])
        self.assertEqual(len(_split_at_gaps(rows, 5)), 1)

    def test_v1_behaviour_without_a_gap_rule(self):
        from rs.dataset import _split_at_gaps
        rows = self.rows("2020-03-13", list(range(0, 50)) + list(range(100, 160)))
        self.assertEqual(len(_split_at_gaps(rows, None)), 1)

    def test_one_regime_rule_across_splits(self):
        """Thresholds come from training sessions only; evaluation is labelled with them."""
        from rs.dataset import build_split_windows, sessions_from_rows
        per_session = []
        days = [f"2020-01-{d:02d}" for d in range(1, 29)]
        for i, day in enumerate(days):
            vol = 1e-3 if i < 20 else 4e-3          # evaluation period is much louder
            per_session += sessions_from_rows("c", self.rows(day, range(0, 320), vol, i), 300)
        splits = {"train": set(days[:20]), "eval": set(days[20:])}
        windows, info = build_split_windows(per_session, splits, length=300, stride=30)
        # Under training thresholds the loud evaluation period is stressed, not
        # re-split into its own terciles.
        ev = windows["eval"]
        later = ev.regime[ev.session > days[21]]
        self.assertTrue(np.all(later == STRESSED))
        self.assertEqual(info["fit_on"], "train")
