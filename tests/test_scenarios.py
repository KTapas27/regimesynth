"""Scenario feed, calibration, risk measures and the API's request handling."""

from __future__ import annotations

import sys
import unittest
from datetime import date, datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import rs  # noqa: F401,E402
from engine.pricing import bs_price  # noqa: E402
from rs.calibration import apply_drift_calibration  # noqa: E402
from rs.features import iv_flattened  # noqa: E402
from rs.scenario_feed import (bs_vec, chain_at, session_snapshots, smile_iv,  # noqa: E402
                              spot_path, t_years)
from rs.stress import risk_summary, var_es  # noqa: E402


class TestPricing(unittest.TestCase):
    def test_vectorised_black_scholes_matches_the_engine(self):
        strikes = np.array([40000.0, 48000, 50000, 52000, 60000])
        sig = np.array([0.35, 0.22, 0.15, 0.17, 0.30])
        for call, ot in ((True, "CE"), (False, "PE")):
            ours = bs_vec(50000.0, strikes, 0.01, 0.065, sig, call)
            theirs = np.array([bs_price(50000.0, k, 0.01, 0.065, s, ot) for k, s in zip(strikes, sig)])
            np.testing.assert_allclose(ours, theirs, rtol=0, atol=1e-8)

    def test_smile_matches_the_feature_definition(self):
        ks = np.linspace(-0.12, 0.12, 49)
        ours = smile_iv(0.14, -0.4, 7.0, ks, 0.021)
        theirs = np.array([iv_flattened(0.14, -0.4, 7.0, k, 0.021) for k in ks])
        np.testing.assert_allclose(ours, theirs)

    def test_put_call_parity_holds_on_a_generated_chain(self):
        chain = chain_at(50000.0, 0.02, 0.15, 0.0, 0.0, step=100)
        k = 50000
        lhs = chain[("CE", k)] - chain[("PE", k)]
        rhs = 50000.0 - k * np.exp(-0.065 * 0.02)
        self.assertAlmostEqual(lhs, rhs, delta=0.11)        # two tick roundings

    def test_snapshots_carry_a_priceable_chain_every_minute(self):
        ts = [datetime(2025, 1, 30, 9, 16 + i) for i in range(5)]
        snaps = session_snapshots(ts, spot_path(50000.0, [0, 1e-3, -1e-3, 0, 0]),
                                  [0.15] * 5, [-0.3] * 5, [5.0] * 5, date(2025, 1, 30), "BANKNIFTY")
        self.assertEqual(len(snaps), 5)
        for s in snaps:
            self.assertEqual(s.dte(), 0)
            self.assertIsNotNone(s.nearest_by_premium("CE", 200.0))
        self.assertAlmostEqual(t_years(ts[0], date(2025, 1, 30)), 374 / (365 * 24 * 60), places=9)


class TestCalibration(unittest.TestCase):
    def test_removes_a_tau_dependent_bias_and_leaves_the_opening_bar(self):
        edges = [-np.inf, np.log(0.01), np.inf]
        cal = {"edges_log_tau": edges, "correction": [-1e-4, 2e-5]}
        tau = np.array([[0.02, 0.005, 0.005], [0.03, 0.02, 0.001]])
        lr = np.array([[0.0, -1e-4, -1e-4], [0.0, 2e-5, -1e-4]])
        fixed = apply_drift_calibration(lr, tau, cal)
        np.testing.assert_allclose(fixed[:, 0], 0.0)
        np.testing.assert_allclose(fixed[:, 1:], 0.0, atol=1e-15)


class TestRisk(unittest.TestCase):
    def test_var_and_expected_shortfall(self):
        pnl = np.concatenate([np.full(95, 100.0), np.linspace(-1000, -100, 5)])
        var, es = var_es(pnl, 0.95)
        self.assertGreaterEqual(var, -100.0)
        self.assertGreaterEqual(es, var)
        self.assertAlmostEqual(var_es(np.arange(-50.0, 50.0), 0.99)[0], 49.01, places=2)

    def test_summary_counts_and_win_rate(self):
        out = risk_summary([100.0, -50.0, 25.0, float("nan")])
        self.assertEqual(out["n"], 3)
        self.assertAlmostEqual(out["win_rate"], 2 / 3)

    def test_drift_check_flags_a_trending_request_only(self):
        from rs.scenarios import drift_check
        flat = drift_check({"return_mean": 0.001, "return_sd": 0.01})
        self.assertFalse(flat["trending"])
        self.assertNotIn("warning", flat)
        up = drift_check({"return_mean": 0.03, "return_sd": 0.01})
        self.assertTrue(up["trending"])
        self.assertIn("+3.00%", up["warning"])
        self.assertTrue(drift_check({"return_mean": -0.02, "return_sd": 0.01})["trending"])


class TestApi(unittest.TestCase):
    def test_health_and_errors_need_no_model(self):
        from scenario_api import handle
        status, body = handle("/health", {})
        self.assertEqual(status, 200)
        self.assertIn("stressed", body["regimes"])
        self.assertEqual(handle("/nope", {})[0], 404)
        self.assertEqual(handle("/scenarios", {"dataset": ["moon"]})[0], 400)
        self.assertEqual(handle("/stress", {"n": ["999"]})[0], 400)

    @unittest.skipUnless((Path(rs.OUT_DIR) / "runs" / "tcn_gan_seed7.pt").exists(), "no checkpoint")
    def test_scenarios_end_to_end(self):
        from scenario_api import handle
        status, body = handle("/scenarios", {"regime": ["calm"], "n": ["8"], "iv0": ["0.14"]})
        self.assertEqual(status, 200)
        self.assertTrue(body["drift_calibrated"])
        self.assertEqual(body["index_risk"]["n"], 8)
        self.assertIn("trending", body["drift_check"])
        self.assertEqual(handle("/scenarios", {"regime": ["panic"]})[0], 400)


if __name__ == "__main__":
    unittest.main()
