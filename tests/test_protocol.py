"""Protocol tests.

The protocol's job is to stop the evaluation moving after results are seen, so
these tests check the mechanisms that would allow it to move: the split leaking,
the hash drifting from the version, the bands being applied loosely, and the
filter's work being credited to the generator.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import rs  # noqa: F401,E402
from rs.protocol import (  # noqa: E402
    HARD_RULES, PROTOCOL_VERSION, SOFT_RULES, SPEC, SPEC_V1, SPEC_V2, compare,
    generation_report, level_dispersion, metric_vector, protocol_hash,
    regime_breakdown, share_tolerance, split_cycles, split_sessions_by_date, stamp,
    tau_int_within,
)
from rs.ess import integrated_autocorrelation_time  # noqa: E402

# Pinned so that changing the spec without bumping the version fails loudly.
# A genuine protocol bug is fixable: bump to v2, document it, rerun what it
# affects, keep the v1 results. Changing it silently is the thing being blocked.
EXPECTED_VERSION = "v2"
EXPECTED_SHA256 = {
    "v1": "f70ed6596db42bd3c590e4cc2d780ae7112704a34e180f434149d6f0fd4f401b",
    "v2": "311361ec662ade7f5a25b75ddef735f46979962a784327c3109db8fa042f0d70",
}


def fake_path(length: int = 300, seed: int = 1, leverage: float = -3.0) -> dict:
    rng = np.random.default_rng(seed)
    ret = rng.standard_t(df=4, size=length) * 0.0004
    iv = np.exp(np.log(0.15) + np.cumsum(leverage * ret + rng.normal(0, 1e-3, length)) * 0.1)
    return {
        "log_return": ret, "atm_iv": iv,
        "slope": np.full(length, -0.35), "curvature": np.full(length, 6.0),
        "tau": np.linspace(0.04, 0.03, length),
    }


def SPECS_ACCEPTANCE(version):
    return (SPEC_V1 if version == "v1" else SPEC_V2)["acceptance"]


class TestVersioning(unittest.TestCase):
    def test_version_is_pinned(self):
        self.assertEqual(PROTOCOL_VERSION, EXPECTED_VERSION)

    def test_hash_is_stable_across_calls(self):
        self.assertEqual(protocol_hash(), protocol_hash())

    def test_hash_matches_the_pinned_value(self):
        """A deliberate-change gate, not an immutability lock.

        Editing the spec changes the hash and fails here. The fix is to bump
        PROTOCOL_VERSION, update this constant, document what changed and why,
        and rerun the experiments the change affects — keeping the old results
        under their old version. What this blocks is editing the evaluation
        after seeing a result and leaving no trace.
        """
        for version, expected in EXPECTED_SHA256.items():
            self.assertEqual(
                protocol_hash(version), expected,
                f"protocol {version} spec changed: bump PROTOCOL_VERSION and update "
                "EXPECTED_SHA256")

    def test_v1_survives_the_bump_unchanged(self):
        """Old results stay verifiable: v1's spec and hash must not move."""
        self.assertEqual(SPEC_V1["version"], "v1")
        self.assertEqual(protocol_hash("v1"), EXPECTED_SHA256["v1"])
        self.assertIn("tau_int", SPEC_V1["acceptance"])
        self.assertNotIn("tau_int", SPEC_V2["acceptance"])

    def test_hash_is_sensitive_to_the_spec(self):
        """Any change to a declared value must change the hash."""
        before = protocol_hash()
        original = SPEC["acceptance"]["raw_rejection_rate"]["pass_below"]
        try:
            SPEC["acceptance"]["raw_rejection_rate"]["pass_below"] = 0.99
            self.assertNotEqual(protocol_hash(), before)
        finally:
            SPEC["acceptance"]["raw_rejection_rate"]["pass_below"] = original
        self.assertEqual(protocol_hash(), before)

    def test_stamp_carries_both_identifiers(self):
        s = stamp()
        self.assertEqual(s["protocol_version"], PROTOCOL_VERSION)
        self.assertEqual(len(s["protocol_sha256"]), 64)

    def test_hard_and_soft_rules_are_disjoint(self):
        self.assertFalse(set(HARD_RULES) & set(SOFT_RULES))

    def test_every_acceptance_band_names_a_metric_that_exists(self):
        paths = [fake_path(seed=s) for s in range(1, 6)]
        for version in ("v1", "v2"):
            metrics = metric_vector(paths, version)
            bands = [k for k in SPECS_ACCEPTANCE(version) if k not in
                     ("all_must_hold", "raw_rejection_rate")]
            for key in bands:
                self.assertIn(key, metrics, f"{version}: band {key} has no metric")


class TestSplit(unittest.TestCase):
    def setUp(self):
        self.files = [Path(f"BANKNIFTY_2024-{m:02d}-01.jsonl.gz") for m in range(1, 13)]
        self.files += [Path(f"BANKNIFTY_2025-{m:02d}-01.jsonl.gz") for m in range(1, 13)]

    def test_groups_do_not_overlap(self):
        sp = split_cycles(self.files)
        train, buf, ev = set(sp["train"]), set(sp["buffer"]), set(sp["eval"])
        self.assertFalse(train & ev)
        self.assertFalse(train & buf)
        self.assertFalse(buf & ev)

    def test_buffer_is_discarded_not_assigned(self):
        sp = split_cycles(self.files)
        assigned = len(sp["train"]) + len(sp["eval"])
        self.assertEqual(assigned + len(sp["buffer"]), len(self.files))
        self.assertGreaterEqual(len(sp["buffer"]), 1)

    def test_evaluation_is_strictly_later_in_time(self):
        """Chronological, so every eval cycle postdates every train cycle."""
        sp = split_cycles(self.files)
        self.assertLess(max(f.stem for f in sp["train"]),
                        min(f.stem for f in sp["eval"]))

    def test_eval_fraction_is_respected(self):
        sp = split_cycles(self.files)
        expected = max(1, int(round(len(self.files) * SPEC_V1["split"]["eval_fraction"])))
        self.assertEqual(len(sp["eval"]), expected)

    def test_is_deterministic(self):
        a, b = split_cycles(self.files), split_cycles(self.files)
        self.assertEqual(a["eval"], b["eval"])

    def test_order_of_input_does_not_matter(self):
        shuffled = list(reversed(self.files))
        self.assertEqual(split_cycles(self.files)["eval"], split_cycles(shuffled)["eval"])

    def test_refuses_too_few_cycles(self):
        with self.assertRaises(ValueError):
            split_cycles(self.files[:3])


class TestMetricVector(unittest.TestCase):
    def test_is_deterministic(self):
        paths = [fake_path(seed=s) for s in range(1, 8)]
        self.assertEqual(metric_vector(paths), metric_vector(paths))

    def test_empty_input_is_empty_not_a_crash(self):
        self.assertEqual(metric_vector([]), {})

    def test_reports_counts_alongside_statistics(self):
        m = metric_vector([fake_path(seed=s) for s in range(1, 5)])
        self.assertEqual(m["n_paths"], 4)
        self.assertEqual(m["n_observations"], 1200)


class TestCompare(unittest.TestCase):
    def setUp(self):
        self.reference = metric_vector([fake_path(seed=s) for s in range(1, 20)])

    def test_a_candidate_identical_to_reference_passes(self):
        """The protocol must not fail its own reference.

        Found a real bug: the min-ratio bands required reference > 0, so any
        metric whose reference came out non-positive failed automatically.
        """
        result = compare(dict(self.reference), self.reference)
        self.assertTrue(result["passed"], result["failed"])

    def test_identity_holds_even_for_a_non_positive_reference(self):
        degenerate = dict(self.reference)
        degenerate["clustering_gap"] = -0.05
        self.assertTrue(compare(dict(degenerate), degenerate)["passed"])

    def test_every_band_must_hold(self):
        """One failure is enough: the protocol declares all_must_hold."""
        self.assertTrue(SPEC["acceptance"]["all_must_hold"])
        candidate = dict(self.reference)
        candidate["tau_int_within"] = self.reference["tau_int_within"] * 0.1
        result = compare(candidate, self.reference)
        self.assertFalse(result["passed"])
        self.assertIn("tau_int_within", result["failed"])

    def test_v1_compare_is_unchanged(self):
        ref = metric_vector([fake_path(seed=s) for s in range(1, 20)], "v1")
        self.assertTrue(compare(dict(ref), ref, "v1")["passed"])
        candidate = dict(ref)
        candidate["tau_int"] = ref["tau_int"] * 0.1
        self.assertIn("tau_int", compare(candidate, ref, "v1")["failed"])

    def test_long_memory_is_not_the_only_criterion(self):
        """Matching tau while destroying leverage must still fail."""
        candidate = dict(self.reference)
        candidate["leverage_mean"] = +0.4
        candidate["leverage_share_negative"] = 0.1
        result = compare(candidate, self.reference)
        self.assertFalse(result["passed"])
        self.assertIn("leverage_mean", result["failed"])
        self.assertIn("leverage_share_negative", result["failed"])

    def test_kurtosis_overshoot_fails_not_just_undershoot(self):
        candidate = dict(self.reference)
        candidate["excess_kurtosis"] = self.reference["excess_kurtosis"] * 3
        self.assertIn("excess_kurtosis", compare(candidate, self.reference)["failed"])

    def test_nan_never_passes_silently(self):
        candidate = dict(self.reference)
        candidate["tau_int_within"] = float("nan")
        self.assertIn("tau_int_within", compare(candidate, self.reference)["failed"])

    def test_result_records_the_protocol_it_used(self):
        result = compare(dict(self.reference), self.reference)
        self.assertEqual(result["protocol_sha256"], protocol_hash())


class TestV2Metrics(unittest.TestCase):
    """The defect v2 exists to fix, reproduced on synthetic data."""

    def test_overlapping_windows_inflate_the_v1_number_not_the_v2_one(self):
        """Sessions with a level each and no memory inside. Cut into 300-step
        windows at stride 30 and pool them in order, as v1 did, and overlap plus
        between-session level differences manufacture "memory" out of nothing.
        The within-path measure must not."""
        rng = np.random.default_rng(3)
        windows = []
        for _ in range(40):                        # one volatility level per session,
            level = rng.lognormal(0, 0.4)          # i.i.d. inside it: no memory at all
            session = rng.standard_t(df=4, size=374) * 1e-3 * level
            windows += [{"log_return": session[s:s + 300]} for s in (0, 30, 60)]
        pooled_v1 = integrated_autocorrelation_time(
            np.abs(np.concatenate([w["log_return"] for w in windows])))
        within = tau_int_within(windows)
        self.assertGreater(pooled_v1, 20.0)
        self.assertLess(within, 2.0)

    def test_within_is_invariant_to_path_order(self):
        paths = [fake_path(seed=s) for s in range(1, 12)]
        shuffled = [paths[i] for i in np.random.default_rng(0).permutation(len(paths))]
        # Order invariance is mathematical, not bit-exact: averaging the
        # per-path values in a different order changes the last bit, and on
        # some platforms it does. assertEqual made this test flake in CI.
        self.assertAlmostEqual(tau_int_within(paths), tau_int_within(shuffled),
                               places=12)

    def test_within_sees_real_persistence(self):
        """It must not simply return 1: an AR(1) volatility path has memory."""
        rng = np.random.default_rng(5)
        paths = []
        for _ in range(40):
            h = np.zeros(300)
            for t in range(1, 300):
                h[t] = 0.97 * h[t - 1] + rng.normal(0, 0.25)
            paths.append({"log_return": rng.normal(0, 1, 300) * np.exp(h)})
        self.assertGreater(tau_int_within(paths), 3.0)

    def test_level_dispersion(self):
        same = [{"log_return": np.full(300, 1e-3) * (1 if i % 2 else -1)} for i in range(5)]
        self.assertAlmostEqual(level_dispersion(same), 0.0, places=12)
        varied = [{"log_return": np.full(300, 1e-3 * (i + 1))} for i in range(5)]
        self.assertGreater(level_dispersion(varied), 0.3)

    def test_leverage_share_is_two_sided(self):
        ref = metric_vector([fake_path(seed=s) for s in range(1, 20)])
        ref = dict(ref, leverage_share_negative=0.931, n_sessions=132)
        tol = share_tolerance(0.931, 132)
        self.assertAlmostEqual(tol, 0.065, places=3)
        too_uniform = dict(ref, leverage_share_negative=0.997)
        self.assertIn("leverage_share_negative", compare(too_uniform, ref)["failed"])
        close = dict(ref, leverage_share_negative=0.95)
        self.assertNotIn("leverage_share_negative", compare(close, ref)["failed"])
        below_floor = dict(ref, leverage_share_negative=0.70, n_sessions=5)
        self.assertIn("leverage_share_negative", compare(below_floor, ref)["failed"])

    def test_a_reference_at_one_hundred_percent_keeps_a_usable_band(self):
        """Unsmoothed, p = 1 gives a zero-width band; 97% would then fail."""
        self.assertGreater(share_tolerance(1.0, 11), 0.15)
        ref = dict(metric_vector([fake_path(seed=s) for s in range(1, 20)]),
                   leverage_share_negative=1.0, n_sessions=11)
        near = dict(ref, leverage_share_negative=0.97)
        self.assertNotIn("leverage_share_negative", compare(near, ref)["failed"])

    def test_raw_rejection_enters_the_verdict(self):
        ref = metric_vector([fake_path(seed=s) for s in range(1, 20)])
        self.assertTrue(compare(dict(ref), ref, raw_rejection_rate=0.0)["passed"])
        result = compare(dict(ref), ref, raw_rejection_rate=0.10)
        self.assertIn("raw_rejection_rate", result["failed"])

    def test_regime_breakdown_reports_the_response(self):
        calm = [{"log_return": np.random.default_rng(i).normal(0, 1e-4, 300),
                 "atm_iv": np.full(300, 0.1)} for i in range(5)]
        stressed = [{"log_return": np.random.default_rng(i).normal(0, 3e-4, 300),
                     "atm_iv": np.full(300, 0.3)} for i in range(5, 10)]
        out = regime_breakdown(calm + stressed, [0] * 5 + [2] * 5)
        self.assertAlmostEqual(out["conditioning_response"], 3.0, delta=0.3)


class TestSessionSplit(unittest.TestCase):
    def setUp(self):
        import datetime as dt
        start = dt.date(2019, 12, 20)
        self.days = [(start + dt.timedelta(days=i)).isoformat() for i in range(200)]
        self.parts = split_sessions_by_date(self.days)

    def test_ranges_follow_the_spec(self):
        spec = SPEC_V2["datasets"]["nifty_2020"]
        for key in ("train", "buffer", "eval", "sealed"):
            for d in self.parts[key]:
                self.assertTrue(spec[key]["from"] <= d <= spec[key]["to"])

    def test_splits_are_disjoint_and_ordered(self):
        p = self.parts
        self.assertLess(max(p["train"]), min(p["buffer"]))
        self.assertLess(max(p["buffer"]), min(p["eval"]))
        self.assertLess(max(p["eval"]), min(p["sealed"]))

    def test_members_and_nonmembers_partition_training(self):
        p = self.parts
        self.assertEqual(sorted(p["member"] + p["nonmember"]), p["train"])
        self.assertFalse(set(p["member"]) & set(p["nonmember"]))
        self.assertEqual(len(p["nonmember"]), len(p["train"]) // 5)


class TestGenerationReport(unittest.TestCase):
    def test_reports_the_three_mandatory_numbers(self):
        report = generation_report([fake_path(seed=s) for s in range(1, 11)])
        for key in ("raw_rejection_rate", "accepted_count", "post_filter_fidelity"):
            self.assertIn(key, report)

    def test_only_hard_violations_gate_the_feed(self):
        """A soft violation is counted and still passed through."""
        paths = [fake_path(seed=s) for s in range(1, 6)]
        rng = np.random.default_rng(0)
        soft = fake_path(seed=99)
        soft["log_return"] = rng.normal(0, 0.0004, 300)   # Gaussian: fails kurtosis
        report = generation_report(paths + [soft])
        self.assertIn("kurtosis", report["breakdown_soft"])
        self.assertEqual(report["accepted_count"], 6)
        self.assertEqual(report["raw_rejection_rate"], 0.0)
        self.assertGreater(report["soft_violation_rate"], 0.0)

    def test_hard_violations_are_excluded_from_the_feed(self):
        paths = [fake_path(seed=s) for s in range(1, 6)]
        broken = fake_path(seed=50)
        broken["atm_iv"] = broken["atm_iv"].copy()
        broken["atm_iv"][10] = -1.0                        # impossible, not unusual
        report = generation_report(paths + [broken])
        self.assertIn("iv_range", report["breakdown_hard"])
        self.assertEqual(report["accepted_count"], 5)
        self.assertAlmostEqual(report["raw_rejection_rate"], 1 / 6, places=6)

    def test_post_filter_fidelity_is_measured_on_survivors_only(self):
        paths = [fake_path(seed=s) for s in range(1, 6)]
        broken = fake_path(seed=50)
        broken["atm_iv"] = broken["atm_iv"].copy()
        broken["atm_iv"][10] = -1.0
        report = generation_report(paths + [broken])
        self.assertEqual(report["post_filter_fidelity"]["n_paths"], 5)

    def test_report_records_the_protocol(self):
        report = generation_report([fake_path(seed=1)])
        self.assertEqual(report["protocol_version"], PROTOCOL_VERSION)

    def test_empty_generation_does_not_crash(self):
        report = generation_report([])
        self.assertEqual(report["accepted_count"], 0)
        self.assertEqual(report["post_filter_fidelity"], {})


if __name__ == "__main__":
    unittest.main()
