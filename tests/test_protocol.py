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
    HARD_RULES, PROTOCOL_VERSION, SOFT_RULES, SPEC, compare, generation_report,
    metric_vector, protocol_hash, split_cycles, stamp,
)

# Pinned so that changing the spec without bumping the version fails loudly.
# A genuine protocol bug is fixable: bump to v2, document it, rerun what it
# affects, keep the v1 results. Changing it silently is the thing being blocked.
EXPECTED_VERSION = "v1"
EXPECTED_SHA256 = "f70ed6596db42bd3c590e4cc2d780ae7112704a34e180f434149d6f0fd4f401b"


def fake_path(length: int = 300, seed: int = 1, leverage: float = -3.0) -> dict:
    rng = np.random.default_rng(seed)
    ret = rng.standard_t(df=4, size=length) * 0.0004
    iv = np.exp(np.log(0.15) + np.cumsum(leverage * ret + rng.normal(0, 1e-3, length)) * 0.1)
    return {
        "log_return": ret, "atm_iv": iv,
        "slope": np.full(length, -0.35), "curvature": np.full(length, 6.0),
        "tau": np.linspace(0.04, 0.03, length),
    }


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
        self.assertEqual(
            protocol_hash(), EXPECTED_SHA256,
            "protocol spec changed: bump PROTOCOL_VERSION and update EXPECTED_SHA256")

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
        metrics = metric_vector([fake_path(seed=s) for s in range(1, 6)])
        for key in ("excess_kurtosis", "acf_abs_1", "clustering_gap",
                    "leverage_mean", "leverage_share_negative", "tau_int"):
            self.assertIn(key, metrics)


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
        expected = max(1, int(round(len(self.files) * SPEC["split"]["eval_fraction"])))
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
        candidate["tau_int"] = self.reference["tau_int"] * 0.1
        result = compare(candidate, self.reference)
        self.assertFalse(result["passed"])
        self.assertIn("tau_int", result["failed"])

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
        candidate["tau_int"] = float("nan")
        self.assertIn("tau_int", compare(candidate, self.reference)["failed"])

    def test_result_records_the_protocol_it_used(self):
        result = compare(dict(self.reference), self.reference)
        self.assertEqual(result["protocol_sha256"], protocol_hash())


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
