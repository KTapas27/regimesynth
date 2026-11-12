"""Score a generated run under the frozen protocol. Local, after Colab.

    python3 score_run.py out/runs/raw_tcn_gan_seed7.npz

Raw output is scored first and reported with its failure breakdown. Only then
is the filter applied and the survivors rescored. Reporting post-filter numbers
alone would hand the filter's work to the generator, which is the single
easiest way to lose marks on this project.

The comparison table puts the run beside real evaluation data and both
classical references, every number computed by the same code.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import rs  # noqa: F401
from rs import OUT_DIR
from rs.axioms import AxiomConfig
from rs.config import load_config
from rs.protocol import (HARD_RULES, compare, generation_report, load_reference,
                         metric_vector, protocol_hash, stamp)
from rs.train import load_paths

METRICS = ("excess_kurtosis", "acf_abs_1", "clustering_gap", "leverage_mean",
           "leverage_share_negative", "tau_int")


def row(label: str, metrics: dict, reject=None) -> str:
    if not metrics:
        return f"{label:<22} (no paths)"
    rej = "     -" if reject is None else f"{100 * reject:5.1f}%"
    return (f"{label:<22} {metrics['excess_kurtosis']:9.2f} "
            f"{metrics['acf_abs_1']:9.3f} {metrics['clustering_gap']:10.3f} "
            f"{metrics['leverage_mean']:9.3f} "
            f"{100 * metrics['leverage_share_negative']:6.0f}% "
            f"{metrics['tau_int']:8.1f} {rej}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", help="an .npz written by rs.train.export_paths")
    ap.add_argument("--baselines", default=str(OUT_DIR / "baseline_protocol_v1.json"))
    ap.add_argument("--label", default=None)
    args = ap.parse_args()

    reference_blob = load_reference("v1")
    if reference_blob is None:
        raise SystemExit("no frozen reference: run the calibration step first")
    ref = reference_blob["metrics"]

    paths, meta = load_paths(Path(args.run))
    label = args.label or meta.get("architecture", "generator")

    print(f"protocol v1  sha256 {protocol_hash('v1')[:16]}   (v2 scoring: evaluate_v2.py)")
    if meta:
        ran_under = meta.get("protocol_sha256", "")
        match = "matches" if ran_under == protocol_hash("v1") else "DIFFERENT"
        print(f"run recorded protocol {meta.get('protocol_version', '?')} "
              f"({ran_under[:16]}) — {match}")
        print(f"run git commit {meta.get('git_commit', '?')[:12]}  seed {meta.get('seed', '?')}")
        if ran_under and ran_under != protocol_hash("v1"):
            print("\nThe run was produced under a different protocol than the one "
                  "installed here.\nCompare only within a protocol version.")

    cfg: AxiomConfig = load_config(hard_bounds="calibrated")   # protocol v1
    report = generation_report(paths, cfg, "v1")
    raw_metrics = metric_vector(paths, "v1")

    print(f"\n--- raw output, before any filtering ({report['total_generated']} paths) ---")
    print(f"raw rejection rate (hard rules) : {100 * report['raw_rejection_rate']:.1f}%")
    print(f"soft violation rate             : {100 * report['soft_violation_rate']:.1f}%")
    print(f"accepted                        : {report['accepted_count']}")
    print(f"hard failures                   : {report['breakdown_hard'] or 'none'}")
    print(f"soft failures                   : {report['breakdown_soft'] or 'none'}")

    header = (f"{'':<22} {'kurtosis':>9} {'acf|r|1':>9} {'clustering':>10} "
              f"{'leverage':>9} {'neg%':>7} {'tau_int':>8} {'raw rej':>6}")
    print(f"\n{header}\n{'-' * len(header)}")
    print(row("real (eval split)", ref))
    baselines = {}
    bpath = Path(args.baselines)
    if bpath.exists():
        blob = json.loads(bpath.read_text())
        baselines = blob.get("results", {})
        for name, rec in baselines.items():
            print(row(name, rec["metrics"], rec.get("raw_rejection_rate")))
    print(row(f"{label} (raw)", raw_metrics, report["raw_rejection_rate"]))
    if report["post_filter_fidelity"]:
        print(row(f"{label} (filtered)", report["post_filter_fidelity"]))

    print("\n--- acceptance under the frozen bands ---")
    for name, metrics in ((f"{label} raw", raw_metrics),
                          (f"{label} filtered", report["post_filter_fidelity"])):
        if not metrics:
            continue
        verdict = compare(metrics, ref, "v1")
        print(f"{name:<22} passed={str(verdict['passed']):<5} "
              f"failed: {verdict['failed'] or 'none'}")

    out = Path(args.run).with_name(Path(args.run).stem + "_score.json")
    out.write_text(json.dumps({
        **stamp("v1"), "run": str(args.run), "run_metadata": meta,
        "reference": ref, "raw_metrics": raw_metrics,
        "generation_report": report,
        "comparison_raw": compare(raw_metrics, ref, "v1"),
        "comparison_filtered": (compare(report["post_filter_fidelity"], ref, "v1")
                                if report["post_filter_fidelity"] else None),
    }, indent=2, default=float))
    print(f"\nwritten {out}")

    if report["raw_rejection_rate"] > 0.20:
        print("\nAbove the pre-registered 20% failure line on raw output. The "
              "response is to\ninspect the failure breakdown and fix the model — "
              "not to adjust the protocol.")


if __name__ == "__main__":
    main()
