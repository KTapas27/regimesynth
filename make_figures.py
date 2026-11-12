"""Regenerate every demo figure from saved results.

    python3 make_figures.py

Reads out/eval_v2_*.json, out/runs_v2/, the frozen references and the v1
windows. Trains nothing, fits nothing. The one computation here — the
measurement-artifact numbers — is deterministic, written to
out/measurement_artifact.json, and plotted from that file.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import rs  # noqa: F401
from rs import OUT_DIR
from rs import plots
from rs.config import load_config
from rs.dataset import WindowSet
from rs.ess import integrated_autocorrelation_time
from rs.protocol import generation_report, tau_int_within
from rs.train import load_paths

GAN_LABELS = {"bnf_2023": "gan_run2", "nifty_2020": "gan_2020"}


def load_eval(dataset: str):
    path = OUT_DIR / f"eval_v2_{dataset}.json"
    return json.loads(path.read_text()) if path.exists() else None


def artifact_numbers() -> dict:
    """The v1 metric versus the v2 metric, on real data and on a no-memory control."""
    ev = WindowSet.load(OUT_DIR / "windows_eval_v1.npz")
    r = np.abs(ev.log_return.astype(float))
    first = np.array([i for i in range(len(ev)) if i == 0 or ev.session[i] != ev.session[i - 1]])
    shuffled = r[np.random.default_rng(0).permutation(len(r))]

    rng = np.random.default_rng(3)
    control = []
    for _ in range(40):
        session = rng.standard_t(df=4, size=374) * 1e-3 * rng.lognormal(0, 0.4)
        control += [{"log_return": session[s:s + 300]} for s in (0, 30, 60)]

    out = {
        "real": {
            "v1 protocol: windows stacked in date order": integrated_autocorrelation_time(r.ravel()),
            "one window per session, date order": integrated_autocorrelation_time(r[first].ravel()),
            "same windows, shuffled": integrated_autocorrelation_time(shuffled.ravel()),
            "v2: measured inside each window": tau_int_within(ev.as_paths()),
        },
        "no_memory_control": {
            "v1": integrated_autocorrelation_time(
                np.abs(np.concatenate([c["log_return"] for c in control]))),
            "v2": tau_int_within(control),
        },
    }
    (OUT_DIR / "measurement_artifact.json").write_text(json.dumps(out, indent=2))
    return out


def as_list(npz: Path) -> list:
    d = np.load(npz)
    return [{k: d[k][i] for k in ("log_return", "atm_iv", "slope", "curvature", "tau")}
            for i in range(d["log_return"].shape[0])]


def main() -> None:
    made = []
    nums = artifact_numbers()
    made.append(plots.measurement_artifact(list(nums["real"].items()),
                                           (nums["no_memory_control"]["v1"],
                                            nums["no_memory_control"]["v2"])))

    cfg = load_config()
    dry, _ = load_paths(OUT_DIR / "runs_dryrun" / "raw_dryrun.npz")
    dry_report = generation_report(dry, cfg, "v2")
    counter_rows = [("Untrained generator", "untrained", dry_report["raw_rejection_rate"],
                     dry_report["breakdown_hard"])]

    for dataset, title in (("bnf_2023", "BankNifty 2023-26"), ("nifty_2020", "NIFTY 2020 (COVID)")):
        blob = load_eval(dataset)
        if blob is None:
            continue
        gan = GAN_LABELS[dataset]
        cands = {("gan" if k == gan else k): v["metrics"] for k, v in blob["candidates"].items()}
        order = {k: cands[k] for k in ("gan", "bootstrap", "garch") if k in cands}
        made.append(plots.metric_comparison_v2(
            blob["reference"], order, f"{title}: each model against real data (protocol v2)",
            path=plots.FIG_DIR / f"metric_comparison_v2_{dataset}.png"))
        for key, label in (("gan", "Trained generator"), ("bootstrap", "Block bootstrap"),
                           ("garch", "GJR-GARCH")):
            src = gan if key == "gan" else key
            if src in blob["candidates"]:
                rep = blob["candidates"][src]["generation_report"]
                counter_rows.append((f"{label} — {title}", key, rep["raw_rejection_rate"],
                                     rep["breakdown_hard"]))
        rows = [("real", {r: v["mean_abs_return"] for r, v in
                          (blob.get("reference_per_regime") or {}).items() if isinstance(v, dict)})]
        for key in ("gan", "bootstrap", "garch"):
            src = gan if key == "gan" else key
            if src in blob["candidates"]:
                rows.append((key, {r: v["mean_abs_return"] for r, v in
                                   blob["candidates"][src]["per_regime"].items()
                                   if isinstance(v, dict)}))
        counts = {r: v["n_paths"] for r, v in (blob.get("reference_per_regime") or {}).items()
                  if isinstance(v, dict)}
        made.append(plots.regime_response(rows, counts,
                                          path=plots.FIG_DIR / f"regime_response_{dataset}.png"))

        ev_file = {"bnf_2023": "windows_eval_v2_bnf_2023.npz",
                   "nifty_2020": "windows_eval_v2_nifty_2020.npz"}[dataset]
        real = WindowSet.load(OUT_DIR / ev_file).as_paths()
        synth = {}
        for key in ("gan", "bootstrap", "garch"):
            src = gan if key == "gan" else key
            f = OUT_DIR / "runs_v2" / dataset / f"{src}.npz"
            if f.exists():
                synth[key] = as_list(f)
        made.append(plots.real_vs_synthetic(real, synth,
                                            path=plots.FIG_DIR / f"real_vs_synthetic_{dataset}.png"))

    plots.SERIES.setdefault("untrained", plots.INK_SOFT)
    made.append(plots.violation_counter(counter_rows))

    panels = []
    for dataset, title in (("nifty_2020", "NIFTY 2020: same-period sessions held out"),
                           ("bnf_2023", "BankNifty: later period as non-members")):
        blob = load_eval(dataset)
        if blob and blob.get("memorization"):
            m = blob["memorization"]
            rule = m["flag_if"]
            if not m["control_caught"]:
                title += (f"\nINCONCLUSIVE by the pre-registered rule: copier AUC "
                          f"{m['positive_control']['membership_auc']:.2f} < 0.90")
            elif m["generator"]["copy_rate"] > rule["copy_rate_above"]:
                title += (f"\nFLAGGED by the pre-registered rule: copy rate "
                          f"{100 * m['generator']['copy_rate']:.1f}% > "
                          f"{100 * rule['copy_rate_above']:.0f}%")
            elif m["generator"]["membership_auc"] > rule["membership_auc_above"]:
                title += (f"\nFLAGGED by the pre-registered rule: membership AUC "
                          f"{m['generator']['membership_auc']:.2f} > "
                          f"{rule['membership_auc_above']:.2f}")
            panels.append((title, m["generator"], m["positive_control"]))
    if panels:
        made.append(plots.memorization_histograms(panels))

    ev = WindowSet.load(OUT_DIR / "windows_eval_v1.npz")
    real_smile = (float(np.median(ev.atm_iv[:, 0])), float(np.median(ev.slope[:, 0])),
                  float(np.median(ev.curvature[:, 0])))
    bad = dry[0]
    made.append(plots.impossible_smile(real_smile, (float(bad["atm_iv"][0]), float(bad["slope"][0]),
                                                    float(bad["curvature"][0])),
                                       tau=float(bad["tau"][0]), k_flat=cfg.k_flat))
    for f in made:
        print(f"wrote {f}")


if __name__ == "__main__":
    main()
