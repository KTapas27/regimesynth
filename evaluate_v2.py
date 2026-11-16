"""Score everything for one dataset under protocol v2.

    python3 evaluate_v2.py --dataset bnf_2023   --checkpoint out/runs/tcn_gan_seed7.pt --label gan_run2
    python3 evaluate_v2.py --dataset nifty_2020 --checkpoint out/runs_v2/tcn_gan_seed7.pt --label gan_2020
    python3 evaluate_v2.py --dataset nifty_2020 --label gan_2020_drift --tag _drift \
        --checkpoint out/runs_drift/nifty_2020/tcn_gan_seed7.pt      # drift-penalty retrain

Every candidate gets the same treatment, because a comparison is only as fair
as its least favoured entrant:

* one generated path per evaluation window, conditioned on that window's
  regime label, tau schedule and starting volatility;
* the block bootstrap and the GARCH composite fitted per regime on the
  training split and sampled with the same three conditions;
* the same filter, metrics, bands and per-regime breakdown.

Then the memorization test, but only after its positive control — a generator
that literally returns training windows plus noise — has been caught. Results go
to out/eval_v2_<dataset>.json; generated paths to out/runs_v2/<dataset>/.

The sealed holdout is never loaded here. See seal.py.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import rs  # noqa: F401
from rs import OUT_DIR
from rs.baselines import BlockBootstrap, GarchComposite
from rs.config import load_config
from rs.dataset import WindowSet
from rs.memorization import (copying_generator, embed, embed_paths, flagged,
                             memorization_report)
from rs.protocol import (SPEC_V2, compare, generation_report, load_reference,
                         metric_vector, protocol_hash, regime_breakdown, stamp)
from rs.train import Normalizer, generate, git_commit, windowset_to_tensors

DATASETS = {
    "bnf_2023": {"train": "windows_train_v1.npz", "eval": "windows_eval_v2_bnf_2023.npz",
                 "nonmember": None},
    "nifty_2020": {"train": "windows_train_v2_nifty_2020.npz",
                   "eval": "windows_eval_v2_nifty_2020.npz",
                   "nonmember": "windows_nonmember_v2_nifty_2020.npz"},
}
SEED = 7


def conditions(ws: WindowSet) -> list:
    return [{"tau": ws.tau[i].astype(float), "log_iv0": float(np.log(ws.atm_iv[i, 0])),
             "regime": int(ws.regime[i])} for i in range(len(ws))]


def baseline_paths(model_cls, train: WindowSet, conds: list, seed: int) -> list:
    """Fit one model per regime on training windows; sample in condition order."""
    out = [None] * len(conds)
    train_paths = train.as_paths()
    for regime in sorted({c["regime"] for c in conds}):
        idx = [i for i, c in enumerate(conds) if c["regime"] == regime]
        source = [p for p, r in zip(train_paths, train.regime) if r == regime]
        if len(source) < 3:                    # too few windows in this regime
            source = train_paths
        model = model_cls().fit(source)
        for i, path in zip(idx, model.sample_conditioned([conds[i] for i in idx],
                                                         seed=seed + regime)):
            out[i] = path
    return out


def gan_paths(checkpoint: Path, conds: list, seed: int) -> list:
    tau = np.stack([c["tau"][1:] for c in conds]).astype(np.float32)
    regime = np.array([c["regime"] for c in conds], dtype=np.int64)
    log_iv0 = np.array([c["log_iv0"] for c in conds], dtype=np.float32)
    raw = generate(checkpoint, len(conds), tau=tau, regime=regime, log_iv0=log_iv0, seed=seed)
    return [{k: raw[k][i] for k in ("log_return", "atm_iv", "slope", "curvature", "tau")}
            for i in range(len(conds))]


def save_paths(paths: list, regimes, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, regime=np.asarray(regimes),
                        **{k: np.stack([p[k] for p in paths]) for k in
                           ("log_return", "atm_iv", "slope", "curvature", "tau")})
    return path


def score(paths: list, regimes, reference: dict, cfg) -> dict:
    report = generation_report(paths, cfg, "v2")
    metrics = metric_vector(paths, "v2")
    return {
        "metrics": metrics,
        "generation_report": report,
        "comparison": compare(metrics, reference, "v2",
                              raw_rejection_rate=report["raw_rejection_rate"]),
        "per_regime": regime_breakdown(paths, regimes),
    }


def row(label: str, m: dict, rej=None, verdict=None) -> str:
    rej_s = "     -" if rej is None else f"{100 * rej:5.1f}%"
    v = "" if verdict is None else ("PASS" if verdict["passed"] else
                                    "fail: " + ", ".join(verdict["failed"]))
    return (f"{label:<14}{m['excess_kurtosis']:8.2f}{m['acf_abs_1']:9.3f}"
            f"{m['clustering_gap']:8.3f}{m['leverage_mean']:9.3f}"
            f"{100 * m['leverage_share_negative']:6.1f}%{m['tau_int_within']:8.2f}"
            f"{m['level_dispersion']:8.3f}{m['tau_int_pooled_v1']:8.1f} {rej_s}  {v}")


def memorization(checkpoint: Path, train: WindowSet, nonmember: WindowSet,
                 bootstrap_train: WindowSet) -> dict:
    import torch
    blob = torch.load(checkpoint, map_location="cpu", weights_only=False)
    norm = Normalizer.from_dict(blob["metadata"]["normalizer"])
    spec = SPEC_V2["memorization"]
    members, nonmembers = embed(train, norm), embed(nonmember, norm)

    # Attack sample: conditioned on member and non-member windows equally.
    rng = np.random.default_rng(SEED)
    half = 1000
    pick_m = rng.integers(0, len(train), size=half)
    pick_n = rng.integers(0, len(nonmember), size=half)
    attack_conds = ([conditions(train)[i] for i in pick_m]
                    + [conditions(nonmember)[i] for i in pick_n])

    control = memorization_report(members, nonmembers,
                                  copying_generator(members, 2 * half, seed=SEED))
    caught = control["copy_rate"] >= 0.5 and control["membership_auc"] >= 0.9
    print(f"\npositive control (copier): copy rate {control['copy_rate']:.2f}, "
          f"membership AUC {control['membership_auc']:.3f} -> "
          f"{'caught' if caught else 'NOT CAUGHT: results below are not readable'}")

    gen = gan_paths(checkpoint, attack_conds, SEED + 100)
    stacked = {k: np.stack([p[k] for p in gen]) for k in
               ("log_return", "atm_iv", "slope", "curvature")}
    gan_report = memorization_report(members, nonmembers, embed_paths(stacked, norm))

    boot = baseline_paths(BlockBootstrap, bootstrap_train, attack_conds, SEED + 200)
    bstack = {k: np.stack([p[k] for p in boot]) for k in
              ("log_return", "atm_iv", "slope", "curvature")}
    boot_report = memorization_report(members, nonmembers, embed_paths(bstack, norm))

    for name, rep in (("generator", gan_report), ("bootstrap", boot_report)):
        print(f"{name:<10} copy rate {rep['copy_rate']:.3f}  membership AUC "
              f"{rep['membership_auc']:.3f}  -> "
              f"{'FLAGGED' if flagged(rep, spec['flag_if']) else 'not flagged'}")
    return {"positive_control": control, "control_caught": caught,
            "generator": gan_report, "bootstrap": boot_report,
            "flag_if": spec["flag_if"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=sorted(DATASETS), required=True)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--label", default="generator")
    ap.add_argument("--tag", default="",
                    help="result-file suffix, so scoring another model keeps the current "
                         "results (_drift -> out/eval_v2_<dataset>_drift.json)")
    args = ap.parse_args()

    files = DATASETS[args.dataset]
    ref_blob = load_reference("v2", args.dataset)
    if ref_blob is None:
        raise SystemExit("no frozen v2 reference: run build_v2.py first")
    if ref_blob["protocol_sha256"] != protocol_hash("v2"):
        raise SystemExit("reference was frozen under a different v2 spec")
    reference = ref_blob["metrics"]
    train = WindowSet.load(OUT_DIR / files["train"])
    ev = WindowSet.load(OUT_DIR / files["eval"])
    if windowset_to_tensors(ev)["paths"].shape[0] != len(ev):
        raise SystemExit("evaluation windows contain non-finite values")
    conds = conditions(ev)
    cfg = load_config()
    out_dir = OUT_DIR / "runs_v2" / args.dataset

    print(f"protocol v2 {protocol_hash('v2')[:16]}  dataset {args.dataset}  "
          f"git {git_commit()[:12]}")
    print(f"train {len(train)} windows / {len(set(train.session.tolist()))} sessions; "
          f"eval {len(ev)} / {reference['n_sessions']}")

    candidates = {}
    for name, cls in (("bootstrap", BlockBootstrap), ("garch", GarchComposite)):
        paths = baseline_paths(cls, train, conds, SEED)
        save_paths(paths, ev.regime, out_dir / f"{name}.npz")
        candidates[name] = score(paths, ev.regime, reference, cfg)
    if args.checkpoint:
        paths = gan_paths(Path(args.checkpoint), conds, SEED)
        save_paths(paths, ev.regime, out_dir / f"{args.label}.npz")
        candidates[args.label] = score(paths, ev.regime, reference, cfg)

    head = (f"{'':<14}{'kurt':>8}{'acf|r|1':>9}{'clust':>8}{'lev':>9}{'neg%':>7}"
            f"{'tau_w':>8}{'lvl_sd':>8}{'tau_v1':>8} {'rawrej':>6}")
    print(f"\n{head}\n{'-' * len(head)}")
    print(row("real (eval)", reference))
    for name, rec in candidates.items():
        print(row(name, rec["metrics"], rec["generation_report"]["raw_rejection_rate"],
                  rec["comparison"]))

    print("\nconditioning response (mean |r| stressed / calm):")
    real_resp = ref_blob.get("per_regime", {}).get("conditioning_response", float("nan"))
    print(f"  {'real':<12}{real_resp:6.2f}")
    for name, rec in candidates.items():
        print(f"  {name:<12}{rec['per_regime'].get('conditioning_response', float('nan')):6.2f}")

    mem = None
    if args.checkpoint:
        nonmember = (WindowSet.load(OUT_DIR / files["nonmember"]) if files["nonmember"] else ev)
        mem = memorization(Path(args.checkpoint), train, nonmember, train)

    result = {**stamp("v2"), "dataset": args.dataset, "git_commit": git_commit(),
              "checkpoint": args.checkpoint, "reference": reference,
              "reference_per_regime": ref_blob.get("per_regime"),
              "candidates": candidates, "memorization": mem}
    path = OUT_DIR / f"eval_v2_{args.dataset}{args.tag}.json"
    path.write_text(json.dumps(result, indent=2, default=float))
    print(f"\nwritten {path}")


if __name__ == "__main__":
    main()
