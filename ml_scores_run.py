"""Discriminative and predictive scores for every candidate on one dataset.

    python3 ml_scores_run.py --dataset bnf_2023 --checkpoint out/runs/tcn_gan_seed7.pt --label gan_run2
    python3 ml_scores_run.py --dataset bnf_2023 --label gan_run2_drift --tag _drift \
        --checkpoint out/runs_drift/bnf_2023/tcn_gan_seed7.pt        # after evaluate_v2 --tag _drift

Discriminative: real evaluation windows against each candidate's paths generated
on the SAME evaluation conditions (out/runs_v2/<dataset>/<name>.npz, written by
evaluate_v2.py), split by session.

Predictive: each candidate generates one window per training window (training
conditions, so evaluation never shapes what the forecaster learns from); a
forecaster trained on those is tested on real evaluation windows. Reference: a
forecaster trained on the real training windows themselves.

Five seeds each; mean and standard deviation reported. Writes
out/ml_scores_<dataset>.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import rs  # noqa: F401
from rs import OUT_DIR
from rs.baselines import BlockBootstrap, GarchComposite
from rs.dataset import WindowSet
from rs.memorization import embed_paths
from rs.ml_scores import discriminative_score, predictive_mae, summarise
from rs.train import Normalizer, git_commit, windowset_to_tensors

from evaluate_v2 import DATASETS, baseline_paths, conditions, gan_paths

SEEDS = (0, 1, 2, 3, 4)


def as_seq(paths_dict: dict, norm: Normalizer) -> np.ndarray:
    flat = embed_paths(paths_dict, norm)
    n = flat.shape[0]
    return flat.reshape(n, 4, -1).transpose(0, 2, 1)          # (n, T, C)


def stack(paths: list) -> dict:
    return {k: np.stack([p[k] for p in paths]) for k in ("log_return", "atm_iv", "slope", "curvature")}


def main() -> None:
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=sorted(DATASETS), required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--label", default="generator")
    ap.add_argument("--tag", default="", help="result-file suffix, as in evaluate_v2.py")
    args = ap.parse_args()
    files = DATASETS[args.dataset]
    blob = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    norm = Normalizer.from_dict(blob["metadata"]["normalizer"])
    train = WindowSet.load(OUT_DIR / files["train"])
    ev = WindowSet.load(OUT_DIR / files["eval"])
    real_eval = as_seq(stack(ev.as_paths()), norm)
    real_train = as_seq(stack(train.as_paths()), norm)

    run_dir = OUT_DIR / "runs_v2" / args.dataset
    candidates = {args.label: run_dir / f"{args.label}.npz",
                  "bootstrap": run_dir / "bootstrap.npz", "garch": run_dir / "garch.npz"}
    out = {"dataset": args.dataset, "checkpoint": args.checkpoint, "git_commit": git_commit(),
           "seeds": list(SEEDS), "discriminative": {}, "predictive": {}}

    for name, path in candidates.items():
        d = np.load(path)
        fake = as_seq({k: d[k] for k in ("log_return", "atm_iv", "slope", "curvature")}, norm)
        runs = [discriminative_score(real_eval, fake, ev.session, seed=s)["score"] for s in SEEDS]
        out["discriminative"][name] = summarise(runs)
        print(f"discriminative  {name:<10} {np.mean(runs):.3f} ± {np.std(runs, ddof=1):.3f}", flush=True)

    train_conds = conditions(train)
    synth = {args.label: gan_paths(Path(args.checkpoint), train_conds, 11),
             "bootstrap": baseline_paths(BlockBootstrap, train, train_conds, 11),
             "garch": baseline_paths(GarchComposite, train, train_conds, 11)}
    ref = [predictive_mae(real_train, real_eval, seed=s)["mae"] for s in SEEDS]
    out["predictive"]["real (train on real)"] = summarise(ref)
    print(f"predictive      {'real':<10} {np.mean(ref):.4f}", flush=True)
    for name, paths in synth.items():
        seq = as_seq(stack(paths), norm)
        runs = [predictive_mae(seq, real_eval, seed=s)["mae"] for s in SEEDS]
        out["predictive"][name] = summarise(runs)
        print(f"predictive      {name:<10} {np.mean(runs):.4f}  (x{np.mean(runs) / np.mean(ref):.2f} of real)",
              flush=True)

    path = OUT_DIR / f"ml_scores_{args.dataset}{args.tag}.json"
    path.write_text(json.dumps(out, indent=1))
    print(f"written {path}")


if __name__ == "__main__":
    main()
