"""Run a TCN-GAN training job from the committed training split.

    python3 train_run.py --epochs 50 --seed 7                    # GAN run 2 (bnf_2023)
    python3 train_run.py --updates 1100 \
        --windows out/windows_train_v2_nifty_2020.npz \
        --out out/runs_v2/nifty_2020 --no-generate                  # protocol v2, 2020
    python3 train_run.py --updates 1100 --drift-weight 1 --device mps \
        --windows out/windows_train_v2_nifty_2020.npz \
        --out out/runs_drift/nifty_2020 --no-generate               # with the drift penalty

Loads only `out/windows_train_v1.npz`. The evaluation split is never touched
here — not for normalisation, not for early stopping, not for a progress check.
Scoring happens afterwards with `score_run.py`, against the frozen protocol.

Same entry point the Colab notebook calls, so a local run and a GPU run differ
only in `--device`.
"""

from __future__ import annotations

import argparse
import time
from datetime import date
from pathlib import Path

import numpy as np

import rs  # noqa: F401
from rs import OUT_DIR
from rs.dataset import WindowSet
from rs.train import (TrainConfig, export_paths, generate, train,
                      windowset_to_tensors)


# The scenario API's request space: any regime, 0-30 calendar days to expiry,
# sampled evenly over the drift penalty's four expiry bands (expiry day, 1-3,
# 4-11, 12-30) so expiry day is not a 1-in-31 rarity.
API_DTE_BANDS = ((0, 0), (1, 3), (4, 11), (12, 30))


def api_conditions(ws: WindowSet, n: int = 3000, seed: int = 0) -> dict:
    """Conditions as the scenario API builds them: full 09:16-15:29 sessions on
    its clock, opening volatility drawn from training windows of the same
    regime. Only the drift penalty sees paths made from these."""
    from rs.scenarios import clock
    rng = np.random.default_rng(seed)
    regime_tr = np.asarray(ws.regime)
    iv_open = np.asarray(ws.atm_iv, dtype=float)[:, 0]
    regime = rng.integers(0, 3, n)
    band = rng.integers(0, len(API_DTE_BANDS), n)
    dte = np.array([rng.integers(API_DTE_BANDS[b][0], API_DTE_BANDS[b][1] + 1) for b in band])
    taus = {d: clock(date(2025, 1, 2), int(d))[1][1:].astype(np.float32) for d in set(dte.tolist())}
    iv0 = np.array([rng.choice(iv_open[regime_tr == k]) for k in regime])
    return {"tau": np.stack([taus[d] for d in dte]), "regime": regime.astype(np.int64),
            "log_iv0": np.log(iv0).astype(np.float32)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--updates", type=int, default=None,
                    help="protocol v2 training budget: set epochs so the number of "
                         "generator updates matches this (run 2 made 1,100)")
    ap.add_argument("--no-generate", action="store_true",
                    help="skip the v1-style export; v2 generation happens in evaluate_v2.py")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--drift-weight", type=float, default=0.0,
                    help="weight of the drift penalty (rs.train.drift_penalty); 0 = off")
    ap.add_argument("--api-conditions", type=int, default=3000,
                    help="scenario-API conditions the drift penalty also acts on; 0 = none")
    ap.add_argument("--windows", default=str(OUT_DIR / "windows_train_v1.npz"))
    ap.add_argument("--n-generate", type=int, default=390,
                    help="protocol v1: match the number of real evaluation windows")
    ap.add_argument("--out", default=str(OUT_DIR / "runs"))
    args = ap.parse_args()

    ws = WindowSet.load(Path(args.windows))
    print(f"train windows {len(ws)} from {len(set(ws.session.tolist()))} sessions, "
          f"length {ws.length}", flush=True)

    epochs = args.epochs
    if args.updates:
        per_epoch = max(1, len(ws) // args.batch_size)
        epochs = -(-args.updates // per_epoch)            # ceiling division
        print(f"budget: {args.updates} generator updates at {per_epoch} per epoch "
              f"-> {epochs} epochs", flush=True)
    cfg = TrainConfig(seed=args.seed, epochs=epochs, batch_size=args.batch_size,
                      drift_weight=args.drift_weight)
    if not cfg.spans_window():
        raise SystemExit("receptive field does not span the window")
    print(f"receptive field {cfg.receptive_field()} vs window {cfg.window_length}",
          flush=True)

    extra = None
    if args.drift_weight and args.api_conditions:
        extra = api_conditions(ws, args.api_conditions)
        print(f"drift penalty weight {args.drift_weight}, plus {args.api_conditions} "
              f"scenario-API conditions", flush=True)

    started = time.time()
    result = train(ws, cfg, out_dir=Path(args.out), device=args.device, log_every=1,
                   drift_conditions=extra)
    print(f"trained in {(time.time() - started) / 60:.1f} min", flush=True)
    print(f"checkpoint {result.checkpoint}", flush=True)
    if args.no_generate:
        return

    # Conditioning comes from the TRAINING split's schedules, so the evaluation
    # period's clock and starting volatility never reach the model.
    tensors = windowset_to_tensors(ws)
    n = min(args.n_generate, tensors["paths"].shape[0])
    raw = generate(result.checkpoint, n, tau=tensors["tau"], regime=tensors["regime"],
                   log_iv0=tensors["log_iv0"], device=args.device, seed=cfg.seed)
    path = export_paths(raw, Path(args.out) / f"raw_tcn_gan_seed{cfg.seed}.npz")
    print(f"raw paths {path}", flush=True)
    print(f"git {result.metadata['git_commit'][:12]}  "
          f"protocol {result.metadata['protocol_version']} "
          f"{result.metadata['protocol_sha256'][:16]}", flush=True)
    print(f"\nnext: python3 score_run.py {path}", flush=True)


if __name__ == "__main__":
    main()
