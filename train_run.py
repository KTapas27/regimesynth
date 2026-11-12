"""Run a TCN-GAN training job from the committed training split.

    python3 train_run.py --epochs 50 --seed 7                    # GAN run 2 (bnf_2023)
    python3 train_run.py --updates 1100 \
        --windows out/windows_train_v2_nifty_2020.npz \
        --out out/runs_v2/nifty_2020 --no-generate                  # protocol v2, 2020

Loads only `out/windows_train_v1.npz`. The evaluation split is never touched
here — not for normalisation, not for early stopping, not for a progress check.
Scoring happens afterwards with `score_run.py`, against the frozen protocol.

Same entry point the Colab notebook calls, so a local run and a GPU run differ
only in `--device`.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import rs  # noqa: F401
from rs import OUT_DIR
from rs.dataset import WindowSet
from rs.train import (TrainConfig, export_paths, generate, train,
                      windowset_to_tensors)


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
    cfg = TrainConfig(seed=args.seed, epochs=epochs, batch_size=args.batch_size)
    if not cfg.spans_window():
        raise SystemExit("receptive field does not span the window")
    print(f"receptive field {cfg.receptive_field()} vs window {cfg.window_length}",
          flush=True)

    started = time.time()
    result = train(ws, cfg, out_dir=Path(args.out), device=args.device, log_every=1)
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
