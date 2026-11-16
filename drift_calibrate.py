"""Fit the post-hoc drift calibration for one checkpoint (rs/calibration.py).

    python3 drift_calibrate.py --dataset nifty_2020 \
        --checkpoint out/runs_drift/nifty_2020/tcn_gan_seed7.pt \
        --out out/runs_drift/nifty_2020/drift_calibration.json

Training conditions and training data only; the evaluation split is not
loaded. The two earlier calibration files were fitted with these same defaults
(16 bins, 3 rounds, seed 100); `--check` refits one and reports whether it
reproduces the saved file.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import rs  # noqa: F401
from rs import OUT_DIR
from rs.calibration import fit_drift_calibration, save
from rs.dataset import WindowSet

from evaluate_v2 import DATASETS


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=sorted(DATASETS), required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--check", action="store_true",
                    help="compare with the existing file at --out instead of writing")
    args = ap.parse_args()
    train = WindowSet.load(OUT_DIR / DATASETS[args.dataset]["train"])
    cal = fit_drift_calibration(Path(args.checkpoint), train)
    per_minute = np.asarray(cal["correction"])
    print(f"correction per minute: {per_minute.min():+.2e} .. {per_minute.max():+.2e} "
          f"over {len(per_minute)} tau bins")
    if args.check:
        old = json.loads(Path(args.out).read_text())
        same = np.allclose(old["correction"], cal["correction"], rtol=1e-6, atol=1e-12)
        print(f"reproduces {args.out}: {same}")
        return
    save(cal, Path(args.out))
    print(f"written {args.out}")


if __name__ == "__main__":
    main()
