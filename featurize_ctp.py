"""Featurise the contract-wise 2020 delivery once, and cache the result.

    python3 featurize_ctp.py "/Users/ktapas/Downloads/2020 jan to jun"

Implied-volatility inversion across every out-of-the-money strike, every
minute, is the slow step. It runs once here and writes one .npz per monthly
contract under out/features_ctp/, so building windows, calibrating and
re-splitting never repeat it.

Nothing in this script looks at a metric. It converts prices to features and
reports data quality only: how many minutes survived, and why the rest did not.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import rs  # noqa: F401
from rs import OUT_DIR
from rs.ctp import front_month_rows

FEATURE_DIR = OUT_DIR / "features_ctp"


def save_rows(name: str, rows: list, report) -> Path:
    FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    path = FEATURE_DIR / f"NIFTY_{name}.npz"
    np.savez_compressed(
        path,
        ts=np.array([r.ts.isoformat() for r in rows], dtype="<U19"),
        spot=np.array([r.spot for r in rows]),
        log_return=np.array([r.log_return for r in rows]),
        tau=np.array([r.tau for r in rows]),
        atm_iv=np.array([r.atm_iv for r in rows]),
        slope=np.array([r.slope for r in rows]),
        curvature=np.array([r.curvature for r in rows]),
        n_strikes=np.array([r.n_strikes for r in rows]),
        report=json.dumps(report.__dict__, default=str),
    )
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    args = ap.parse_args()
    started = time.time()
    result = front_month_rows(Path(args.root))
    for name, (rows, report) in result.items():
        print(f"  wrote {save_rows(name, rows, report)}", flush=True)
    print(f"done in {(time.time() - started) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
