"""The sealed holdout: June 2020, scored exactly once.

    python3 seal.py status
    python3 seal.py open --checkpoint out/runs_v2/nifty_2020/tcn_gan_seed7.pt

Every other number in this project was produced by a process that could, in
principle, have been adjusted after seeing it. This one cannot. The June 2020
windows were built and hashed when protocol v2 was frozen, and no other script
loads them. `open` verifies the hash, scores the final generator and both
baselines on them under protocol v2, writes everything to out/sealed/opened.json
together with the commit, a clean-tree flag, the checkpoint's hash and the
time — and refuses ever to run again.

Opening is a one-way door. Do it when the model is final, not to see how it is
doing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np

import rs  # noqa: F401
from rs import OUT_DIR
from rs.baselines import BlockBootstrap, GarchComposite
from rs.config import load_config
from rs.dataset import WindowSet
from rs.protocol import metric_vector, protocol_hash, regime_breakdown, stamp
from rs.train import git_commit

from evaluate_v2 import SEED, baseline_paths, conditions, gan_paths, row, score

SEALED_DIR = OUT_DIR / "sealed"
OPENED = SEALED_DIR / "opened.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def manifest_entry() -> dict:
    manifest = json.loads((OUT_DIR / "manifest_v2.json").read_text())
    return manifest["nifty_2020"]["sealed"]


def status() -> None:
    entry = manifest_entry()
    path = OUT_DIR.parent / entry["file"]
    ok = path.exists() and sha256(path) == entry["sha256"]
    print(f"sealed file   {entry['file']}")
    print(f"hash          {'matches the manifest' if ok else 'DOES NOT MATCH — tampered or missing'}")
    print(f"windows       {entry['windows']} from {entry['sessions']} sessions")
    if OPENED.exists():
        opened = json.loads(OPENED.read_text())
        print(f"state         OPENED {opened['opened_at']} at commit {opened['git_commit'][:12]}")
    else:
        print("state         sealed — never scored")


def clean_tree() -> bool:
    out = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                         cwd=str(OUT_DIR.parent), capture_output=True, text=True)
    return out.returncode == 0 and not out.stdout.strip()


def open_seal(checkpoint: Path) -> None:
    if OPENED.exists():
        raise SystemExit("the seal has already been opened; it opens once")
    entry = manifest_entry()
    path = OUT_DIR.parent / entry["file"]
    if sha256(path) != entry["sha256"]:
        raise SystemExit("sealed file does not match the hash recorded at freeze time")
    manifest = json.loads((OUT_DIR / "manifest_v2.json").read_text())
    if manifest["protocol_sha256"] != protocol_hash("v2"):
        raise SystemExit("protocol v2 spec differs from the one the seal was made under")

    sealed = WindowSet.load(path)
    train = WindowSet.load(OUT_DIR / "windows_train_v2_nifty_2020.npz")
    reference = metric_vector(sealed.as_paths(), "v2")
    reference["n_sessions"] = int(len(set(sealed.session.tolist())))
    conds = conditions(sealed)
    cfg = load_config()

    candidates = {}
    for name, cls in (("bootstrap", BlockBootstrap), ("garch", GarchComposite)):
        candidates[name] = score(baseline_paths(cls, train, conds, SEED),
                                 sealed.regime, reference, cfg)
    candidates["generator"] = score(gan_paths(checkpoint, conds, SEED),
                                    sealed.regime, reference, cfg)

    print(f"SEALED HOLDOUT — June 2020, {len(sealed)} windows, "
          f"{reference['n_sessions']} sessions\n")
    print(row("real (sealed)", reference))
    for name, rec in candidates.items():
        print(row(name, rec["metrics"], rec["generation_report"]["raw_rejection_rate"],
                  rec["comparison"]))

    record = {**stamp("v2"), "opened_at": datetime.now().isoformat(timespec="seconds"),
              "git_commit": git_commit(), "clean_tree": clean_tree(),
              "checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint),
              "sealed_sha256": entry["sha256"], "reference": reference,
              "reference_per_regime": regime_breakdown(sealed.as_paths(), sealed.regime),
              "candidates": candidates}
    OPENED.write_text(json.dumps(record, indent=2, default=float))
    print(f"\nwritten {OPENED} — the seal is now open and cannot be reopened")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    op = sub.add_parser("open")
    op.add_argument("--checkpoint", required=True)
    args = ap.parse_args()
    if args.cmd == "status":
        status()
    else:
        open_seal(Path(args.checkpoint))


if __name__ == "__main__":
    main()
