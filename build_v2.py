"""Build every protocol-v2 input, then freeze the references.

    python3 build_v2.py

Two datasets, one regime rule each, fitted on that dataset's training sessions:

* bnf_2023 — the v1 BankNifty data. Training windows are exactly what GAN run 2
  learned from; the rebuild below must reproduce them bit for bit, which is
  what proves the regime thresholds used to relabel evaluation are v1's own.
* nifty_2020 — the CloudTraderPro 2020 delivery (run featurize_ctp.py first).
  Train Jan-Apr with every 5th session held out as a non-member, a one-week
  buffer, evaluation in May, and June sealed.

The sealed windows are written to out/sealed/ and hashed. Nothing here computes
a statistic on them. References are computed on the evaluation splits only.

Writes out/manifest_v2.json, which records every file's SHA-256, so a later
result can be traced to exactly these inputs.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np

import rs  # noqa: F401
from rs import CACHE_DIR, OUT_DIR
from rs.config import load_config
from rs.dataset import (WindowSet, build_split_windows, load_cycle_sessions,
                        sessions_from_rows)
from rs.features import FeatureRow
from rs.protocol import (SPEC_V2, generation_report, load_reference, metric_vector,
                         protocol_hash, regime_breakdown, save_reference,
                         split_sessions_by_date)

LENGTH = SPEC_V2["window"]["length"]
STRIDE = SPEC_V2["window"]["stride"]
MAX_GAP = SPEC_V2["window"]["max_gap_minutes"]
SEALED_DIR = OUT_DIR / "sealed"


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def same_windows(a: WindowSet, b: WindowSet) -> bool:
    keys = ("log_return", "atm_iv", "slope", "curvature", "tau", "regime", "session")
    return len(a) == len(b) and all(np.array_equal(getattr(a, k), getattr(b, k)) for k in keys)


def freeze_reference(dataset: str, ev: WindowSet) -> dict:
    """Compute, or verify, the frozen v2 reference for one dataset."""
    metrics = metric_vector(ev.as_paths(), "v2")
    metrics["n_sessions"] = int(len(set(ev.session.tolist())))
    breakdown = regime_breakdown(ev.as_paths(), ev.regime)
    existing = load_reference("v2", dataset)
    if existing is not None:
        if existing.get("protocol_sha256") != protocol_hash("v2"):
            raise SystemExit(f"{dataset}: frozen reference was made under a different "
                             "v2 spec — the spec changed after freezing")
        drift = {k: (existing["metrics"].get(k), v) for k, v in metrics.items()
                 if isinstance(v, float) and not np.isclose(existing["metrics"].get(k, np.nan), v,
                                                            equal_nan=True)}
        if drift:
            raise SystemExit(f"{dataset}: rebuilt reference differs from the frozen one: {drift}")
        print(f"  reference {dataset}: matches the frozen file")
        return existing
    save_reference(metrics, extra={"per_regime": breakdown,
                                   "frozen_at": datetime.now().isoformat(timespec="seconds")},
                   version="v2", dataset=dataset)
    print(f"  reference {dataset}: frozen")
    return load_reference("v2", dataset)


def build_bnf_2023() -> dict:
    print("bnf_2023: featurising 37 cached cycles (about 6 minutes)", flush=True)
    v1 = json.loads((OUT_DIR / "reference_v1.json").read_text())["split"]
    files = {name: CACHE_DIR / f"{name}.gz" for part in v1.values() for name in part}
    missing = [str(p) for p in files.values() if not p.exists()]
    if missing:
        raise SystemExit(f"missing cached cycles: {missing[:3]}")
    per_session = load_cycle_sessions(sorted(files.values()), length=LENGTH)
    dates = [s for _, s, _ in per_session]
    if len(dates) != len(set(dates)):
        raise SystemExit("a session date appears in two cycles")
    by_cycle = {}
    for cycle, session, _ in per_session:
        by_cycle.setdefault(f"BANKNIFTY_{cycle}", set()).add(session)
    pick = lambda part: set().union(*(by_cycle.get(n, set()) for n in v1[part]))  # noqa: E731
    for part in ("train", "eval"):
        absent = [n for n in v1[part] if n not in by_cycle]
        if absent:
            raise SystemExit(f"v1 {part} cycles not found among featurised cycles: {absent[:3]}")
    splits = {"train": pick("train"), "eval": pick("eval")}
    windows, info = build_split_windows(per_session, splits, fit_on="train",
                                        length=LENGTH, stride=STRIDE)

    v1_train = WindowSet.load(OUT_DIR / "windows_train_v1.npz")
    if not same_windows(windows["train"], v1_train):
        raise SystemExit("rebuilt bnf_2023 training windows differ from v1 — the "
                         "thresholds would not be v1's own; refusing to relabel")
    print("  training windows reproduce v1 bit for bit", flush=True)

    v1_eval = WindowSet.load(OUT_DIR / "windows_eval_v1.npz")
    ev = windows["eval"]
    for k in ("log_return", "atm_iv", "slope", "curvature", "tau", "session"):
        if not np.array_equal(getattr(ev, k), getattr(v1_eval, k)):
            raise SystemExit(f"rebuilt evaluation windows differ from v1 in {k}")
    relabelled = int(np.sum(ev.regime != v1_eval.regime))
    print(f"  evaluation windows identical to v1 except regime: {relabelled} of "
          f"{len(ev)} relabelled under training thresholds", flush=True)

    ev_path = ev.save(OUT_DIR / "windows_eval_v2_bnf_2023.npz")
    ref = freeze_reference("bnf_2023", ev)
    return {
        "train": {"file": "out/windows_train_v1.npz",
                  "sha256": sha256(OUT_DIR / "windows_train_v1.npz"),
                  **v1_train.summary()},
        "eval": {"file": str(ev_path.relative_to(OUT_DIR.parent)), "sha256": sha256(ev_path),
                 **ev.summary(), "relabelled_from_v1": relabelled},
        "regime_thresholds": info["thresholds"],
        "reference_sha256": ref["protocol_sha256"],
    }


def load_ctp_rows(path: Path) -> list:
    d = np.load(path)
    return [FeatureRow(ts=datetime.fromisoformat(t), spot=float(sp), log_return=float(r),
                       tau=float(tau), atm_iv=float(iv), slope=float(sl),
                       curvature=float(cu), n_strikes=int(nk))
            for t, sp, r, tau, iv, sl, cu, nk in zip(
                d["ts"], d["spot"], d["log_return"], d["tau"], d["atm_iv"],
                d["slope"], d["curvature"], d["n_strikes"])]


def build_nifty_2020() -> dict:
    feature_dir = OUT_DIR / "features_ctp"
    files = sorted(feature_dir.glob("NIFTY_*.npz"))
    if not files:
        raise SystemExit("no 2020 features: run featurize_ctp.py first")
    print(f"nifty_2020: {len(files)} monthly contracts", flush=True)
    per_session = []
    for f in files:
        per_session.extend(sessions_from_rows(f.stem.replace("NIFTY_", ""), load_ctp_rows(f),
                                              LENGTH, max_gap_minutes=MAX_GAP))
    dates = [s for _, s, _ in per_session]
    if len(dates) != len(set(dates)):
        raise SystemExit("a session date appears in two contracts")

    parts = split_sessions_by_date(dates, "nifty_2020")
    splits = {"train": set(parts["train"]), "eval": set(parts["eval"]),
              "sealed": set(parts["sealed"])}
    windows, info = build_split_windows(per_session, splits, fit_on="train",
                                        length=LENGTH, stride=STRIDE,
                                        member_sessions=set(parts["member"]))
    train = windows["train"]
    members = WindowSet(**{k: getattr(train, k)[train.is_member] for k in
                           ("log_return", "atm_iv", "slope", "curvature", "tau",
                            "regime", "session", "is_member")})
    nonmembers = WindowSet(**{k: getattr(train, k)[~train.is_member] for k in
                              ("log_return", "atm_iv", "slope", "curvature", "tau",
                               "regime", "session", "is_member")})
    out = {}
    for name, ws in (("train", members), ("nonmember", nonmembers), ("eval", windows["eval"])):
        path = ws.save(OUT_DIR / f"windows_{name}_v2_nifty_2020.npz")
        out[name] = {"file": str(path.relative_to(OUT_DIR.parent)), "sha256": sha256(path),
                     **ws.summary()}
        print(f"  {name:<9} {ws.summary()}", flush=True)
    SEALED_DIR.mkdir(parents=True, exist_ok=True)
    sealed_path = windows["sealed"].save(SEALED_DIR / "windows_sealed_v2_nifty_2020.npz")
    out["sealed"] = {"file": str(sealed_path.relative_to(OUT_DIR.parent)),
                     "sha256": sha256(sealed_path),
                     "windows": len(windows["sealed"]),
                     "sessions": len(set(windows["sealed"].session.tolist())),
                     "note": "counts only; no statistic computed"}
    print(f"  sealed    {out['sealed']['windows']} windows, sha256 "
          f"{out['sealed']['sha256'][:16]} — no statistic computed", flush=True)

    # The filter must pass real data before it can judge a generator. Measured
    # on training members only: nothing about evaluation or the seal is looked at.
    check = generation_report(members.as_paths(), load_config(), "v2")
    print(f"  real-data filter check on training members: hard "
          f"{100 * check['raw_rejection_rate']:.1f}% {check['breakdown_hard'] or ''}, soft "
          f"{100 * check['soft_violation_rate']:.1f}% {check['breakdown_soft'] or ''}", flush=True)
    out["real_train_rejection"] = {k: check[k] for k in (
        "raw_rejection_rate", "soft_violation_rate", "breakdown_hard", "breakdown_soft")}

    ref = freeze_reference("nifty_2020", windows["eval"])
    out.update({"regime_thresholds": info["thresholds"],
                "sessions": {k: parts[k] for k in ("train", "member", "nonmember",
                                                   "buffer", "eval", "sealed", "unassigned")},
                "reference_sha256": ref["protocol_sha256"]})
    return out


def main() -> None:
    manifest = {"protocol_version": "v2", "protocol_sha256": protocol_hash("v2"),
                "built_at": datetime.now().isoformat(timespec="seconds"),
                "window": SPEC_V2["window"]}
    manifest["nifty_2020"] = build_nifty_2020()
    manifest["bnf_2023"] = build_bnf_2023()
    path = OUT_DIR / "manifest_v2.json"
    path.write_text(json.dumps(manifest, indent=2, default=float))
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
