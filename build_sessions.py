"""Whole trading sessions, with timestamps and spot, for strategy stress tests.

    python3 build_sessions.py            # both datasets (BankNifty takes ~6 min)

Training windows are 300-minute slices with no clock and no price level, which
is all the generator needs. A strategy needs more: the actual entry and exit
times, and the index level that sets which strikes exist. This writes one
ragged array set per dataset, every session in full, plus its regime label under
the SAME frozen training thresholds the v2 windows use.

The sealed June 2020 sessions are excluded here, not just unused: nothing
downstream of this file can touch them.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np

import rs  # noqa: F401
from engine.cache import CachedFeed
from rs import CACHE_DIR, OUT_DIR
from rs.dataset import MINUTES_PER_SESSION, SESSIONS_PER_YEAR, label_regime
from rs.features import FeatureRow, extract_features, iter_days
from rs.protocol import split_sessions_by_date

USABLE = 301          # a session needs a full window (300 returns) to set a regime


def _prior_volatility(sessions: list) -> tuple:
    """Previous usable session's realized volatility, as the v2 windows label it."""
    rv, prior, last = {}, {}, float("nan")
    scale = np.sqrt(MINUTES_PER_SESSION * SESSIONS_PER_YEAR)
    for s, _, _, _, rows in sessions:
        prior[s] = last
        if len(rows) >= USABLE:
            ret = np.array([r.log_return for r in rows[1:]])
            rv[s] = float(np.nanstd(ret) * scale)
            last = rv[s]
    return prior, rv


def write(path: Path, sessions: list, thresholds: tuple) -> dict:
    prior, _ = _prior_volatility(sessions)
    cols = {k: [] for k in ("ts", "spot", "log_return", "tau", "atm_iv", "slope", "curvature")}
    offsets, meta = [0], {k: [] for k in ("session", "cycle", "expiry", "split", "regime")}
    for s, cycle, expiry, split, rows in sessions:
        for i, r in enumerate(rows):
            cols["ts"].append(r.ts.isoformat()[:19])
            cols["spot"].append(r.spot)
            cols["log_return"].append(0.0 if i == 0 else r.log_return)   # overnight gap out
            cols["tau"].append(r.tau)
            cols["atm_iv"].append(r.atm_iv)
            cols["slope"].append(r.slope)
            cols["curvature"].append(r.curvature)
        offsets.append(offsets[-1] + len(rows))
        meta["session"].append(s)
        meta["cycle"].append(cycle)
        meta["expiry"].append(expiry)
        meta["split"].append(split)
        meta["regime"].append(label_regime(prior[s], thresholds))
    np.savez_compressed(
        path, ts=np.array(cols["ts"], dtype="<U19"),
        **{k: np.asarray(v, dtype=float) for k, v in cols.items() if k != "ts"},
        offsets=np.asarray(offsets, dtype=np.int64),
        session=np.array(meta["session"], dtype="<U10"), cycle=np.array(meta["cycle"], dtype="<U16"),
        expiry=np.array(meta["expiry"], dtype="<U10"), split=np.array(meta["split"], dtype="<U8"),
        regime=np.asarray(meta["regime"], dtype=np.int8))
    expiry_days = sum(1 for s, _, e, _, _ in sessions if s == e)
    return {"sessions": len(sessions), "rows": int(offsets[-1]), "expiry_days": expiry_days}


def bnf() -> dict:
    manifest = json.loads((OUT_DIR / "manifest_v2.json").read_text())
    split = json.loads((OUT_DIR / "reference_v1.json").read_text())["split"]
    part_of = {name: part for part, names in split.items() for name in names}
    sessions = []
    for name in sorted(part_of):
        rows = extract_features(CachedFeed(CACHE_DIR / f"{name}.gz"))
        expiry = name.replace("BANKNIFTY_", "").replace(".jsonl", "")
        for day, day_rows in iter_days(rows):
            sessions.append((day.isoformat(), name, expiry, part_of[name], day_rows))
        print(f"  {name}: {len(rows)} rows", flush=True)
    return write(OUT_DIR / "sessions_bnf_2023.npz", sessions,
                 tuple(manifest["bnf_2023"]["regime_thresholds"]))


def nifty() -> dict:
    manifest = json.loads((OUT_DIR / "manifest_v2.json").read_text())
    sessions = []
    for f in sorted((OUT_DIR / "features_ctp").glob("NIFTY_*.npz")):
        d = np.load(f)
        rows = [FeatureRow(ts=datetime.fromisoformat(t), spot=float(sp), log_return=float(r),
                           tau=float(tau), atm_iv=float(iv), slope=float(sl), curvature=float(cu),
                           n_strikes=int(nk))
                for t, sp, r, tau, iv, sl, cu, nk in zip(d["ts"], d["spot"], d["log_return"],
                                                         d["tau"], d["atm_iv"], d["slope"],
                                                         d["curvature"], d["n_strikes"])]
        name = f.stem.replace("NIFTY_", "")
        expiry = f"{name[:4]}-{name[4:6]}-{name[6:]}"
        for day, day_rows in iter_days(rows):
            sessions.append((day.isoformat(), name, expiry, None, day_rows))
    parts = split_sessions_by_date([s for s, *_ in sessions], "nifty_2020")
    where = {s: k for k in ("train", "buffer", "eval", "sealed") for s in parts[k]}
    kept = [(s, c, e, where.get(s, "none"), r) for s, c, e, _, r in sessions
            if where.get(s) in ("train", "eval")]          # sealed and buffer never written
    return write(OUT_DIR / "sessions_nifty_2020.npz", kept,
                 tuple(manifest["nifty_2020"]["regime_thresholds"]))


def load_sessions(path: Path) -> list:
    """[{session, cycle, expiry, split, regime, ts, spot, log_return, ...}]"""
    with np.load(path) as z:                      # decompress each array once, not per session
        d = {k: z[k] for k in z.files}
    off = d["offsets"]
    out = []
    for i in range(len(off) - 1):
        a, b = off[i], off[i + 1]
        rec = {k: d[k][i] for k in ("session", "cycle", "expiry", "split", "regime")}
        rec.update({k: d[k][a:b] for k in ("ts", "spot", "log_return", "tau", "atm_iv",
                                          "slope", "curvature")})
        out.append(rec)
    return out


if __name__ == "__main__":
    print("nifty_2020", nifty(), flush=True)
    print("bnf_2023", bnf(), flush=True)
