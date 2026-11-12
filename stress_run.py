"""Stress-test a strategy on history and on generated markets.

    python3 stress_run.py --dataset bnf_2023 --checkpoint out/runs/tcn_gan_seed7.pt \
        --spec bn_expiry_day_strangle --per-day 20

For every real session the strategy can trade (for the expiry-day strangle: each
monthly expiry day), four sources of that day are run through QuantLab's
unmodified executor:

  real       the day itself, priced from its fitted smiles
  generator  --per-day generated days, each conditioned on that day's clock,
             regime label and opening volatility, opening at its index level
  bootstrap  the same conditioning, block-resampled from training windows
  garch      the same conditioning, GJR-GARCH composite

The strategy as written is one cell of a 5 x 5 grid of variants (premium target
x per-leg stop). Real days and generated days run the whole grid, so
`rs.overfit` can ask how much of the best variant's record is selection luck.

Results: out/stress_<dataset>.json. Every number in the dashboard comes from it.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import date, datetime
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp

import rs  # noqa: F401
from rs import OUT_DIR
from rs.baselines import BlockBootstrap, GarchComposite
from rs.calibration import apply_drift_calibration
from rs.calibration import load as load_calibration
from rs.config import load_config
from rs.dataset import WindowSet
from rs.protocol import REGIME_NAMES
from rs.scenario_feed import session_snapshots, spot_path
from rs.stress import load_spec, risk_summary, run_session, spec_variant
from rs.train import generate, git_commit
from build_sessions import load_sessions

GRID_PREMIUM = (100.0, 150.0, 200.0, 250.0, 300.0)
GRID_SL = (30.0, 40.0, 50.0, 60.0, 75.0)
MARKETS = {"bnf_2023": {"symbol": "BANKNIFTY", "lot": 35, "step": 100,
                        "train": "windows_train_v1.npz"},
           "nifty_2020": {"symbol": "NIFTY", "lot": 75, "step": 50,
                          "train": "windows_train_v2_nifty_2020.npz"}}
SEED = 7


def tradable(sess: dict, entry: str = "09:19", latest_start_of_close: str = "14:30") -> bool:
    """An expiry day whose smile is priceable from before entry to at least 14:30.

    Expiry-day smiles stop being fittable 20-30 minutes before the close
    (BankNifty: last fitted minute 14:53-15:09 on 31 of 37 days), so the
    strategy exits at 15:20 or the last priceable minute, whichever is first.
    The three days that end before 14:30 are left out."""
    if sess["session"] != sess["expiry"]:
        return False
    times = [str(t)[11:16] for t in sess["ts"]]
    return bool(times) and times[0] <= entry and times[-1] >= latest_start_of_close


def _job(payload: dict) -> list:
    """Worker: build one day's snapshots once, run every requested variant."""
    k_flat = load_config().k_flat
    snaps = session_snapshots(payload["ts"], payload["spot"], payload["atm_iv"],
                              payload["slope"], payload["curvature"],
                              date.fromisoformat(payload["expiry"]), payload["symbol"],
                              step=payload["step"], k_flat=k_flat)
    base = load_spec(payload["spec"])
    out = []
    for premium, sl in payload["variants"]:
        spec = base if (premium, sl) == (None, None) else spec_variant(base, premium=premium,
                                                                       sl_pct=sl)
        out.append(run_session(spec, snaps, lot_size=payload["lot"])["net"])
    return out


def payload_for(sess: dict, arrays: dict, market: dict, spec: str, variants: list) -> dict:
    return {"ts": list(sess["ts"]), "expiry": str(sess["expiry"]), "symbol": market["symbol"],
            "step": market["step"], "lot": market["lot"], "spec": spec, "variants": variants,
            **{k: np.asarray(arrays[k], dtype=float) for k in ("spot", "atm_iv", "slope", "curvature")}}


def generated_days(checkpoint: Path, sess: dict, n: int, seed: int,
                   calibration: dict = None) -> list:
    tau = np.repeat(np.asarray(sess["tau"][1:], dtype=np.float32)[None, :], n, axis=0)
    regime = np.full(n, int(sess["regime"]), dtype=np.int64)
    log_iv0 = np.full(n, float(np.log(sess["atm_iv"][0])), dtype=np.float32)
    g = generate(checkpoint, n, tau=tau, regime=regime, log_iv0=log_iv0, seed=seed)
    lr = g["log_return"]
    if calibration is not None:
        lr = apply_drift_calibration(lr, g["tau"], calibration)
    s0 = float(sess["spot"][0])
    return [{"spot": spot_path(s0, lr[i]), "atm_iv": g["atm_iv"][i],
             "slope": g["slope"][i], "curvature": g["curvature"][i]} for i in range(n)]


def baseline_days(models: dict, sess: dict, n: int, seed: int) -> list:
    model = models.get(int(sess["regime"])) or models["all"]
    cond = {"tau": np.asarray(sess["tau"], dtype=float), "log_iv0": float(np.log(sess["atm_iv"][0]))}
    s0 = float(sess["spot"][0])
    return [{"spot": spot_path(s0, p["log_return"]), "atm_iv": p["atm_iv"], "slope": p["slope"],
             "curvature": p["curvature"]} for p in model.sample_conditioned([cond] * n, seed=seed)]


def fit_baselines(cls, train: WindowSet) -> dict:
    paths = train.as_paths()
    models = {"all": cls().fit(paths)}
    for r in (0, 1, 2):
        src = [p for p, reg in zip(paths, train.regime) if reg == r]
        if len(src) >= 3:
            models[r] = cls().fit(src)
    return models


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=sorted(MARKETS), required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--spec", default="bn_expiry_day_strangle")
    ap.add_argument("--per-day", type=int, default=20)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--drift-calibration", default=None,
                    help="rs.calibration file; the calibrated generator runs the full grid, "
                         "the raw generator runs the strategy as written for comparison")
    args = ap.parse_args()
    market = MARKETS[args.dataset]
    started = time.time()

    days = [s for s in load_sessions(OUT_DIR / f"sessions_{args.dataset}.npz") if tradable(s)]
    print(f"{len(days)} tradable expiry days; {args.per_day} generated per day per source",
          flush=True)
    grid = [(p, s) for p in GRID_PREMIUM for s in GRID_SL]
    spec_cell = grid.index((200.0, 50.0))
    train = WindowSet.load(OUT_DIR / market["train"])
    boots, garchs = fit_baselines(BlockBootstrap, train), fit_baselines(GarchComposite, train)

    cal = load_calibration(args.drift_calibration)
    jobs, index = [], []
    for d, sess in enumerate(days):
        real = {"spot": sess["spot"], "atm_iv": sess["atm_iv"], "slope": sess["slope"],
                "curvature": sess["curvature"]}
        jobs.append(payload_for(sess, real, market, args.spec, grid))
        index.append(("real", d))
        if cal is not None:
            for arr in generated_days(Path(args.checkpoint), sess, args.per_day, SEED + d, cal):
                jobs.append(payload_for(sess, arr, market, args.spec, grid))
                index.append(("generator", d))
            for arr in generated_days(Path(args.checkpoint), sess, args.per_day, SEED + d):
                jobs.append(payload_for(sess, arr, market, args.spec, [grid[spec_cell]]))
                index.append(("generator_raw", d))
        else:
            for arr in generated_days(Path(args.checkpoint), sess, args.per_day, SEED + d):
                jobs.append(payload_for(sess, arr, market, args.spec, grid))
                index.append(("generator", d))
        for name, models in (("bootstrap", boots), ("garch", garchs)):
            for arr in baseline_days(models, sess, args.per_day, SEED + 1000 + d):
                jobs.append(payload_for(sess, arr, market, args.spec, [grid[spec_cell]]))
                index.append((name, d))
    print(f"{len(jobs)} simulated days queued ({time.time() - started:.0f}s)", flush=True)

    with Pool(args.workers) as pool:
        results = []
        for i, res in enumerate(pool.imap(_job, jobs, chunksize=4)):
            results.append(res)
            if (i + 1) % 200 == 0:
                print(f"  {i + 1}/{len(jobs)} ({time.time() - started:.0f}s)", flush=True)

    out = {"dataset": args.dataset, "spec": args.spec, "checkpoint": args.checkpoint,
           "git_commit": git_commit(), "lot": market["lot"], "symbol": market["symbol"],
           "slippage": "1% of premium on every fill (model prices, not quotes)",
           "grid": [list(g) for g in grid], "spec_cell": spec_cell,
           "days": [{"session": str(s["session"]), "regime": int(s["regime"]),
                     "split": str(s["split"])} for s in days],
           "sources": {}}
    out["drift_calibration"] = args.drift_calibration
    for name in ("real", "generator", "generator_raw", "bootstrap", "garch"):
        rows = [(d, r) for (src, d), r in zip(index, results) if src == name]
        if not rows:
            continue
        main = [r[spec_cell] if len(r) > 1 else r[0] for _, r in rows]
        regimes = [int(days[d]["regime"]) for d, _ in rows]
        rec = {"day": [d for d, _ in rows], "pnl": main,
               "summary": risk_summary(main),
               "by_regime": {REGIME_NAMES[g]: risk_summary([p for p, rg in zip(main, regimes) if rg == g])
                             for g in (0, 1, 2) if g in regimes}}
        if rows and len(rows[0][1]) > 1:
            rec["grid_pnl"] = [r for _, r in rows]
        out["sources"][name] = rec
    real_pnl = out["sources"]["real"]["pnl"]
    for name in [n for n in out["sources"] if n != "real"]:
        ks = ks_2samp(real_pnl, out["sources"][name]["pnl"])
        out["sources"][name]["ks_vs_real"] = {"statistic": float(ks.statistic), "p_value": float(ks.pvalue)}

    path = OUT_DIR / f"stress_{args.dataset}.json"
    path.write_text(json.dumps(out, indent=1, default=float))
    print(f"\n{'source':<11}{'n':>6}{'mean':>10}{'win%':>7}{'VaR95':>10}{'ES95':>10}{'VaR99':>10}"
          f"{'worst':>11}{'KS p':>8}")
    for name, rec in out["sources"].items():
        s = rec["summary"]
        ks = rec.get("ks_vs_real", {}).get("p_value", float("nan"))
        print(f"{name:<11}{s['n']:>6}{s['mean']:>10.0f}{100 * s['win_rate']:>6.0f}%{s['var95']:>10.0f}"
              f"{s['es95']:>10.0f}{s['var99']:>10.0f}{s['worst']:>11.0f}{ks:>8.3f}")
    print(f"\nwritten {path}  ({(time.time() - started) / 60:.1f} min)")


if __name__ == "__main__":
    main()
