"""Where does the generated drift sit, condition by condition?

    python3 drift_by_condition.py        # -> out/drift_by_condition.json
    python3 drift_by_condition.py --models drift   # the drift-penalty retrains
                                                   # -> out/drift_by_condition_drift.json

The drift calibration (rs/calibration.py) subtracts the average generated drift
per time-to-expiry bin, averaged over the training conditions. That fixes the
average. It cannot fix a drift that also depends on the regime asked for, and
the scenario API lets a user ask for one regime at one point in the expiry
cycle. Two measurements, for both models:

1. **Evaluation windows** (300 minutes, the conditions the protocol scores):
   mean window return by regime and by days to expiry, real against generated,
   raw and calibrated.
2. **Full sessions as the scenario API makes them** (09:16-15:29, 374 minutes):
   regime x days to expiry, opening volatility at that regime's median in the
   training windows, 200 sessions per cell.

3. **Real training windows** by regime x days to expiry: what the drift penalty
   (rs.train.drift_penalty) aims at. Its target is a zero mean in every cell;
   this table is the evidence that real data agrees. Sessions, not windows, set
   the standard error, since one session's overlapping windows are near-copies.

Descriptive only. Nothing here changes a protocol result.
"""

from __future__ import annotations

import argparse
import json

import numpy as np

import rs  # noqa: F401
from rs import OUT_DIR, scenarios
from rs.calibration import apply_drift_calibration, load as load_calibration
from rs.dataset import WindowSet
from rs.train import git_commit

from evaluate_v2 import DATASETS, conditions, gan_paths

REGIMES = ("calm", "normal", "stressed")
DTE = (0, 3, 10, 25)
DTE_BANDS = ((0, 1), (1, 4), (4, 12), (12, 40))
N_SESSIONS = 200
SEED = 3


def window_table(dataset: str) -> dict:
    model = scenarios.MODELS[dataset]
    ev = WindowSet.load(OUT_DIR / DATASETS[dataset]["eval"])
    cal = load_calibration(model["calibration"])
    gen = gan_paths(model["checkpoint"], conditions(ev), SEED)
    raw = np.stack([np.asarray(p["log_return"], dtype=float)[1:] for p in gen])
    tau = np.stack([np.asarray(p["tau"], dtype=float)[1:] for p in gen])
    fixed = np.stack([apply_drift_calibration(r, t, cal) for r, t in zip(raw, tau)])
    real = np.asarray(ev.log_return, dtype=float)[:, 1:]
    regime = np.asarray(ev.regime)
    dte = np.asarray(ev.tau, dtype=float)[:, 0] * 365.0

    def cell(mask) -> dict:
        return {"windows": int(mask.sum()),
                "real": float(real[mask].sum(1).mean()),
                "real_sd": float(real[mask].sum(1).std()),
                "generated_raw": float(raw[mask].sum(1).mean()),
                "generated_calibrated": float(fixed[mask].sum(1).mean()),
                "generated_calibrated_sd": float(fixed[mask].sum(1).std())}

    return {"all": cell(np.ones(len(ev), dtype=bool)),
            "by_regime": {name: cell(regime == k) for k, name in enumerate(REGIMES)
                          if (regime == k).any()},
            "by_days_to_expiry": {f"{lo}-{hi}": cell((dte >= lo) & (dte < hi))
                                  for lo, hi in DTE_BANDS if ((dte >= lo) & (dte < hi)).any()}}


def training_table(dataset: str) -> dict:
    train = WindowSet.load(OUT_DIR / DATASETS[dataset]["train"])
    ret = np.asarray(train.log_return, dtype=float)[:, 1:].sum(1)
    regime = np.asarray(train.regime)
    dte = np.asarray(train.tau, dtype=float)[:, 1] * 365.0
    session = np.asarray(train.session)
    out = {}
    for k, name in enumerate(REGIMES):
        row = {}
        for lo, hi in DTE_BANDS:
            m = (regime == k) & (dte >= lo) & (dte < hi)
            if not m.any():
                continue
            n_sess = len(set(session[m].tolist()))
            sd = float(ret[m].std())
            row[f"{lo}-{hi}"] = {"windows": int(m.sum()), "sessions": n_sess,
                                 "mean": float(ret[m].mean()), "sd": sd,
                                 "t_by_session": (float(ret[m].mean() / (sd / np.sqrt(n_sess)))
                                                  if n_sess > 1 and sd > 0 else None)}
        out[name] = row
    return out


def session_grid(dataset: str) -> dict:
    train = WindowSet.load(OUT_DIR / DATASETS[dataset]["train"])
    regime = np.asarray(train.regime)
    iv_open = np.asarray(train.atm_iv, dtype=float)[:, 0]
    out = {}
    for k, name in enumerate(REGIMES):
        iv0 = float(np.median(iv_open[regime == k]))
        row = {"iv0": iv0}
        for dte in DTE:
            cells = {}
            for calibrated in (False, True):
                g = scenarios.sessions(dataset, name, N_SESSIONS, iv0, 10_000.0, dte,
                                       seed=SEED, calibrated=calibrated)
                ret = np.log(g["spot"][:, -1] / g["spot"][:, 0])
                cells["calibrated" if calibrated else "raw"] = {
                    "mean": float(ret.mean()), "sd": float(ret.std())}
            row[f"dte_{dte}"] = cells
        out[name] = row
    return out


# The drift-penalty retrains (HANDOFF.md section 3), scored in place of the
# current models without touching scenarios.MODELS on disk.
RETRAINS = {ds: {"checkpoint": OUT_DIR / "runs_drift" / ds / "tcn_gan_seed7.pt",
                 "calibration": OUT_DIR / "runs_drift" / ds / "drift_calibration.json"}
            for ds in ("bnf_2023", "nifty_2020")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", choices=("current", "drift"), default="current")
    args = ap.parse_args()
    if args.models == "drift":
        for ds, paths in RETRAINS.items():
            scenarios.MODELS[ds] = {**scenarios.MODELS[ds], **paths}
    out = {"git_commit": git_commit(), "descriptive_only": True, "models_scored": args.models,
           "checkpoints": {ds: str(m["checkpoint"]) for ds, m in scenarios.MODELS.items()},
           "sessions_per_cell": N_SESSIONS, "seed": SEED, "models": {}}
    for dataset in scenarios.MODELS:
        out["models"][dataset] = {"evaluation_windows": window_table(dataset),
                                  "api_sessions": session_grid(dataset),
                                  "training_windows_real": training_table(dataset)}
    path = OUT_DIR / ("drift_by_condition.json" if args.models == "current"
                      else f"drift_by_condition_{args.models}.json")
    path.write_text(json.dumps(out, indent=2))

    for dataset, blob in out["models"].items():
        w = blob["evaluation_windows"]
        print(f"\n{dataset}: evaluation windows, mean window return % (real | raw -> calibrated)")
        for group in ("by_regime", "by_days_to_expiry"):
            for key, c in w[group].items():
                print(f"  {key:<9} n={c['windows']:4d}  real {100 * c['real']:+5.2f} | "
                      f"{100 * c['generated_raw']:+5.2f} -> {100 * c['generated_calibrated']:+5.2f}")
        print(f"{dataset}: API sessions (374 min), calibrated mean session return % [sd]")
        for name, row in blob["api_sessions"].items():
            cells = "  ".join(f"dte {d:>2}: {100 * row[f'dte_{d}']['calibrated']['mean']:+5.2f} "
                              f"[{100 * row[f'dte_{d}']['calibrated']['sd']:.2f}]" for d in DTE)
            print(f"  {name:<9} iv0 {row['iv0']:.3f}  {cells}")
        print(f"{dataset}: real training windows, mean window return % [sd] (t by session)")
        for name, row in blob["training_windows_real"].items():
            for band, c in row.items():
                t = f"{c['t_by_session']:+.1f}" if c["t_by_session"] is not None else "n/a"
                print(f"  {name:<9} dte {band:<6} sessions {c['sessions']:3d}  "
                      f"{100 * c['mean']:+5.2f} [{100 * c['sd']:.2f}]  t {t}")
    print(f"\nwritten {path}")


if __name__ == "__main__":
    main()
