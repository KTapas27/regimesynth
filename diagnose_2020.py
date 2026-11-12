"""Descriptive checks on the 2020 model that protocol v2 does not make.

    python3 diagnose_2020.py        # -> out/diagnostics_nifty_2020.json

None of these is a pass/fail rule and none changes one. The memorization flag
stays exactly as protocol v2 decided it; this script only asks what drives it.

1. **Is closeness to training windows specific to training windows?** The copy
   rate counts generated windows nearer a training window than the copy line.
   Training has 61 sessions and the never-seen set 15, and a bigger, more varied
   set is nearer to anything by chance. So the same count is made against 15
   training sessions at a time (all their windows, 200 random draws) and against
   the 15 never-seen sessions. Copying shows as training sessions being near
   generated output far more often than never-seen sessions are.

2. **Regime response.** The protocol's response (mean |r| stressed / calm) is
   undefined on the 2020 evaluation windows, which hold no calm window. The
   never-seen sessions hold all three regimes, so the ratio is measured there,
   for real data and for the generator conditioned on the same windows.

3. **Drift calibration on evaluation windows.** The correction is fitted on
   training data only; this measures what it does to windows it never saw.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import rs  # noqa: F401
from rs import OUT_DIR
from rs.calibration import apply_drift_calibration, load as load_calibration
from rs.dataset import WindowSet
from rs.memorization import embed, embed_paths, nearest_distance
from rs.train import Normalizer, git_commit

from evaluate_v2 import DATASETS, SEED, conditions, gan_paths

CHECKPOINT = OUT_DIR / "runs_v2" / "nifty_2020" / "tcn_gan_seed7.pt"
CALIBRATION = OUT_DIR / "runs_v2" / "nifty_2020" / "drift_calibration.json"
FIELDS = ("log_return", "atm_iv", "slope", "curvature")


def attack_sample(train: WindowSet, nonmember: WindowSet) -> list:
    """The exact conditions evaluate_v2.memorization drew, in the same order."""
    rng = np.random.default_rng(SEED)
    half = 1000
    pick_m = rng.integers(0, len(train), size=half)
    pick_n = rng.integers(0, len(nonmember), size=half)
    return ([conditions(train)[i] for i in pick_m]
            + [conditions(nonmember)[i] for i in pick_n])


def session_matched(generated: np.ndarray, members: np.ndarray, member_sessions: np.ndarray,
                    nonmembers: np.ndarray, n_sessions: int, line: float,
                    draws: int = 200) -> dict:
    sessions = np.array(sorted(set(member_sessions.tolist())))
    rates, sizes = [], []
    for s in range(draws):
        pick = np.random.default_rng(s).choice(sessions, n_sessions, replace=False)
        subset = members[np.isin(member_sessions, pick)]
        sizes.append(len(subset))
        rates.append(float(np.mean(nearest_distance(generated, subset) < line)))
    rates = np.array(rates)
    never_seen = float(np.mean(nearest_distance(generated, nonmembers) < line))
    return {"sessions_per_set": int(n_sessions), "draws": draws,
            "mean_windows_per_training_set": float(np.mean(sizes)),
            "training_sets": {"mean": float(rates.mean()), "p05": float(np.quantile(rates, 0.05)),
                              "p95": float(np.quantile(rates, 0.95))},
            "never_seen_set": never_seen,
            "share_of_draws_training_not_above_never_seen": float(np.mean(rates <= never_seen))}


def stressed_over_calm(paths: list, regime: np.ndarray) -> float:
    amp = np.array([np.mean(np.abs(np.asarray(p["log_return"], dtype=float)[1:])) for p in paths])
    return float(amp[regime == 2].mean() / amp[regime == 0].mean())


def main() -> None:
    import torch
    files = DATASETS["nifty_2020"]
    train = WindowSet.load(OUT_DIR / files["train"])
    nonmember = WindowSet.load(OUT_DIR / files["nonmember"])
    ev = WindowSet.load(OUT_DIR / files["eval"])
    evaluation = json.loads((OUT_DIR / "eval_v2_nifty_2020.json").read_text())
    line = evaluation["memorization"]["generator"]["copy_line"]

    blob = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    norm = Normalizer.from_dict(blob["metadata"]["normalizer"])
    members, nonmembers = embed(train, norm), embed(nonmember, norm)

    conds = attack_sample(train, nonmember)
    gen = gan_paths(CHECKPOINT, conds, SEED + 100)
    generated = embed_paths({k: np.stack([p[k] for p in gen]) for k in FIELDS}, norm)
    to_train = nearest_distance(generated, members)
    copy_rate = float(np.mean(to_train < line))
    if abs(copy_rate - evaluation["memorization"]["generator"]["copy_rate"]) > 1e-9:
        raise SystemExit("attack sample does not reproduce evaluate_v2's copy rate")
    flagged = to_train < line
    regime = np.array([c["regime"] for c in conds])
    amp = np.linalg.norm(generated, axis=1)

    matched = session_matched(generated, members, np.asarray(train.session), nonmembers,
                              len(set(nonmember.session.tolist())), line)
    copy = {"copy_line": line, "copy_rate": copy_rate, "session_matched": matched,
            "flagged_share_by_regime": {name: float(flagged[regime == k].mean())
                                        for k, name in enumerate(("calm", "normal", "stressed"))},
            "flagged_share_by_condition_source": {"training": float(flagged[:1000].mean()),
                                                  "never_seen": float(flagged[1000:].mean())},
            "embedding_norm_median": {"flagged": float(np.median(amp[flagged])),
                                      "not_flagged": float(np.median(amp[~flagged])),
                                      "training": float(np.median(np.linalg.norm(members, axis=1)))}}

    nm_regime = np.asarray(nonmember.regime)
    response = {"measured_on": "never-seen 2020 sessions (evaluation windows hold no calm window)",
                "windows_by_regime": np.bincount(nm_regime, minlength=3).tolist(),
                "real": stressed_over_calm(nonmember.as_paths(), nm_regime),
                "generator": stressed_over_calm(gan_paths(CHECKPOINT, conditions(nonmember), SEED + 300),
                                                nm_regime)}

    cal = load_calibration(CALIBRATION)
    gp = gan_paths(CHECKPOINT, conditions(ev), SEED + 400)
    raw = np.stack([np.asarray(p["log_return"], dtype=float)[1:] for p in gp])
    tau = np.stack([np.asarray(p["tau"], dtype=float)[1:] for p in gp])
    fixed = np.stack([apply_drift_calibration(r, t, cal) for r, t in zip(raw, tau)])
    real = np.asarray(ev.log_return, dtype=float)[:, 1:]
    drift = {name: {"mean_window_return": float(x.sum(1).mean()),
                    "sd_window_return": float(x.sum(1).std())}
             for name, x in (("real", real), ("generator_raw", raw), ("generator_calibrated", fixed))}

    out = {"dataset": "nifty_2020", "checkpoint": str(CHECKPOINT.relative_to(OUT_DIR.parent)),
           "git_commit": git_commit(), "descriptive_only": True,
           "copy_diagnostic": copy, "regime_response": response, "drift_calibration": drift}
    path = OUT_DIR / "diagnostics_nifty_2020.json"
    path.write_text(json.dumps(out, indent=2))

    m = matched["training_sets"]
    print(f"copy rate {copy_rate:.3f} (protocol flag stands)")
    print(f"  within the line, {matched['sessions_per_set']} sessions at a time: training "
          f"{m['mean']:.3f} (5-95% {m['p05']:.3f}-{m['p95']:.3f})  never seen "
          f"{matched['never_seen_set']:.3f}")
    print(f"  flagged share by regime {copy['flagged_share_by_regime']}")
    print(f"regime response stressed/calm: real {response['real']:.2f}  generator "
          f"{response['generator']:.2f}")
    for name, d in drift.items():
        print(f"{name:<22} mean window return {100 * d['mean_window_return']:+.3f}%  "
              f"sd {100 * d['sd_window_return']:.3f}%")
    print(f"written {path}")


if __name__ == "__main__":
    main()
