"""Monitor drift month by month against each model's training data.

    python3 drift_run.py

bnf_2023: the training split (2023-25) against each evaluation month
(Jul 2025 - Jan 2026), the period the model was actually scored on.

nifty_2020, retrospective: a monitor whose reference is January 2020 only,
watching February through May. Not the deployed reference — the question it
answers is whether this monitor would have raised its hand before the crash
reached the model's inputs. June is sealed and is not read.

Writes out/drift.json.
"""

from __future__ import annotations

import json

import numpy as np

import rs  # noqa: F401
from rs import OUT_DIR
from rs.config import load_config
from rs.dataset import WindowSet
from rs.drift import drift_report, subset


def by_month(ws) -> dict:
    months = np.array([s[:7] for s in ws.session])
    return {m: subset(ws, months == m) for m in sorted(set(months.tolist()))}


def concat(*sets) -> WindowSet:
    keys = ("log_return", "atm_iv", "slope", "curvature", "tau", "regime", "session", "is_member")
    return WindowSet(**{k: np.concatenate([getattr(s, k) for s in sets]) for k in keys})


def main() -> None:
    cfg = load_config()
    out = {"psi_thresholds": {"stable_below": 0.10, "significant_above": 0.25,
                              "basis": "conventional model-monitoring reading, not a test"}}

    train = WindowSet.load(OUT_DIR / "windows_train_v1.npz")
    ev = WindowSet.load(OUT_DIR / "windows_eval_v2_bnf_2023.npz")
    out["bnf_2023"] = {"reference": "training split, 2023-01 .. 2025-05",
                       "months": {m: drift_report(train, w, cfg) for m, w in by_month(ev).items()}}

    nifty = concat(WindowSet.load(OUT_DIR / "windows_train_v2_nifty_2020.npz"),
                   WindowSet.load(OUT_DIR / "windows_nonmember_v2_nifty_2020.npz"),
                   WindowSet.load(OUT_DIR / "windows_eval_v2_nifty_2020.npz"))
    months = by_month(nifty)
    ref_month = "2020-01"
    out["nifty_2020_retrospective"] = {
        "reference": f"{ref_month} only (a monitor deployed before the crash)",
        "months": {m: drift_report(months[ref_month], w, cfg)
                   for m, w in months.items() if m > ref_month}}

    for key in ("bnf_2023", "nifty_2020_retrospective"):
        print(f"\n{key} — reference: {out[key]['reference']}")
        print(f"{'month':<9}{'sess':>5}  {'IV out of range':>16}{'IV shift (sd)':>15}"
              f"{'vol out of range':>18}{'PSI max':>9}  {'status':<12}{'stressed':>9}{'habits broken':>15}")
        for m, rep in out[key]["months"].items():
            o, z = rep["out_of_range"], rep["shift_z"]
            print(f"{m:<9}{rep['n_sessions']:>5}  {100 * o['atm_iv']:>15.0f}%{z['atm_iv']:>+15.1f}"
                  f"{100 * o['vol_level']:>17.0f}%{rep['psi_max']:>9.2f}  {rep['status']:<12}"
                  f"{100 * rep['regime_mix']['stressed']:>8.0f}%{100 * rep['soft_rule_rate']:>14.0f}%")
    (OUT_DIR / "drift.json").write_text(json.dumps(out, indent=1, default=float))
    print("\nwritten out/drift.json")


if __name__ == "__main__":
    main()
