"""Export the committed results as the dashboard's tables (CSV).

    python3 export_dashboard.py      # writes out/dashboard/*.csv

Every number on the RegimeSynth Risk Desk comes from one of these files, and
every file from a committed result JSON named in its header row's source.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import rs  # noqa: F401
from rs import OUT_DIR
from rs.config import load_config
from rs.protocol import generation_report, share_tolerance
from rs.train import load_paths

DIR = OUT_DIR / "dashboard"
LABELS = {"real": "History (33 real expiry days)", "generator": "Generator, drift-calibrated",
          "generator_raw": "Generator, raw", "bootstrap": "Block bootstrap", "garch": "GJR-GARCH"}


def write(name: str, rows: list) -> None:
    path = DIR / f"{name}.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"{path.name}: {len(rows)} rows")


def r(x, n=4):
    return round(float(x), n)


def fidelity_rows(ev: dict, cand: dict) -> list:
    ref = ev["reference"]
    tol = share_tolerance(ref["leverage_share_negative"], ref["n_sessions"])
    bands = {"excess_kurtosis": ("Fat tails (excess kurtosis)", ref["excess_kurtosis"] * 0.5, ref["excess_kurtosis"] * 2),
             "acf_abs_1": ("Volatility clustering (acf of |r|, lag 1)", ref["acf_abs_1"] - 0.10, ref["acf_abs_1"] + 0.10),
             "clustering_gap": ("Clustering gap", ref["clustering_gap"] * 0.6, None),
             "leverage_mean": ("Leverage effect (return / volatility corr.)", ref["leverage_mean"] - 0.15, ref["leverage_mean"] + 0.15),
             "leverage_share_negative": ("Sessions with negative leverage", max(0.75, ref["leverage_share_negative"] - tol), min(1.0, ref["leverage_share_negative"] + tol)),
             "tau_int_within": ("Persistence inside a session (minutes)", ref["tau_int_within"] * 0.5, ref["tau_int_within"] * 2),
             "level_dispersion": ("Volatility level spread between sessions", ref["level_dispersion"] * 0.5, ref["level_dispersion"] * 2)}
    rows = []
    for key, (label, lo, hi) in bands.items():
        row = {"metric": key, "label": label, "real": r(ref[key]),
               "band_low": r(lo), "band_high": "" if hi is None else r(hi)}
        for c in cand:
            row[c] = r(ev["candidates"][c]["metrics"][key])
            row[f"{c}_pass"] = int(ev["candidates"][c]["comparison"]["checks"][key])
        rows.append(row)
    return rows


def worst_api_cell(blob: dict, kind: str) -> tuple:
    """Largest |mean session return| / sd over the 12 regime x expiry cells."""
    ratios = [abs(c[kind]["mean"]) / c[kind]["sd"] for row in blob["api_sessions"].values()
              for k, c in row.items() if k.startswith("dte_")]
    return max(ratios), sum(x > 0.5 for x in ratios)


def retrain_rows() -> list:
    """The drift-penalty retrain against the current models, as the adoption
    rule fixed before training compares them (HANDOFF.md section 3)."""
    rows = []
    drift = {"current": json.loads((OUT_DIR / "drift_by_condition.json").read_text()),
             "retrain": json.loads((OUT_DIR / "drift_by_condition_drift.json").read_text())}
    for dataset, name, gans in (("bnf_2023", "BankNifty", ("gan_run2", "gan_run2_drift")),
                                ("nifty_2020", "NIFTY 2020", ("gan_2020", "gan_2020_drift"))):
        for model, tag, gan in (("current", "", gans[0]), ("retrain", "_drift", gans[1])):
            ev = json.loads((OUT_DIR / f"eval_v2_{dataset}{tag}.json").read_text())
            ml = json.loads((OUT_DIR / f"ml_scores_{dataset}{tag}.json").read_text())
            cand, mem = ev["candidates"][gan], ev["memorization"]
            rule, gen = mem["flag_if"], mem["generator"]
            flagged = (gen["copy_rate"] > rule["copy_rate_above"]
                       or gen["membership_auc"] > rule["membership_auc_above"])
            raw, raw_over = worst_api_cell(drift[model]["models"][dataset], "raw")
            cal, cal_over = worst_api_cell(drift[model]["models"][dataset], "calibrated")
            ref_pred = ml["predictive"]["real (train on real)"]["mean"]
            rows.append({"key": f"{dataset}|{model}", "dataset": name, "model": model,
                         "label": f"{name}, {'current model' if model == 'current' else 'drift-penalty retrain'}",
                         "worst_drift_uncorrected": r(raw, 2), "cells_over_uncorrected": raw_over,
                         "worst_drift_corrected": r(cal, 2), "cells_over_corrected": cal_over,
                         "bands_failed": len(cand["comparison"]["failed"]),
                         "clustering_acf": r(cand["metrics"]["acf_abs_1"], 3),
                         "clustering_acf_real": r(ev["reference"]["acf_abs_1"], 3),
                         "memorization": ("inconclusive" if not mem["control_caught"]
                                          else "flagged" if flagged else "not flagged"),
                         "copy_rate_pct": r(100 * gen["copy_rate"], 1),
                         "discriminative": r(ml["discriminative"][gan]["mean"], 3),
                         "predictive_ratio": r(ml["predictive"][gan]["mean"] / ref_pred, 3),
                         "in_use": "yes" if model == "current" else "no"})
    return rows


def main() -> None:
    DIR.mkdir(parents=True, exist_ok=True)
    stress = json.loads((OUT_DIR / "stress_bnf_2023.json").read_text())
    order = ["real", "generator", "generator_raw", "bootstrap", "garch"]
    write("stress_summary", [{
        "source": k, "label": LABELS[k], "days": s["summary"]["n"],
        "mean_pnl": r(s["summary"]["mean"], 0), "win_pct": r(100 * s["summary"]["win_rate"], 1),
        "var95": r(s["summary"]["var95"], 0), "es95": r(s["summary"]["es95"], 0),
        "var99": r(s["summary"]["var99"], 0), "worst": r(s["summary"]["worst"], 0),
        "ks_p_vs_history": "" if k == "real" else r(s["ks_vs_real"]["p_value"], 4)}
        for k in order for s in [stress["sources"][k]]])
    write("stress_pnl", [{"source": k, "pnl": r(p, 0)} for k in order
                         for p in stress["sources"][k]["pnl"]])
    write("stress_regime", [{"source": k, "label": LABELS[k], "regime": g, "key": f"{k}|{g}",
                             "days": v["n"], "mean_pnl": r(v["mean"], 0), "var95": r(v["var95"], 0),
                             "es95": r(v["es95"], 0)}
                            for k in order for g, v in stress["sources"][k]["by_regime"].items()])

    over = json.loads((OUT_DIR / "overfit_bnf_2023.json").read_text())
    h, g = over["history"], over["generated"]
    write("overfit_grid", [{"cell": i, "premium": int(p), "stop_pct": int(sl),
                            "sharpe_history": r(h["sharpes"][i]), "sharpe_generated": r(g["sharpes"][i]),
                            "is_your_spec": int(i == over["spec_cell"]),
                            "is_history_best": int(i == h["selected"]),
                            "is_generated_best": int(i == g["best"])}
                           for i, (p, sl) in enumerate(over["grid"])])
    write("overfit_summary", [{
        "row": "bnf_2023", "history_days": h["n_days"], "generated_days": g["n_days"],
        "history_best": h["selected_label"], "history_best_sharpe": r(h["selected_sharpe"]),
        "luck_level_sharpe": r(h["sr0_luck_of_25"]), "dsr": r(h["dsr"], 3),
        "psr_vs_zero": r(h["psr_vs_zero"], 3), "pbo_history": r(h["pbo"]["pbo"], 3),
        "pbo_splits": h["pbo"]["n_splits"], "your_spec_rank_history": h["spec_rank"],
        "history_winner_rank_generated": g["history_winner_rank"],
        "generated_best": g["best_label"], "pbo_generated": r(g["pbo"]["pbo"], 3)}])

    for dataset, suffix, gan in (("bnf_2023", "", "gan_run2"), ("nifty_2020", "_2020", "gan_2020")):
        cand = {gan: "Generator", "bootstrap": "Block bootstrap", "garch": "GJR-GARCH"}
        ev = json.loads((OUT_DIR / f"eval_v2_{dataset}.json").read_text())
        write("fidelity" + suffix, fidelity_rows(ev, cand))
        ml = json.loads((OUT_DIR / f"ml_scores_{dataset}.json").read_text())
        ref_pred = ml["predictive"]["real (train on real)"]["mean"]
        srows = []
        if dataset == "bnf_2023":
            dry, _ = load_paths(OUT_DIR / "runs_dryrun" / "raw_dryrun.npz")
            untrained = generation_report(dry, load_config(), "v2")
            srows.append({"candidate": "untrained", "label": "Untrained generator",
                          "impossible_pct": r(100 * untrained["raw_rejection_rate"], 1),
                          "paths": untrained["total_generated"], "bands_failed": "",
                          "discriminative": "", "discriminative_sd": "", "predictive_ratio": ""})
        for c, label in cand.items():
            rep = ev["candidates"][c]["generation_report"]
            srows.append({"candidate": c, "label": label, "impossible_pct": r(100 * rep["raw_rejection_rate"], 1),
                          "paths": rep["total_generated"], "bands_failed": len(ev["candidates"][c]["comparison"]["failed"]),
                          "discriminative": r(ml["discriminative"][c]["mean"], 3),
                          "discriminative_sd": r(ml["discriminative"][c]["sd"], 3),
                          "predictive_ratio": r(ml["predictive"][c]["mean"] / ref_pred, 3)})
        write("scores" + suffix, srows)

    mrows = []
    for dataset, label in (("nifty_2020", "NIFTY 2020, same-period sessions held out"),
                           ("bnf_2023", "BankNifty, later period as non-members")):
        m = json.loads((OUT_DIR / f"eval_v2_{dataset}.json").read_text())["memorization"]
        rule, gen, ctrl = m["flag_if"], m["generator"], m["positive_control"]
        flagged = (gen["copy_rate"] > rule["copy_rate_above"]
                   or gen["membership_auc"] > rule["membership_auc_above"])
        verdict = "inconclusive" if not m["control_caught"] else ("flagged" if flagged else "not flagged")
        mrows.append({"dataset": dataset, "label": label, "verdict": verdict,
                      "copy_rate_pct": r(100 * gen["copy_rate"], 1),
                      "copy_limit_pct": r(100 * rule["copy_rate_above"], 0),
                      "membership_auc": r(gen["membership_auc"], 2),
                      "auc_limit": r(rule["membership_auc_above"], 2),
                      "control_copy_rate_pct": r(100 * ctrl["copy_rate"], 0),
                      "control_auc": r(ctrl["membership_auc"], 2),
                      "control_caught": int(m["control_caught"]),
                      "held_out_windows": gen["n_nonmembers"]})
    write("memorization", mrows)

    dg = json.loads((OUT_DIR / "diagnostics_nifty_2020.json").read_text())
    cd, rr, dc = dg["copy_diagnostic"], dg["regime_response"], dg["drift_calibration"]
    sm = cd["session_matched"]
    write("diagnostics_2020", [{
        "row": "nifty_2020",
        "regime_response_real": r(rr["real"], 2), "regime_response_generator": r(rr["generator"], 2),
        "matched_sessions": sm["sessions_per_set"],
        "matched_training_pct": r(100 * sm["training_sets"]["mean"], 1),
        "matched_training_p05_pct": r(100 * sm["training_sets"]["p05"], 1),
        "matched_training_p95_pct": r(100 * sm["training_sets"]["p95"], 1),
        "matched_never_seen_pct": r(100 * sm["never_seen_set"], 2),
        "drift_real_pct": r(100 * dc["real"]["mean_window_return"], 2),
        "drift_raw_pct": r(100 * dc["generator_raw"]["mean_window_return"], 2),
        "drift_calibrated_pct": r(100 * dc["generator_calibrated"]["mean_window_return"], 2)}])

    write("retrain", retrain_rows())

    sealed = OUT_DIR / "sealed" / "opened.json"
    if sealed.exists():                       # June 2020, scored once by seal.py
        op = json.loads(sealed.read_text())
        cand = {"generator": "Generator", "bootstrap": "Block bootstrap", "garch": "GJR-GARCH"}
        write("fidelity_sealed", fidelity_rows(op, cand))
        write("sealed_summary", [{
            "candidate": c, "label": label, "bands_failed": len(op["candidates"][c]["comparison"]["failed"]),
            "impossible_pct": r(100 * op["candidates"][c]["generation_report"]["raw_rejection_rate"], 1),
            "windows": op["candidates"][c]["generation_report"]["total_generated"],
            "sessions": op["reference"]["n_sessions"], "opened_at": op["opened_at"],
            "git_commit": op["git_commit"][:7]} for c, label in cand.items()])

    drift = json.loads((OUT_DIR / "drift.json").read_text())
    drows = []
    for key, name in (("bnf_2023", "BankNifty, against 2023-25 training"),
                      ("nifty_2020_retrospective", "NIFTY 2020, against January only")):
        for m, rep in drift[key]["months"].items():
            drows.append({"panel": key, "panel_label": name, "month": m, "key": f"{key}|{m}",
                          "sessions": rep["n_sessions"], "iv_out_of_range_pct": r(100 * rep["out_of_range"]["atm_iv"], 0),
                          "iv_shift_sd": r(rep["shift_z"]["atm_iv"], 1),
                          "vol_out_of_range_pct": r(100 * rep["out_of_range"]["vol_level"], 0),
                          "psi_max": r(rep["psi_max"], 2), "status": rep["status"],
                          "stressed_pct": r(100 * rep["regime_mix"]["stressed"], 0),
                          "habits_broken_pct": r(100 * rep["soft_rule_rate"], 0)})
    write("drift", drows)


if __name__ == "__main__":
    main()
