"""The backtest-overfitting guard, on history and on generated markets.

    python3 overfit_run.py --dataset bnf_2023

Reads the 5 x 5 variant grid from out/stress_<dataset>.json and asks three
questions a trader choosing a strangle setting should ask:

1. On history alone: if I pick the variant with the best Sharpe over these
   expiry days, how much of that Sharpe is the luck of picking the best of 25?
   (Deflated Sharpe Ratio.) And how often does the in-sample winner land in the
   bottom half out of sample? (Probability of Backtest Overfitting, CSCV.)
2. On generated expiry days the selection never saw: where does history's
   winner rank among the 25?
3. The same two measures on the generated days themselves, where there are 20
   times as many sessions.

Caveat carried into every output: the generator learned from the same history,
so generated days are not independent evidence — they are a stress test of the
choice, not a second sample of the market.
"""

from __future__ import annotations

import argparse
import json

import numpy as np

import rs  # noqa: F401
from rs import OUT_DIR
from rs.overfit import deflated_sharpe, pbo, sharpe


def label(grid, j) -> str:
    p, sl = grid[j]
    return f"premium {p:.0f}, stop {sl:.0f}%"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="bnf_2023")
    args = ap.parse_args()
    stress = json.loads((OUT_DIR / f"stress_{args.dataset}.json").read_text())
    grid = stress["grid"]
    real = np.asarray(stress["sources"]["real"]["grid_pnl"], dtype=float)
    gen = np.asarray(stress["sources"]["generator"]["grid_pnl"], dtype=float)
    spec_cell = stress["spec_cell"]

    hist = deflated_sharpe(real)
    hist_pbo = pbo(real, n_blocks=6)
    gen_sharpes = np.array([sharpe(gen[:, j]) for j in range(gen.shape[1])])
    order = np.argsort(-gen_sharpes)
    rank_on_gen = int(np.where(order == hist["selected"])[0][0]) + 1
    spec_rank_hist = int(np.where(np.argsort(-np.array(hist["sharpes"])) == spec_cell)[0][0]) + 1
    gen_dsr = deflated_sharpe(gen)
    gen_pbo = pbo(gen, n_blocks=16)

    out = {"dataset": args.dataset, "grid": grid, "spec_cell": spec_cell,
           "history": {"n_days": int(real.shape[0]), "selected": hist["selected"],
                       "selected_label": label(grid, hist["selected"]),
                       "selected_sharpe": hist["sharpe"], "sr0_luck_of_25": hist["sr0"],
                       "dsr": hist["dsr"], "psr_vs_zero": hist["psr_vs_zero"],
                       "pbo": hist_pbo, "spec_rank": spec_rank_hist,
                       "spec_sharpe": hist["sharpes"][spec_cell], "sharpes": hist["sharpes"]},
           "generated": {"n_days": int(gen.shape[0]), "history_winner_rank": rank_on_gen,
                         "history_winner_sharpe": float(gen_sharpes[hist["selected"]]),
                         "best": int(order[0]), "best_label": label(grid, int(order[0])),
                         "best_sharpe": float(gen_sharpes[order[0]]),
                         "dsr_of_best": gen_dsr["dsr"], "pbo": gen_pbo,
                         "spec_sharpe": float(gen_sharpes[spec_cell]),
                         "sharpes": gen_sharpes.tolist()},
           "caveat": ("generated days come from a model trained on the same history; they "
                      "stress-test the selection, they are not independent evidence")}
    (OUT_DIR / f"overfit_{args.dataset}.json").write_text(json.dumps(out, indent=1))

    h, g = out["history"], out["generated"]
    print(f"HISTORY ({h['n_days']} expiry days, 25 variants)")
    print(f"  best: {h['selected_label']}  Sharpe/session {h['selected_sharpe']:+.3f}")
    print(f"  luck alone would give the best of 25 about {h['sr0_luck_of_25']:+.3f}")
    print(f"  P(edge > 0) undeflated {h['psr_vs_zero']:.2f}   deflated (DSR) {h['dsr']:.2f}")
    print(f"  PBO {h['pbo']['pbo']:.2f} over {h['pbo']['n_splits']} splits;"
          f" in-sample winner loses out of sample {100 * h['pbo']['prob_oos_loss']:.0f}% of the time")
    print(f"  your spec (premium 200, stop 50%) ranks {h['spec_rank']}/25, Sharpe {h['spec_sharpe']:+.3f}")
    print(f"GENERATED ({g['n_days']} days)")
    print(f"  history's winner ranks {g['history_winner_rank']}/25 here (Sharpe {g['history_winner_sharpe']:+.3f})")
    print(f"  best here: {g['best_label']}  Sharpe {g['best_sharpe']:+.3f}  DSR {g['dsr_of_best']:.2f}")
    print(f"  PBO {g['pbo']['pbo']:.2f};  your spec Sharpe {g['spec_sharpe']:+.3f}")


if __name__ == "__main__":
    main()
