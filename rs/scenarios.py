"""The scenario service: ask for a market, get sessions and their risk.

Three questions a user can ask, in increasing order of cost:

    sessions(...)       N generated trading sessions for a regime, starting
                        volatility, index level and days to expiry
    index_risk(...)     the distribution of the session's index return and
                        intraday drawdown, with VaR and expected shortfall
    strategy_risk(...)  a QuantLab strategy spec run on those sessions through
                        the unmodified executor: P&L, VaR, expected shortfall

The clock is built, not sampled: minutes from 09:16 to 15:29 on a session date,
time to expiry measured to 15:30 on the expiry date by the engine's own
convention. `scenario_api.py` serves these over HTTP; this module is the part
that is tested.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np

from . import OUT_DIR
from .scenario_feed import session_snapshots, spot_path, t_years
from .stress import load_spec, risk_summary, run_session, var_es

REGIMES = {"calm": 0, "normal": 1, "stressed": 2}
MODELS = {"bnf_2023": {"checkpoint": OUT_DIR / "runs" / "tcn_gan_seed7.pt",
                       "calibration": OUT_DIR / "runs" / "drift_calibration_gan_run2.json",
                       "symbol": "BANKNIFTY", "lot": 35, "step": 100},
          "nifty_2020": {"checkpoint": OUT_DIR / "runs_v2" / "nifty_2020" / "tcn_gan_seed7.pt",
                         "calibration": OUT_DIR / "runs_v2" / "nifty_2020" / "drift_calibration.json",
                         "symbol": "NIFTY", "lot": 75, "step": 50}}
MAX_SESSIONS = 500


def clock(session_day: date, dte: int, start: str = "09:16", end: str = "15:29") -> tuple:
    """(timestamps, tau) for one session, `dte` calendar days before expiry."""
    h0, m0 = (int(x) for x in start.split(":"))
    h1, m1 = (int(x) for x in end.split(":"))
    t0 = datetime.combine(session_day, datetime.min.time()).replace(hour=h0, minute=m0)
    n = (h1 * 60 + m1) - (h0 * 60 + m0) + 1
    stamps = [t0 + timedelta(minutes=i) for i in range(n)]
    expiry = session_day + timedelta(days=int(dte))
    return stamps, np.array([t_years(s, expiry) for s in stamps]), expiry


@lru_cache(maxsize=4)
def _generator(checkpoint: str):
    from .train import load_generator
    return load_generator(Path(checkpoint))


def sessions(dataset: str, regime: str, n: int, iv0: float, spot0: float, dte: int = 0,
             session_day: Optional[date] = None, seed: int = 7, calibrated: bool = True) -> dict:
    """N generated sessions. Returns arrays plus the clock they run on.

    `calibrated` removes the generator's time-to-expiry return drift
    (rs.calibration) when a calibration file exists; the response says which.
    """
    from .calibration import apply_drift_calibration, load as load_calibration
    from .train import generate
    if regime not in REGIMES:
        raise ValueError(f"regime must be one of {sorted(REGIMES)}")
    if not 1 <= n <= MAX_SESSIONS:
        raise ValueError(f"n must be between 1 and {MAX_SESSIONS}")
    if not (0.02 <= iv0 <= 2.0 and spot0 > 0 and dte >= 0):
        raise ValueError("iv0 must be within [0.02, 2.0], spot0 positive, dte non-negative")
    model = MODELS[dataset]
    day = session_day or date(2025, 1, 2)
    stamps, tau, expiry = clock(day, dte)
    g = generate(model["checkpoint"], n,
                 tau=np.repeat(tau[1:].astype(np.float32)[None, :], n, axis=0),
                 regime=np.full(n, REGIMES[regime], dtype=np.int64),
                 log_iv0=np.full(n, np.log(iv0), dtype=np.float32), seed=seed)
    cal = load_calibration(model["calibration"]) if calibrated else None
    lr = apply_drift_calibration(g["log_return"], g["tau"], cal) if cal else g["log_return"]
    spot = np.stack([spot_path(spot0, lr[i]) for i in range(n)])
    return {"dataset": dataset, "regime": regime, "n": n, "iv0": iv0, "spot0": spot0,
            "dte": dte, "expiry": expiry.isoformat(), "drift_calibrated": cal is not None,
            "timestamps": [s.isoformat() for s in stamps],
            "spot": spot, "atm_iv": g["atm_iv"], "slope": g["slope"], "curvature": g["curvature"]}


def index_risk(gen: dict) -> dict:
    """Session return and intraday drawdown, with their loss tails."""
    spot = np.asarray(gen["spot"], dtype=float)
    ret = spot[:, -1] / spot[:, 0] - 1.0
    running_max = np.maximum.accumulate(spot, axis=1)
    drawdown = (spot / running_max - 1.0).min(axis=1)
    v95, e95 = var_es(ret, 0.95)
    v99, e99 = var_es(ret, 0.99)
    return {"n": int(ret.size), "return_mean": float(ret.mean()), "return_sd": float(ret.std(ddof=1)),
            "var95": v95, "es95": e95, "var99": v99, "es99": e99,
            "drawdown_median": float(np.median(drawdown)), "drawdown_p05": float(np.quantile(drawdown, 0.05)),
            "atm_iv_end_median": float(np.median(np.asarray(gen["atm_iv"])[:, -1]))}


# A display threshold, chosen after the per-request drift below was found; not a
# protocol rule. Real sessions average about zero (BankNifty evaluation windows:
# -0.01% to +0.02% by regime, sd 0.4-0.5%), so a generated mean this large
# relative to the spread is the model's drift, not a forecast.
DRIFT_WARN_RATIO = 0.5


def drift_check(risk: dict) -> dict:
    """Is this request's generated market trending? The drift calibration fixes
    the average over training conditions, not any single request: a normal
    BankNifty expiry day still averages about +1.3% a session after it, a
    stressed NIFTY 2020 expiry day about +3.7% (out/drift_by_condition.json)."""
    mean, sd = float(risk["return_mean"]), float(risk["return_sd"])
    ratio = abs(mean) / sd if sd > 0 else float("inf")
    out = {"mean_session_return": mean, "sd_session_return": sd,
           "mean_over_sd": ratio, "warn_above": DRIFT_WARN_RATIO,
           "trending": bool(ratio > DRIFT_WARN_RATIO)}
    if out["trending"]:
        out["warning"] = (f"generated sessions average {100 * mean:+.2f}% against a spread of "
                          f"{100 * sd:.2f}%; real sessions average about zero, so this is the "
                          "model's drift, not a forecast. Treat tail figures for this request "
                          "with caution.")
    return out


def strategy_risk(gen: dict, spec_name: str = "bn_expiry_day_strangle") -> dict:
    """A QuantLab spec on every generated session; rupee P&L after costs."""
    from .config import load_config
    model = MODELS[gen["dataset"]]
    spec = load_spec(spec_name)
    k_flat = load_config().k_flat
    expiry = date.fromisoformat(gen["expiry"])
    pnl = []
    for i in range(gen["n"]):
        snaps = session_snapshots(gen["timestamps"], gen["spot"][i], gen["atm_iv"][i],
                                  gen["slope"][i], gen["curvature"][i], expiry, model["symbol"],
                                  step=model["step"], k_flat=k_flat)
        pnl.append(run_session(spec, snaps, lot_size=model["lot"])["net"])
    return {"spec": spec_name, "lot": model["lot"], "pnl": pnl, **risk_summary(pnl)}
