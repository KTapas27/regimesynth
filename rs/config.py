"""Filter thresholds, loaded from what was measured rather than typed by hand.

`calibrate.py` writes out/calibration.json. This turns that file into an
AxiomConfig, so the thresholds the generator is judged against come from the
market instead of from someone's intuition about the market. The defaults baked
into AxiomConfig are already measurement-informed, but they were measured on six
cycles; re-run calibration over more and load the result here.

    from rs.config import load_config
    cfg = load_config()          # falls back to defaults if never calibrated
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from . import OUT_DIR
from .axioms import AxiomConfig

CALIBRATION_PATH = OUT_DIR / "calibration.json"


def load_calibration(path: Optional[Path] = None) -> Optional[dict]:
    """The raw calibration record, or None if calibration has not been run."""
    path = Path(path or CALIBRATION_PATH)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except (ValueError, OSError):
        return None


def load_config(path: Optional[Path] = None, leverage_mode: str = "off",
                headroom: float = 1.5, hard_bounds: str = "physical") -> AxiomConfig:
    """Build an AxiomConfig from a calibration file.

    `headroom` widens the measured extremes before they become limits. Six
    cycles cannot have seen the worst minute the market will ever print, so the
    largest observed move is a floor on the limit, not the limit itself.

    leverage_mode defaults to "off" for the reason documented on AxiomConfig:
    per-path leverage gating rejects real trading days.

    `hard_bounds` is "physical" under protocol v2 (calibrated bands become soft
    rules) and "calibrated" to reproduce protocol v1 exactly.
    """
    data = load_calibration(path)
    if data is None:
        return AxiomConfig(leverage_mode=leverage_mode, hard_bounds=hard_bounds)

    cfg = AxiomConfig(leverage_mode=leverage_mode, hard_bounds=hard_bounds)

    k_window = data.get("k_window")
    if k_window and k_window > 0:
        cfg.k_flat = round(float(k_window), 4)
        # Probe a few windows out: far enough to be a stress case, near enough
        # that a local fit can still be held responsible for the answer.
        cfg.k_probe = round(float(k_window) * 5.0, 4)

    iv_band = data.get("atm_iv_p1_p99")
    if iv_band and len(iv_band) == 2:
        lo, hi = float(iv_band[0]), float(iv_band[1])
        cfg.iv_min = max(0.005, lo / headroom)
        cfg.iv_max = hi * headroom

    max_move = data.get("max_abs_log_return")
    if max_move:
        cfg.max_abs_log_return = max(0.01, float(max_move) * headroom)

    kurt = data.get("pooled_excess_kurtosis")
    if kurt and kurt > 0:
        cfg.kurtosis_max = float(kurt) * 3.0

    target = data.get("leverage_target")
    if target is not None:
        cfg.leverage_target = float(target)
    sd = data.get("leverage_sd")
    if sd is not None:
        cfg.leverage_tol = max(0.10, float(sd) * 3.0)

    return cfg


def describe(cfg: AxiomConfig) -> str:
    """One-line summary, for printing at the top of a training run."""
    return (f"k_flat={cfg.k_flat} k_probe={cfg.k_probe} "
            f"iv=[{cfg.iv_min:.3f},{cfg.iv_max:.3f}] "
            f"|ret|<={cfg.max_abs_log_return:.4f} "
            f"kurt=[{cfg.kurtosis_min},{cfg.kurtosis_max:.0f}] "
            f"leverage={cfg.leverage_mode}")
