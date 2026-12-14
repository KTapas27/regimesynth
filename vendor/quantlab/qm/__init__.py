"""QuantLab — Quantman-style declarative backtesting + UI.

Built ON TOP of the ~/banknifty-backtest engine (data feeds, portfolio, costs,
calendar, Dhan client, cache). This package bootstraps that project onto
sys.path so `from engine import ...` resolves everywhere; nothing there is
copied or modified.

Override locations with env vars:
  QL_ENGINE_DIR  — path to the banknifty-backtest checkout (default ~/banknifty-backtest)
  QL_CACHE_DIR   — snapshot cache dir (default <engine>/out/cache, shared with the old CLIs)
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ENGINE_DIR = Path(os.getenv("QL_ENGINE_DIR", str(Path.home() / "banknifty-backtest")))
if not (ENGINE_DIR / "engine" / "__init__.py").exists():
    raise ImportError(
        f"banknifty-backtest engine not found at {ENGINE_DIR} — "
        "set QL_ENGINE_DIR to its location."
    )
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

CACHE_DIR = Path(os.getenv("QL_CACHE_DIR", str(ENGINE_DIR / "out" / "cache")))
ROOT = Path(__file__).resolve().parent.parent
SPECS_DIR = ROOT / "specs"
RUNS_DIR = ROOT / "runs"
