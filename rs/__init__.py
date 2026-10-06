"""RegimeSynth — a generative model for options-market data.

Built ON TOP of the ~/banknifty-backtest engine (feeds, pricing, calendar,
cache). This package bootstraps that project onto sys.path so
`from engine import ...` resolves everywhere; nothing there is copied or
modified. Same arrangement QuantLab uses.

Nothing in this package talks to a data vendor. Everything reads
`MarketSnapshot` objects — from CachedFeed (real, already on disk), MockFeed
(synthetic, free), or a future SyntheticFeed (generated). That is what makes
the whole project independent of which vendor fills the cache.

Override locations with env vars:
  RS_ENGINE_DIR  — path to the banknifty-backtest checkout (default ~/banknifty-backtest)
  RS_CACHE_DIR   — snapshot cache dir (default <engine>/out/cache)
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ENGINE_DIR = Path(os.getenv("RS_ENGINE_DIR", str(Path.home() / "banknifty-backtest")))
if not (ENGINE_DIR / "engine" / "__init__.py").exists():
    raise ImportError(
        f"banknifty-backtest engine not found at {ENGINE_DIR} — "
        "set RS_ENGINE_DIR to its location."
    )
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

CACHE_DIR = Path(os.getenv("RS_CACHE_DIR", str(ENGINE_DIR / "out" / "cache")))
ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "out"

__all__ = ["ENGINE_DIR", "CACHE_DIR", "ROOT", "OUT_DIR"]
