"""Cycles -> training windows, with a regime label attached to each.

Three jobs:

* **Windowing.** The generator learns from fixed-length stretches of minutes.
  Windows overlap, which is a legitimate way to get more samples out of limited
  history, but they must never straddle an expiry *or a session boundary*.

  The expiry rule is obvious: the cycle resets there. The session rule was
  learned the hard way. Measured on real data, the gap from one session's close
  to the next session's open is about ten times the median one-minute move, and
  the largest overnight gap in a cycle exceeds the largest intraday move. It is
  a different distribution wearing the same label. Before this was fixed, 99% of
  windows contained at least one overnight gap sitting in the series as though
  it were a minute of trading, which inflated measured kurtosis and polluted the
  leverage correlation.

  So a window now lives inside one session, and each session's first return —
  the overnight gap itself — is dropped. That caps path length at roughly 350
  minutes, which is simply what a trading session is.

  This also settles the privacy unit, which has to be one thing and not two:
  **one record is one trading session.** Every window derives from exactly one
  session, so a session is either in the training set or out of it, and DP-SGD's
  notion of an adjacent dataset lines up with the membership attack's notion of
  a member.

* **The regime signal.** What the generator is conditioned on, so a stressed
  month can be requested rather than waited for. Regime is realized volatility
  bucketed into calm / normal / stressed — measured from the window's own recent
  past, never from its future, which would be lookahead.

* **Export.** Writes .npz so training can happen on Colab (no torch here) while
  every decision above stays reproducible from this repo.

Reads cached snapshots. No vendor, no network.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

from engine.cache import CachedFeed
from .features import extract_features, iter_days, to_arrays

# Minutes per trading session, used to annualize realized volatility.
MINUTES_PER_SESSION = 375
SESSIONS_PER_YEAR = 250

CALM, NORMAL, STRESSED = 0, 1, 2
REGIME_NAMES = {CALM: "calm", NORMAL: "normal", STRESSED: "stressed"}


def realized_volatility(returns, window: int = MINUTES_PER_SESSION) -> np.ndarray:
    """Trailing realized volatility, annualized, aligned to the last minute used.

    Entries before a full window has accumulated are NaN rather than computed on
    a partial window — a volatility estimate from 20 minutes is not comparable
    to one from a full session.
    """
    ret = np.asarray(returns, dtype=float).ravel()
    n = ret.size
    out = np.full(n, np.nan)
    if n < window:
        return out
    scale = np.sqrt(MINUTES_PER_SESSION * SESSIONS_PER_YEAR)
    # Rolling standard deviation via cumulative sums.
    csum = np.concatenate([[0.0], np.cumsum(ret)])
    csum2 = np.concatenate([[0.0], np.cumsum(ret ** 2)])
    idx = np.arange(window, n + 1)
    total = csum[idx] - csum[idx - window]
    total2 = csum2[idx] - csum2[idx - window]
    var = np.maximum(total2 / window - (total / window) ** 2, 0.0)
    out[idx - 1] = np.sqrt(var) * scale
    return out


def regime_thresholds(rv, quantiles: tuple = (0.33, 0.67)) -> tuple:
    """Cut points for calm / normal / stressed, from the pooled distribution.

    Taken across the whole training history rather than per cycle, so "stressed"
    means stressed relative to the market, not relative to whatever month the
    window happens to sit in.
    """
    arr = np.asarray(rv, dtype=float).ravel()
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return (float("nan"), float("nan"))
    lo, hi = np.percentile(arr, [100 * quantiles[0], 100 * quantiles[1]])
    return (float(lo), float(hi))


def label_regime(rv_value: float, thresholds: tuple) -> int:
    """Bucket one realized-volatility reading."""
    lo, hi = thresholds
    if not np.isfinite(rv_value):
        return NORMAL
    if rv_value < lo:
        return CALM
    if rv_value > hi:
        return STRESSED
    return NORMAL


@dataclass
class WindowSet:
    """Stacked training windows. Every array's first axis is the window index."""
    log_return: np.ndarray        # (n_windows, length)
    atm_iv: np.ndarray
    slope: np.ndarray
    curvature: np.ndarray
    tau: np.ndarray
    regime: np.ndarray            # (n_windows,) int
    session: np.ndarray           # (n_windows,) str — the session it came from
    is_member: np.ndarray         # (n_windows,) bool — for the privacy attack

    def __len__(self) -> int:
        return int(self.log_return.shape[0])

    @property
    def length(self) -> int:
        return int(self.log_return.shape[1]) if len(self) else 0

    def summary(self) -> dict:
        counts = {REGIME_NAMES[r]: int((self.regime == r).sum())
                  for r in (CALM, NORMAL, STRESSED)}
        return {
            "windows": len(self),
            "length": self.length,
            "sessions": int(len(set(self.session.tolist()))),
            "regimes": counts,
            "member_windows": int(self.is_member.sum()),
            "nonmember_windows": int((~self.is_member).sum()),
        }

    def save(self, path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            log_return=self.log_return, atm_iv=self.atm_iv, slope=self.slope,
            curvature=self.curvature, tau=self.tau, regime=self.regime,
            session=self.session, is_member=self.is_member,
        )
        return path

    @classmethod
    def load(cls, path) -> "WindowSet":
        d = np.load(Path(path), allow_pickle=False)
        return cls(**{k: d[k] for k in
                      ("log_return", "atm_iv", "slope", "curvature", "tau",
                       "regime", "session", "is_member")})

    def as_paths(self) -> list:
        """One dict per window, in the shape the axiomatic filter consumes."""
        return [{
            "log_return": self.log_return[i], "atm_iv": self.atm_iv[i],
            "slope": self.slope[i], "curvature": self.curvature[i],
            "tau": self.tau[i],
        } for i in range(len(self))]


def _windows_from_arrays(arrays: dict, length: int, stride: int) -> list:
    """Slice one cycle's feature arrays into overlapping windows."""
    n = arrays["log_return"].size
    out = []
    for start in range(0, max(0, n - length + 1), stride):
        out.append({k: v[start:start + length] for k, v in arrays.items()})
    return out


DEFAULT_LENGTH = 300


def build_windows(cycle_files: Iterable, length: int = DEFAULT_LENGTH,
                  stride: int = 30, member_sessions: Optional[set] = None,
                  quantiles: tuple = (0.33, 0.67),
                  verbose: bool = False) -> WindowSet:
    """Build the training set from cached cycles.

    Windows live inside one session of one cycle — never across an expiry, never
    across an overnight gap (see the module docstring for why). Each session's
    first return is the overnight move and is dropped.

    `member_sessions` names the sessions (as ISO dates) that count as training
    members for the privacy attack; anything else is held out. A session is the
    privacy record, so it is wholly in or wholly out.

    Regime thresholds are computed once across every session, then applied — so
    a label means the same thing everywhere.
    """
    cycle_files = [Path(p) for p in cycle_files]
    per_session: list = []
    pooled_rv: list = []

    for path in cycle_files:
        rows = extract_features(CachedFeed(path))
        cycle_name = path.stem.replace("BANKNIFTY_", "")
        kept = 0
        for day, day_rows in iter_days(rows):
            # Drop the overnight gap sitting in this session's first return.
            day_rows = day_rows[1:]
            if len(day_rows) < length:
                continue
            arrays = to_arrays(day_rows)
            rv = realized_volatility(arrays["log_return"], window=min(length, len(day_rows)))
            arrays["_rv"] = rv
            per_session.append((cycle_name, day.isoformat(), arrays))
            pooled_rv.append(rv)
            kept += 1
        if verbose:
            print(f"  {path.stem}: {len(rows)} rows, {kept} usable sessions")

    if not per_session:
        raise ValueError(
            f"no session produced at least {length} rows — lower `length`"
        )

    # A window inside one session has no trailing history of its own, so the
    # regime label comes from the PREVIOUS session's realized volatility. That
    # is genuinely known before the window opens — no lookahead — and it is also
    # the honest signal: "what kind of market have we been in lately".
    session_rv = {s: float(np.nanstd(a["log_return"]) * np.sqrt(MINUTES_PER_SESSION * SESSIONS_PER_YEAR))
                  for _, s, a in per_session}
    ordered = sorted(session_rv)
    prior_rv = {s: session_rv[ordered[i - 1]] if i > 0 else float("nan")
                for i, s in enumerate(ordered)}
    thresholds = regime_thresholds(np.array(list(session_rv.values())), quantiles)

    cols = {k: [] for k in ("log_return", "atm_iv", "slope", "curvature", "tau")}
    regimes, sessions, members = [], [], []

    for cycle_name, session, arrays in per_session:
        feature_only = {k: v for k, v in arrays.items() if k != "_rv"}
        n = feature_only["log_return"].size
        regime = label_regime(prior_rv[session], thresholds)
        for start in range(0, max(0, n - length + 1), stride):
            end = start + length
            for k in cols:
                cols[k].append(feature_only[k][start:end])
            regimes.append(regime)
            sessions.append(session)
            members.append(member_sessions is None or session in member_sessions)

    return WindowSet(
        log_return=np.stack(cols["log_return"]),
        atm_iv=np.stack(cols["atm_iv"]),
        slope=np.stack(cols["slope"]),
        curvature=np.stack(cols["curvature"]),
        tau=np.stack(cols["tau"]),
        regime=np.asarray(regimes, dtype=np.int8),
        session=np.asarray(sessions, dtype="<U16"),
        is_member=np.asarray(members, dtype=bool),
    )
