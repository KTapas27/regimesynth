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


def _split_at_gaps(day_rows: list, max_gap_minutes: Optional[float]) -> list:
    """Cut a session wherever consecutive kept minutes are too far apart.

    The return across a long gap — a circuit-breaker halt, or a stretch where no
    smile could be fitted — spans many minutes but would sit in the series as
    one. It is the overnight-gap problem inside a session, and it is handled the
    same way: the segment after the gap starts one row later, so the return
    measured across the gap is dropped rather than kept.
    """
    if max_gap_minutes is None or len(day_rows) < 2:
        return [day_rows]
    segments, current = [], [day_rows[0]]
    for prev, row in zip(day_rows, day_rows[1:]):
        gap = (row.ts - prev.ts).total_seconds() / 60.0
        if gap > max_gap_minutes:
            segments.append(current)
            current = []                  # `row` carries the gap return: dropped
            continue
        current.append(row)
    segments.append(current)
    return [seg for seg in segments if seg]


def sessions_from_rows(cycle_name: str, rows: list, length: int = DEFAULT_LENGTH,
                       max_gap_minutes: Optional[float] = None) -> list:
    """One cycle's feature rows -> [(cycle, session_iso, [segment arrays])].

    Each session's first return is the overnight move and is dropped. Only
    segments long enough to hold one window are kept; a session with none is
    left out entirely, exactly as in v1.
    """
    out = []
    for day, day_rows in iter_days(rows):
        day_rows = day_rows[1:]
        segments = [to_arrays(seg) for seg in _split_at_gaps(day_rows, max_gap_minutes)
                    if len(seg) >= length]
        if segments:
            out.append((cycle_name, day.isoformat(), segments))
    return out


def session_volatility(per_session: list) -> dict:
    """Annualised realized volatility of each session, over all its kept returns."""
    scale = np.sqrt(MINUTES_PER_SESSION * SESSIONS_PER_YEAR)
    out = {}
    for _, session, segments in per_session:
        ret = np.concatenate([seg["log_return"] for seg in segments])
        out[session] = float(np.nanstd(ret) * scale)
    return out


def prior_session_volatility(session_rv: dict) -> dict:
    """Each session mapped to the previous session's realized volatility.

    A window inside one session has no trailing history of its own, so the
    regime label comes from the previous session. That is genuinely known
    before the window opens — no lookahead — and it is the honest signal: "what
    kind of market have we been in lately". The first session has no
    predecessor and gets NaN, which labels as normal.
    """
    ordered = sorted(session_rv)
    return {s: session_rv[ordered[i - 1]] if i > 0 else float("nan")
            for i, s in enumerate(ordered)}


def assemble_windows(per_session: list, length: int, stride: int, prior_rv: dict,
                     thresholds: tuple, member_sessions: Optional[set] = None,
                     include: Optional[set] = None) -> WindowSet:
    """Slice sessions into windows and label each with a fixed regime rule.

    `include` restricts which sessions contribute (a split); `thresholds` is
    passed in rather than computed here, so a label means the same volatility
    level in every split that uses them.
    """
    cols = {k: [] for k in ("log_return", "atm_iv", "slope", "curvature", "tau")}
    regimes, sessions, members = [], [], []
    for _, session, segments in per_session:
        if include is not None and session not in include:
            continue
        regime = label_regime(prior_rv.get(session, float("nan")), thresholds)
        for seg in segments:
            n = seg["log_return"].size
            for begin in range(0, max(0, n - length + 1), stride):
                end = begin + length
                for k in cols:
                    cols[k].append(seg[k][begin:end])
                regimes.append(regime)
                sessions.append(session)
                members.append(member_sessions is None or session in member_sessions)
    if not regimes:
        raise ValueError("no windows in the requested sessions")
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


def build_split_windows(per_session: list, splits: dict, fit_on: str = "train",
                        length: int = DEFAULT_LENGTH, stride: int = 30,
                        quantiles: tuple = (0.33, 0.67),
                        member_sessions: Optional[set] = None) -> tuple:
    """Windows for several splits under ONE regime rule fitted on one of them.

    `splits` maps a split name to a set of session dates. Regime thresholds are
    the terciles of realized volatility across the `fit_on` split's sessions
    only, then applied unchanged everywhere. Each session's label still comes
    from the session before it in the full chronology, so the first evaluation
    session is labelled from the last session before it, not left unlabelled.

    Returns ({split: WindowSet}, info).
    """
    rv = session_volatility(per_session)
    prior = prior_session_volatility(rv)
    fit_sessions = splits[fit_on]
    thresholds = regime_thresholds(np.array([rv[s] for s in rv if s in fit_sessions]),
                                   quantiles)
    out = {}
    for name, include in splits.items():
        if not include:
            continue
        out[name] = assemble_windows(per_session, length, stride, prior, thresholds,
                                     member_sessions=member_sessions if name == fit_on else None,
                                     include=set(include))
    info = {"thresholds": list(thresholds), "fit_on": fit_on,
            "quantiles": list(quantiles),
            "sessions": {name: sorted(s for s in include if s in rv)
                         for name, include in splits.items()}}
    return out, info


def build_windows(cycle_files: Iterable, length: int = DEFAULT_LENGTH,
                  stride: int = 30, member_sessions: Optional[set] = None,
                  quantiles: tuple = (0.33, 0.67),
                  verbose: bool = False) -> WindowSet:
    """Build windows from cached cycles, with regime thresholds from these cycles.

    Windows live inside one session of one cycle — never across an expiry, never
    across an overnight gap (see the module docstring for why). Each session's
    first return is the overnight move and is dropped.

    `member_sessions` names the sessions (as ISO dates) that count as training
    members for the privacy attack; anything else is held out. A session is the
    privacy record, so it is wholly in or wholly out.

    This is the v1 entry point: thresholds are fitted on whatever is passed in.
    For splits that must share one regime rule, use `build_split_windows`.
    """
    per_session = load_cycle_sessions(cycle_files, length=length, verbose=verbose)
    if not per_session:
        raise ValueError(
            f"no session produced at least {length} rows — lower `length`"
        )
    rv = session_volatility(per_session)
    thresholds = regime_thresholds(np.array(list(rv.values())), quantiles)
    return assemble_windows(per_session, length, stride,
                            prior_session_volatility(rv), thresholds,
                            member_sessions=member_sessions)


def load_cycle_sessions(cycle_files: Iterable, length: int = DEFAULT_LENGTH,
                        max_gap_minutes: Optional[float] = None,
                        verbose: bool = False) -> list:
    """Featurise cached cycles into sessions. The slow step: IV inversion."""
    per_session: list = []
    for path in [Path(p) for p in cycle_files]:
        rows = extract_features(CachedFeed(path))
        cycle_name = path.stem.replace("BANKNIFTY_", "")
        got = sessions_from_rows(cycle_name, rows, length, max_gap_minutes)
        per_session.extend(got)
        if verbose:
            print(f"  {path.stem}: {len(rows)} rows, {len(got)} usable sessions", flush=True)
    return per_session
