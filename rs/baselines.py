"""Two non-neural references the generator has to justify itself against.

Both emit paths in exactly the shape `features.to_arrays` produces, so the
filter, the stylized facts, the leverage cohort and the effective-sample-size
machinery all apply unchanged. That is deliberate: comparing a generator against
a baseline evaluated differently proves nothing.

**Block bootstrap** resamples contiguous stretches of real data. It is the
harder of the two and the one that matters, because it answers the sharpest
objection available — why not just resample history? It reproduces volatility
clustering, fat tails and the leverage effect by construction, since it is made
of real market minutes. What it cannot do is produce a combination of
behaviours that never occurred, which is precisely what the generator is for. If
the bootstrap matches the generator on every metric, the deep model has not
earned its place, and that is a result rather than a failure.

**GARCH** is the classical conditional-volatility reference. On its own it is not
comparable to a joint generator: it models the variance of a return series and
nothing else, so holding it up against a model that emits returns, volatility
level and smile shape would be comparing different objects. It is therefore
wrapped into a composite classical simulator — GJR-GARCH for the return and
variance dynamics, a fitted map from realized volatility to ATM implied
volatility, and paired draws from the real joint distribution of smile shape.
Stated plainly so nobody mistakes it for GARCH alone.

Neither baseline is handicapped. A reference that is easy to beat is worth
nothing, and a professor can spot one immediately.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

CHANNELS = ("log_return", "atm_iv", "slope", "curvature")


def _as_paths(obj) -> list:
    """Accept a WindowSet or a list of path dicts."""
    if hasattr(obj, "as_paths"):
        return obj.as_paths()
    return list(obj)


def _regime_mask(obj, regime: Optional[int]) -> Optional[np.ndarray]:
    if regime is None or not hasattr(obj, "regime"):
        return None
    return np.asarray(obj.regime) == regime


@dataclass
class BlockBootstrap:
    """Resample real paths in contiguous blocks, jointly across channels.

    Two design points, both of which matter more than they look:

    **Blocks are drawn jointly.** One set of block positions indexes every
    channel at once, so a resampled block carries the return, the volatility
    move, and the smile move that actually occurred together in that minute.
    Drawing each channel's blocks independently was the first implementation,
    and it measured as a near-perfect reproduction of marginals and clustering
    alongside a leverage correlation of exactly zero — the cross-channel
    relationship had been severed. A baseline crippled that way is worse than no
    baseline, because beating it proves nothing.

    **Increments, not levels.** Volatility, skew and curvature are resampled as
    changes and integrated from a real starting value, which keeps them
    continuous. Splicing level blocks together would leave a discontinuity at
    every join, and the filter would rightly reject the result.

    The time-to-expiry schedule is taken whole from a real window. The clock is
    not a random variable.
    """

    block: int = 60
    seed: Optional[int] = 7

    # Fitted state: one increment matrix per source path, columns aligned as
    # (log_return, d log atm_iv, d slope, d curvature).
    matrices: list = field(default_factory=list, repr=False)
    starts: list = field(default_factory=list, repr=False)
    taus: list = field(default_factory=list, repr=False)
    _fitted: bool = False

    def fit(self, source, regime: Optional[int] = None) -> "BlockBootstrap":
        paths = _as_paths(source)
        mask = _regime_mask(source, regime)
        if mask is not None:
            paths = [p for p, keep in zip(paths, mask) if keep]
        if not paths:
            raise ValueError("no source paths to bootstrap from")

        self.matrices, self.starts, self.taus = [], [], []
        for p in paths:
            ret = np.asarray(p["log_return"], dtype=float)
            iv = np.asarray(p["atm_iv"], dtype=float)
            slope = np.asarray(p["slope"], dtype=float)
            curv = np.asarray(p["curvature"], dtype=float)
            n = min(ret.size, iv.size, slope.size, curv.size)
            if n < 3:
                continue
            log_iv = np.log(np.maximum(iv[:n], 1e-8))
            matrix = np.column_stack([
                ret[1:n],                     # the return realised over that step
                np.diff(log_iv),              # the volatility move beside it
                np.diff(slope[:n]),
                np.diff(curv[:n]),
            ])
            good = np.all(np.isfinite(matrix), axis=1)
            matrix = matrix[good]
            if matrix.shape[0] < 3:
                continue
            self.matrices.append(matrix)
            self.starts.append((float(log_iv[0]), float(slope[0]), float(curv[0])))
            self.taus.append(np.asarray(p["tau"], dtype=float))

        if not self.matrices:
            raise ValueError("no usable source paths")
        self._fitted = True
        return self

    def _joint_blocks(self, length: int, rng) -> np.ndarray:
        """Rows resampled in blocks, never spanning two source paths."""
        n_blocks = int(np.ceil(length / self.block))
        chunks = []
        for _ in range(n_blocks):
            matrix = self.matrices[int(rng.integers(0, len(self.matrices)))]
            rows = matrix.shape[0]
            if rows <= self.block:
                chunks.append(matrix)
            else:
                s = int(rng.integers(0, rows - self.block))
                chunks.append(matrix[s:s + self.block])
        return np.vstack(chunks)[:length]

    def sample(self, n_paths: int = 100, length: int = 300,
               seed: Optional[int] = None) -> list:
        if not self._fitted:
            raise RuntimeError("call fit() first")
        rng = np.random.default_rng(self.seed if seed is None else seed)
        out = []
        for _ in range(n_paths):
            rows = self._joint_blocks(length - 1, rng)
            if rows.shape[0] < length - 1:
                rows = np.resize(rows, (length - 1, 4))
            log_iv0, slope0, curv0 = self.starts[int(rng.integers(0, len(self.starts)))]
            # The first minute carries no measured return, exactly as in the
            # real feature rows, where log_return is 0.0 for the opening bar.
            ret = np.concatenate([[0.0], rows[:, 0]])
            iv = np.exp(np.concatenate([[log_iv0], log_iv0 + np.cumsum(rows[:, 1])]))
            slope = np.concatenate([[slope0], slope0 + np.cumsum(rows[:, 2])])
            curv = np.concatenate([[curv0], curv0 + np.cumsum(rows[:, 3])])
            tau = self.taus[int(rng.integers(0, len(self.taus)))][:length].copy()
            if tau.size < length:
                tau = np.resize(tau, length)
            out.append({"log_return": ret, "atm_iv": iv, "slope": slope,
                        "curvature": curv, "tau": tau})
        return out

    def sample_conditioned(self, conditions: list, seed: Optional[int] = None) -> list:
        """One path per condition, in order (protocol v2).

        Each condition supplies what the generator is given and nothing more: a
        tau schedule and a starting log volatility. The regime enters by fitting
        a separate bootstrap per regime. The smile's starting shape is drawn from
        a training window, as in `sample`, because the generator is not told it.
        """
        if not self._fitted:
            raise RuntimeError("call fit() first")
        rng = np.random.default_rng(self.seed if seed is None else seed)
        out = []
        for cond in conditions:
            tau = np.asarray(cond["tau"], dtype=float)
            length = tau.size
            rows = self._joint_blocks(length - 1, rng)
            if rows.shape[0] < length - 1:
                rows = np.resize(rows, (length - 1, 4))
            rows = rows[:length - 1]
            _, slope0, curv0 = self.starts[int(rng.integers(0, len(self.starts)))]
            log_iv0 = float(cond["log_iv0"])
            out.append({
                "log_return": np.concatenate([[0.0], rows[:, 0]]),
                "atm_iv": np.exp(np.concatenate([[log_iv0], log_iv0 + np.cumsum(rows[:, 1])])),
                "slope": np.concatenate([[slope0], slope0 + np.cumsum(rows[:, 2])]),
                "curvature": np.concatenate([[curv0], curv0 + np.cumsum(rows[:, 3])]),
                "tau": tau.copy(),
            })
        return out


@dataclass
class GarchComposite:
    """GJR-GARCH returns, plus the bridges needed to make it comparable.

    Three pieces, each named so the comparison stays honest:

    1. **GJR-GARCH(1,1,1) with Student-t innovations** on real returns. This
       supplies volatility clustering, fat tails and the asymmetric response of
       variance to negative returns — the leverage effect, by construction.
    2. **A fitted map from realized volatility to ATM implied volatility**,
       because GARCH produces a conditional variance and the evaluation needs an
       implied-volatility level. Least squares on real data, reported with its
       R-squared so the bridge's quality is visible.
    3. **Paired draws of (slope, curvature)** from the real joint distribution.
       Drawing them jointly preserves their correlation; drawing them
       independently would invent a smile shape that never occurred.

    Piece 1 is the classical model. Pieces 2 and 3 exist so that the baseline
    emits the same object the generator does. They are not claimed as modelling
    contributions, and the generator is not credited for beating them.
    """

    scale: float = 100.0          # arch prefers returns in percent
    max_obs: int = 50_000         # fitting on every minute is slow and adds little
    seed: Optional[int] = 7

    result: object = field(default=None, repr=False)
    iv_map: tuple = field(default=(0.0, 1.0, float("nan")), repr=False)   # (intercept, slope, r2)
    shape_pairs: np.ndarray = field(default=None, repr=False)
    taus: list = field(default_factory=list, repr=False)

    def fit(self, source, regime: Optional[int] = None) -> "GarchComposite":
        from arch import arch_model               # imported here: optional dependency

        paths = _as_paths(source)
        mask = _regime_mask(source, regime)
        if mask is not None:
            paths = [p for p, keep in zip(paths, mask) if keep]
        if not paths:
            raise ValueError("no source paths to fit")

        ret = np.concatenate([np.asarray(p["log_return"], dtype=float) for p in paths])
        ret = ret[np.isfinite(ret)]
        if ret.size > self.max_obs:
            ret = ret[-self.max_obs:]
        model = arch_model(ret * self.scale, p=1, o=1, q=1, vol="GARCH", dist="t",
                           mean="Zero", rescale=False)
        self.result = model.fit(disp="off", show_warning=False)

        # Bridge 2: realized volatility (per path) -> median ATM implied vol.
        rv, iv = [], []
        for p in paths:
            r = np.asarray(p["log_return"], dtype=float)
            v = np.asarray(p["atm_iv"], dtype=float)
            if r.size < 10 or v.size < 10:
                continue
            rv.append(float(np.std(r) * np.sqrt(375 * 250)))
            iv.append(float(np.median(v)))
        if len(rv) >= 3:
            x = np.asarray(rv); y = np.asarray(iv)
            beta, alpha = np.polyfit(x, y, 1)
            pred = alpha + beta * x
            ss_res = float(np.sum((y - pred) ** 2))
            ss_tot = float(np.sum((y - y.mean()) ** 2))
            r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
            self.iv_map = (float(alpha), float(beta), float(r2))
        else:
            self.iv_map = (float(np.median(iv)) if iv else 0.15, 0.0, float("nan"))

        # Bridge 3: the real joint distribution of smile shape.
        pairs = []
        for p in paths:
            s = np.asarray(p["slope"], dtype=float)
            c = np.asarray(p["curvature"], dtype=float)
            n = min(s.size, c.size)
            if n:
                pairs.append(np.column_stack([s[:n], c[:n]]))
        self.shape_pairs = np.vstack(pairs) if pairs else np.zeros((1, 2))
        self.taus = [np.asarray(p["tau"], dtype=float) for p in paths]
        return self

    def _draw_innovations_from(self, rng) -> None:
        """Route the model's shocks through `rng`.

        arch's simulate() draws from its distribution's own generator, which
        fit() leaves unseeded, so until 2026-11-24 every run gave different
        GARCH paths whatever `seed` said: BankNifty evaluation excess kurtosis
        came out 18.7 in one run and 106 in the next. A fresh Student-t sharing
        `rng` keeps the fitted parameters (nu included) and makes a seed
        reproduce.
        """
        from arch.univariate import StudentsT
        self.result.model.distribution = StudentsT(seed=rng)

    def sample(self, n_paths: int = 100, length: int = 300,
               seed: Optional[int] = None) -> list:
        if self.result is None:
            raise RuntimeError("call fit() first")
        rng = np.random.default_rng(self.seed if seed is None else seed)
        self._draw_innovations_from(rng)
        alpha, beta, _ = self.iv_map
        out = []
        for i in range(n_paths):
            sim = self.result.model.simulate(self.result.params, length)
            ret = np.asarray(sim["data"], dtype=float) / self.scale
            sigma = np.asarray(sim["volatility"], dtype=float) / self.scale
            # Conditional volatility -> annualized -> implied volatility level.
            annualized = sigma * np.sqrt(375 * 250)
            iv = np.maximum(alpha + beta * annualized, 1e-3)
            idx = rng.integers(0, self.shape_pairs.shape[0])
            slope, curv = self.shape_pairs[idx]
            tau = self.taus[int(rng.integers(0, len(self.taus)))][:length].copy()
            if tau.size < length:
                tau = np.resize(tau, length)
            out.append({
                "log_return": ret,
                "atm_iv": iv,
                "slope": np.full(length, float(slope)),
                "curvature": np.full(length, float(curv)),
                "tau": tau,
            })
        return out

    def sample_conditioned(self, conditions: list, seed: Optional[int] = None) -> list:
        """One path per condition, in order (protocol v2).

        The starting volatility is honoured twice over. The variance recursion
        starts, with no burn-in, at the realized level the condition implies
        (inverting the fitted realized-to-implied map; if that map is unusable
        it starts at the model's long-run level instead). And the implied-vol
        path is anchored so its first value is exactly the condition's, moving
        thereafter by the map's slope times the model's own volatility changes
        — so every candidate starts at the same "here". Regime enters by
        fitting a separate model per regime.
        """
        if self.result is None:
            raise RuntimeError("call fit() first")
        rng = np.random.default_rng(self.seed if seed is None else seed)
        self._draw_innovations_from(rng)
        alpha, beta, _ = self.iv_map
        per_year = np.sqrt(375 * 250)
        out = []
        for cond in conditions:
            tau = np.asarray(cond["tau"], dtype=float)
            length = tau.size
            iv0 = float(np.exp(cond["log_iv0"]))
            annualized0 = (iv0 - alpha) / beta if beta > 0 else float("nan")
            if np.isfinite(annualized0) and annualized0 > 0:
                sigma0 = annualized0 / per_year * self.scale
                sim = self.result.model.simulate(self.result.params, length, burn=0,
                                                 initial_value_vol=sigma0 ** 2)
            else:                                  # map unusable: long-run start
                sim = self.result.model.simulate(self.result.params, length)
            ret = np.asarray(sim["data"], dtype=float) / self.scale
            annual = np.asarray(sim["volatility"], dtype=float) / self.scale * per_year
            iv = np.maximum(iv0 + beta * (annual - annual[0]), 1e-3)
            slope, curv = self.shape_pairs[rng.integers(0, self.shape_pairs.shape[0])]
            ret = ret.copy()
            ret[0] = 0.0                           # the opening bar carries no return
            out.append({
                "log_return": ret, "atm_iv": iv,
                "slope": np.full(length, float(slope)),
                "curvature": np.full(length, float(curv)),
                "tau": tau.copy(),
            })
        return out

    def summary(self) -> dict:
        if self.result is None:
            return {}
        alpha, beta, r2 = self.iv_map
        return {
            "params": {k: float(v) for k, v in self.result.params.items()},
            "loglikelihood": float(self.result.loglikelihood),
            "iv_map_intercept": alpha,
            "iv_map_slope": beta,
            "iv_map_r2": r2,
            "shape_pairs": int(self.shape_pairs.shape[0]),
        }
