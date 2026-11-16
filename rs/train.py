"""TCN-GAN: the generator, and the training loop that is allowed to see only
the training split.

Architecture is a temporal convolutional network on both sides, following the
published approach for financial sequence generation. One design choice is
load-bearing rather than conventional: **the receptive field must span the whole
window.** Real |returns| carry an integrated autocorrelation time of 162
minutes on the evaluation split, and reproducing that is the pre-registered
metric separating this model from the block bootstrap, which structurally cannot
reach it. A network that cannot see 162 minutes at once cannot reproduce 162
minutes of memory, so the dilation stack is sized to exceed the window and
`TrainConfig.receptive_field` reports what it actually achieves.

Everything the generator is allowed to know is enumerated in the config, because
leakage in a generative model is hard to see after the fact:

    generated channels  : log_return, d_log_atm_iv, slope, curvature
    conditioning        : regime (one-hot), tau schedule, starting log volatility
    never supplied      : future path information, evaluation-split statistics,
                          filter decisions, any statistic of the path being made

Time to expiry is conditioning rather than output for the same reason the
bootstrap takes a real tau schedule: the clock is not a random variable. The
starting volatility level is conditioning because the question this tool answers
is "what might happen from here", which presupposes a here.

Normalisation statistics come from the training split only. Computing them over
everything would leak the evaluation period's volatility level into the model.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from . import OUT_DIR
from .protocol import PROTOCOL_VERSION, protocol_hash

# Generated path channels, in order. Fixed: the exporter, the critic and the
# scorer all index by this.
CHANNELS = ("log_return", "d_log_iv", "slope", "curvature")
N_REGIMES = 3


@dataclass
class TrainConfig:
    """Every hyperparameter, in one object rather than scattered in notebook cells."""

    # Data
    window_length: int = 300
    batch_size: int = 64

    # Architecture. kernel 3 with dilations 1,2,4,...  gives a receptive field of
    # 1 + 2*(k-1)*(2^n_layers - 1); 8 layers reaches 1021, comfortably past 300.
    z_dim: int = 32
    hidden: int = 64
    n_layers: int = 8
    kernel_size: int = 3

    # Optimisation. WGAN-GP rather than a saturating loss: on a dataset this
    # small, mode collapse is the live risk and the critic's gradient stays
    # informative when the generator is poor.
    lr_g: float = 1e-4
    lr_d: float = 1e-4
    betas: tuple = (0.5, 0.9)
    n_critic: int = 5
    gp_weight: float = 10.0
    epochs: int = 50

    # Leverage penalty. Off by default: measured per path the effect is
    # unreliable, so it is an ablation arm rather than a default (see the
    # project doc's risks).
    leverage_weight: float = 0.0
    leverage_target: Optional[float] = None

    # Drift penalty (added 2026-11-16). Both trained models drift: the critic
    # judges minute-by-minute increments, and a mean of 0.002% a minute is
    # invisible there while it compounds to percent over a session. This term
    # penalises the mean generated window return in each condition cell
    # (regime x days-to-expiry band), relative to that regime's real spread, so
    # the target is zero mean, which is what real data shows in every cell
    # (out/drift_by_condition.json, training windows). Off by default so old
    # checkpoints reload unchanged. See `drift_penalty`.
    drift_weight: float = 0.0

    # Reproducibility
    seed: int = 7

    # Declared interface, for auditing rather than for the code to read.
    generated_channels: tuple = CHANNELS
    conditioning: tuple = ("regime_onehot", "tau", "log_iv0")
    never_supplied: tuple = ("future_path_information", "evaluation_split_statistics",
                             "filter_decisions", "statistics_of_the_path_being_generated")

    def receptive_field(self) -> int:
        return 1 + 2 * (self.kernel_size - 1) * (2 ** self.n_layers - 1)

    def spans_window(self) -> bool:
        return self.receptive_field() >= self.window_length

    def cond_channels(self) -> int:
        return N_REGIMES + 2          # regime one-hot + tau + log_iv0


def git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(Path(__file__).resolve().parent.parent),
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def experiment_metadata(config: TrainConfig, architecture: str = "tcn_gan",
                        extra: Optional[dict] = None) -> dict:
    """What every run records so a number can be traced back to its code."""
    meta = {
        "git_commit": git_commit(),
        "protocol_version": PROTOCOL_VERSION,
        "protocol_sha256": protocol_hash(),
        "architecture": architecture,
        "seed": config.seed,
        "config": asdict(config),
        "receptive_field": config.receptive_field(),
        "spans_window": config.spans_window(),
    }
    if extra:
        meta.update(extra)
    return meta


def seed_everything(seed: int) -> None:
    import torch
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# --------------------------------------------------------------------------- #
# Data preparation
# --------------------------------------------------------------------------- #

@dataclass
class Normalizer:
    """Per-channel centre and scale, fitted on the training split only."""
    centre: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, data: np.ndarray) -> "Normalizer":
        centre = np.median(data, axis=(0, 2))
        spread = np.percentile(np.abs(data - centre[None, :, None]), 95, axis=(0, 2))
        spread = np.where(spread > 0, spread, 1.0)
        return cls(centre=centre.astype(np.float32), scale=spread.astype(np.float32))

    def forward(self, data: np.ndarray) -> np.ndarray:
        return (data - self.centre[None, :, None]) / self.scale[None, :, None]

    def inverse(self, data: np.ndarray) -> np.ndarray:
        return data * self.scale[None, :, None] + self.centre[None, :, None]

    def to_dict(self) -> dict:
        return {"centre": self.centre.tolist(), "scale": self.scale.tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> "Normalizer":
        return cls(centre=np.asarray(d["centre"], dtype=np.float32),
                   scale=np.asarray(d["scale"], dtype=np.float32))


def windowset_to_tensors(ws) -> dict:
    """A WindowSet into the arrays the trainer consumes.

    Volatility becomes an increment channel plus a starting level, mirroring the
    block bootstrap exactly so the two are comparable at the representation
    level and not merely at the metric level.
    """
    iv = np.asarray(ws.atm_iv, dtype=np.float64)
    log_iv = np.log(np.maximum(iv, 1e-8))
    d_log_iv = np.diff(log_iv, axis=1)
    ret = np.asarray(ws.log_return, dtype=np.float64)[:, 1:]
    slope = np.asarray(ws.slope, dtype=np.float64)[:, 1:]
    curv = np.asarray(ws.curvature, dtype=np.float64)[:, 1:]
    paths = np.stack([ret, d_log_iv, slope, curv], axis=1).astype(np.float32)

    tau = np.asarray(ws.tau, dtype=np.float64)[:, 1:].astype(np.float32)
    regime = np.asarray(ws.regime, dtype=np.int64)
    log_iv0 = log_iv[:, 0].astype(np.float32)

    good = np.all(np.isfinite(paths), axis=(1, 2)) & np.all(np.isfinite(tau), axis=1)
    return {"paths": paths[good], "tau": tau[good], "regime": regime[good],
            "log_iv0": log_iv0[good]}


def build_conditioning(tau: np.ndarray, regime: np.ndarray, log_iv0: np.ndarray,
                       tau_scale: float, iv0_centre: float) -> np.ndarray:
    """(B, cond_channels, T): regime one-hot, tau, starting log volatility."""
    b, t = tau.shape
    onehot = np.zeros((b, N_REGIMES, t), dtype=np.float32)
    onehot[np.arange(b), np.clip(regime, 0, N_REGIMES - 1), :] = 1.0
    tau_c = (tau / tau_scale).astype(np.float32)[:, None, :]
    iv0_c = np.repeat((log_iv0 - iv0_centre).astype(np.float32)[:, None, None], t, axis=2)
    return np.concatenate([onehot, tau_c, iv0_c], axis=1)


# --------------------------------------------------------------------------- #
# Networks
# --------------------------------------------------------------------------- #

def _build_modules():
    """Networks are defined inside a function so importing this module never
    requires torch — the data preparation and metadata helpers above are used by
    CPU-only code paths and by tests that do not train."""
    import torch
    import torch.nn as nn

    class TCNBlock(nn.Module):
        def __init__(self, channels: int, dilation: int, kernel_size: int):
            super().__init__()
            pad = dilation * (kernel_size - 1) // 2
            self.conv1 = nn.Conv1d(channels, channels, kernel_size,
                                   padding=pad, dilation=dilation)
            self.conv2 = nn.Conv1d(channels, channels, kernel_size,
                                   padding=pad, dilation=dilation)
            self.act = nn.LeakyReLU(0.2)
            self.norm = nn.GroupNorm(1, channels)

        def forward(self, x):
            h = self.act(self.conv1(x))
            h = self.conv2(h)
            if h.shape[-1] != x.shape[-1]:          # even kernel/dilation parity
                h = h[..., :x.shape[-1]]
            return self.act(self.norm(x + h))

    class Generator(nn.Module):
        """Noise plus conditioning to a path. Non-causal: the whole window is
        produced at once, so a step may depend on both directions, which widens
        the effective receptive field for long-memory structure."""

        def __init__(self, cfg: TrainConfig):
            super().__init__()
            self.cfg = cfg
            self.inp = nn.Conv1d(cfg.z_dim + cfg.cond_channels(), cfg.hidden, 1)
            self.blocks = nn.ModuleList([
                TCNBlock(cfg.hidden, 2 ** i, cfg.kernel_size) for i in range(cfg.n_layers)
            ])
            self.out = nn.Conv1d(cfg.hidden, len(CHANNELS), 1)

        def forward(self, z, cond):
            h = self.inp(torch.cat([z, cond], dim=1))
            for block in self.blocks:
                h = block(h)
            # Linear output, deliberately unbounded.
            #
            # The first version was `3.0 * tanh(...)`, added as a safety rail so
            # the generator could not wander into values the filter would
            # reject. Measured, it was the cause of the worst failure in the
            # first run: normalisation divides by the 95th percentile, so a
            # hard cap at 3 clipped every tail the evaluation exists to
            # measure. Excess kurtosis came out at 0.34 against a real 4.40 —
            # the model was not failing to learn fat tails, it was forbidden
            # from expressing them. The filter is the right place to catch
            # implausible output, and it measures that catch; the architecture
            # should not pre-empt it.
            return self.out(h)

    class Critic(nn.Module):
        """Statistics pooling, not mean pooling.

        The first version ended in `h.mean(dim=2)`, and that single line
        explains the other failure in the first run: autocorrelation of
        |returns| came out at 0.022 against a real 0.193, i.e. no volatility
        clustering at all. A critic that averages its features over time cannot
        distinguish a path whose volatility is bunched from one whose identical
        volatility is spread evenly — the time-average is the same either way.
        With no critic signal to separate them, the generator had no reason to
        cluster anything.

        Pooling the standard deviation alongside the mean restores exactly that
        distinction: dispersion over time is what clustering *is*. Min and max
        are carried too, so the extremes a tail-bearing path produces survive
        pooling instead of being averaged away.
        """

        def __init__(self, cfg: TrainConfig):
            super().__init__()
            self.inp = nn.Conv1d(len(CHANNELS) + cfg.cond_channels(), cfg.hidden, 1)
            self.blocks = nn.ModuleList([
                TCNBlock(cfg.hidden, 2 ** i, cfg.kernel_size) for i in range(cfg.n_layers)
            ])
            self.head = nn.Linear(cfg.hidden * 4, 1)

        def forward(self, x, cond):
            h = self.inp(torch.cat([x, cond], dim=1))
            for block in self.blocks:
                h = block(h)
            pooled = torch.cat([h.mean(dim=2), h.std(dim=2),
                                h.amin(dim=2), h.amax(dim=2)], dim=1)
            # self.head(pooled), written out. On Apple's GPU backend (torch 2.8,
            # `--device mps`) a Linear with ONE output returns a wrong input
            # gradient, about a quarter of the true size; forward values are
            # right, so nothing looks broken. The gradient penalty is built from
            # exactly that input gradient, so the critic trained on a wrong
            # penalty. The weighted sum is the same arithmetic without the
            # one-column matrix product, and the layer's parameters, and so
            # every checkpoint, are unchanged. Found 2026-11-16 benchmarking
            # mps against cpu.
            return (pooled * self.head.weight).sum(dim=1) + self.head.bias

    return Generator, Critic


def gradient_penalty(critic, real, fake, cond):
    import torch
    b = real.shape[0]
    eps = torch.rand(b, 1, 1, device=real.device)
    mixed = (eps * real + (1 - eps) * fake).requires_grad_(True)
    score = critic(mixed, cond)
    grad = torch.autograd.grad(score.sum(), mixed, create_graph=True)[0]
    return ((grad.flatten(1).norm(2, dim=1) - 1) ** 2).mean()


# Days-to-expiry band edges for the drift penalty's condition cells: expiry
# day, 1-4 days, 4-12, 12+. The bands drift_by_condition.py reports.
DRIFT_DTE_EDGES = (1.0, 4.0, 12.0)


def condition_cells(tau: np.ndarray, regime: np.ndarray) -> np.ndarray:
    """Regime x days-to-expiry band per path, from its first tau value (years)."""
    dte = np.asarray(tau, dtype=np.float64)[:, 0] * 365.0
    band = np.searchsorted(np.asarray(DRIFT_DTE_EDGES), dte, side="right")
    return (np.asarray(regime, dtype=np.int64) * (len(DRIFT_DTE_EDGES) + 1) + band).astype(np.int64)


def drift_penalty(path_return, cell, scale):
    """How far the generated mean path return sits from zero, cell by cell.

    `path_return` (B,) is each generated path's cumulative log return in real
    units, `cell` (B,) its condition cell, `scale` (B,) the real spread of a
    path of that regime and length. With z = path_return / scale, the value is
    the average of z_i * z_j over pairs of DIFFERENT paths in the same cell.

    Its expectation is a weighted average over cells of (cell mean / spread)^2,
    zero exactly when every cell averages zero. Squaring a batch mean instead
    would also count the variance of that mean, and the generator could lower
    it by making paths less variable, i.e. by losing the volatility the
    protocol scores. Pairing different paths removes that route: a path's own
    noise never multiplies itself, so only moving the mean lowers the penalty.
    A single batch can come out negative; the expectation cannot.
    """
    import torch
    z = path_return / scale
    same = (cell[:, None] == cell[None, :]) & ~torch.eye(cell.shape[0], dtype=torch.bool,
                                                          device=cell.device)
    same = same.to(z.dtype)
    return (z[:, None] * z[None, :] * same).sum() / same.sum().clamp(min=1.0)


def leverage_penalty(fake):
    """Squared distance between the batch's return/volatility correlation and
    the measured real one. Kept as an ablation arm, not a default."""
    import torch
    ret = fake[:, 0, :]
    d_iv = fake[:, 1, :]
    rc = ret - ret.mean(dim=1, keepdim=True)
    vc = d_iv - d_iv.mean(dim=1, keepdim=True)
    denom = rc.norm(dim=1) * vc.norm(dim=1) + 1e-8
    return ((rc * vc).sum(dim=1) / denom).mean()


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #

@dataclass
class TrainResult:
    history: list = field(default_factory=list)
    metadata: dict = field(default_factory=dict)
    checkpoint: Optional[Path] = None


def train(ws, config: Optional[TrainConfig] = None,
          out_dir: Optional[Path] = None, device: str = "cpu",
          log_every: int = 10, max_batches: Optional[int] = None,
          drift_conditions: Optional[dict] = None) -> TrainResult:
    """Train on a WindowSet built from the training split only.

    `max_batches` caps batches per epoch, for smoke tests and dry runs.

    `drift_conditions` (tau (M, T'), regime (M,), log_iv0 (M,)) are extra
    conditions on which ONLY the drift penalty acts, each update drawing a batch
    of them: the conditions the scenario API is asked for but training data
    barely covers (expiry day: 2 of 1,450 BankNifty training windows, none of
    the 2020 ones). The critic never sees these paths, since there is no real
    path to compare against; the penalty's target, a zero mean, needs none.
    """
    import torch

    cfg = config or TrainConfig()
    if not cfg.spans_window():
        raise ValueError(
            f"receptive field {cfg.receptive_field()} does not span the "
            f"{cfg.window_length}-step window; long-memory structure is "
            "unreachable by construction")
    seed_everything(cfg.seed)
    out_dir = Path(out_dir or OUT_DIR / "runs")
    out_dir.mkdir(parents=True, exist_ok=True)

    data = windowset_to_tensors(ws)
    if data["paths"].shape[0] < 2:
        raise ValueError("not enough usable windows to train on")
    norm = Normalizer.fit(data["paths"])
    paths = norm.forward(data["paths"]).astype(np.float32)
    tau_scale = float(np.percentile(data["tau"], 95)) or 1.0
    iv0_centre = float(np.median(data["log_iv0"]))
    cond = build_conditioning(data["tau"], data["regime"], data["log_iv0"],
                              tau_scale, iv0_centre)

    # Drift penalty scale: the real spread of a window's return, per regime, from
    # training windows only, spread per minute so paths of another length scale
    # by sqrt(length).
    t_steps = data["paths"].shape[2]
    real_sum = data["paths"][:, 0, :].astype(np.float64).sum(axis=1)
    regime_sd = np.array([float(real_sum[data["regime"] == k].std())
                          if (data["regime"] == k).sum() >= 2 else float(real_sum.std())
                          for k in range(N_REGIMES)])
    minute_sd = regime_sd / np.sqrt(t_steps)
    cell_t = torch.from_numpy(condition_cells(data["tau"], data["regime"]))
    scale_t = torch.from_numpy((minute_sd[data["regime"]] * np.sqrt(t_steps)).astype(np.float32))
    ret_scale = float(norm.scale[0])
    ret_centre = float(norm.centre[0])
    pool = None
    if cfg.drift_weight and drift_conditions is not None:
        tau_x = np.asarray(drift_conditions["tau"], dtype=np.float32)
        reg_x = np.asarray(drift_conditions["regime"], dtype=np.int64)
        iv_x = np.asarray(drift_conditions["log_iv0"], dtype=np.float32)
        pool = {"cond": torch.from_numpy(build_conditioning(tau_x, reg_x, iv_x, tau_scale, iv0_centre)),
                "cell": torch.from_numpy(condition_cells(tau_x, reg_x)),
                "scale": torch.from_numpy((minute_sd[reg_x] * np.sqrt(tau_x.shape[1])).astype(np.float32))}

    Generator, Critic = _build_modules()
    gen, critic = Generator(cfg).to(device), Critic(cfg).to(device)
    opt_g = torch.optim.Adam(gen.parameters(), lr=cfg.lr_g, betas=cfg.betas)
    opt_d = torch.optim.Adam(critic.parameters(), lr=cfg.lr_d, betas=cfg.betas)

    paths_t = torch.from_numpy(paths)
    cond_t = torch.from_numpy(cond)
    n, t = paths_t.shape[0], paths_t.shape[2]
    history = []

    for epoch in range(cfg.epochs):
        order = torch.randperm(n)
        d_losses, g_losses, drift_terms = [], [], []
        n_batches = max(1, n // cfg.batch_size)
        if max_batches:
            n_batches = min(n_batches, max_batches)
        for b in range(n_batches):
            idx = order[b * cfg.batch_size:(b + 1) * cfg.batch_size]
            if idx.numel() < 2:
                continue
            real = paths_t[idx].to(device)
            c = cond_t[idx].to(device)

            for _ in range(cfg.n_critic):
                z = torch.randn(real.shape[0], cfg.z_dim, t, device=device)
                with torch.no_grad():
                    fake = gen(z, c)
                loss_d = (critic(fake, c).mean() - critic(real, c).mean()
                          + cfg.gp_weight * gradient_penalty(critic, real, fake, c))
                opt_d.zero_grad(set_to_none=True)
                loss_d.backward()
                opt_d.step()
            d_losses.append(float(loss_d.detach()))

            z = torch.randn(real.shape[0], cfg.z_dim, t, device=device)
            fake = gen(z, c)
            loss_adv = -critic(fake, c).mean()
            loss_g = loss_adv
            if cfg.leverage_weight and cfg.leverage_target is not None:
                corr = leverage_penalty(fake)
                loss_g = loss_g + cfg.leverage_weight * (corr - cfg.leverage_target) ** 2
            if cfg.drift_weight:
                ret = fake[:, 0, :] * ret_scale + ret_centre
                drift = drift_penalty(ret.sum(dim=1), cell_t[idx].to(device), scale_t[idx].to(device))
                if pool is not None:
                    pick = torch.randint(pool["cond"].shape[0], (cfg.batch_size,))
                    cx = pool["cond"][pick].to(device)
                    zx = torch.randn(cx.shape[0], cfg.z_dim, cx.shape[2], device=device)
                    rx = gen(zx, cx)[:, 0, :] * ret_scale + ret_centre
                    drift = drift + drift_penalty(rx.sum(dim=1), pool["cell"][pick].to(device),
                                                  pool["scale"][pick].to(device))
                loss_g = loss_g + cfg.drift_weight * drift
                drift_terms.append(float(drift.detach()))
            opt_g.zero_grad(set_to_none=True)
            loss_g.backward()
            opt_g.step()
            # The adversarial part only, so logs stay comparable with runs
            # trained without a penalty.
            g_losses.append(float(loss_adv.detach()))

        record = {"epoch": epoch, "loss_d": float(np.mean(d_losses)) if d_losses else float("nan"),
                  "loss_g": float(np.mean(g_losses)) if g_losses else float("nan")}
        if drift_terms:
            record["drift"] = float(np.mean(drift_terms))
        history.append(record)
        if log_every and epoch % log_every == 0:
            print(f"epoch {epoch:4d}  loss_d {record['loss_d']:+.4f}  "
                  f"loss_g {record['loss_g']:+.4f}"
                  + (f"  drift {record['drift']:+.4f}" if drift_terms else ""), flush=True)

    meta = experiment_metadata(cfg, extra={
        "n_train_windows": int(n), "window_steps": int(t),
        "tau_scale": tau_scale, "iv0_centre": iv0_centre,
        "normalizer": norm.to_dict(),
        "device": str(device),
        "drift_penalty": ({"weight": cfg.drift_weight, "target": "zero mean path return per cell",
                           "dte_edges": list(DRIFT_DTE_EDGES), "regime_window_sd": regime_sd.tolist(),
                           "extra_conditions": int(pool["cond"].shape[0]) if pool is not None else 0}
                          if cfg.drift_weight else None),
    })
    ckpt = out_dir / f"tcn_gan_seed{cfg.seed}.pt"
    torch.save({"generator": gen.state_dict(), "critic": critic.state_dict(),
                "config": asdict(cfg), "metadata": meta, "history": history}, ckpt)
    (out_dir / f"tcn_gan_seed{cfg.seed}_meta.json").write_text(
        json.dumps({**meta, "history": history}, indent=2, default=float))
    return TrainResult(history=history, metadata=meta, checkpoint=ckpt)


def load_generator(checkpoint: Path, device: str = "cpu"):
    """Rebuild a generator from a checkpoint. Returns (generator, config, metadata)."""
    import torch
    blob = torch.load(Path(checkpoint), map_location=device, weights_only=False)
    cfg = TrainConfig(**blob["config"])
    Generator, _ = _build_modules()
    gen = Generator(cfg).to(device)
    gen.load_state_dict(blob["generator"])
    gen.eval()
    return gen, cfg, blob["metadata"]


def generate(checkpoint: Path, n_paths: int, tau: np.ndarray, regime: np.ndarray,
             log_iv0: np.ndarray, device: str = "cpu",
             seed: Optional[int] = None) -> dict:
    """Produce raw paths. No filtering happens here, by design.

    Raw output is what the protocol scores first. Filtering before measurement
    would credit the filter's work to the generator.
    """
    import torch
    gen, cfg, meta = load_generator(checkpoint, device)
    norm = Normalizer.from_dict(meta["normalizer"])
    if seed is not None:
        seed_everything(seed)
    tau = np.asarray(tau, dtype=np.float32)[:n_paths]
    regime = np.asarray(regime, dtype=np.int64)[:n_paths]
    log_iv0 = np.asarray(log_iv0, dtype=np.float32)[:n_paths]
    cond = build_conditioning(tau, regime, log_iv0,
                              meta["tau_scale"], meta["iv0_centre"])
    with torch.no_grad():
        z = torch.randn(cond.shape[0], cfg.z_dim, cond.shape[2])
        raw = gen(z, torch.from_numpy(cond)).cpu().numpy()
    channels = norm.inverse(raw.astype(np.float64))

    # Increments back to levels, exactly inverting windowset_to_tensors.
    d_log_iv = channels[:, 1, :]
    log_iv = np.concatenate([log_iv0[:, None], log_iv0[:, None] + np.cumsum(d_log_iv, axis=1)],
                            axis=1)
    zeros = np.zeros((channels.shape[0], 1))
    return {
        "log_return": np.concatenate([zeros, channels[:, 0, :]], axis=1),
        "atm_iv": np.exp(log_iv),
        "slope": np.concatenate([channels[:, 2, :1], channels[:, 2, :]], axis=1),
        "curvature": np.concatenate([channels[:, 3, :1], channels[:, 3, :]], axis=1),
        "tau": np.concatenate([tau[:, :1], tau], axis=1).astype(np.float64),
        "regime": regime,
        "metadata": meta,
    }


def export_paths(generated: dict, path: Path) -> Path:
    """Write raw generated paths plus their provenance."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = generated.get("metadata", {})
    np.savez_compressed(
        path,
        log_return=generated["log_return"], atm_iv=generated["atm_iv"],
        slope=generated["slope"], curvature=generated["curvature"],
        tau=generated["tau"], regime=generated["regime"],
        metadata=json.dumps(meta, default=float),
    )
    return path


def load_paths(path: Path) -> tuple:
    """Read an export back as (list of path dicts, metadata)."""
    blob = np.load(Path(path), allow_pickle=False)
    meta = json.loads(str(blob["metadata"])) if "metadata" in blob else {}
    out = []
    for i in range(blob["log_return"].shape[0]):
        out.append({k: blob[k][i] for k in
                    ("log_return", "atm_iv", "slope", "curvature", "tau")})
    return out, meta
