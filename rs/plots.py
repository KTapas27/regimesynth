"""Figures for the demo and the presentation.

The deliverable is a demo and a presentation, which makes legibility a scoring
criterion rather than a nicety — an audience that cannot read the result cannot
be persuaded by it. Three rules are applied throughout:

* **One axis per panel.** Kurtosis is 4.4, long memory is 162. Putting them on
  one scale would be the commonest chart mistake there is, so metrics on
  different scales get small multiples, never a shared axis.
* **Identity is never colour alone.** Every series carries a direct label as
  well as its hue, which is also what the palette's contrast check requires of
  the lighter slots.
* **Figures replay saved artifacts.** Nothing here trains, fits or samples; it
  reads what a run already wrote. A figure that recomputes its own data is a
  figure that can disagree with the number in the table beside it.

Palette is the validated categorical default — checked with the validator rather
than chosen by eye (worst adjacent CVD dE 9.1, normal-vision 22.9, both clear).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from . import OUT_DIR

# Surface and ink
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SOFT = "#52514e"
GRID = "#e4e3df"

# Categorical slots, in fixed order. Never cycled, never reassigned by rank:
# a series keeps its hue when another is filtered out.
SERIES = {
    "real": "#2a78d6",        # slot 1, blue
    "gan": "#eb6834",         # slot 2, orange
    "bootstrap": "#1baf7a",   # slot 3, aqua
    "garch": "#eda100",       # slot 4, yellow
}
LABELS = {"real": "Real market", "gan": "Generator", "bootstrap": "Block bootstrap",
          "garch": "GJR-GARCH"}

FIG_DIR = OUT_DIR / "figures"


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "text.color": INK, "axes.labelcolor": INK_SOFT, "axes.edgecolor": GRID,
        "xtick.color": INK_SOFT, "ytick.color": INK_SOFT,
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "semibold",
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 1.6, "figure.dpi": 140,
    })
    return plt


def _spot_from_returns(log_return) -> np.ndarray:
    """A price path from log returns, indexed to 100 so panels are comparable."""
    r = np.asarray(log_return, dtype=float)
    return 100.0 * np.exp(np.cumsum(np.nan_to_num(r)))


def real_vs_synthetic(real_paths: Sequence[dict], synthetic: dict,
                      n: int = 4, seed: int = 7,
                      path: Optional[Path] = None) -> Path:
    """Demo screen 1 — can you tell which is which?

    Small multiples rather than an overlay: overlaid paths invite the eye to
    compare two specific lines, when the claim is about the *population* they
    are drawn from. Panels are shuffled within each row and labelled only by
    row, so the comparison stays honest.
    """
    plt = _style()
    rng = np.random.default_rng(seed)
    rows = [("real", real_paths)] + [(k, v) for k, v in synthetic.items()]
    fig, axes = plt.subplots(len(rows), n, figsize=(3.0 * n, 2.1 * len(rows)),
                             sharex=True, squeeze=False)

    for r, (key, paths) in enumerate(rows):
        paths = list(paths)
        if not paths:
            continue
        pick = rng.choice(len(paths), size=min(n, len(paths)), replace=False)
        for c in range(n):
            ax = axes[r][c]
            if c < len(pick):
                spot = _spot_from_returns(paths[pick[c]]["log_return"])
                ax.plot(spot, color=SERIES.get(key, INK), solid_capstyle="round")
            ax.set_yticks([])
            if c == 0:
                # Direct label on the row: identity never rests on hue alone.
                ax.set_ylabel(LABELS.get(key, key), color=SERIES.get(key, INK),
                              fontweight="semibold", fontsize=10)
            if r == len(rows) - 1:
                ax.set_xlabel("minutes")
    fig.suptitle("One trading session, indexed to 100 — real against generated",
                 fontsize=12, fontweight="semibold", y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out = Path(path or FIG_DIR / "real_vs_synthetic.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


METRIC_PANELS = (
    ("excess_kurtosis", "Fat tails\n(excess kurtosis)"),
    ("acf_abs_1", "Volatility clustering\n(acf of |returns|, lag 1)"),
    ("leverage_mean", "Leverage effect\n(return / volatility corr.)"),
    ("tau_int", "Long memory\n(autocorrelation time, minutes)"),
)


def metric_comparison(reference: dict, candidates: dict,
                      path: Optional[Path] = None) -> Path:
    """How close each model gets, metric by metric, against the real reference.

    One panel per metric because the scales are unrelated — a shared axis would
    put a correlation of −0.28 beside a memory of 162 minutes and make the
    smaller one invisible. Real data is a reference line rather than a bar: it
    is the target, not a competitor.
    """
    plt = _style()
    fig, axes = plt.subplots(1, len(METRIC_PANELS),
                             figsize=(3.1 * len(METRIC_PANELS), 3.4))
    keys = list(candidates)

    for ax, (metric, title) in zip(np.atleast_1d(axes), METRIC_PANELS):
        values = [float(candidates[k].get(metric, np.nan)) for k in keys]
        ref = float(reference.get(metric, np.nan))
        y = np.arange(len(keys))
        ax.barh(y, values, height=0.55,
                color=[SERIES.get(k, INK) for k in keys], zorder=3)
        ax.axvline(ref, color=SERIES["real"], linestyle="--", linewidth=1.6,
                   zorder=4)
        ax.text(ref, len(keys) - 0.35, f" real {ref:.3g}", color=SERIES["real"],
                fontsize=9, fontweight="semibold", va="bottom")
        ax.set_yticks(y)
        ax.set_yticklabels([LABELS.get(k, k) for k in keys], fontsize=9)
        # Direct value labels: the relief rule for the lighter slots, and it
        # removes any need to read a value off the axis.
        for yi, v in zip(y, values):
            if np.isfinite(v):
                ax.text(v, yi, f" {v:.3g}", va="center", fontsize=9, color=INK_SOFT)
        ax.set_title(title, loc="left")
        ax.grid(axis="y", visible=False)
        ax.margins(x=0.28)

    fig.suptitle("Neither classical reference reproduces long memory",
                 fontsize=12, fontweight="semibold", y=1.02)
    fig.tight_layout()
    out = Path(path or FIG_DIR / "metric_comparison.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def rejection_curve(history: Sequence[dict], threshold_pass: float = 0.05,
                    threshold_fail: float = 0.20,
                    path: Optional[Path] = None) -> Path:
    """Demo screen 2 — the hallucination headline, across training.

    Measured on raw output before filtering. The two pre-registered lines are
    drawn because a threshold declared after seeing the curve is not a
    threshold.
    """
    plt = _style()
    epochs = [h["epoch"] for h in history]
    rates = [h.get("raw_rejection_rate", np.nan) for h in history]
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.axhspan(0, threshold_pass, color=SERIES["bootstrap"], alpha=0.10, zorder=1)
    ax.axhline(threshold_pass, color=SERIES["bootstrap"], linewidth=1.2,
               linestyle="--", zorder=2)
    ax.axhline(threshold_fail, color="#e34948", linewidth=1.2, linestyle="--",
               zorder=2)
    ax.text(epochs[-1] if epochs else 0, threshold_pass, " calibrated (5%)",
            color=SERIES["bootstrap"], fontsize=9, va="bottom", ha="right")
    ax.text(epochs[-1] if epochs else 0, threshold_fail, " failed (20%)",
            color="#e34948", fontsize=9, va="bottom", ha="right")
    ax.plot(epochs, rates, color=SERIES["gan"], marker="o", markersize=4,
            zorder=5, label="raw rejection rate")
    ax.set_xlabel("training epoch")
    ax.set_ylabel("share of raw paths rejected")
    ax.set_ylim(0, max(1.0, float(np.nanmax(rates)) if rates else 1.0))
    ax.set_title("Hallucination rate on raw generator output, before filtering",
                 loc="left")
    fig.tight_layout()
    out = Path(path or FIG_DIR / "rejection_curve.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out
