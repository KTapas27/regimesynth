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

# Status colours are reserved for pass / fail and always carry a word beside
# them; they are never a fifth series.
STATUS_FAIL = "#e34948"
STATUS_PASS = "#1baf7a"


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

    fig.suptitle("Protocol v1 (withdrawn long-memory metric) — kept for the record",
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


def _save(fig, plt, name: str, path: Optional[Path]) -> Path:
    out = Path(path or FIG_DIR / name)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def measurement_artifact(ways: Sequence[tuple], null_case: tuple,
                         path: Optional[Path] = None) -> Path:
    """The v1 bug: the same real data, one metric, four ways of pooling.

    `ways` is [(label, value)] for real evaluation data; `null_case` is
    (v1 value, v2 value) on synthetic data with no memory at all. Two panels on
    their own axes: the left is real data, the right is the control that shows
    the number can be manufactured from nothing.
    """
    plt = _style()
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.4),
                                  gridspec_kw={"width_ratios": [1.7, 1]})
    labels = [w[0] for w in ways]
    values = [w[1] for w in ways]
    y = np.arange(len(ways))[::-1]
    ax.barh(y, values, height=0.55, color=SERIES["real"], zorder=3)
    for yi, v in zip(y, values):
        ax.text(v, yi, f"  {v:.1f}", va="center", fontsize=10, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.5)
    ax.set_xlabel("autocorrelation time of |returns| (minutes)")
    ax.set_title("Real evaluation data, measured four ways", loc="left")
    ax.grid(axis="y", visible=False)
    ax.margins(x=0.18)

    v1, v2 = null_case
    y2 = np.array([1, 0])
    ax2.barh(y2, [v1, v2], height=0.55, color=[INK_SOFT, INK_SOFT], zorder=3)
    for yi, v in zip(y2, (v1, v2)):
        ax2.text(v, yi, f"  {v:.1f}", va="center", fontsize=10, color=INK)
    ax2.set_yticks(y2)
    ax2.set_yticklabels(["v1 metric", "v2 metric"], fontsize=9.5)
    ax2.set_xlabel("same units")
    ax2.set_title("Control: data with no memory at all", loc="left")
    ax2.grid(axis="y", visible=False)
    ax2.margins(x=0.25)
    fig.suptitle("The v1 long-memory number came from how windows were stacked, "
                 "not from the market", fontsize=12, fontweight="semibold", y=1.03)
    fig.tight_layout()
    return _save(fig, plt, "measurement_artifact.png", path)


V2_PANELS = (
    ("excess_kurtosis", "Fat tails\n(excess kurtosis)", ("ratio", 0.5, 2.0)),
    ("acf_abs_1", "Volatility clustering\n(acf |r|, lag 1)", ("abs", 0.10)),
    ("leverage_mean", "Leverage effect\n(return / vol corr.)", ("abs", 0.15)),
    ("tau_int_within", "Persistence inside\na session (minutes)", ("ratio", 0.5, 2.0)),
    ("level_dispersion", "Volatility level\nspread between sessions", ("ratio", 0.5, 2.0)),
)


def metric_comparison_v2(reference: dict, candidates: dict, title: str,
                         path: Optional[Path] = None) -> Path:
    """Each candidate against the frozen reference, with the acceptance band drawn.

    The shaded band is the pre-registered pass region, so pass/fail reads off
    the chart without a table. One panel per metric: their scales are unrelated.
    """
    plt = _style()
    fig, axes = plt.subplots(1, len(V2_PANELS), figsize=(2.75 * len(V2_PANELS), 3.3))
    keys = list(candidates)
    for ax, (metric, label, band) in zip(axes, V2_PANELS):
        ref = float(reference.get(metric, np.nan))
        lo, hi = ((ref * band[1], ref * band[2]) if band[0] == "ratio"
                  else (ref - band[1], ref + band[1]))
        ax.axvspan(min(lo, hi), max(lo, hi), color=SERIES["real"], alpha=0.10, zorder=1)
        values = [float(candidates[k].get(metric, np.nan)) for k in keys]
        y = np.arange(len(keys))[::-1]
        ax.barh(y, values, height=0.55, color=[SERIES.get(k, INK) for k in keys], zorder=3)
        ax.axvline(ref, color=SERIES["real"], linestyle="--", linewidth=1.4, zorder=4)
        ax.set_ylim(-1.1, len(keys) - 0.45)
        ax.text(ref, -0.85, f"real {ref:.3g}", color=INK, fontsize=8.5,
                ha="center", va="center",
                bbox={"boxstyle": "round,pad=0.2", "fc": SURFACE, "ec": "none"})
        for yi, v in zip(y, values):
            if np.isfinite(v):
                inside = min(lo, hi) <= v <= max(lo, hi)
                text = f"{v:.3g}" + ("" if inside else " ✕")
                ax.text(v, yi, f" {text}" if v >= 0 else f"{text} ", va="center",
                        ha="left" if v >= 0 else "right",
                        fontsize=8.5, color=INK if inside else STATUS_FAIL)
        ax.set_yticks(y)
        ax.set_yticklabels([LABELS.get(k, k) for k in keys] if ax is axes[0] else [],
                           fontsize=9)
        ax.set_title(label, loc="left", fontsize=9.5)
        ax.grid(axis="y", visible=False)
        ax.margins(x=0.30)
    fig.suptitle(title, fontsize=12, fontweight="semibold", y=1.04)
    fig.text(0.01, -0.04, "Shaded: the pre-registered pass band.  ✕ outside it.",
             fontsize=8.5, color=INK_SOFT)
    fig.tight_layout()
    return _save(fig, plt, "metric_comparison_v2.png", path)


def violation_counter(rows: Sequence[tuple], path: Optional[Path] = None) -> Path:
    """Demo screen 3 — how often each source produces something impossible.

    `rows` is [(label, series_key, raw_rejection_rate, breakdown_hard)]. Raw
    output, before any filtering, against the two pre-registered lines.
    """
    plt = _style()
    fig, ax = plt.subplots(figsize=(8.6, 0.62 * len(rows) + 1.4))
    y = np.arange(len(rows))[::-1]
    rates = [100 * r[2] for r in rows]
    ax.barh(y, rates, height=0.55, color=[SERIES.get(r[1], INK_SOFT) for r in rows], zorder=3)
    ax.axvline(5, color=STATUS_PASS, linestyle="--", linewidth=1.2, zorder=2)
    ax.axvline(20, color=STATUS_FAIL, linestyle="--", linewidth=1.2, zorder=2)
    ax.set_ylim(-1.2, len(rows) - 0.5)
    ax.text(5, -0.55, " pass line 5%", color=INK_SOFT, fontsize=8.5, va="center")
    ax.text(20, -0.95, " fail line 20%", color=INK_SOFT, fontsize=8.5, va="center")
    for yi, (label, key, rate, breakdown) in zip(y, rows):
        why = ", ".join(f"{k} {v}" for k, v in sorted(breakdown.items(),
                                                      key=lambda kv: -kv[1])) if breakdown else ""
        ax.text(100 * rate, yi, f"  {100 * rate:.1f}%" + (f"   ({why})" if why else ""),
                va="center", fontsize=9, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=9.5)
    ax.set_xlim(0, 100)
    ax.set_xlabel("share of raw generated paths breaking a hard rule (%)")
    ax.set_title("Impossible output, counted: the hallucination rate before any filtering",
                 loc="left")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return _save(fig, plt, "violation_counter.png", path)


def memorization_histograms(panels: Sequence[tuple], path: Optional[Path] = None) -> Path:
    """Demo screen 4 — does the generator copy its training sessions?

    `panels` is [(title, report, control_report)]: each report from
    rs.memorization. Distance to the nearest training window, for never-seen
    real windows (the yardstick), the generator's output, and the deliberate
    copier. The copy line is the yardstick's 1st percentile.
    """
    plt = _style()
    fig, axes = plt.subplots(1, len(panels), figsize=(5.6 * len(panels), 3.6), squeeze=False)
    for ax, (title, rep, ctrl) in zip(axes[0], panels):
        d = rep["distances"]
        series = [
            ("Real windows it never saw", np.asarray(d["nonmember_to_train"]), SERIES["real"]),
            ("Generator output", np.asarray(d["generated_to_train"]), SERIES["gan"]),
            ("Copier (positive control)",
             np.asarray(ctrl["distances"]["generated_to_train"]), INK_SOFT),
        ]
        hi = max(float(np.quantile(x, 0.995)) for _, x, _ in series)
        bins = np.linspace(0, hi, 50)
        for name, x, colour in series:
            ax.hist(x, bins=bins, density=True, histtype="step", linewidth=1.8,
                    color=colour, label=name, zorder=3)
        ax.axvline(rep["copy_line"], color=STATUS_FAIL, linestyle="--", linewidth=1.2)
        ax.text(rep["copy_line"], ax.get_ylim()[1] * 0.92, " copy line", color=INK_SOFT,
                fontsize=8.5)
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_xlabel("distance to nearest training window")
        ax.set_yticks([])
        ax.text(0.98, 0.70,
                f"generator: copy rate {100 * rep['copy_rate']:.1f}%, "
                f"membership AUC {rep['membership_auc']:.2f}\n"
                f"copier:    copy rate {100 * ctrl['copy_rate']:.0f}%, "
                f"membership AUC {ctrl['membership_auc']:.2f}",
                transform=ax.transAxes, ha="right", va="top", fontsize=8.5, color=INK,
                family="monospace")
        ax.legend(loc="upper right", fontsize=8.5, frameon=False)
    fig.suptitle("Memorization: the test catches a copier — does it catch the generator?",
                 fontsize=12, fontweight="semibold", y=1.03)
    fig.tight_layout()
    return _save(fig, plt, "memorization.png", path)


def impossible_smile(real: tuple, impossible: tuple, tau: float, spot: float = 10_000.0,
                     k_flat: float = 0.021, rate: float = 0.065, h: float = 0.01,
                     path: Optional[Path] = None) -> Path:
    """Demo screen 5 — what "impossible" means, priced in index points.

    `real` and `impossible` are (atm_iv, slope, curvature) smiles at one
    minute. Left: the smile itself. Right: the price of a butterfly at each
    centre strike — buy one call either side, sell two in the middle. It pays
    off something or nothing and can never lose, so its price can never be
    negative. Where the impossible smile makes it negative, the market would be
    paying you to hold a position that cannot lose.
    """
    from engine.pricing import bs_price
    from .features import iv_flattened

    plt = _style()
    ks = np.linspace(-0.06, 0.06, 121)
    strikes = spot * np.exp(ks)

    def smile(params):
        return np.array([iv_flattened(*params, k, k_flat) for k in ks])

    def fly(params):
        out = []
        for k in ks:
            K = spot * np.exp(k)
            prices = [bs_price(spot, K * (1 + d), tau, rate,
                               iv_flattened(*params, float(np.log(K * (1 + d) / spot)), k_flat),
                               "CE") for d in (-h, 0.0, h)]
            out.append(prices[0] - 2 * prices[1] + prices[2])
        return np.array(out)

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.7))
    for params, key, name in ((real, "real", "Real market minute"),
                              (impossible, "gan", "Untrained generator")):
        colour = SERIES[key]
        ax.plot(strikes, 100 * smile(params), color=colour, label=name)
        ax2.plot(strikes, fly(params), color=colour, label=name)
    ax.set_xlabel(f"strike (spot {spot:,.0f})")
    ax.set_ylabel("implied volatility (%)")
    ax.set_title("The volatility smile", loc="left")
    ax.legend(frameon=False, fontsize=9)

    bad = fly(impossible)
    ax2.axhline(0, color=INK_SOFT, linewidth=1.0)
    ax2.fill_between(strikes, bad, 0, where=bad < 0, color=STATUS_FAIL, alpha=0.18,
                     zorder=1)
    worst = int(np.argmin(bad))
    if bad[worst] < 0:
        ax2.annotate(f"paid {abs(bad[worst]):.1f} points to hold\na position that cannot lose",
                     xy=(strikes[worst], bad[worst]),
                     xytext=(strikes[worst] + spot * 0.012, bad[worst] * 0.6),
                     fontsize=9, color=INK,
                     arrowprops={"arrowstyle": "-", "color": INK_SOFT, "lw": 0.8})
    ax2.set_xlabel("butterfly centre strike")
    ax2.set_ylabel("butterfly price (index points)")
    ax2.set_title(f"Butterfly price, wings ±{100 * h:.0f}% — can never be negative", loc="left")
    ax2.legend(frameon=False, fontsize=9, loc="upper left")
    fig.suptitle("What a hard-rule violation is: a smile that prints free money",
                 fontsize=12, fontweight="semibold", y=1.03)
    fig.tight_layout()
    return _save(fig, plt, "impossible_smile.png", path)


def regime_response(rows: Sequence[tuple], counts: Optional[dict] = None,
                    path: Optional[Path] = None) -> Path:
    """Does asking for a stressed market produce one?

    `rows` is [(series_key, {regime_name: mean_abs_return})]. Grouped by regime,
    one bar per source, direct-labelled; real is the target, not a competitor.
    """
    plt = _style()
    regimes = ("calm", "normal", "stressed")
    fig, ax = plt.subplots(figsize=(8.0, 3.6))
    width = 0.8 / len(rows)
    for i, (key, values) in enumerate(rows):
        x = np.arange(len(regimes)) + (i - (len(rows) - 1) / 2) * width
        v = [1e4 * values.get(r, np.nan) for r in regimes]
        ax.bar(x, v, width=width * 0.92, color=SERIES.get(key, INK), label=LABELS.get(key, key),
               zorder=3)
    ax.set_xticks(np.arange(len(regimes)))
    counts = counts or {}
    ax.set_xticklabels([f"asked for: {r}" + (f"\n({counts[r]} windows)" if r in counts else "")
                        for r in regimes])
    top = max(1e4 * v for _, vals in rows for v in vals.values() if np.isfinite(v))
    ax.set_ylim(0, top * 1.28)
    ax.set_ylabel("mean |1-min return| (bp)")
    ax.set_title("Conditioning: volatility delivered for each regime requested", loc="left")
    ax.legend(frameon=False, fontsize=9, ncol=len(rows), loc="upper left")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    return _save(fig, plt, "regime_response.png", path)
