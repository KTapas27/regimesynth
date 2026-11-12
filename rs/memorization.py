"""Does the generator copy its training data? Measured, with a positive control.

The privacy half of the project. Synthetic data is only worth sharing if it is
not a lightly disguised copy of the real data it was trained on, so two
questions are asked of a trained generator, both defined in protocol v2 before
the 2020 model existed:

* **Copy rate.** For each generated window, how far is the nearest training
  window? Real windows the model never saw give the yardstick: their nearest
  training window is at some typical distance, and the 1st percentile of those
  distances is "suspiciously close". A generator that copies puts far more than
  1% of its output inside that line.

* **Membership inference.** The attacker's question: given a real window, was
  it in the training set? The score is how close the nearest *generated*
  window comes to it. If generated output clusters around training windows,
  members score closer than non-members and the attack's AUC rises above 0.5.

Both tests are only worth reading if they can catch a generator that really
does copy. So `copying_generator` builds one — training windows plus a little
noise — and the protocol requires the tests to flag it before any real result
is reported. A membership attack that fails against a copier proves nothing
about anything else.

Non-members matter as much as members. On the 2020 data every 5th training
session was held out of training: same months, same regimes, never seen. On the
BankNifty data no such sessions exist, so evaluation windows stand in, from a
later period; distribution shift then makes non-members look *less* like the
generator's output for reasons unrelated to memory, which biases that test
towards finding memorization rather than away from it.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from .train import Normalizer, windowset_to_tensors


def embed(ws, normalizer: Normalizer) -> np.ndarray:
    """Windows -> (n, 4 * steps) in the generator's own scaled representation."""
    tensors = windowset_to_tensors(ws)
    scaled = normalizer.forward(tensors["paths"].astype(np.float64))
    return scaled.reshape(scaled.shape[0], -1)


def embed_paths(paths: dict, normalizer: Normalizer) -> np.ndarray:
    """Generated output (the dict `generate` returns) -> the same representation."""
    log_iv = np.log(np.maximum(np.asarray(paths["atm_iv"], dtype=float), 1e-8))
    stacked = np.stack([
        np.asarray(paths["log_return"], dtype=float)[:, 1:],
        np.diff(log_iv, axis=1),
        np.asarray(paths["slope"], dtype=float)[:, 1:],
        np.asarray(paths["curvature"], dtype=float)[:, 1:],
    ], axis=1)
    scaled = normalizer.forward(stacked)
    return scaled.reshape(scaled.shape[0], -1)


def nearest_distance(a: np.ndarray, b: np.ndarray, chunk: int = 256) -> np.ndarray:
    """Euclidean distance from each row of `a` to its nearest row of `b`."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    b_sq = np.einsum("ij,ij->i", b, b)
    out = np.empty(a.shape[0])
    for i in range(0, a.shape[0], chunk):
        block = a[i:i + chunk]
        d2 = (np.einsum("ij,ij->i", block, block)[:, None] + b_sq[None, :]
              - 2.0 * block @ b.T)
        out[i:i + chunk] = np.sqrt(np.maximum(d2.min(axis=1), 0.0))
    return out


def auc(positive: np.ndarray, negative: np.ndarray) -> float:
    """Probability a random positive outscores a random negative (ties count half)."""
    pos = np.asarray(positive, dtype=float)
    neg = np.asarray(negative, dtype=float)
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    scores = np.concatenate([pos, neg])
    order = scores.argsort(kind="mergesort")
    ranks = np.empty(scores.size)
    sorted_scores = scores[order]
    i = 0
    while i < scores.size:                       # average ranks over ties
        j = i
        while j + 1 < scores.size and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    rank_sum = ranks[:pos.size].sum()
    return float((rank_sum - pos.size * (pos.size + 1) / 2.0) / (pos.size * neg.size))


def memorization_report(members: np.ndarray, nonmembers: np.ndarray,
                        generated: np.ndarray, copy_quantile: float = 0.01,
                        seed: int = 7) -> dict:
    """Copy rate and membership AUC for one generated sample.

    `members` and `nonmembers` are embedded real windows; `generated` is the
    embedded attack sample. Members are subsampled to the non-member count so
    the attack compares like with like.
    """
    rng = np.random.default_rng(seed)
    n = min(len(members), len(nonmembers))
    m_idx = rng.choice(len(members), size=n, replace=False)
    nm_idx = rng.choice(len(nonmembers), size=n, replace=False)
    m, nm = members[m_idx], nonmembers[nm_idx]

    # Yardstick: how close do never-seen real windows come to the training set?
    nonmember_to_train = nearest_distance(nm, members)
    line = float(np.quantile(nonmember_to_train, copy_quantile))
    gen_to_train = nearest_distance(generated, members)
    copy_rate = float(np.mean(gen_to_train < line))

    # Attack: members should sit closer to the generated cloud if it copies.
    m_score = -nearest_distance(m, generated)
    nm_score = -nearest_distance(nm, generated)
    return {
        "n_members": int(n), "n_nonmembers": int(n), "n_generated": int(len(generated)),
        "copy_line": line,
        "copy_rate": copy_rate,
        "membership_auc": auc(m_score, nm_score),
        "generated_to_train": {"median": float(np.median(gen_to_train)),
                               "p01": float(np.quantile(gen_to_train, 0.01))},
        "nonmember_to_train": {"median": float(np.median(nonmember_to_train)),
                               "p01": line},
        "distances": {"generated_to_train": gen_to_train.tolist(),
                      "nonmember_to_train": nonmember_to_train.tolist(),
                      "member_to_generated": (-m_score).tolist(),
                      "nonmember_to_generated": (-nm_score).tolist()},
    }


def copying_generator(members: np.ndarray, n: int, noise: float = 0.10,
                      seed: Optional[int] = 7) -> np.ndarray:
    """The positive control: training windows returned with a little noise.

    Embedded values are already scaled to unit spread per channel, so `noise`
    is a fraction of each channel's scale.
    """
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(members), size=n)
    return members[idx] + rng.normal(0.0, noise, size=(n, members.shape[1]))


def flagged(report: dict, flags: dict) -> bool:
    return bool(report["copy_rate"] > flags["copy_rate_above"]
                or report["membership_auc"] > flags["membership_auc_above"])
