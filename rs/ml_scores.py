"""Two learned fidelity scores, as defined for TimeGAN (Yoon, Jarrett & van der
Schaar, NeurIPS 2019), alongside the hand-built stylized facts.

* **Discriminative score.** Train a small recurrent classifier to tell real
  windows from generated ones, and report |test accuracy - 0.5|. Zero means the
  classifier cannot tell; 0.5 means it always can. It catches any difference a
  network can find, including ones nobody thought to write a metric for.

* **Predictive score (train-on-synthetic, test-on-real).** Train a small
  recurrent forecaster on generated windows to predict each next minute, then
  measure its error on real windows. If the generated data carries the real
  dynamics, a model that learned from it forecasts reality about as well as one
  that learned from reality. Reported beside that real-trained reference.

Two adjustments to the published recipe, both to stop the scores flattering
anyone:

* Real evaluation windows overlap 90% within a session, so a random train/test
  split would put near-duplicates on both sides. The split is by session: every
  window of a session, and the generated window paired with it, stays together.
* Everything is in the generator's own scaled representation, so no candidate
  gets a scale advantage.
"""

from __future__ import annotations

from typing import Optional

import numpy as np


def _torch():
    import torch
    torch.set_num_threads(2)            # share the CPU with any training run
    return torch


def _gru(n_in: int, hidden: int, n_out: int):
    torch = _torch()
    nn = torch.nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.rnn = nn.GRU(n_in, hidden, num_layers=2, batch_first=True)
            self.head = nn.Linear(hidden, n_out)

        def forward(self, x):
            h, _ = self.rnn(x)
            return h

    return Net()


def _group_split(groups: np.ndarray, test_share: float, seed: int) -> tuple:
    rng = np.random.default_rng(seed)
    uniq = np.array(sorted(set(groups.tolist())))
    rng.shuffle(uniq)
    n_test = max(1, int(round(test_share * uniq.size)))
    test_groups = set(uniq[:n_test].tolist())
    test = np.array([g in test_groups for g in groups])
    return ~test, test


def discriminative_score(real: np.ndarray, fake: np.ndarray, groups: np.ndarray,
                         seed: int = 0, epochs: int = 25, hidden: int = 24) -> dict:
    """real, fake: (n, T, C) paired one-to-one; groups: (n,) session of each pair."""
    torch = _torch()
    torch.manual_seed(seed)
    tr, te = _group_split(np.asarray(groups), 0.2, seed)
    x = np.concatenate([real, fake]).astype(np.float32)
    y = np.concatenate([np.ones(len(real)), np.zeros(len(fake))]).astype(np.float32)
    tr2, te2 = np.concatenate([tr, tr]), np.concatenate([te, te])
    net = _gru(x.shape[2], hidden, 1)
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    lossf = torch.nn.BCEWithLogitsLoss()
    xt, yt = torch.from_numpy(x[tr2]), torch.from_numpy(y[tr2])
    for _ in range(epochs):
        order = torch.randperm(xt.shape[0])
        for b in range(0, xt.shape[0], 64):
            idx = order[b:b + 64]
            logit = net.head(net(xt[idx])[:, -1, :]).squeeze(-1)
            loss = lossf(logit, yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        logit = net.head(net(torch.from_numpy(x[te2]))[:, -1, :]).squeeze(-1).numpy()
    acc = float(np.mean((logit > 0) == (y[te2] > 0.5)))
    return {"accuracy": acc, "score": abs(acc - 0.5), "n_test": int(te2.sum())}


def predictive_mae(train: np.ndarray, test: np.ndarray, seed: int = 0, epochs: int = 20,
                   hidden: int = 24) -> dict:
    """Train a next-step forecaster on `train` windows; MAE on `test` windows."""
    torch = _torch()
    torch.manual_seed(seed)
    c = train.shape[2]
    net = _gru(c, hidden, c)
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    xt = torch.from_numpy(train.astype(np.float32))
    for _ in range(epochs):
        order = torch.randperm(xt.shape[0])
        for b in range(0, xt.shape[0], 64):
            seq = xt[order[b:b + 64]]
            pred = net.head(net(seq[:, :-1, :]))
            loss = torch.mean(torch.abs(pred - seq[:, 1:, :]))
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        seq = torch.from_numpy(test.astype(np.float32))
        err = torch.abs(net.head(net(seq[:, :-1, :])) - seq[:, 1:, :]).numpy()
    return {"mae": float(err.mean()), "mae_per_channel": err.mean(axis=(0, 1)).tolist()}


def summarise(values: list) -> dict:
    v = np.asarray(values, dtype=float)
    return {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if v.size > 1 else 0.0,
            "runs": v.tolist()}
