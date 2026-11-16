"""CPU smoke test for the TCN-GAN.

Not software hygiene. Every methodological bug in this project so far — session
boundaries, the privacy-unit mismatch, independently resampled bootstrap
channels, in-sample baseline references — looked fine until something cheap was
run against it. So these tests check scientific properties alongside shapes:
that the receptive field actually spans the window, that normalisation is fitted
on training data only, that the generator is handed nothing it could not know at
generation time, and that an export round-trips into the exact structure the
scorer expects.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import rs  # noqa: F401,E402
from rs.protocol import PROTOCOL_VERSION  # noqa: E402
from rs.dataset import WindowSet  # noqa: E402
from rs.train import (  # noqa: E402
    CHANNELS, N_REGIMES, Normalizer, TrainConfig, build_conditioning,
    condition_cells, drift_penalty, experiment_metadata, export_paths, generate,
    load_paths, train, windowset_to_tensors,
)

try:
    import torch  # noqa: F401
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False

# Deliberately tiny: 4 layers reaches a receptive field of 61 against a 40-step
# window, so the span assertion is satisfied without a slow test.
SMOKE = TrainConfig(window_length=40, batch_size=8, z_dim=4, hidden=8,
                    n_layers=4, epochs=2, n_critic=2, seed=3)


def fake_windowset(n: int = 24, length: int = 40, seed: int = 1) -> WindowSet:
    rng = np.random.default_rng(seed)
    ret = rng.standard_t(df=4, size=(n, length)) * 0.0004
    iv = np.exp(np.log(0.15) + np.cumsum(-3.0 * ret + rng.normal(0, 1e-3, (n, length)), axis=1))
    return WindowSet(
        log_return=ret,
        atm_iv=iv,
        slope=np.full((n, length), -0.35) + rng.normal(0, 0.01, (n, length)),
        curvature=np.full((n, length), 6.0) + rng.normal(0, 0.2, (n, length)),
        tau=np.tile(np.linspace(0.04, 0.035, length), (n, 1)),
        regime=rng.integers(0, N_REGIMES, n).astype(np.int8),
        session=np.array([f"2024-01-{1 + i % 28:02d}" for i in range(n)]),
        is_member=np.ones(n, dtype=bool),
    )


class TestConfigGuards(unittest.TestCase):
    def test_default_receptive_field_spans_the_window(self):
        cfg = TrainConfig()
        self.assertTrue(cfg.spans_window(),
                        f"{cfg.receptive_field()} < {cfg.window_length}")

    def test_receptive_field_formula(self):
        cfg = TrainConfig(kernel_size=3, n_layers=8)
        self.assertEqual(cfg.receptive_field(), 1 + 2 * 2 * (2 ** 8 - 1))

    def test_a_network_too_short_for_the_window_is_refused(self):
        """Long memory is the pre-registered target; a model that cannot see it
        must fail loudly rather than train and quietly miss."""
        cfg = TrainConfig(n_layers=2, window_length=300)
        self.assertFalse(cfg.spans_window())
        if HAVE_TORCH:
            with self.assertRaises(ValueError):
                train(fake_windowset(), cfg)

    def test_conditioning_is_declared_explicitly(self):
        cfg = TrainConfig()
        self.assertEqual(cfg.generated_channels, CHANNELS)
        self.assertIn("regime_onehot", cfg.conditioning)
        self.assertIn("future_path_information", cfg.never_supplied)

    def test_metadata_records_code_and_protocol(self):
        meta = experiment_metadata(TrainConfig())
        for key in ("git_commit", "protocol_version", "protocol_sha256",
                    "architecture", "seed", "config"):
            self.assertIn(key, meta)
        self.assertEqual(len(meta["protocol_sha256"]), 64)


class TestDataPreparation(unittest.TestCase):
    def setUp(self):
        self.ws = fake_windowset()
        self.tensors = windowset_to_tensors(self.ws)

    def test_channel_order_and_shape(self):
        paths = self.tensors["paths"]
        self.assertEqual(paths.shape[1], len(CHANNELS))
        self.assertEqual(paths.shape[2], 39)        # one step lost to differencing

    def test_volatility_becomes_an_increment_plus_a_start(self):
        """Mirrors the block bootstrap, so the two are comparable at the
        representation level and not only at the metric level."""
        self.assertIn("log_iv0", self.tensors)
        rebuilt = np.exp(self.tensors["log_iv0"][0]
                         + np.cumsum(self.tensors["paths"][0, 1, :]))
        np.testing.assert_allclose(rebuilt, self.ws.atm_iv[0, 1:], rtol=1e-5)

    def test_non_finite_windows_are_dropped(self):
        ws = fake_windowset()
        ws.atm_iv[0, 5] = np.nan
        self.assertEqual(windowset_to_tensors(ws)["paths"].shape[0], len(ws) - 1)

    def test_conditioning_shape_and_onehot(self):
        cfg = TrainConfig()
        cond = build_conditioning(self.tensors["tau"], self.tensors["regime"],
                                  self.tensors["log_iv0"], 0.04, 0.0)
        self.assertEqual(cond.shape[1], cfg.cond_channels())
        np.testing.assert_allclose(cond[:, :N_REGIMES, 0].sum(axis=1), 1.0)

    def test_conditioning_contains_no_path_information(self):
        """The conditioning block must be constructible without the path.

        If a path statistic ever leaked into conditioning, this call would need
        the path to produce it.
        """
        cond = build_conditioning(self.tensors["tau"], self.tensors["regime"],
                                  self.tensors["log_iv0"], 0.04, 0.0)
        self.assertTrue(np.all(np.isfinite(cond)))


class TestNormalizer(unittest.TestCase):
    def test_round_trips(self):
        data = np.random.default_rng(2).normal(size=(10, 4, 30)) * 3 + 1
        norm = Normalizer.fit(data)
        np.testing.assert_allclose(norm.inverse(norm.forward(data)), data, rtol=1e-5)

    def test_serialises(self):
        norm = Normalizer.fit(np.random.default_rng(3).normal(size=(8, 4, 20)))
        back = Normalizer.from_dict(json.loads(json.dumps(norm.to_dict())))
        np.testing.assert_allclose(back.centre, norm.centre)
        np.testing.assert_allclose(back.scale, norm.scale)

    def test_constant_channel_does_not_divide_by_zero(self):
        data = np.ones((6, 4, 15))
        self.assertTrue(np.all(np.isfinite(Normalizer.fit(data).forward(data))))


@unittest.skipUnless(HAVE_TORCH, "torch not installed")
class TestTrainingSmoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ws = fake_windowset()
        cls.tmp = tempfile.TemporaryDirectory()
        cls.result = train(cls.ws, SMOKE, out_dir=Path(cls.tmp.name),
                           log_every=0, max_batches=2)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_ran_the_requested_epochs(self):
        self.assertEqual(len(self.result.history), SMOKE.epochs)

    def test_both_losses_are_finite(self):
        for record in self.result.history:
            self.assertTrue(np.isfinite(record["loss_d"]), record)
            self.assertTrue(np.isfinite(record["loss_g"]), record)

    def test_checkpoint_and_sidecar_exist(self):
        self.assertTrue(self.result.checkpoint.exists())
        sidecar = self.result.checkpoint.with_name(
            self.result.checkpoint.stem + "_meta.json")
        self.assertTrue(sidecar.exists())
        self.assertIn("protocol_sha256", json.loads(sidecar.read_text()))

    def test_checkpoint_reloads_and_generates(self):
        tensors = windowset_to_tensors(self.ws)
        out = generate(self.result.checkpoint, n_paths=5, tau=tensors["tau"],
                       regime=tensors["regime"], log_iv0=tensors["log_iv0"], seed=1)
        for key in ("log_return", "atm_iv", "slope", "curvature", "tau"):
            self.assertEqual(out[key].shape[0], 5, key)
            self.assertEqual(out[key].shape[1], 40, key)

    def test_generation_is_deterministic_for_a_seed(self):
        tensors = windowset_to_tensors(self.ws)
        kw = dict(tau=tensors["tau"], regime=tensors["regime"],
                  log_iv0=tensors["log_iv0"])
        a = generate(self.result.checkpoint, 4, seed=5, **kw)
        b = generate(self.result.checkpoint, 4, seed=5, **kw)
        np.testing.assert_allclose(a["log_return"], b["log_return"])

    def test_generated_volatility_is_positive(self):
        tensors = windowset_to_tensors(self.ws)
        out = generate(self.result.checkpoint, 6, tau=tensors["tau"],
                       regime=tensors["regime"], log_iv0=tensors["log_iv0"], seed=2)
        self.assertTrue(np.all(out["atm_iv"] > 0))

    def test_export_round_trips_into_the_scorer_shape(self):
        tensors = windowset_to_tensors(self.ws)
        out = generate(self.result.checkpoint, 7, tau=tensors["tau"],
                       regime=tensors["regime"], log_iv0=tensors["log_iv0"], seed=3)
        with tempfile.TemporaryDirectory() as tmp:
            path = export_paths(out, Path(tmp) / "raw.npz")
            paths, meta = load_paths(path)
        self.assertEqual(len(paths), 7)
        self.assertEqual(set(paths[0]), {"log_return", "atm_iv", "slope",
                                         "curvature", "tau"})
        self.assertEqual(meta["protocol_version"], PROTOCOL_VERSION)

    def test_exported_paths_score_under_the_protocol(self):
        """The whole point of the shape contract: the scorer must just work."""
        from rs.protocol import generation_report, metric_vector
        tensors = windowset_to_tensors(self.ws)
        out = generate(self.result.checkpoint, 10, tau=tensors["tau"],
                       regime=tensors["regime"], log_iv0=tensors["log_iv0"], seed=4)
        with tempfile.TemporaryDirectory() as tmp:
            paths, _ = load_paths(export_paths(out, Path(tmp) / "raw.npz"))
        self.assertEqual(metric_vector(paths)["n_paths"], 10)
        report = generation_report(paths)
        self.assertIn("raw_rejection_rate", report)
        self.assertIn("post_filter_fidelity", report)


class TestConditionCells(unittest.TestCase):
    def test_expiry_day_and_regime_offset(self):
        day = 1.0 / 365.0
        tau = np.array([[0.26 * day], [2.3 * day], [7.0 * day], [20.0 * day], [0.26 * day]])
        regime = np.array([0, 0, 0, 0, 2])
        np.testing.assert_array_equal(condition_cells(tau, regime), [0, 1, 2, 3, 8])


@unittest.skipUnless(HAVE_TORCH, "torch not installed")
class TestDriftPenalty(unittest.TestCase):
    def batches(self, mean, sd, cells, draws=4000, seed=0):
        import torch
        g = torch.Generator().manual_seed(seed)
        cell = torch.as_tensor(cells)
        scale = torch.ones(len(cells))
        vals = [float(drift_penalty(mean + sd * torch.randn(len(cells), generator=g), cell, scale))
                for _ in range(draws)]
        return float(np.mean(vals)), float(np.std(vals) / np.sqrt(draws))

    def test_zero_mean_scores_zero_whatever_the_spread(self):
        """Squaring a batch mean would reward a smaller spread; pairing does not."""
        cells = [0] * 8 + [1] * 8
        for sd in (1.0, 0.1):
            m, se = self.batches(0.0, sd, cells)
            self.assertLess(abs(m), 4 * se + 1e-9, (sd, m, se))

    def test_a_shifted_mean_scores_its_square(self):
        import torch
        m, se = self.batches(torch.full((16,), 0.5), 1.0, [0] * 8 + [1] * 8)
        self.assertAlmostEqual(m, 0.25, delta=4 * se)

    def test_opposite_drifts_in_two_cells_do_not_cancel(self):
        import torch
        mean = torch.tensor([0.5] * 8 + [-0.5] * 8)
        m, se = self.batches(mean, 1.0, [0] * 8 + [1] * 8)
        self.assertAlmostEqual(m, 0.25, delta=4 * se)

    def test_gradient_moves_the_mean_not_the_spread(self):
        """With a common shift, every path is pushed back the same way."""
        import torch
        x = torch.tensor([1.0, 3.0, 2.0, 4.0], requires_grad=True)
        drift_penalty(x, torch.zeros(4, dtype=torch.long), torch.ones(4)).backward()
        self.assertTrue(torch.all(x.grad > 0))

    def test_a_cell_with_one_path_contributes_nothing(self):
        import torch
        out = drift_penalty(torch.tensor([5.0, 1.0]), torch.tensor([0, 1]), torch.ones(2))
        self.assertEqual(float(out), 0.0)


@unittest.skipUnless(HAVE_TORCH, "torch not installed")
class TestTrainingWithDriftPenalty(unittest.TestCase):
    def test_runs_logs_and_records_the_penalty(self):
        from dataclasses import replace
        ws = fake_windowset()
        rng = np.random.default_rng(0)
        extra = {"tau": np.tile(np.linspace(0.0007, 0.0, 50), (12, 1)),
                 "regime": rng.integers(0, N_REGIMES, 12), "log_iv0": np.log(np.full(12, 0.15))}
        with tempfile.TemporaryDirectory() as tmp:
            result = train(ws, replace(SMOKE, drift_weight=1.0), out_dir=Path(tmp), log_every=0,
                           max_batches=2, drift_conditions=extra)
            self.assertTrue(all(np.isfinite(r["drift"]) for r in result.history))
            meta = result.metadata["drift_penalty"]
            self.assertEqual(meta["weight"], 1.0)
            self.assertEqual(meta["extra_conditions"], 12)
            self.assertEqual(len(meta["regime_window_sd"]), N_REGIMES)
            gen = generate(result.checkpoint, 3, tau=extra["tau"], regime=extra["regime"],
                           log_iv0=extra["log_iv0"], seed=1)
            self.assertEqual(gen["log_return"].shape, (3, 51))   # opening bar + 50 steps

    def test_off_by_default(self):
        self.assertEqual(TrainConfig().drift_weight, 0.0)


@unittest.skipUnless(HAVE_TORCH, "torch not installed")
class TestCriticHead(unittest.TestCase):
    """The critic's last layer is written as a weighted sum to dodge a wrong
    gradient on Apple's GPU backend; it must stay the same arithmetic."""

    def critic_and_input(self):
        import torch
        from rs.train import _build_modules
        torch.manual_seed(0)
        _, Critic = _build_modules()
        # 16 paths: the GPU bug appears from a batch of 16 up, not at 6.
        return Critic(SMOKE), torch.randn(16, len(CHANNELS), 40), torch.randn(16, SMOKE.cond_channels(), 40)

    def test_same_score_as_the_linear_layer(self):
        import torch
        critic, x, c = self.critic_and_input()
        h = critic.inp(torch.cat([x, c], dim=1))
        for block in critic.blocks:
            h = block(h)
        pooled = torch.cat([h.mean(dim=2), h.std(dim=2), h.amin(dim=2), h.amax(dim=2)], dim=1)
        torch.testing.assert_close(critic(x, c), critic.head(pooled).squeeze(-1))

    @unittest.skipUnless(HAVE_TORCH and __import__("torch").backends.mps.is_available(),
                         "no Apple GPU")
    def test_gpu_input_gradient_matches_cpu(self):
        import copy
        import torch
        critic, x, c = self.critic_and_input()
        grads = []
        for dev in ("cpu", "mps"):
            xi = x.clone().to(dev).requires_grad_(True)
            score = copy.deepcopy(critic).to(dev)(xi, c.to(dev))
            grads.append(torch.autograd.grad(score.sum(), xi, create_graph=True)[0].detach().cpu())
        torch.testing.assert_close(grads[1], grads[0], rtol=1e-4, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
