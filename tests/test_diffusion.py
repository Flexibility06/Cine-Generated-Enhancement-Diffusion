"""Reference dimensions, numerical endpoints, loss scaling and batch replay."""

import unittest

import torch

from diffusion.ddim import sample_ddim, timesteps
from diffusion.schedule import cumulative_alpha, linear_betas
from diffusion.training import lr_factor, training_loss
from losses.diffusion_loss import DiffusionLoss, LossNormalizer, snr_weights
from models.cgebackbone import CGEBackbone
from tensor_io import CONFIGS, read_config
from train import batches


class TinyDenoiser(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.factor = torch.nn.Parameter(torch.tensor(0.1))

    def forward(self, x, cine, label, t):
        assert x.shape[1] == 2
        return self.factor * x[:, :1] + 0.01 * x[:, 1:]


class DiffusionTests(unittest.TestCase):
    def setUp(self):
        self.config = read_config(CONFIGS / "training.yaml")
        self.betas = linear_betas(self.config.diffusion, "cpu")
        self.model = TinyDenoiser()
        self.batch = dict(
            closest_cine_image=torch.zeros(2, 1, 16, 16),
            blood_pool_contrast_class=torch.arange(2),
            cine_images=torch.zeros(2, 1, 20, 16, 16),
        )

    def test_architecture(self):
        model = CGEBackbone(self.config)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 53467471)
        self.assertEqual(len(model.state_dict()), 801)

    def test_grid_and_endpoints(self):
        self.assertEqual(timesteps(1000, 100), list(range(0, 1000, 10)))
        for bad in (0, 3, 1001):
            with self.assertRaises(ValueError):
                timesteps(1000, bad)
        torch.testing.assert_close(self.betas[[0, -1]], torch.tensor([0.0001, 0.02]))
        self.assertEqual(cumulative_alpha(self.betas, torch.tensor([-1])).item(), 1.0)
        rates = self.config.scheduler
        for step, value in [(0, 1e-6), (5000, 1.0), (1000000, 0.01), (2000000, 0.01)]:
            self.assertAlmostEqual(lr_factor(step, rates), value)

    def test_deterministic_ddim(self):
        noise = torch.randn(2, 1, 16, 16)
        first = sample_ddim(self.model, self.batch, self.betas, noise)
        second = sample_ddim(self.model, self.batch, self.betas, noise)
        self.assertTrue(torch.equal(first, second))
        self.assertLessEqual(first.abs().max().item(), 1.0)
        self.assertFalse(first.requires_grad)

    def test_min_snr_and_running_scale(self):
        eps, img = snr_weights(torch.tensor([0.5, 0.99]), 5.0)
        torch.testing.assert_close(eps, torch.tensor([1.0, 5 / 99]))
        torch.testing.assert_close(img, torch.tensor([0.2, 1.0]))
        norm = LossNormalizer(2, 0.5)
        v = torch.tensor([1.0, -2.0, 4.0, 8.0])
        torch.testing.assert_close(norm(v), v.sign())
        second = norm(v)
        torch.testing.assert_close(second, v * norm.weight)
        norm.eval()
        norm(v)
        self.assertEqual(norm.counter.item(), 2)

    def test_gradients_without_downloading_vgg(self):
        self.config.loss.weight_perceptual = 0.0
        self.batch["psir_image"] = torch.rand(2, 1, 16, 16) * 2 - 1
        criterion = DiffusionLoss(self.config.loss)
        loss, parts = training_loss(
            self.model,
            criterion,
            self.batch,
            self.betas,
            timesteps=torch.tensor([2, 500]),
        )
        self.assertEqual(set(parts), set(criterion.keys))
        loss.backward()
        self.assertTrue(torch.isfinite(self.model.factor.grad))
        self.assertNotEqual(self.model.factor.grad.item(), 0.0)

    def test_replay_batches(self):
        def stream(first, rank):
            return [v.tolist() for v in batches(7, 2, rank, 2, 42, first, 6)]

        for rank in (0, 1):
            self.assertEqual(stream(0, rank)[3:], stream(3, rank))
        for a, b in zip(stream(0, 0), stream(0, 1)):
            self.assertEqual(len(a), len(b))
        first_epoch = sum(stream(0, 0)[:2] + stream(0, 1)[:2], [])
        self.assertEqual(set(first_epoch), set(range(7)))
