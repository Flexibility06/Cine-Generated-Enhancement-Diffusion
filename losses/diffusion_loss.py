"""Four training losses, with timestep weighting and running scale estimates."""

import torch
from torch import nn

from .mutual_information import MILossGaussian
from .perceptual import PerceptualLoss


class LossNormalizer(nn.Module):
    def __init__(self, warmup, momentum):
        super().__init__()
        self.warmup = warmup
        self.momentum = momentum
        self.register_buffer("weight", torch.ones(4))
        self.register_buffer("counter", torch.zeros(1, dtype=torch.int64))

    def forward(self, values):
        inverse = 1 / values.detach().abs().clamp_min(1e-8)
        if self.training:
            self.weight.copy_(
                (1 - self.momentum) * inverse + self.momentum * self.weight
            )
            self.counter.add_(1)
        scale = self.weight if self.counter >= self.warmup else inverse
        return values * scale


def snr_weights(alpha, gamma):
    if gamma <= 0:
        raise ValueError("The Min-SNR threshold must be positive")
    a = alpha.flatten()
    snr = a / (1 - a + 1e-8)
    limited = snr.clamp_max(gamma)
    return limited / (snr + 1e-8), limited / gamma


class DiffusionLoss(nn.Module):
    keys = ("l1", "mutual_information", "perceptual", "diffusion")

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.register_buffer(
            "weights",
            torch.tensor(
                [
                    config.weight_l1,
                    config.weight_mutual_information,
                    config.weight_perceptual,
                    config.weight_simple,
                ],
                dtype=torch.float32,
            ),
        )
        self.normalizer = (
            LossNormalizer(config.normalization_warmup, config.normalization_momentum)
            if config.is_losses_prenorm
            else nn.Identity()
        )
        self.mi = MILossGaussian()
        self.perceptual = (
            PerceptualLoss(
                config.perceptual_feature_layers, config.perceptual_style_layers
            )
            if config.weight_perceptual
            else None
        )

    def forward(self, prediction, noise, reconstruction, target, alpha, mask):
        diffusion = (prediction.float() - noise).square().mean((1, 2, 3))
        image, truth = (reconstruction + 1) / 2, (target + 1) / 2
        if self.config.use_min_snr_weighting:
            eps_weight, x0_weight = snr_weights(alpha, self.config.min_snr_gamma)
        else:
            eps_weight = x0_weight = torch.ones_like(diffusion)
        l1 = (image - truth).abs().mean((1, 2, 3))
        mi = self.mi(image, truth, mask[:, None])
        perceptual = (
            self.perceptual(image, truth)
            if self.perceptual is not None
            else torch.zeros_like(diffusion)
        )
        values = torch.stack(
            [(term * x0_weight).mean() for term in (l1, mi, perceptual)]
            + [(diffusion * eps_weight).mean()]
        )
        total = (self.normalizer(values) * self.weights).sum()
        return total, dict(zip(self.keys, values.detach().unbind()))
