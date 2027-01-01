"""Differentiable Gaussian histogram estimate of negative normalized MI."""

import math

import torch
from torch import nn


class MILossGaussian(nn.Module):
    def __init__(self, bins=64, fraction=0.1):
        super().__init__()
        self.register_buffer("centers", torch.linspace(0, 1, bins).unsqueeze(1))
        self.sigma = (1 / bins) / (2 * math.sqrt(2 * math.log(2)))
        self.fraction = fraction

    def kernels(self, values):
        exponents = -(values - self.centers).square() / (2 * self.sigma**2)
        return exponents.clamp_min(-50).exp() / (math.sqrt(2 * math.pi) * self.sigma)

    @torch.autocast("cuda", enabled=False)
    def forward(self, x, y, mask):
        # Share a draw of spatial locations across the batch and the two images.
        n = x.shape[-1] * x.shape[-2]
        indices = torch.randperm(n, device=x.device)[: max(1, int(n * self.fraction))]

        def histogram_features(image):
            pixels = image.float().clamp(0, 1).masked_fill(~mask, -1000)
            return self.kernels(pixels.flatten(2)[:, :, indices])

        first = histogram_features(x)
        second = histogram_features(y)
        counts = first.bmm(second.transpose(1, 2))
        eps = 1e-5
        joint = counts / (counts.flatten(1).sum(1) + eps)[:, None, None]

        def entropy(p, axes):
            p = p.clamp_min(eps)
            return -(p * p.log()).sum(dim=axes)

        marginal = entropy(joint.sum(2), 1) + entropy(joint.sum(1), 1)
        ratio = marginal / (entropy(joint, (1, 2)) + eps)
        return -ratio.clamp(0, 10).to(x.dtype)
