"""Frozen VGG16 feature and Gram-matrix distances at native resolution."""

import torch
from torch import nn
from torchvision.models import VGG16_Weights, vgg16


class PerceptualLoss(nn.Module):
    def __init__(self, feature_layers, style_layers):
        super().__init__()
        self.feature_layers = tuple(feature_layers)
        self.style_layers = tuple(style_layers)
        endpoints = [0, 4, 9, 16, 23, 25, 30]
        selected = self.feature_layers + self.style_layers
        if not selected or min(selected) < 0 or max(selected) >= len(endpoints) - 1:
            raise ValueError("VGG blocks must be between 0 and 5")
        features = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features
        self.blocks = (
            nn.ModuleList(
                features[endpoints[i] : endpoints[i + 1]]
                for i in range(max(selected) + 1)
            )
            .eval()
            .requires_grad_(False)
        )
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )

    def train(self, mode=True):
        return super().train(False)

    def forward(self, x, y):
        # Preserve the reference transform for unbounded training reconstructions.
        if x.min() < 0:
            x, y = (x + 1) / 2, (y + 1) / 2

        def normalize(tensor):
            return (tensor.repeat(1, 3, 1, 1) - self.mean) / self.std

        def squared_distance(a, b):
            return (a - b).square().flatten(1).sum(1)

        def gram(tensor):
            values = tensor.flatten(2) / tensor[0].numel()
            return values @ values.transpose(1, 2)

        x, y = normalize(x), normalize(y)
        terms = []
        for i, block in enumerate(self.blocks):
            x, y = block(x), block(y)
            if i in self.feature_layers:
                terms.append(squared_distance(x, y) / x[0].numel())
            if i in self.style_layers:
                terms.append(squared_distance(gram(x), gram(y)))
        return torch.stack(terms, dim=-1).mean(-1)
