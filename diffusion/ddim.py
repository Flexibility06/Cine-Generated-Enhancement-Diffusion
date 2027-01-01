"""Uniform DDIM sampling in normalized image space."""

import torch

from .schedule import cumulative_alpha, predict_noise


def timesteps(total, steps):
    if not 0 < steps <= total or total % steps:
        raise ValueError(
            "The requested step count must be a positive divisor of the schedule length"
        )
    return list(range(0, total, total // steps))


@torch.no_grad()
def sample_ddim(
    model,
    batch,
    betas,
    initial_noise,
    *,
    steps=100,
    eta=0.0,
    clip_x0=True,
    generator=None,
):
    """Return a B x 1 x H x W reconstruction. Pass an explicit noise tensor for replay."""
    if not 0 <= eta <= 1:
        raise ValueError("eta must be in [0, 1]")
    if initial_noise.shape != batch["closest_cine_image"].shape:
        raise ValueError("Initial noise and reference image shapes must agree")
    seq = timesteps(len(betas), steps)
    x = initial_noise
    for i, j in reversed(list(zip(seq, [-1] + seq[:-1]))):
        t = torch.full((x.size(0),), i, device=x.device, dtype=torch.long)
        at = cumulative_alpha(betas, t)
        prev = cumulative_alpha(betas, torch.full_like(t, j))
        eps = predict_noise(model, batch, x, t)
        x0 = (x - eps * (1 - at).sqrt()) / at.clamp_min(1e-8).sqrt()
        if clip_x0:
            x0 = x0.clamp(-1, 1)
        sigma = eta * ((1 - at / prev) * (1 - prev) / (1 - at)).clamp_min(0).sqrt()
        direction = (1 - prev - sigma.square()).clamp_min(0).sqrt()
        x = prev.sqrt() * x0
        if eta:
            x = x + sigma * torch.randn(
                x.shape, device=x.device, dtype=x.dtype, generator=generator
            )
        x = x + direction * eps
    return x
