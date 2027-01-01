"""Forward noising, noise prediction and reconstruction for supervision."""

import math

import torch

from .schedule import predict_noise


def training_loss(model, criterion, batch, betas, *, timesteps=None, noise=None):
    target = batch["psir_image"]
    n = target.size(0)
    if noise is None:
        noise = torch.randn_like(target)
    if timesteps is None:
        half = torch.randint(len(betas), (n // 2 + 1,), device=target.device)
        timesteps = torch.cat((half, len(betas) - half - 1))[:n]
    alpha = (1 - betas).cumprod(0).index_select(0, timesteps).view(-1, 1, 1, 1)
    noisy = target * alpha.sqrt() + noise * (1 - alpha).sqrt()
    eps = predict_noise(model, batch, noisy, timesteps)
    clean = (noisy - eps * (1 - alpha).sqrt()) / alpha.clamp_min(1e-8).sqrt()
    mask = batch.get("image_location_mask")
    if mask is None:
        mask = torch.ones_like(target[:, 0], dtype=torch.bool)
    return criterion(eps, noise, clean, target, alpha, mask)


def lr_factor(step, schedule):
    warmup = schedule.warm_up_steps
    if not 0 <= warmup < schedule.cycle_length:
        raise ValueError("The warmup must end before the cosine cycle ends")
    if step < warmup:
        return (schedule.f_max - schedule.f_start) / warmup * step + schedule.f_start
    progress = min(1.0, (step - warmup) / (schedule.cycle_length - warmup))
    return schedule.f_min + 0.5 * (schedule.f_max - schedule.f_min) * (
        1 + math.cos(progress * math.pi)
    )
