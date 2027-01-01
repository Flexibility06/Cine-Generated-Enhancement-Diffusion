"""The shared linear beta schedule and cumulative signal power."""

import numpy as np
import torch


def linear_betas(config, device):
    if config.beta_schedule != "linear" or config.parameterization != "eps":
        raise ValueError(
            "This implementation uses a linear schedule and noise prediction"
        )
    if (
        not 0 < config.beta_start <= config.beta_end < 1
        or config.num_diffusion_timesteps < 1
    ):
        raise ValueError("Invalid beta schedule")
    values = np.linspace(
        config.beta_start,
        config.beta_end,
        config.num_diffusion_timesteps,
        dtype=np.float64,
    )
    return torch.from_numpy(values).float().to(device)


def cumulative_alpha(betas, t):
    """The clean endpoint at t = -1 has cumulative alpha equal to one."""
    padded = torch.cat((betas.new_zeros(1), betas))
    return (1 - padded).cumprod(0).index_select(0, t + 1).view(-1, 1, 1, 1)


def predict_noise(model, batch, noisy, t):
    inputs = torch.cat((noisy, batch["closest_cine_image"]), dim=1)
    return model(
        inputs, batch["cine_images"], batch["blood_pool_contrast_class"], t.float()
    )
