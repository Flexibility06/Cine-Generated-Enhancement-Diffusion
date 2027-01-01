"""Generate CGE arrays from prepared cine tensors and contrast classes."""

import argparse
from pathlib import Path

import numpy as np
import torch

from diffusion.ddim import sample_ddim
from diffusion.schedule import linear_betas
from models.cgebackbone import CGEBackbone
from tensor_io import CONFIGS, load_weights, read_config, read_tensors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIGS / "inference.yaml")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--steps", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--batch-size", type=int)
    args = parser.parse_args()
    config = read_config(args.config)
    options = config.sampling
    size = options.batch_size if args.batch_size is None else args.batch_size
    steps = options.steps if args.steps is None else args.steps
    seed = options.seed if args.seed is None else args.seed
    if size < 1:
        parser.error("--batch-size must be positive")
    if args.output.exists() or args.output.suffix != ".npy":
        parser.error("Choose an unused .npy output path")
    data = read_tensors(args.input, training=False)
    model = CGEBackbone(config)
    load_weights(model, args.checkpoint)
    device = torch.device(args.device)
    model.to(device).eval()
    betas = linear_betas(config.diffusion, device)
    generator = torch.Generator(device=device).manual_seed(seed)
    chunks = []
    for start in range(0, len(data["cine_images"]), size):
        batch = {k: v[start : start + size].to(device) for k, v in data.items()}
        noise = torch.randn(
            batch["closest_cine_image"].shape, device=device, generator=generator
        )
        result = sample_ddim(
            model,
            batch,
            betas,
            noise,
            steps=steps,
            eta=options.eta,
            clip_x0=options.clip_x0,
            generator=generator,
        )
        if not torch.isfinite(result).all():
            raise FloatingPointError("Nonfinite DDIM output")
        chunks.append(((result + 1) * 0.5).clamp(0, 1).cpu())
    images = torch.cat(chunks).numpy()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as f:
        np.save(f, images, allow_pickle=False)
    print(f"DDIM steps={steps} seed={seed} output={images.shape} dtype={images.dtype}")


if __name__ == "__main__":
    main()
