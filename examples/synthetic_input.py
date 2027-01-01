"""Write random tensors to exercise both CLIs. No medical examples are included."""

import argparse
from pathlib import Path

import numpy as np


def generate(folder, count=1, seed=1234):
    if count < 1:
        raise ValueError("Count must be positive")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    shape = (count, 1, 128, 128)
    conditions = dict(
        cine_images=rng.uniform(-1, 1, (count, 1, 20, 128, 128)).astype("float32"),
        closest_cine_image=rng.uniform(-1, 1, shape).astype("float32"),
        blood_pool_contrast_class=np.arange(count, dtype=np.int64) % 5,
    )
    with (folder / "conditions.npz").open("xb") as output:
        np.savez(output, **conditions)
    with (folder / "training.npz").open("xb") as output:
        np.savez(
            output, **conditions, psir_image=rng.uniform(-1, 1, shape).astype("float32")
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    generate(args.output, args.count, args.seed)
