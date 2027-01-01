"""Configuration, tensor validation and strict checkpoint loading for both CLIs."""

from argparse import Namespace
from pathlib import Path

import numpy as np
import torch
import yaml

CONFIGS = Path(__file__).resolve().parent / "configs"


def read_config(path):
    def namespace(mapping):
        return Namespace(
            **{
                k: namespace(v) if isinstance(v, dict) else v
                for k, v in mapping.items()
            }
        )

    common = yaml.safe_load((CONFIGS / "model.yaml").read_text())
    options = yaml.safe_load(Path(path).read_text())
    if set(options) & set(common):
        raise ValueError(
            "Use configs/model.yaml for the shared architecture and diffusion schedule"
        )
    return namespace({**common, **options})


def validate_tensors(tensors, *, training):
    """Check the complete, already prepared input. Return the number of samples."""
    fields = {
        "cine_images": (torch.float32, (1, 20, 128, 128)),
        "closest_cine_image": (torch.float32, (1, 128, 128)),
        "blood_pool_contrast_class": (torch.int64, ()),
    }
    if training:
        fields["psir_image"] = (torch.float32, (1, 128, 128))
        if "image_location_mask" in tensors:
            fields["image_location_mask"] = (torch.bool, (128, 128))
    if set(tensors) != set(fields):
        raise ValueError(f"Expected exactly these input fields: {sorted(fields)}")
    count = None
    for key, (dtype, shape) in fields.items():
        x = tensors[key]
        if not isinstance(x, torch.Tensor) or x.dtype != dtype:
            raise TypeError(f"{key} requires {dtype}")
        if x.ndim != len(shape) + 1 or x.shape[1:] != shape or not x.size(0):
            raise ValueError(f"{key} requires a nonempty batch followed by {shape}")
        if count is None:
            count = x.size(0)
        if x.size(0) != count:
            raise ValueError(f"Inconsistent batch size for {key}")
        if dtype == torch.float32:
            low, high = torch.aminmax(x)
            if not (low >= -1 and high <= 1):
                raise ValueError(f"{key} requires finite values in [-1, 1]")
        if dtype == torch.int64 and (x.min() < 0 or x.max() > 4):
            raise ValueError("Contrast class must be in [0, 4]")
        if dtype == torch.bool and not x.flatten(1).any(1).all():
            raise ValueError("Each mask must include at least one pixel")
    return count


def read_tensors(path, *, training):
    with np.load(path, allow_pickle=False) as data:
        if len(data.files) != len(set(data.files)):
            raise ValueError("Duplicate NPZ fields")
        tensors = {key: torch.from_numpy(data[key]) for key in data.files}
    validate_tensors(tensors, training=training)
    return tensors


def load_weights(model, path):
    """Support raw state dictionaries, training snapshots and legacy sequences."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(state, (list, tuple)) and state:
        state = state[0]
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    if (
        not isinstance(state, dict)
        or not state
        or not all(
            isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in state.items()
        )
    ):
        raise ValueError("Expected a model state dictionary")
    if all(k.startswith("module.") for k in state):
        state = {k.removeprefix("module."): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
