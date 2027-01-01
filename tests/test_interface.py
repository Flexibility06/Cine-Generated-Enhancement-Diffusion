"""Contract and checkpoint tests using only temporary random arrays."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from examples.synthetic_input import generate
from tensor_io import load_weights, read_tensors, validate_tensors


class TensorContractTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        generate(self.root)
        self.conditions = read_tensors(self.root / "conditions.npz", training=False)

    def test_distinct_contracts(self):
        train = read_tensors(self.root / "training.npz", training=True)
        train["image_location_mask"] = torch.ones((1, 128, 128), dtype=torch.bool)
        self.assertEqual(validate_tensors(train, training=True), 1)
        with self.assertRaises(ValueError):
            validate_tensors(train, training=False)
        with self.assertRaises(ValueError):
            validate_tensors(self.conditions, training=True)
        train["image_location_mask"].zero_()
        with self.assertRaises(ValueError):
            validate_tensors(train, training=True)

    def test_malformed_inputs(self):
        for key, wrong in [
            ("cine_images", torch.zeros(1, 1, 19, 128, 128)),
            ("cine_images", torch.zeros(1, 1, 20, 128, 128, dtype=torch.float64)),
            ("closest_cine_image", torch.full((1, 1, 128, 128), float("nan"))),
            ("closest_cine_image", torch.full((1, 1, 128, 128), -1.1)),
            ("blood_pool_contrast_class", torch.tensor([5])),
            ("blood_pool_contrast_class", torch.tensor([0, 1])),
            ("blood_pool_contrast_class", torch.tensor([1.0])),
            ("extra", torch.tensor([1])),
        ]:
            with self.subTest(key=key), self.assertRaises((TypeError, ValueError)):
                validate_tensors({**self.conditions, key: wrong}, training=False)

    def test_no_pickled_arrays(self):
        path = self.root / "bad.npz"
        np.savez(path, values=np.asarray([{}], dtype=object))
        with self.assertRaises(ValueError):
            read_tensors(path, training=False)

    def test_strict_checkpoint_loading(self):
        model = torch.nn.Linear(3, 2)
        expected = {k: v.clone() for k, v in model.state_dict().items()}
        path = self.root / "weights.pt"
        for state in (
            expected,
            {"model": expected},
            [{"module." + k: v for k, v in expected.items()}],
        ):
            torch.save(state, path)
            copy = torch.nn.Linear(3, 2)
            load_weights(copy, path)
            torch.testing.assert_close(copy.state_dict(), expected)
        for invalid in (
            {"weight": expected["weight"]},
            {**expected, "other": torch.ones(1)},
            {**expected, "weight": torch.ones(1)},
        ):
            torch.save(invalid, path)
            with self.assertRaises(RuntimeError):
                load_weights(model, path)
