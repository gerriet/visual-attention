"""The COCO-Search18 category prior must be a density, not a mask."""

import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

import coco_search


class FakeAdapter:
    def __init__(self, path):
        self.path = path

    def image_path(self, record):
        return self.path


class TestBuildPriors(unittest.TestCase):
    def test_sparse_targets_give_a_smooth_density(self):
        # 200 targets scattered around one spot. Blurring them as 8-bit points
        # rounded nearly everything to zero: 2-4 grey levels, a mask.
        rng = np.random.default_rng(3)
        with tempfile.TemporaryDirectory() as tmp:
            image = Path(tmp) / "image.png"
            Image.new("L", (1680, 1050)).save(image)
            records = [{"task": "cup", "bbox": [x, y, 100, 100]}
                       for x, y in zip(rng.normal(500, 150, 200), rng.normal(400, 100, 200))]
            paths = coco_search.build_priors(records, os.path.join(tmp, "p"), FakeAdapter(image))
            prior = np.asarray(Image.open(paths["cup"]), dtype=float)
        self.assertGreater(len(np.unique(prior)), 100)
        self.assertEqual(prior.max(), 255)
        # The peak is where the targets are, and it falls off with distance.
        y, x = np.unravel_index(prior.argmax(), prior.shape)
        self.assertAlmostEqual(x / prior.shape[1], 550 / 1680, delta=0.06)
        self.assertAlmostEqual(y / prior.shape[0], 450 / 1050, delta=0.06)
        self.assertLess(prior[-1, -1], 10)


if __name__ == "__main__":
    unittest.main()
