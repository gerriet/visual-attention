"""The length-matched `@k` control rows of scanpath_vs_human.py (EVAL-4): they
must come with a clean run, not only after --refresh-field."""

import argparse
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

import scanpath_vs_human as svh

SIZE = (64, 48)


def _humans(n_observers=4, length=10, seed=0):
    rng = np.random.RandomState(seed)
    return [[(float(rng.randint(0, SIZE[0])), float(rng.randint(0, SIZE[1]))) for _ in range(length)]
            for _ in range(n_observers)]


class TestLengthMatchedArms(unittest.TestCase):
    def setUp(self):
        self.saliency = np.random.RandomState(1).rand(SIZE[1], SIZE[0])
        self.field = [(10.0, 10.0), (30.0, 20.0), (50.0, 30.0), (20.0, 40.0)]

    def test_all_five_arms_at_the_models_length(self):
        arms = svh.length_matched_arms(self.field, self.saliency, _humans(), SIZE, n_max=10, seed=0)
        self.assertEqual(set(arms), {"inter-observer@k", "thesis-field@k", "thesis-wta@k", "center@k", "random@k"})

    def test_none_when_the_field_is_too_short_or_observers_too_few(self):
        self.assertEqual(svh.length_matched_arms(self.field[:1], self.saliency, _humans(), SIZE, 10, 0), {})
        self.assertEqual(svh.length_matched_arms(self.field, self.saliency, _humans(1), SIZE, 10, 0), {})
        # observers with fewer than k fixations do not count
        self.assertEqual(svh.length_matched_arms(self.field, self.saliency, _humans(length=3), SIZE, 10, 0), {})

    def test_deterministic_for_a_seed(self):
        a = svh.length_matched_arms(self.field, self.saliency, _humans(), SIZE, 10, 5)
        b = svh.length_matched_arms(self.field, self.saliency, _humans(), SIZE, 10, 5)
        self.assertEqual(a, b)


class TestFreshRun(unittest.TestCase):
    def test_clean_run_writes_the_k_rows(self):
        from datasets import mit1003
        with tempfile.TemporaryDirectory() as out:
            stimulus = os.path.join(out, "stim.jpeg")
            Image.new("RGB", SIZE, (120, 120, 120)).save(stimulus)
            args = argparse.Namespace(
                binary="unused", out=os.path.join(out, "res"), config="c", attend_config="a", profile=[],
                no_operators=True, resume=False, refresh_field=False, limit=0, sample_seed=0, n=10,
                samples=2, seed=0, json=False)
            saliency = np.random.RandomState(1).rand(SIZE[1], SIZE[0])
            field = [(10.0, 10.0), (30.0, 20.0), (50.0, 30.0), (20.0, 40.0)]
            with mock.patch.object(mit1003, "available", return_value=True), \
                    mock.patch.object(mit1003, "scanpaths_available", return_value=True), \
                    mock.patch.object(mit1003, "iter_stimuli",
                                      return_value=iter([(Path(stimulus), None, None)])), \
                    mock.patch.object(mit1003, "iter_scanpaths",
                                      side_effect=lambda stem, size: iter(enumerate(_humans()))), \
                    mock.patch.object(svh, "pipeline_map", return_value=(saliency, field)), \
                    mock.patch.object(svh, "objectfile_path", return_value=field):
                svh.run_mit1003(args)
            with open(os.path.join(args.out, "rows.json")) as fh:
                rows = json.load(fh)
        row = rows["stim"]
        for arm in ("inter-observer@k", "thesis-field@k", "thesis-wta@k", "center@k", "random@k"):
            self.assertIn(arm, row)
        self.assertEqual(row["_field_fixations"], 4)


if __name__ == "__main__":
    unittest.main()
