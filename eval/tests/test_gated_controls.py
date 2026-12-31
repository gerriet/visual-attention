"""Unit tests for the H2-controls scorers (eval/gated_recognition.py --controls)."""

import math
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import gated_recognition as gr


class TestMotRecall(unittest.TestCase):
    def gt(self):
        # track 1 present frames 0-3 (window 0 = frames 0-1, window 1 = frames 2-3); track 2 only frame 0
        return {0: {1: (0, 0, 10, 100), 2: (100, 0, 10, 50)}, 1: {1: (0, 0, 10, 100)},
                2: {1: (0, 0, 10, 100)}, 3: {1: (0, 0, 10, 100)}}

    def test_one_hit_in_a_window_recovers_the_window(self):
        dets = {1: [(0, 0, 10, 100)]}           # only frame 1: window 0 of track 1
        # track 1: 1 of 2 windows; track 2 (frame 0 only): 0 of 1 -> mean(0.5, 0)
        self.assertAlmostEqual(gr.mot_recall(self.gt(), dets, 0.3, fps=2), 0.25)

    def test_detection_must_match_in_the_same_frame(self):
        dets = {5: [(0, 0, 10, 100)]}           # right place, no GT frame
        self.assertEqual(gr.mot_recall(self.gt(), dets, 0.3, fps=2), 0.0)

    def test_min_height_drops_small_ground_truth(self):
        dets = {0: [(0, 0, 10, 100)], 2: [(0, 0, 10, 100)]}
        self.assertAlmostEqual(gr.mot_recall(self.gt(), dets, 0.3, fps=2, min_height=80), 1.0)

    def test_precision(self):
        dets = {0: [(0, 0, 10, 100), (500, 500, 10, 10)]}
        self.assertAlmostEqual(gr.mot_precision(self.gt(), dets, 0.3), 0.5)
        self.assertTrue(math.isnan(gr.mot_precision(self.gt(), {}, 0.3)))


class TestAggregate(unittest.TestCase):
    def test_random_arms_report_mean_and_sd_deterministic_arms_median_ms(self):
        runs = [{"recall_03": 0.2, "total_ms": 10.0}, {"recall_03": 0.4, "total_ms": 30.0}]
        random_arm = gr.aggregate(runs, False)
        self.assertAlmostEqual(random_arm["recall_03"], 0.3)
        self.assertAlmostEqual(random_arm["recall_03_sd"], math.sqrt(0.02))
        fixed = gr.aggregate(runs + [{"recall_03": 0.2, "total_ms": 20.0}], True)
        self.assertEqual(fixed["total_ms"], 20.0)
        self.assertEqual(fixed["recall_03"], 0.2)


if __name__ == "__main__":
    unittest.main()
