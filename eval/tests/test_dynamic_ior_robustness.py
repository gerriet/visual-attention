"""Unit tests for the H1 robustness probe (eval/dynamic_ior_robustness.py)."""

import os
import random
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import dynamic_ior_robustness as rb


def gt_scene(onsets, frames=12):
    """Objects far apart on a line, object i visible from onsets[i]."""
    objs = []
    for i, on in enumerate(onsets):
        objs.append({"id": i, "positions": [
            {"frame": f, "x": 40 + 80 * i, "y": 50, "visible": f >= on} for f in range(frames)]})
    return {"frames": frames, "objects": objs}


def look_at(gt, oid, f):
    p = gt["objects"][oid]["positions"][f]
    return {"frame": f, "x": p["x"], "y": p["y"]}


class TestOnsetLatency(unittest.TestCase):
    def test_none_without_late_objects(self):
        gt = gt_scene([0, 0])
        self.assertEqual(rb.onset_latency(gt, [look_at(gt, 0, 0)], 28.0), (None, None))

    def test_only_late_objects_count(self):
        gt = gt_scene([0, 3, 6])
        scan = [look_at(gt, 0, 0), look_at(gt, 1, 5), look_at(gt, 2, 6)]
        lat, cens = rb.onset_latency(gt, scan, 28.0)
        self.assertAlmostEqual(lat, (2 + 0) / 2)  # object 1: 5-3, object 2: 6-6; object 0 ignored
        self.assertEqual(cens, 0.0)

    def test_never_attended_is_censored_at_clip_end(self):
        gt = gt_scene([0, 4])
        lat, cens = rb.onset_latency(gt, [look_at(gt, 0, 0)], 28.0)
        self.assertEqual(lat, 12 - 4)
        self.assertEqual(cens, 1.0)

    def test_first_fixation_counts_not_later_ones(self):
        gt = gt_scene([0, 2])
        scan = [look_at(gt, 1, 3), look_at(gt, 1, 4)]
        self.assertEqual(rb.onset_latency(gt, scan, 28.0)[0], 1.0)


class TestFloors(unittest.TestCase):
    def test_closed_form(self):
        self.assertEqual(rb.closed_form_latency_floor(4), 1.5)
        self.assertEqual(rb.closed_form_latency_floor(1), 0.0)

    def test_novelty_first_attains_the_closed_form_floor(self):
        gt = gt_scene([0, 0, 0, 0])
        m = rb.full_score(gt, rb.oracle_scanpath(gt, "novelty-first"), 28.0)
        self.assertAlmostEqual(m["mean_latency"], rb.closed_form_latency_floor(4))
        self.assertEqual(m["coverage"], 1.0)

    def test_novelty_first_has_zero_onset_latency_when_arrivals_are_spaced(self):
        gt = gt_scene([0, 0, 5, 8])
        m = rb.full_score(gt, rb.oracle_scanpath(gt, "novelty-first"), 28.0)
        self.assertEqual(m["onset_latency"], 0.0)


class TestOracles(unittest.TestCase):
    def test_round_robin_cycles_in_id_order(self):
        gt = gt_scene([0, 0, 0])
        order = [e["label"] for e in rb.oracle_scanpath(gt, "round-robin")]
        self.assertEqual(order, [0, 1, 2] * 4)

    def test_round_robin_skips_invisible_and_keeps_cycling(self):
        gt = gt_scene([0, 0, 3], frames=8)
        order = [e["label"] for e in rb.oracle_scanpath(gt, "round-robin")]
        self.assertEqual(order[:3], [0, 1, 0])  # object 2 not yet visible
        self.assertIn(2, order[3:])

    def test_round_robin_minimises_staleness_vs_random(self):
        gt = gt_scene([0, 0, 0, 0], frames=40)
        rr = rb.full_score(gt, rb.oracle_scanpath(gt, "round-robin"), 28.0)["staleness"]
        rnd = rb.full_score(gt, rb.oracle_scanpath(gt, "random-object", random.Random(1)), 28.0)["staleness"]
        self.assertLess(rr, rnd)

    def test_random_object_only_fixates_visible_objects_and_is_seeded(self):
        gt = gt_scene([0, 6], frames=10)
        a = rb.oracle_scanpath(gt, "random-object", random.Random(3))
        b = rb.oracle_scanpath(gt, "random-object", random.Random(3))
        self.assertEqual(a, b)
        self.assertTrue(all(e["label"] == 0 for e in a if e["frame"] < 6))
        self.assertEqual(len(a), 10)

    def test_unknown_policy(self):
        with self.assertRaises(ValueError):
            rb.oracle_scanpath(gt_scene([0]), "best")

    def test_gap_fraction(self):
        self.assertAlmostEqual(rb.gap_fraction(2.0, 4.0, 1.0), 2 / 3)
        self.assertEqual(rb.gap_fraction(1.0, 4.0, 1.0), 1.0)
        self.assertEqual(rb.gap_fraction(4.0, 4.0, 1.0), 0.0)
        self.assertIsNone(rb.gap_fraction(1.0, 1.0, 1.0))


class TestArms(unittest.TestCase):
    def test_keys_are_unique_and_cover_the_radius_sweep(self):
        table = rb.arm_table()
        for name, arms in table.items():
            keys = [k for k, _, _ in arms]
            self.assertEqual(len(keys), len(set(keys)), name)
        plain = {k for k, _, _ in table["plain"]}
        for r in rb.RADII:
            self.assertIn(rb.key_for("spatial-ior", "plain", r), plain)
            self.assertIn(rb.key_for("spatial-ior-mc", "plain", r), plain)
        self.assertIn(rb.key_for("object-ior", "id"), {k for k, _, _ in table["id"]})

    def test_study_radii_are_in_the_grid(self):
        for r in (18, 20, 60):
            self.assertIn(r, rb.RADII)

    def test_cells_cover_regimes_ladder_and_onset(self):
        for name in ("standard", "fast", "occlusion", "occlusion-slow", "speed-3", "speed-40", "late-n6-s6",
                     "late-n10-s40"):
            self.assertIn(name, rb.CELLS)
        self.assertIn("--late", rb.CELLS["late-n10-s20"]["scene"])


if __name__ == "__main__":
    unittest.main()
