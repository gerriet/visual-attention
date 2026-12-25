"""H7 baselines: picking rules of the new arms, the delivery-coverage metric,
and the generator's --colours option."""

import json
import os
import random
import subprocess
import sys
import tempfile
import unittest

from h7_baselines import (colour_picks, crop_source_box, delivery, location_decay_picks, mock_accuracy,
                          motion_picks, pad_picks, random_picks)
from vlm_video import location_picks, make_questions

GENERATOR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                         "tools", "make_dynamic_scene.py")

# One object fixated at frame 0, again after it moved 300 px, then a newcomer
# where it first stood.
PATH = [{"frame": 0, "x": 100, "y": 100}, {"frame": 5, "x": 400, "y": 100}, {"frame": 30, "x": 110, "y": 100}]


class TestLocationDecay(unittest.TestCase):
    def test_never_forgetting_equals_the_existing_rule(self):
        self.assertEqual(location_decay_picks(PATH, 5, 96, None), location_picks(PATH, 5, 96))

    def test_a_forgetting_memory_admits_the_old_place_again(self):
        self.assertEqual([p[0] for p in location_decay_picks(PATH, 5, 96, 10)], [0, 5, 30])

    def test_memory_still_blocks_within_its_window(self):
        path = PATH[:1] + [{"frame": 3, "x": 105, "y": 100}]
        self.assertEqual(len(location_decay_picks(path, 5, 96, 10)), 1)

    def test_budget_caps(self):
        self.assertEqual(len(location_decay_picks(PATH, 1, 96, 10)), 1)


class TestColourKeyed(unittest.TestCase):
    def path(self, colours):
        return [{"frame": i, "x": 10 * i, "y": 0, "rgb": c} for i, c in enumerate(colours)]

    def test_one_crop_per_new_colour_bin_wherever_it_is(self):
        picks = colour_picks(self.path([[230, 60, 60], [60, 200, 60], [231, 61, 61]]), 5, 32)
        self.assertEqual([p[0] for p in picks], [0, 1])

    def test_background_fixations_are_skipped(self):
        picks = colour_picks(self.path([None, [230, 60, 60]]), 5, 32)
        self.assertEqual([p[0] for p in picks], [1])

    def test_same_colour_collapses_to_one_crop(self):
        self.assertEqual(len(colour_picks(self.path([[70, 110, 240]] * 6), 6, 32)), 1)

    def test_wide_bins_merge_similar_colours(self):
        path = self.path([[230, 60, 60], [220, 110, 30]])
        self.assertEqual(len(colour_picks(path, 5, 16)), 2)
        self.assertEqual(len(colour_picks(path, 5, 128)), 1)


class TestMotionRandomPad(unittest.TestCase):
    def test_motion_takes_largest_new_blob_one_per_frame(self):
        blobs = {1: [(10, 100, 100), (50, 500, 500)], 2: [(60, 510, 505), (20, 900, 100)], 3: [(5, 900, 110)]}
        self.assertEqual(motion_picks(blobs, 5, 96), [(1, 500, 500), (2, 900, 100)])

    def test_random_picks_are_in_range_time_ordered_and_reproducible(self):
        a = random_picks(40, 1280, 960, 6, random.Random(1))
        self.assertEqual(a, random_picks(40, 1280, 960, 6, random.Random(1)))
        self.assertEqual(a, sorted(a))
        self.assertTrue(all(0 <= f < 40 and 0 <= x <= 1280 and 0 <= y <= 960 for f, x, y in a))

    def test_pad_fills_to_budget_and_keeps_own_picks_first(self):
        own = [(3, 10, 10)]
        padded = pad_picks(own, 4, 40, 1280, 960, random.Random(0))
        self.assertEqual((len(padded), padded[0]), (4, own[0]))
        self.assertEqual(len(pad_picks(own * 5, 4, 40, 1280, 960, random.Random(0))), 5)  # never trims


def gt_two():
    pos = lambda x, y: [{"frame": 0, "x": x, "y": y, "visible": True}]  # noqa: E731
    return {"width": 1280, "height": 960, "frames": 1,
            "objects": [{"id": 0, "tag": "K7", "color": "red", "tag_box": [11, 5], "positions": pos(300, 300)},
                        {"id": 1, "tag": "A3", "color": "red", "tag_box": [11, 5], "positions": pos(900, 700)}]}


class TestDelivery(unittest.TestCase):
    def view(self, x, y, scale=1.0, side=192):
        return {"frame": 0, "source_box": crop_source_box(1280, 960, x, y, side), "scale": scale}

    def test_crop_box_stays_inside_the_frame(self):
        self.assertEqual(crop_source_box(1280, 960, 5, 5, 192), (0, 0, 192, 192))
        self.assertEqual(crop_source_box(1280, 960, 1270, 950, 192), (1088, 768, 1280, 960))

    def test_coverage_counts_distinct_objects_and_wasted_counts_useless_crops(self):
        views = [self.view(300, 300), self.view(305, 302), self.view(100, 800)]
        d = delivery(gt_two(), views, 5)
        self.assertEqual((d["coverage"], d["crops"], d["wasted"]), (0.5, 3, 2))  # duplicate + empty

    def test_both_objects_delivered(self):
        d = delivery(gt_two(), [self.view(300, 300), self.view(900, 700)], 5)
        self.assertEqual((d["coverage"], d["wasted"]), (1.0, 0))

    def test_downsampled_view_does_not_deliver(self):
        full = {"frame": 0, "source_box": (0, 0, 1280, 960), "scale": 0.3}
        self.assertEqual(delivery(gt_two(), [full], 5)["coverage"], 0.0)

    def test_extra_views_deliver_but_are_not_counted_as_crops(self):
        full = {"frame": 0, "source_box": (0, 0, 1280, 960), "scale": 1.0}
        d = delivery(gt_two(), [self.view(300, 300)], 5, extra_views=[full])
        self.assertEqual((d["coverage"], d["wasted"], d["crops"]), (1.0, 1, 1))

    def test_clipped_code_is_not_delivered(self):
        d = delivery(gt_two(), [{"frame": 0, "source_box": (306, 280, 498, 472), "scale": 1.0}], 5)
        self.assertEqual(d["coverage"], 0.0)

    def test_mock_accuracy_equals_coverage_in_both_question_modes(self):
        for mode in ("colour", "presence"):
            self.assertEqual(mock_accuracy(gt_two(), [0], 3, mode), 0.5)
            self.assertEqual(mock_accuracy(gt_two(), [0, 1], 3, mode), 1.0)
            self.assertEqual(mock_accuracy(gt_two(), [], 3, mode), 0.0)

    def test_presence_questions_use_codes_in_no_object(self):
        for q in make_questions(gt_two(), 1, "presence"):
            self.assertEqual(len(q["choices"]), 4)
            self.assertEqual([c for c in q["choices"] if c in ("K7", "A3")], [q["answer"]])


class TestGeneratorColours(unittest.TestCase):
    def gt(self, *flags):
        with tempfile.TemporaryDirectory() as d:
            subprocess.run([sys.executable, GENERATOR, "--out", d, "--frames", "3", "--width", "320", "--height", "240",
                            "--tags", "--seed", "4", *flags], check=True, stdout=subprocess.DEVNULL)
            return json.load(open(os.path.join(d, "gt.json")))

    def test_same_colour_one_colour_distinct_codes_same_motion(self):
        base, same = self.gt("--objects", "6"), self.gt("--objects", "6", "--colours", "1")
        self.assertEqual(len({o["color"] for o in same["objects"]}), 1)
        self.assertEqual(len({o["tag"] for o in same["objects"]}), 6)
        self.assertEqual([o["positions"] for o in base["objects"]], [o["positions"] for o in same["objects"]])
        self.assertEqual([o["tag"] for o in base["objects"]], [o["tag"] for o in same["objects"]])

    def test_two_colours_balanced(self):
        colours = [o["color"] for o in self.gt("--objects", "12", "--colours", "2")["objects"]]
        self.assertEqual(sorted(colours.count(c) for c in set(colours)), [6, 6])

    def test_twelve_distinct_colours_possible(self):
        self.assertEqual(len({o["color"] for o in self.gt("--objects", "12")["objects"]}), 12)


if __name__ == "__main__":
    unittest.main()
