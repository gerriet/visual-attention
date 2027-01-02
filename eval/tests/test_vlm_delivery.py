"""What an arm sends, checked on pixels.

The two VLM harnesses decide everything about an image from its record (which
region of the source it shows, at what scale): whether the target was
delivered, what it costs, and what the mock answers. Their --check used to
assert only consequences of those records, so a crop that was black, cut from
the wrong place or taken from another frame passed it
(docs/review-2026-12/BUGS.md, section 6). These tests cover the comparison with
the source that --check now makes, and each kind of wrong image it has to
reject.
"""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import vlm_frontend
import vlm_video
from vlm_backends import create_backend
from vlm_frontend import (RESAMPLED_TOLERANCE, delivery_failures, make_view, target_shown, target_visible,
                          view_error, view_shows_source)
from vlm_video import check_failures, read_code, read_delivered

try:
    from PIL import Image, ImageDraw
except ImportError:
    Image = None

GENERATOR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                         "tools", "make_dynamic_scene.py")


def textured(size, seed=0):
    """An image with structure everywhere, so that any two different regions
    of it differ: a grid of rectangles in seeded colours."""
    import random
    rng = random.Random(seed)
    image = Image.new("RGB", size, (30, 30, 30))
    draw = ImageDraw.Draw(image)
    for y in range(0, size[1], 16):
        for x in range(0, size[0], 16):
            draw.rectangle([x, y, x + 11, y + 11], fill=tuple(rng.randrange(40, 256) for _ in range(3)))
    return image


@unittest.skipIf(Image is None, "needs PIL (eval venv)")
class TestViewShowsSource(unittest.TestCase):
    def setUp(self):
        self.native = textured((400, 300))
        self.box = (120, 80, 216, 176)

    def crop(self, box=None, image=None, scale=1.0):
        box = box or self.box
        return make_view(image if image is not None else self.native.crop(box), box, scale)

    def test_an_exact_cut_out_is_faithful(self):
        self.assertEqual(view_error(self.crop(), self.native), 0.0)
        self.assertTrue(view_shows_source(self.crop(), self.native))

    def test_a_crop_cut_one_pixel_off_is_not(self):
        x0, y0, x1, y1 = self.box
        shifted = self.native.crop((x0 + 1, y0, x1 + 1, y1))
        self.assertFalse(view_shows_source(self.crop(image=shifted), self.native))

    def test_a_black_crop_is_not(self):
        black = Image.new("RGB", (96, 96))
        self.assertFalse(view_shows_source(self.crop(image=black), self.native))

    def test_a_crop_from_another_image_is_not(self):
        other = textured((400, 300), seed=1).crop(self.box)
        self.assertFalse(view_shows_source(self.crop(image=other), self.native))

    def test_an_image_whose_size_contradicts_the_recorded_scale_is_not(self):
        half = self.native.crop(self.box).resize((48, 48), Image.LANCZOS)
        self.assertEqual(view_error(self.crop(image=half), self.native), float("inf"))
        self.assertTrue(view_shows_source(self.crop(image=half, scale=0.5), self.native))

    def test_a_resampled_view_is_compared_within_a_tolerance(self):
        whole = (0, 0, 400, 300)
        lanczos = self.native.resize((200, 150), Image.LANCZOS)
        self.assertEqual(view_error(make_view(lanczos, whole, 0.5), self.native), 0.0)
        # Another filter is the same content, a few tenths of a grey level off.
        bicubic = make_view(self.native.resize((200, 150), Image.BICUBIC), whole, 0.5)
        self.assertGreater(view_error(bicubic, self.native), 0.0)
        self.assertTrue(view_shows_source(bicubic, self.native))
        # Another image at the right size is not.
        other = make_view(textured((400, 300), seed=1).resize((200, 150), Image.LANCZOS), whole, 0.5)
        self.assertGreater(view_error(other, self.native), 10 * RESAMPLED_TOLERANCE)
        self.assertFalse(view_shows_source(other, self.native))

    def test_a_box_restricts_the_comparison_to_the_target(self):
        # Paint over the target only: a small part of the view, which the mean
        # over the whole view of a resampled image would let through.
        whole, target = (0, 0, 400, 300), (200, 120, 226, 146)
        spoiled = self.native.copy()
        ImageDraw.Draw(spoiled).rectangle(target, fill=(30, 30, 30))
        view = make_view(spoiled.resize((200, 150), Image.LANCZOS), whole, 0.5)
        self.assertLess(view_error(view, self.native), RESAMPLED_TOLERANCE)
        self.assertFalse(view_shows_source(view, self.native, target))
        self.assertTrue(view_shows_source(view, self.native, (40, 40, 66, 66)))

    def test_a_box_outside_the_view_is_not_shown(self):
        self.assertEqual(view_error(self.crop(), self.native, (300, 200, 320, 220)), float("inf"))


@unittest.skipIf(Image is None, "needs PIL (eval venv)")
class TestTargetShown(unittest.TestCase):
    """vlm_frontend: the rule (`target_visible`) against the pixels (`target_shown`)."""

    def setUp(self):
        self.image, self.item = vlm_frontend.synthetic_item({})
        self.boxes = self.item["target_boxes"]
        (x0, y0, x1, y1), = self.boxes
        self.window = (x0 - 100, y0 - 100, x1 + 100, y1 + 100)

    def test_a_true_crop_on_the_target_is_delivered_and_shown(self):
        views = [make_view(self.image.crop(self.window), self.window, 1.0)]
        self.assertTrue(target_visible(views, self.boxes, 24))
        self.assertTrue(target_shown(views, self.image, self.boxes, 24))

    def test_the_rule_cannot_tell_a_misplaced_crop_and_the_pixels_can(self):
        x0, y0, x1, y1 = self.window
        elsewhere = self.image.crop((x0 - 400, y0, x1 - 400, y1))
        for wrong in (elsewhere, Image.new("RGB", elsewhere.size)):
            views = [make_view(wrong, self.window, 1.0)]
            self.assertTrue(target_visible(views, self.boxes, 24))  # the record is all the rule sees
            self.assertFalse(target_shown(views, self.image, self.boxes, 24))

    def test_the_size_threshold_is_still_the_rules(self):
        # A faithful downsample shows the target's pixels, too small: not delivered.
        small = make_view(self.image.resize((400, 300), Image.LANCZOS), (0, 0, 1600, 1200), 0.25)
        self.assertTrue(view_shows_source(small, self.image, self.boxes[0]))
        self.assertFalse(target_shown([small], self.image, self.boxes, 24))
        self.assertIsNone(target_shown([small], self.image, None, 24))

    def test_the_arms_the_harness_builds_are_faithful_and_a_shifted_crop_is_caught(self):
        params = {"k": 3, "fovea_side": 336, "global_side": 512, "full_max_side": 1512}
        (x0, y0, x1, y1), = self.boxes
        fixations = [((x0 + x1) / 2, (y0 + y1) / 2, 1.0), (300.0, 300.0, 0.5)]

        def build():
            return vlm_frontend.build_arms(self.image, fixations, params, oracle_boxes=self.boxes, seed="demo")

        for arm, views in build().items():
            self.assertEqual([view_shows_source(v, self.image) for v in views], [True] * len(views), arm)
        self.assertTrue(target_shown(build()["fovea"], self.image, self.boxes, 24))

        # The delivery error the old --check could not see: every crop cut 400 px
        # to the left of where its record says.
        def misplaced(image, source_box, scale):
            if scale == 1.0 and image.size != self.image.size:
                bx0, by0, bx1, by1 = source_box
                image = self.image.crop((bx0 - 400, by0, bx1 - 400, by1))
            return make_view(image, source_box, scale)

        with mock.patch.object(vlm_frontend, "make_view", misplaced):
            arms = build()
        self.assertTrue(target_visible(arms["fovea"], self.boxes, 24))
        self.assertFalse(target_shown(arms["fovea"], self.image, self.boxes, 24))
        self.assertGreater(sum(1 for v in arms["fovea"] if not view_shows_source(v, self.image)), 0)


class TestFrontendDeliveryFailures(unittest.TestCase):
    def row(self, **fovea):
        good = {"target_visible": True, "target_shown": True, "unfaithful_views": 0}
        return {"fovea": dict(good, **fovea),
                "uniform": {"target_visible": False, "target_shown": False, "unfaithful_views": 0},
                "item": {"question_id": None}}

    def test_nothing_to_report_when_every_image_is_what_its_record_says(self):
        self.assertEqual(delivery_failures([self.row()]), [])

    def test_an_unfaithful_image_is_reported(self):
        failures = delivery_failures([self.row(unfaithful_views=2)])
        self.assertEqual(len(failures), 1)
        self.assertIn("2 image(s) of the fovea arm", failures[0])

    def test_delivered_by_the_rule_but_not_on_pixels_is_reported(self):
        failures = delivery_failures([self.row(target_shown=False)])
        self.assertEqual(len(failures), 1)
        self.assertIn("pixels do not show it", failures[0])

    def test_rows_that_were_never_compared_do_not_pass(self):
        row = self.row()
        del row["fovea"]["unfaithful_views"], row["fovea"]["target_shown"]
        self.assertEqual(len(delivery_failures([row])), 2)


TAG_SIZE = 20
RADIUS = 44


def generate(out, seed, *flags):
    """A small scene of three disks; returns its ground truth."""
    subprocess.run([sys.executable, GENERATOR, "--out", out, "--frames", "6", "--objects", "3", "--width", "640",
                    "--height", "480", "--radius", str(RADIUS), "--speed", "30", "--seed", str(seed), *flags],
                   check=True, stdout=subprocess.DEVNULL)
    with open(os.path.join(out, "gt.json")) as fh:
        return json.load(fh)


def closest_pair(gt, frame):
    """(distance, first-drawn object, later-drawn object) of the two disks
    nearest to each other in `frame`."""
    import math
    objects = gt["objects"]
    return min((math.hypot(a["positions"][frame]["x"] - b["positions"][frame]["x"],
                           a["positions"][frame]["y"] - b["positions"][frame]["y"]), a["id"], b["id"])
               for i, a in enumerate(objects) for b in objects[i + 1:])


@unittest.skipIf(Image is None, "needs PIL (eval venv)")
class TestReadCode(unittest.TestCase):
    """vlm_video: the code is in the pixels of the crop, or it is not."""

    TAG_SIZE = TAG_SIZE

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.scene = os.path.join(cls.tmp.name, "scene")
        cls.plain = os.path.join(cls.tmp.name, "plain")
        # Seed 6: no two disks come near each other in any of the six frames.
        cls.gt = generate(cls.scene, 6, "--tags", "--tag-size", str(TAG_SIZE))
        generate(cls.plain, 6)
        cls.frames = vlm_video.Frames(cls.scene)
        cls.codes = [o["tag"] for o in cls.gt["objects"]]

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def crop(self, obj, frame=0, image=None, side=128):
        p = obj["positions"][frame]
        return vlm_video.crop_view(image if image is not None else self.frames(frame), frame, p["x"], p["y"], side)

    def test_the_scene_is_usable_for_these_tests(self):
        # Three objects with three different codes and colours, no disk touching
        # another in any frame, every object well away three frames later:
        # otherwise the cases below prove nothing.
        self.assertEqual(len(set(self.codes)), 3)
        self.assertEqual(len({o["color"] for o in self.gt["objects"]}), 3)
        for frame in range(6):
            self.assertGreater(closest_pair(self.gt, frame)[0], 2 * RADIUS)
        for obj in self.gt["objects"]:
            a, b = obj["positions"][0], obj["positions"][3]
            self.assertGreater(abs(a["x"] - b["x"]) + abs(a["y"] - b["y"]), 40)

    def test_reads_each_code_off_a_native_crop_and_off_the_whole_frame(self):
        for obj in self.gt["objects"]:
            self.assertEqual(read_code(self.crop(obj), obj, self.codes, self.TAG_SIZE), obj["tag"])
            whole = vlm_video.scaled_view(self.frames(0), 0, 1.0)
            self.assertEqual(read_code(whole, obj, self.codes, self.TAG_SIZE), obj["tag"])

    def test_the_answer_comes_from_the_pixels_not_from_the_candidates(self):
        # Without the object's own code among the candidates nothing matches.
        obj = self.gt["objects"][0]
        others = [c for c in self.codes if c != obj["tag"]] + ["E3", "F3"]
        self.assertIsNone(read_code(self.crop(obj), obj, others, self.TAG_SIZE))

    def test_reads_nothing_off_a_wrong_image(self):
        obj, other = self.gt["objects"][0], self.gt["objects"][1]
        true_crop = self.crop(obj)
        size = true_crop["image"].size
        x0, y0, x1, y1 = true_crop["source_box"]
        wrong = {
            "black": Image.new("RGB", size),
            "shifted by 6 px": self.frames(0).crop((x0 + 6, y0, x1 + 6, y1)),
            "three frames later": self.frames(3).crop((x0, y0, x1, y1)),
            "another object": self.crop(other)["image"],
            "a scene without codes": vlm_video.Frames(self.plain)(0).crop((x0, y0, x1, y1)),
        }
        for what, image in wrong.items():
            view = dict(make_view(image, true_crop["source_box"], 1.0), frame=0)
            self.assertIsNone(read_code(view, obj, self.codes, self.TAG_SIZE), what)

    def test_does_not_read_a_resampled_view(self):
        obj = self.gt["objects"][0]
        half = vlm_video.scaled_view(self.frames(0), 0, 0.5)
        self.assertIsNone(read_code(half, obj, self.codes, self.TAG_SIZE))

    def test_read_delivered_separates_not_delivered_from_not_in_the_pixels(self):
        obj = self.gt["objects"][0]
        true_crop = self.crop(obj)
        black = dict(make_view(Image.new("RGB", true_crop["image"].size), true_crop["source_box"], 1.0), frame=0)
        half = vlm_video.scaled_view(self.frames(0), 0, 0.5)
        elsewhere = vlm_video.crop_view(self.frames(0), 0, 0, 0, 64)
        args = (obj, self.codes, 10, self.TAG_SIZE)
        self.assertIs(read_delivered([half, true_crop], *args), True)
        # By the rule the black crop delivers the code as well as the true one.
        self.assertTrue(vlm_video.delivered([black], obj, 10))
        self.assertIs(read_delivered([half, black], *args), False)
        self.assertIs(read_delivered([black, true_crop], *args), True)
        self.assertIsNone(read_delivered([half, elsewhere], *args))

    def test_the_oracle_arm_as_built_delivers_every_code_and_a_wrong_frame_does_not(self):
        params = {"k": 3, "crop_side": 128, "global_side": 256, "frames_shown": 2, "full_max_side": 640}
        picks = {"oracle": vlm_video.oracle_picks(self.gt, 3)}
        wanted = ["oracle", "frames-full", "frames-uniform"]
        backend = create_backend("mock")

        def faults_and_readings(arms):
            native = vlm_video.Frames(self.scene)
            faults = {arm: sum(1 for v in views if not view_shows_source(v, native(v["frame"])))
                      for arm, views in arms.items()}
            read = [read_delivered(arms["oracle"], obj, self.codes, 10, self.TAG_SIZE) for obj in self.gt["objects"]]
            return faults, read

        arms = vlm_video.build_arms(vlm_video.Frames(self.scene), self.gt, picks, wanted, backend, params)
        self.assertEqual(faults_and_readings(arms),
                         ({"frames-full": 0, "frames-uniform": 0, "oracle": 0}, [True, True, True]))

        # The delivery error the old --check could not see: the crops are cut
        # from another frame than the one their record names.
        class WrongFrame(vlm_video.Frames):
            def __call__(self, f):
                return super().__call__((f + 3) % 6)

        arms = vlm_video.build_arms(WrongFrame(self.scene), self.gt, picks, wanted, backend, params)
        for obj in self.gt["objects"]:
            self.assertTrue(vlm_video.delivered(arms["oracle"], obj, 10))  # the rule still says delivered
        faults, read = faults_and_readings(arms)
        self.assertEqual(read, [False, False, False])
        self.assertTrue(all(n > 0 for n in faults.values()), faults)


@unittest.skipIf(Image is None, "needs PIL (eval venv)")
class TestCoveredObject(unittest.TestCase):
    """A disk that another disk covers. Found in January 2027 while --check was
    given a pixel comparison, and not in docs/review-2026-12/BUGS.md before:
    tools/make_dynamic_scene.py draws all codes after all disks, so the code of
    a covered disk is written on the disk that covers it, and the ground truth
    calls the covered disk visible. On development seeds 0-29 at the study's
    defaults this is the case for 4 of the oracle's 180 codes."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        # Seed 3: in frame 0 one disk lies almost on top of another.
        cls.gt = generate(cls.tmp.name, 3, "--tags", "--tag-size", str(TAG_SIZE))
        cls.frame = vlm_video.Frames(cls.tmp.name)(0)
        cls.codes = [o["tag"] for o in cls.gt["objects"]]
        distance, below, above = closest_pair(cls.gt, 0)
        cls.distance = distance
        cls.covered, cls.covering = cls.gt["objects"][below], cls.gt["objects"][above]

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def crop(self, obj):
        p = obj["positions"][0]
        return vlm_video.crop_view(self.frame, 0, p["x"], p["y"], 128)

    def test_the_pixels_do_not_show_the_covered_code_on_its_disk(self):
        self.assertLess(self.distance, RADIUS - 10)  # the covered disk's centre is under the other disk
        self.assertTrue(view_shows_source(self.crop(self.covered), self.frame))  # a faithful crop of that frame
        self.assertIsNone(read_code(self.crop(self.covered), self.covered, self.codes, TAG_SIZE))
        self.assertEqual(read_code(self.crop(self.covering), self.covering, self.codes, TAG_SIZE),
                         self.covering["tag"])

    def test_the_rule_calls_it_delivered_today(self):
        self.assertTrue(vlm_video.delivered([self.crop(self.covered)], self.covered, 10))
        self.assertIs(read_delivered([self.crop(self.covered)], self.covered, self.codes, 10, TAG_SIZE), False)

    @unittest.expectedFailure
    def test_a_code_under_another_disk_is_not_delivered(self):
        """Open: the legibility rule knows nothing of one disk covering
        another, and the scene's ground truth does not say it. Fails until
        either the rule or the generator accounts for it."""
        self.assertFalse(vlm_video.delivered([self.crop(self.covered)], self.covered, 10))


class TestVideoCheckFailures(unittest.TestCase):
    def state(self, unfaithful=0, read=True, keep_measures=True):
        question = {"object": 0, "correct": 1, "delivered": True}
        arm = {"accuracy": 1.0}
        if keep_measures:
            question["read_on_pixels"] = read
            arm["unfaithful_views"] = unfaithful
        summary = {"oracle": dict(arm), "frames-uniform": dict(arm, accuracy=0.0, unfaithful_views=0),
                   "scanpath": {}}
        if not keep_measures:
            del summary["frames-uniform"]["unfaithful_views"]
        return summary, [{"seed": 0, "arms": {"oracle": {"questions": [question]}}}]

    def test_passes_when_rule_and_pixels_agree(self):
        self.assertEqual(check_failures(*self.state()), [])

    def test_the_rule_based_tests_are_kept(self):
        summary, records = self.state()
        summary["oracle"]["accuracy"] = 0.5
        self.assertIn("oracle accuracy 0.500, expected 1.0", check_failures(summary, records))
        summary, records = self.state()
        summary["frames-uniform"]["accuracy"] = 1.0
        self.assertIn("frames-uniform read the codes as well as the oracle", check_failures(summary, records))

    def test_an_unfaithful_image_fails_it(self):
        failures = check_failures(*self.state(unfaithful=3))
        self.assertEqual(len(failures), 1)
        self.assertIn("3 image(s) of the oracle arm", failures[0])

    def test_a_code_that_is_not_in_the_pixels_fails_it(self):
        for read in (False, None):
            failures = check_failures(*self.state(read=read))
            self.assertEqual(len(failures), 1, read)
            self.assertIn("1 of the oracle's 1 codes", failures[0])

    def test_rows_of_a_harness_that_did_not_look_do_not_pass(self):
        self.assertEqual(len(check_failures(*self.state(keep_measures=False))), 3)


if __name__ == "__main__":
    unittest.main()
