"""Unit tests for the MIT1003 I-DT fixation extraction (datasets/mit1003.py), M11.

Tests the fixation-detection logic directly (no scipy, no dataset), and the
.mat reader on files written in the archive's layout where scipy is available.
The handling of the fixation a trial starts with is at the end."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from datasets import mit1003

try:
    from scipy.io import savemat
except ImportError:
    savemat = None


def _cluster(cx, cy, n=60, jitter=2.0, seed=0):
    rng = np.random.RandomState(seed)
    return np.tile([cx, cy], (n, 1)) + rng.randn(n, 2) * jitter


class TestIDT(unittest.TestCase):
    size = (1024, 768)

    def test_two_dwells_with_saccade(self):
        samples = np.vstack([_cluster(300, 200, seed=1),
                             np.linspace([300, 200], [700, 550], 12),
                             _cluster(700, 550, seed=2)])
        fx = mit1003.idt_fixations(samples, self.size)
        self.assertEqual(len(fx), 2)
        self.assertLess(abs(fx[0][0] - 300), 8)
        self.assertLess(abs(fx[1][0] - 700), 8)

    def test_blink_separates_nearby_fixations(self):
        # Two nearby dwells split by a blink (NaN) must NOT merge — deleting the
        # blink samples and treating survivors as contiguous once fused them.
        samples = np.vstack([_cluster(300, 200, seed=1),
                             np.full((15, 2), np.nan),
                             _cluster(320, 210, seed=2)])
        self.assertEqual(len(mit1003.idt_fixations(samples, self.size)), 2)

    def test_offscreen_excursion_separates(self):
        samples = np.vstack([_cluster(300, 200, seed=1),
                             np.tile([5000, 5000], (15, 1)),  # off-screen
                             _cluster(320, 210, seed=2)])
        self.assertEqual(len(mit1003.idt_fixations(samples, self.size)), 2)

    def test_pure_saccade_yields_nothing(self):
        samples = np.linspace([0, 0], [1000, 700], 40)
        self.assertEqual(mit1003.idt_fixations(samples, self.size), [])


SIZE = (1024, 768)
CROSS = (SIZE[0] / 2, SIZE[1] / 2)


def _trial(first, second, seed=0):
    """A raw gaze stream as MIT1003 records a trial. The observer looks at a
    cross in the centre of the screen before the image appears, so the stream
    starts there; two dwells on the image follow."""
    return np.vstack([_cluster(*CROSS, seed=seed),
                      np.linspace(CROSS, first, 12),
                      _cluster(*first, seed=seed + 1),
                      np.linspace(first, second, 12),
                      _cluster(*second, seed=seed + 2)])


def _near(fixation, point, tolerance=8.0):
    return abs(fixation[0] - point[0]) < tolerance and abs(fixation[1] - point[1]) < tolerance


class TestPreTrialFixation(unittest.TestCase):
    """The fixation on the cross belongs to the trial protocol, not to the
    image. EVAL-1 in docs/review-2026-12/BUGS.md, section 1: the adapter keeps
    it, so a constant-centre baseline gets one matching fixation for free."""

    OBSERVERS = {"aa": ((250.0, 200.0), (800.0, 600.0)), "bb": ((700.0, 150.0), (300.0, 560.0))}
    STEM = "i1_street"

    def write_archive(self, root):
        """DATA/<observer>/<stimulus>.mat in the layout of Judd's archive: one
        struct named after the stimulus, its DATA field holding eyeData."""
        for n, (observer, (first, second)) in enumerate(sorted(self.OBSERVERS.items())):
            folder = Path(root) / "DATA" / observer
            folder.mkdir(parents=True)
            savemat(str(folder / (self.STEM + ".mat")), {self.STEM: {
                "subName": observer, "imgName": self.STEM + ".jpeg",
                "DATA": {"block": 1, "trial": 1, "eyeData": _trial(first, second, seed=10 * n)}}})

    def scanpaths(self):
        with tempfile.TemporaryDirectory() as root:
            self.write_archive(root)
            return list(mit1003.iter_scanpaths(self.STEM, SIZE, root=root))

    def test_the_filter_reports_the_dwell_on_the_cross_first(self):
        # The filter's job is every dwell, in order. That the first one is the
        # cross is what lets an adapter recognise and drop it.
        first, second = self.OBSERVERS["aa"]
        fixations = mit1003.idt_fixations(_trial(first, second), SIZE)
        self.assertEqual(len(fixations), 3)
        self.assertTrue(_near(fixations[0], CROSS), fixations[0])
        self.assertTrue(_near(fixations[1], first), fixations[1])
        self.assertTrue(_near(fixations[2], second), fixations[2])

    @unittest.skipIf(savemat is None, "needs scipy (eval venv)")
    def test_each_observer_yields_the_dwells_on_the_image_in_order(self):
        scanpaths = self.scanpaths()
        self.assertEqual([subject for subject, _ in scanpaths], sorted(self.OBSERVERS))
        for subject, fixations in scanpaths:
            first, second = self.OBSERVERS[subject]
            self.assertTrue(_near(fixations[-2], first), (subject, fixations))
            self.assertTrue(_near(fixations[-1], second), (subject, fixations))

    @unittest.skipIf(savemat is None, "needs scipy (eval venv)")
    @unittest.expectedFailure
    def test_the_pre_trial_fixation_is_not_part_of_the_scanpath(self):
        """Open: EVAL-1, docs/review-2026-12/BUGS.md section 1. Fails until
        the adapter drops the fixation on the cross, as the COCO-Search18
        adapter does (skip_initial); fixing it changes the H4 table."""
        for subject, fixations in self.scanpaths():
            first, second = self.OBSERVERS[subject]
            self.assertEqual([_near(f, p) for f, p in zip(fixations, (first, second))] + [len(fixations)],
                             [True, True, 2], (subject, fixations))


if __name__ == "__main__":
    unittest.main()
