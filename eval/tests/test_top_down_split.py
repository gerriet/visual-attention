"""The tune/confirm split of eval/top_down_weights.py (M20, H8).

The study's claim to the experimental bar rests on a sentence in its docstring:
"t is chosen on held-out training trials (--tune), and the chosen t is then run
once on validation (--confirm). Neither phase sees the other's trials." Nothing
tested it. These tests run the script's main() on a small made-up dataset, with
the binary, the weight learning, the scoring and the prior building replaced by
recorders, and look at which trials each of them was handed.

Three properties the review found not to hold (EVAL-8 in
docs/review-2026-12/BUGS.md, section 1) are stated as expected failures: they
trip when the script is fixed, which changes tune-phase numbers and which
trials the tables are computed on.
"""

import contextlib
import io
import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import coco_search
import top_down_weights as tdw
from datasets import cocosearch18

TASKS = ("bottle", "cup")
TRAIN_PER_TASK, VALIDATION_PER_TASK = 12, 8


def records(split, per_task):
    """Two observers per (image, task) trial, in no particular order, as in the
    dataset's files. Every record says which split it came from."""
    out = [{"name": "%s_%s_%02d.jpg" % (split[:1], task, i), "task": task, "subject": subject, "split": split,
            "bbox": [10 + i, 20, 30, 40], "X": [840.0], "Y": [525.0], "correct": 1}
           for task in TASKS for i in range(per_task) for subject in (1, 2)]
    random.Random(len(out)).shuffle(out)
    return out


class FakeAdapter:
    """datasets/cocosearch18.py as far as main() uses it, over made-up records."""

    def __init__(self, root):
        self.root = Path(root)
        self.splits = {"train": records("train", TRAIN_PER_TASK),
                       "validation": records("validation", VALIDATION_PER_TASK)}
        self.loaded = []

    def available(self):
        return True

    def load_fixations(self, split):
        self.loaded.append(split)
        return self.splits[split]

    unique_trials = staticmethod(cocosearch18.unique_trials)

    def image_path(self, record):
        return self.root / "images" / record["task"] / record["name"]


def keys_of(recs):
    return {(r["name"], r["task"]) for r in recs}


def run_main(*argv):
    """Run top_down_weights.main() with `argv`; returns what it handed on:

      learned       {category: [trial key, ...]} the weights were learned from
      keys, trials  the trials it scored, and the trial table they index
      prior_records the records the category prior was built from, or None
      loaded        the splits it read, in order
    """
    seen = {"learned": {}, "prior_records": None}

    def learn(binary, adapter, task, recs, examples, config, out_dir, whole_box=False):
        seen["learned"][task] = [(r["name"], r["task"]) for r in recs[:examples]]
        return {"color": 2.0}, len(recs[:examples])

    def score(binary, adapter, trials, keys, weights_by_task, factors, cap, out_dir,
              priors=None, prior_weight=1.5, controls=False, profile=None):
        seen.update(trials=trials, keys=list(keys), priors=priors)
        return {"bottom-up": [1.0] * len(keys)}, 0

    def priors(recs, out_dir, adapter, **kwargs):
        seen["prior_records"] = list(recs)
        return {task: "prior.png" for task in TASKS}

    with tempfile.TemporaryDirectory() as out:
        adapter = FakeAdapter(out)
        command = ["top_down_weights.py", "--binary", sys.executable, "--out", out] + list(argv)
        with mock.patch.object(coco_search, "import_adapter", return_value=adapter), \
                mock.patch.object(tdw, "learn_category_weights", learn), \
                mock.patch.object(tdw, "score_arms", score), \
                mock.patch.object(coco_search, "build_priors", priors), \
                mock.patch.object(sys, "argv", command), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            tdw.main()
        seen["loaded"] = adapter.loaded
        seen["train_keys"] = keys_of(adapter.splits["train"])
        seen["validation_keys"] = keys_of(adapter.splits["validation"])
    seen["learned_keys"] = {key for keys in seen["learned"].values() for key in keys}
    seen["scored_records"] = [r for key in seen["keys"] for r in seen["trials"][key]]
    return seen


class TestTuneConfirmSplit(unittest.TestCase):
    def test_the_made_up_splits_share_no_trial(self):
        run = run_main("--tune", "--limit", "0")
        self.assertEqual(len(run["train_keys"]), len(TASKS) * TRAIN_PER_TASK)
        self.assertEqual(len(run["validation_keys"]), len(TASKS) * VALIDATION_PER_TASK)
        self.assertEqual(run["train_keys"] & run["validation_keys"], set())

    def test_exactly_one_phase_has_to_be_chosen(self):
        for argv in ((), ("--tune", "--confirm")):
            with self.assertRaises(SystemExit):
                run_main(*argv)

    def test_tune_scores_training_trials_that_no_weight_was_learned_from(self):
        run = run_main("--tune", "--limit", "0", "--examples", "3")
        self.assertEqual({r["split"] for r in run["scored_records"]}, {"train"})
        self.assertEqual(set(run["keys"]) & run["learned_keys"], set())
        # Held out means all the rest: nothing is dropped on the way.
        self.assertEqual(set(run["keys"]) | run["learned_keys"], run["train_keys"])
        self.assertNotIn("validation", run["loaded"])  # the tune phase never opens the other split

    def test_confirm_scores_validation_trials_with_weights_from_training(self):
        run = run_main("--confirm", "--limit", "0", "--examples", "3")
        self.assertEqual({r["split"] for r in run["scored_records"]}, {"validation"})
        self.assertEqual(set(run["keys"]), run["validation_keys"])
        self.assertLessEqual(run["learned_keys"], run["train_keys"])
        self.assertEqual({task: len(keys) for task, keys in run["learned"].items()}, dict.fromkeys(TASKS, 3))

    def test_a_limit_above_the_pool_scores_the_whole_pool(self):
        # The default of 10 examples per category leaves 2 of 12 per category.
        run = run_main("--tune", "--limit", "5")
        self.assertEqual(len(run["keys"]), len(TASKS) * (TRAIN_PER_TASK - 10))

    def test_no_trial_is_scored_in_both_phases(self):
        tune, confirm = run_main("--tune", "--limit", "0"), run_main("--confirm", "--limit", "0")
        self.assertEqual(set(tune["keys"]) & set(confirm["keys"]), set())

    def test_the_confirm_prior_is_built_from_training_records_only(self):
        run = run_main("--confirm", "--with-prior", "--limit", "0")
        self.assertEqual({r["split"] for r in run["prior_records"]}, {"train"})
        self.assertEqual(keys_of(run["prior_records"]) & set(run["keys"]), set())
        self.assertIsNone(run_main("--confirm", "--limit", "0")["prior_records"])

    def test_limit_caps_the_scored_trials_within_the_phases_pool(self):
        for phase, pool in (("--tune", "train_keys"), ("--confirm", "validation_keys")):
            run = run_main(phase, "--limit", "5", "--examples", "3")
            self.assertEqual(len(run["keys"]), 5)
            self.assertEqual(len(set(run["keys"])), 5)
            self.assertLessEqual(set(run["keys"]), run[pool])
            if phase == "--tune":
                self.assertEqual(set(run["keys"]) & run["learned_keys"], set())

    def test_example_seed_draws_the_learning_examples_and_holds_exactly_those_out(self):
        runs = {seed: run_main("--tune", "--limit", "0", "--examples", "3", "--example-seed", seed)
                for seed in ("7", "8")}
        again = run_main("--tune", "--limit", "0", "--examples", "3", "--example-seed", "7")
        self.assertEqual(again["learned"], runs["7"]["learned"])  # a seed names one draw
        self.assertNotEqual(runs["7"]["learned"], runs["8"]["learned"])
        for run in runs.values():
            self.assertEqual({task: len(keys) for task, keys in run["learned"].items()}, dict.fromkeys(TASKS, 3))
            self.assertTrue(all(key[1] == task for task, keys in run["learned"].items() for key in keys))
            self.assertLessEqual(run["learned_keys"], run["train_keys"])
            self.assertEqual(set(run["keys"]), run["train_keys"] - run["learned_keys"])


class TestOpenFindings(unittest.TestCase):
    """EVAL-8, docs/review-2026-12/BUGS.md section 1. Each test states what
    should hold and does not, as one comparison whose last element is the open
    part: the others hold today, so the test starts passing only when the
    finding is fixed and not when something else breaks."""

    @unittest.expectedFailure
    def test_a_tuned_trials_own_target_box_is_not_in_its_prior(self):
        """Open: --tune --with-prior builds the category prior from the whole
        training split, which contains the trials it then scores. Every
        tune-phase "weights + prior against prior" number is affected; the
        choice of t is not."""
        run = run_main("--tune", "--with-prior", "--limit", "0")
        shared = keys_of(run["prior_records"]) & set(run["keys"])
        self.assertEqual(({r["split"] for r in run["prior_records"]}, len(run["keys"]) > 0, len(shared)),
                         ({"train"}, True, 0))

    @unittest.expectedFailure
    def test_the_learning_examples_are_a_sample_by_default(self):
        """Open: without --example-seed the learning examples are the first
        ones by file name, and the documented commands do not pass it."""
        run = run_main("--tune", "--limit", "0", "--examples", "3")
        first = {task: sorted(k for k in run["train_keys"] if k[1] == task)[:3] for task in TASKS}
        learned = {task: sorted(keys) for task, keys in run["learned"].items()}
        sizes = {task: len(keys) for task, keys in learned.items()}
        self.assertEqual((sizes, run["learned_keys"] <= run["train_keys"], learned == first),
                         (dict.fromkeys(TASKS, 3), True, False))

    @unittest.expectedFailure
    def test_the_validation_trials_scored_are_a_sample(self):
        """Open: --confirm --limit N scores the first N validation trials by
        file name, not a random N, and not the N that coco_search.py scores."""
        run = run_main("--confirm", "--limit", "5")
        first = sorted(run["validation_keys"])[:5]
        scored = set(run["keys"])
        self.assertEqual((len(scored), scored <= run["validation_keys"], sorted(scored) == first), (5, True, False))


if __name__ == "__main__":
    unittest.main()
