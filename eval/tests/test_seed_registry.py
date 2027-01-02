"""The seed registry: which scene seeds a run may use, the three steps of a
confirmatory experiment (claim, run, close), what the studies hand to the
check, and the scene generator's own refusal."""

import contextlib
import copy
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import seed_registry
from seed_registry import RegistryError, decide, guard, pieces, ranges, validate

EVAL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(EVAL)
GENERATOR = os.path.join(REPO, "tools", "make_dynamic_scene.py")

DESIGN = {key: "answer to " + key for key, _ in seed_registry.DESIGN}


def ledger():
    """Development 0-99, a spent block, an open claim and a closed experiment."""
    return {"schema": seed_registry.SCHEMA, "blocks": [
        {"first": 0, "last": 99, "state": "development", "used_by": "tuning"},
        {"first": 1000, "last": 1029, "state": "spent", "used_by": "an earlier study", "doc": "docs/X.md"},
        {"first": 5000, "last": 5029, "state": "reserved", "experiment": "open-one", "purpose": "a test",
         "claimed": "2027-01-02", "design": dict(DESIGN)},
        {"first": 6000, "last": 6029, "state": "spent", "experiment": "closed-one", "used_by": "confirmatory run"},
    ]}


def clean_record(**more):
    record = {"git": {"revision": "a" * 40, "dirty": False}, "command_line": ["study.py"], "seeds": {}}
    record.update(more)
    return record


def quiet(call, *args, **kwargs):
    """`call`, with what it prints captured: (result, stdout, stderr)."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        result = call(*args, **kwargs)
    return result, out.getvalue(), err.getvalue()


class TestLedger(unittest.TestCase):
    def test_the_shipped_ledger_is_valid_and_lists_every_block_a_write_up_names(self):
        shipped = seed_registry.load()
        state = {(b["first"], b["last"]): b["state"] for b in shipped["blocks"]}
        # The blocks the study write-ups name as used: three H1 runs, the
        # dossier's comparison, and the three of the December 2026 review.
        for first in (1000, 2000, 3000, 4000, 6000, 7000, 9000):
            self.assertEqual(state.get((first, first + 29)), "spent", first)
        # Seeds 0-9 tuned every study, so no confirmatory run may use them.
        refusals, _ = decide(shipped, [[0, 9]], "anything")
        self.assertTrue(any("development" in r for r in refusals))
        # Nothing is claimed on a fresh checkout: a reserved block belongs to an
        # experiment in progress and is committed with it.
        self.assertFalse([b for b in shipped["blocks"] if b["state"] == "reserved"])
        # Every write-up the ledger points to exists.
        for entry in shipped["blocks"] + shipped["data"]:
            if entry.get("doc"):
                self.assertTrue(os.path.isfile(os.path.join(REPO, entry["doc"])), entry["doc"])

    def test_a_ledger_the_checks_cannot_rely_on_is_refused(self):
        def broken(change):
            registry = ledger()
            change(registry)
            with self.assertRaises(RegistryError):
                validate(registry)

        broken(lambda r: r["blocks"].append({"first": 1020, "last": 1040, "state": "spent"}))  # overlaps 1000-1029
        broken(lambda r: r["blocks"][2].pop("design"))  # a claim that promises nothing
        broken(lambda r: r["blocks"][2]["design"].update(oracle="  "))  # ... or leaves one answer empty
        broken(lambda r: r["blocks"][2].pop("experiment"))
        broken(lambda r: r["blocks"][1].update(state="used"))
        broken(lambda r: r["blocks"][1].update(first=1030, last=1000))
        broken(lambda r: r["blocks"].append({"first": 7000, "last": 7009, "state": "spent",
                                             "experiment": "open-one"}))  # one experiment, open and closed
        broken(lambda r: r.update(schema="something-else"))
        validate(ledger())  # and the unbroken one passes

    def test_ranges_merge_and_pieces_cut_along_the_ledger(self):
        self.assertEqual(ranges([(10, 5), (15, 5), (40, 1), (0, 0)]), [[10, 19], [40, 40]])
        cut = [(first, last, block["state"] if block else None) for first, last, block in pieces(ledger(), [90, 1005])]
        self.assertEqual(cut, [(90, 99, "development"), (100, 999, None), (1000, 1005, "spent")])
        self.assertEqual(pieces(ledger(), [200, 300]), [(200, 300, None)])


class TestDecision(unittest.TestCase):
    def test_an_exploratory_run_is_refused_only_on_a_reserved_block(self):
        for span in ([0, 9], [1000, 1029], [6000, 6029]):  # development, spent, a closed experiment
            self.assertEqual(decide(ledger(), [span]), ([], []), span)
        refusals, unregistered = decide(ledger(), [[4990, 5005]])
        self.assertEqual(len(refusals), 1)
        self.assertIn("seeds 5000-5005: reserved for the confirmatory experiment 'open-one'", refusals[0])
        self.assertEqual(unregistered, [[4990, 4999]])  # the rest is in no block, which is allowed and reported

    def test_a_confirmatory_run_takes_the_seeds_of_its_own_claim_and_no_others(self):
        self.assertEqual(decide(ledger(), [[5000, 5029]], "open-one"), ([], []))
        self.assertEqual(decide(ledger(), [[5010, 5011]], "open-one"), ([], []))  # part of the claim is fine

        def reasons(span, experiment="open-one"):
            return " | ".join(decide(ledger(), [span], experiment)[0])

        self.assertIn("seeds 0-9: development", reasons([0, 9]))
        self.assertIn("seeds 1000-1029: spent (an earlier study, docs/X.md)", reasons([1000, 1029]))
        self.assertIn("seeds 8000-8029: not claimed", reasons([8000, 8029]))
        self.assertIn("seed 5030: not claimed", reasons([5000, 5030]))  # one seed past the claim
        self.assertNotIn("5000-5029", reasons([5000, 5030]))  # ... and only that one is named

    def test_another_experiments_claim_and_a_closed_experiment_are_refused(self):
        registry = ledger()
        registry["blocks"].append({"first": 7000, "last": 7029, "state": "reserved", "experiment": "other",
                                   "design": dict(DESIGN)})
        refusals, _ = decide(registry, [[7000, 7029]], "open-one")
        self.assertEqual(refusals, ["seeds 7000-7029: reserved for the confirmatory experiment 'other'"])
        refusals, _ = decide(ledger(), [[6000, 6029]], "closed-one")
        self.assertIn("experiment 'closed-one' is closed", refusals[0])
        refusals, _ = decide(ledger(), [[5000, 5029]], "never-claimed")
        self.assertIn("experiment 'never-claimed' has no claim", refusals[0])


class TestGuard(unittest.TestCase):
    def setUp(self):
        patches = [mock.patch.dict(os.environ),
                   mock.patch.object(seed_registry, "_binary_sources_changed", lambda revision: False),
                   mock.patch.object(seed_registry, "_committed", lambda path: True)]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        os.environ.pop(seed_registry.ENVIRONMENT, None)

    def test_an_exploratory_run_is_recorded_and_clears_a_name_left_in_the_environment(self):
        os.environ[seed_registry.ENVIRONMENT] = "left-over"
        record, _, err = quiet(guard, clean_record(), [(0, 10)], registry=ledger())
        self.assertEqual(record["seed_registry"], {"experiment": None, "scene_seeds": [[0, 9]]})
        self.assertNotIn(seed_registry.ENVIRONMENT, os.environ)
        self.assertEqual(err, "")
        self.assertEqual(record["git"]["revision"], "a" * 40)  # the rest of the record is kept

    def test_seeds_in_no_block_run_and_are_reported(self):
        record, _, err = quiet(guard, clean_record(), [(8000, 10)], registry=ledger())
        self.assertEqual(record["seed_registry"]["unregistered"], [[8000, 8009]])
        self.assertIn("8000-8009", err)
        self.assertIn("spend --first 8000 --count 10", err)

    def test_an_exploratory_run_on_a_reserved_block_stops(self):
        with self.assertRaises(SystemExit) as stopped:
            guard(clean_record(), [(5000, 2)], registry=ledger())
        self.assertIn("reserved for the confirmatory experiment 'open-one'", str(stopped.exception))
        # Also when the block is only used for tuning inside a run.
        with self.assertRaises(SystemExit):
            guard(clean_record(), [(0, 10)], development=[(5000, 2)], registry=ledger())

    def test_a_confirmatory_run_records_its_claim_and_tells_the_generator(self):
        record, _, err = quiet(guard, clean_record(binary={"git": {"revision": "b" * 40, "dirty": False}}),
                               [(5000, 30)], "open-one", development=[(0, 10)], registry=ledger())
        entry = record["seed_registry"]
        self.assertEqual((entry["experiment"], entry["scene_seeds"], entry["development_seeds"]),
                         ("open-one", [[5000, 5029]], [[0, 9]]))
        self.assertEqual(entry["claim"]["design"], DESIGN)  # what was promised travels with the results
        self.assertEqual(entry["claim"]["seeds"], [[5000, 5029]])
        self.assertEqual(os.environ[seed_registry.ENVIRONMENT], "open-one")
        for key in DESIGN:
            self.assertIn("%s: answer to %s" % (key, key), err)  # and is on the screen of the run

    def test_a_confirmatory_run_needs_a_committed_checkout_and_a_binary_built_from_one(self):
        def refused(record, fresh=((5000, 30),)):
            with self.assertRaises(SystemExit) as stopped:
                guard(record, list(fresh), "open-one", registry=ledger())
            self.assertNotIn(seed_registry.ENVIRONMENT, os.environ)  # nothing is set on a refusal
            return str(stopped.exception)

        self.assertIn("Commit first", refused(clean_record(git={"revision": "a" * 40, "dirty": True})))
        self.assertIn("no git revision", refused(clean_record(git={"revision": "unknown", "dirty": False})))
        self.assertIn("uncommitted changes", refused(clean_record(binary={"git": {"revision": "b" * 40,
                                                                                    "dirty": True}})))
        self.assertIn("does not report the revision", refused(clean_record(binary=None)))
        self.assertIn("generates no scenes", refused(clean_record(), fresh=()))
        with mock.patch.object(seed_registry, "_binary_sources_changed", lambda revision: True):
            self.assertIn("C++ sources differ", refused(clean_record(binary={"git": {"revision": "b" * 40,
                                                                                      "dirty": False}})))
        # A prediction that is only on disk is in no revision: an untracked
        # file leaves the checkout clean.
        with mock.patch.object(seed_registry, "_committed", lambda path: False):
            self.assertIn("the prediction %s, named by the claim, is not committed" % DESIGN["prediction"],
                          refused(clean_record()))
        # The same seeds from a clean checkout without a binary argument pass.
        quiet(guard, clean_record(), [(5000, 30)], "open-one", registry=ledger())



class TestGuardAndGeneratorAgree(unittest.TestCase):
    """Both ask the ledger, at different moments: the study once, before it
    writes, and the generator for every scene. A run the first lets through
    must not stop at the second."""

    def setUp(self):
        patches = [mock.patch.dict(os.environ),
                   mock.patch.object(seed_registry, "_binary_sources_changed", lambda revision: False),
                   mock.patch.object(seed_registry, "_committed", lambda path: True)]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)
        self.path = os.path.join(self.tmp, "ledger.json")
        with open(self.path, "w") as handle:
            json.dump(ledger(), handle)

    def scene(self, seed):
        return seed_registry.check_scene(seed, os.environ.get(seed_registry.ENVIRONMENT), self.path)

    def test_every_scene_of_an_accepted_confirmatory_run_is_generated(self):
        quiet(guard, clean_record(), [(5000, 30)], "open-one", development=[(0, 10)], registry=ledger())
        self.assertEqual([seed for seed in list(range(5000, 5030)) + list(range(0, 10)) if self.scene(seed)], [])
        # What the run did not ask for stays closed to it.
        for seed in (1001, 6000, 8000):
            self.assertIsNotNone(self.scene(seed), seed)

    def test_every_scene_of_an_accepted_exploratory_run_is_generated(self):
        quiet(guard, clean_record(), [(1000, 30)], development=[(0, 10), (8000, 5)], registry=ledger())
        self.assertEqual([seed for seed in [1000, 1029, 0, 9, 8000, 8004] if self.scene(seed)], [])
        self.assertIn("reserved", self.scene(5000))


class TestBinaryCheck(unittest.TestCase):
    def test_it_compares_sources_not_revisions(self):
        head = subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        if not head:
            self.skipTest("not a git checkout")
        # A binary built from the revision that is checked out is current, and
        # so is one built before a commit that touched no C++ source. One built
        # from a revision this checkout does not have cannot be vouched for.
        self.assertFalse(seed_registry._binary_sources_changed(head))
        self.assertTrue(seed_registry._binary_sources_changed("0" * 40))

    def test_a_file_counts_as_committed_only_if_the_revision_has_it(self):
        if not subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True).stdout.strip():
            self.skipTest("not a git checkout")
        self.assertTrue(seed_registry._committed("eval/seed_registry.json"))
        self.assertFalse(seed_registry._committed("docs/no_such_prediction.md"))
        with tempfile.NamedTemporaryFile(dir=os.path.join(REPO, "docs"), suffix=".md") as untracked:
            self.assertFalse(seed_registry._committed(os.path.relpath(untracked.name, REPO)))

    def test_the_working_trees_of_the_repository_are_found(self):
        listed = subprocess.run(["git", "-C", REPO, "worktree", "list", "--porcelain"], capture_output=True, text=True)
        if listed.returncode != 0:
            self.skipTest("not a git checkout")
        trees = seed_registry._worktrees()
        self.assertEqual(trees[0], REPO)  # this one first
        self.assertEqual(len(trees), listed.stdout.count("worktree "))  # and each of them once
        self.assertEqual(len({os.path.realpath(tree) for tree in trees}), len(trees))


class TestCommands(unittest.TestCase):
    """claim, close, spend and scan, on a ledger and a repository of their own."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)
        self.path = os.path.join(self.tmp, "ledger.json")
        with open(self.path, "w") as handle:
            json.dump(ledger(), handle)
        self.results = os.path.join(self.tmp, "results")
        os.makedirs(self.results)
        # The prediction and the write-up are files of the repository.
        patch = mock.patch.object(seed_registry, "REPO", self.tmp)
        patch.start()
        self.addCleanup(patch.stop)
        os.makedirs(os.path.join(self.tmp, "docs"))
        for name in ("PREDICTION.md", "RESULT.md"):
            with open(os.path.join(self.tmp, "docs", name), "w") as handle:
                handle.write("text\n")

    def run_command(self, *argv):
        _, out, _ = quiet(seed_registry.main, ["--registry", self.path] + list(argv))
        return out

    def refused(self, *argv):
        with self.assertRaises(SystemExit) as stopped:
            self.run_command(*argv)
        self.assertNotIn(stopped.exception.code, (0, None))
        return str(stopped.exception)

    def claim(self, *more, experiment="new-one", count="30", leave_out=()):
        argv = ["claim", "--experiment", experiment, "--count", count, "--purpose", "what it tests",
                "--results", self.results]
        for key, _ in seed_registry.DESIGN:
            if key not in leave_out:
                argv += ["--" + key.replace("_", "-"), "docs/PREDICTION.md" if key == "prediction" else "n/a: " + key]
        return argv + list(more)

    def blocks(self):
        return seed_registry.load(self.path)["blocks"]

    def test_a_claim_reserves_the_next_free_thousand_with_its_design(self):
        out = self.run_command(*self.claim())
        block = [b for b in self.blocks() if b.get("experiment") == "new-one"][0]
        self.assertEqual((block["first"], block["last"], block["state"]), (7000, 7029, "reserved"))  # above 6029
        self.assertEqual(block["design"]["prediction"], "docs/PREDICTION.md")
        self.assertEqual(sorted(block["design"]), sorted(key for key, _ in seed_registry.DESIGN))
        self.assertIn("Commit the ledger and the prediction before the run", out)
        # From now on the block is the experiment's and nobody else's.
        registry = seed_registry.load(self.path)
        self.assertEqual(decide(registry, [[7000, 7029]], "new-one"), ([], []))
        self.assertTrue(decide(registry, [[7000, 7029]])[0])

    def test_a_claim_states_every_answer_before_the_run(self):
        before = self.blocks()
        for key, _ in seed_registry.DESIGN:
            self.assertIn("--" + key.replace("_", "-"), self.refused(*self.claim(leave_out=(key,))))
        self.assertIn("n >= 20", self.refused(*self.claim(count="19")))
        os.remove(os.path.join(self.tmp, "docs", "PREDICTION.md"))
        self.assertIn("not a file of this repository", self.refused(*self.claim()))
        self.assertEqual(self.blocks(), before)  # a refused claim leaves the ledger as it was

    def test_a_claim_is_refused_on_seeds_that_are_not_fresh(self):
        self.assertIn("seeds 1010-1029: spent", self.refused(*self.claim("--first", "1010")))
        self.assertIn("seeds 5000-5029: reserved", self.refused(*self.claim("--first", "4990", "--count", "40")))
        self.assertIn("is closed", self.refused(*self.claim(experiment="closed-one")))
        # Seeds that a local output names are used, whatever the ledger says: a
        # scene on disk, and a study history.
        scene = os.path.join(self.results, "run", "scene_8003")
        os.makedirs(scene)
        with open(os.path.join(scene, "gt.json"), "w") as handle:
            json.dump({"schema": "dynamic-scene-gt/v1", "width": 320, "height": 240, "frames": 4, "seed": 8003,
                       "speed": 6.0, "objects": []}, handle, indent=2)
        message = self.refused(*self.claim("--first", "8000"))
        self.assertIn("local outputs already contain seeds 8003", message)
        self.assertIn(os.path.join("scene_8003", "gt.json"), message)
        with open(os.path.join(self.results, "run", "provenance.json"), "w") as handle:
            json.dump({"runs": [{"seed_registry": {"experiment": None, "scene_seeds": [[9000, 9004]]}}]}, handle)
        self.assertIn("seeds 9000-9004", self.refused(*self.claim("--first", "8990")))
        # The default block steps over what the outputs contain as well.
        self.run_command(*self.claim())
        self.assertEqual([b["first"] for b in self.blocks() if b.get("experiment") == "new-one"], [10000])

    def test_a_claim_reads_histories_written_before_the_registry(self):
        # They record the seed arguments and no blocks.
        os.makedirs(os.path.join(self.results, "old"))
        with open(os.path.join(self.results, "old", "provenance.json"), "w") as handle:
            json.dump({"runs": [{"seeds": {"fresh_seed0": 8000, "fresh_seeds": 30, "dev_seed0": 0, "dev_seeds": 10,
                                           "seed": 7}}]}, handle)
        message = self.refused(*self.claim("--first", "8020"))
        self.assertIn("local outputs already contain seeds 8020-8029", message)
        self.assertEqual(seed_registry._argument_seeds({"seed0": 40, "seeds": 3, "seed": 9, "example_seed": 1}),
                         [40, 41, 42])
        self.assertEqual(seed_registry._argument_seeds({"seeds": 30}), [])  # a count alone names no block
        self.assertEqual(seed_registry._argument_seeds({"seed0": 0, "seeds": 10 ** 9}), [])
        self.assertEqual(seed_registry._argument_seeds(None), [])

    def test_a_claim_reads_the_results_of_every_working_tree(self):
        # Results are not in git: a study run in another working tree of the
        # repository left its scenes there.
        other = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, other)
        scene = os.path.join(other, "results", "scene_8003")
        os.makedirs(scene)
        with open(os.path.join(scene, "gt.json"), "w") as handle:
            json.dump({"schema": "dynamic-scene-gt/v1", "seed": 8003, "objects": []}, handle, indent=2)
        empty = tempfile.mkdtemp()  # a working tree without results is skipped
        self.addCleanup(shutil.rmtree, empty)
        with mock.patch.object(seed_registry, "_worktrees", lambda: [self.tmp, other, empty]):
            self.assertEqual(seed_registry.default_scan_roots(), [self.results, os.path.join(other, "results")])
            self.assertIn("local outputs already contain seeds 8003", self.refused(*self.claim("--first", "8000")))
        self.run_command(*self.claim("--first", "8000"))  # not seen from this tree alone
        # --results adds a directory to the default ones.
        with open(self.path, "w") as handle:
            json.dump(ledger(), handle)
        self.assertIn("seeds 8003", self.refused(*self.claim("--first", "8000", "--results",
                                                             os.path.join(other, "results"))))

    def test_the_prediction_is_stored_as_git_knows_it(self):
        # The run asks git whether the file is committed, by this path.
        absolute = os.path.join(self.tmp, "docs", "PREDICTION.md")
        for given in (os.path.join("docs", "..", "docs", "PREDICTION.md"), absolute):
            with open(self.path, "w") as handle:
                json.dump(ledger(), handle)
            argv = self.claim()
            argv[argv.index("--prediction") + 1] = given
            self.run_command(*argv)
            block, = [b for b in self.blocks() if b.get("experiment") == "new-one"]
            self.assertEqual(block["design"]["prediction"], "docs/PREDICTION.md")
        with tempfile.NamedTemporaryFile(suffix=".md") as outside:
            argv = self.claim(experiment="another")
            argv[argv.index("--prediction") + 1] = outside.name
            self.assertIn("is not a file of this repository", self.refused(*argv))

    def test_a_block_has_at_least_one_seed(self):
        for command in (("check", "--first", "5000", "--count", "0"),
                        ("spend", "--first", "8000", "--count", "0", "--used-by", "x")):
            with self.assertRaises(SystemExit) as stopped, contextlib.redirect_stderr(io.StringIO()) as err:
                seed_registry.main(["--registry", self.path] + list(command))
            self.assertEqual(stopped.exception.code, 2)
            self.assertIn("at least one seed", err.getvalue())

    def test_closing_spends_the_block_and_ends_the_experiment(self):
        self.run_command(*self.claim("--first", "8000"))
        self.assertIn("not a file of this repository", self.refused("close", "--experiment", "new-one", "--doc",
                                                                     "docs/MISSING.md"))
        self.run_command("close", "--experiment", "new-one", "--doc", "docs/RESULT.md")
        block = [b for b in self.blocks() if b.get("experiment") == "new-one"][0]
        self.assertEqual((block["state"], block["doc"]), ("spent", "docs/RESULT.md"))
        registry = seed_registry.load(self.path)
        self.assertIn("is closed", decide(registry, [[8000, 8029]], "new-one")[0][0])  # no second confirmatory run
        self.assertEqual(decide(registry, [[8000, 8029]]), ([], []))  # exploratory work on them is free again
        self.assertIn("no open claim", self.refused("close", "--experiment", "new-one", "--doc", "docs/RESULT.md"))
        self.assertIn("is closed", self.refused(*self.claim()))  # and the name is not reused

    def test_spend_records_only_what_the_ledger_does_not_know(self):
        self.run_command("spend", "--first", "1020", "--count", "20", "--used-by", "a probe")
        added = [b for b in self.blocks() if b.get("used_by") == "a probe"]
        self.assertEqual([(b["first"], b["last"], b["state"]) for b in added], [(1030, 1039, "spent")])
        self.assertIn("nothing to record", self.run_command("spend", "--first", "0", "--count", "5", "--used-by", "x"))
        self.assertIn("reserved", self.refused("spend", "--first", "5000", "--count", "5", "--used-by", "x"))

    def test_scan_reports_what_outputs_name_and_fails_on_seeds_in_no_block(self):
        for seed in (3, 4, 1001):
            scene = os.path.join(self.results, "scene_%d" % seed)
            os.makedirs(scene)
            with open(os.path.join(scene, "gt.json"), "w") as handle:
                json.dump({"schema": "dynamic-scene-gt/v1", "seed": seed, "objects": []}, handle, indent=2)
        with open(os.path.join(self.results, "gt.json"), "w") as handle:
            json.dump({"seed": 4242}, handle)  # a gt.json of something else is not a scene
        out = self.run_command("scan", self.results)
        self.assertIn("3 scene and history file(s) read", out)
        self.assertRegex(out, r"3-4\s+development")
        self.assertRegex(out, r"1001\s+spent")
        self.assertNotIn("4242", out)
        os.makedirs(os.path.join(self.results, "scene_2500"))
        with open(os.path.join(self.results, "scene_2500", "gt.json"), "w") as handle:
            json.dump({"schema": "dynamic-scene-gt/v1", "seed": 2500, "objects": []}, handle, indent=2)
        self.assertIn("seeds in outputs and not in the ledger: 2500", self.refused("scan", self.results))

    def test_check_answers_for_both_kinds_of_run(self):
        self.assertIn("exploratory run allowed on seeds 0-9", self.run_command("check", "--first", "0", "--count", "10"))
        self.assertIn("reserved", self.refused("check", "--first", "5000", "--count", "1"))
        self.assertIn("allowed", self.run_command("check", "--first", "5000", "--count", "30", "--experiment",
                                                  "open-one"))
        self.assertIn("development", self.refused("check", "--first", "0", "--count", "10", "--experiment", "open-one"))


class TestStudiesDeclareTheirSeeds(unittest.TestCase):
    """What each study hands to the check, per mode. The check is replaced by
    one that records its arguments and stops the study there."""

    class Stopped(Exception):
        pass

    def declared(self, module_name, *argv):
        module = __import__(module_name)
        seen = {}

        def capture(record, scene_seeds=(), experiment=None, development=(), registry=None):
            seen.update(scene=ranges(scene_seeds), experiment=experiment, development=ranges(development))
            raise self.Stopped()

        # sys.executable stands in for the binary: it exists, and nothing runs.
        with mock.patch.object(seed_registry, "guard", capture), \
                mock.patch.object(sys, "argv", [module_name + ".py", "--binary", sys.executable] + list(argv)):
            with self.assertRaises(self.Stopped):
                quiet(module.main)
        return seen["scene"], seen["development"], seen["experiment"]

    def test_dynamic_ior(self):
        self.assertEqual(self.declared("dynamic_ior", "--regime", "standard", "--seed0", "5000", "--seeds", "30",
                                       "--confirmatory", "open-one"), ([[5000, 5029]], [], "open-one"))
        self.assertEqual(self.declared("dynamic_ior", "--regime", "all"), ([[0, 9]], [], None))
        # Real video generates no scenes, whatever the seed options say.
        self.assertEqual(self.declared("dynamic_ior", "--davis", "/no/such", "--regime", "standard",
                                       "--seed0", "5000"), ([], [], None))

    def test_dynamic_ior_robustness(self):
        blocks = ("--dev-seed0", "0", "--dev-seeds", "10", "--fresh-seed0", "5000", "--fresh-seeds", "30")
        self.assertEqual(self.declared("dynamic_ior_robustness", "run", "--phase", "dev", *blocks), ([], [[0, 9]], None))
        self.assertEqual(self.declared("dynamic_ior_robustness", "run", "--phase", "fresh", *blocks),
                         ([[5000, 5029]], [], None))
        for command in ("all", "report"):  # the report rests on both blocks
            self.assertEqual(self.declared("dynamic_ior_robustness", command, "--confirmatory", "open-one", *blocks),
                             ([[5000, 5029]], [[0, 9]], "open-one"))

    def test_h7_baselines(self):
        blocks = ("--dev-seeds", "10", "--fresh-seed0", "5000", "--fresh-seeds", "30")
        self.assertEqual(self.declared("h7_baselines", "all", *blocks), ([[5000, 5029]], [[0, 9]], None))
        for stage in ("dev", "sweep"):
            self.assertEqual(self.declared("h7_baselines", stage, *blocks), ([], [[0, 9]], None))
        for stage in ("fresh", "report"):
            self.assertEqual(self.declared("h7_baselines", stage, "--confirmatory", "open-one", *blocks),
                             ([[5000, 5029]], [], "open-one"))
        self.assertEqual(self.declared("h7_baselines", "--check", *blocks), ([], [[0, 0]], None))  # the smoke's one scene

    def test_recognition_scheduler_vlm_video_and_priority_search(self):
        self.assertEqual(self.declared("recognition_scheduler", "--seed0", "5000", "--seeds", "30", "--confirmatory",
                                       "open-one"), ([[5000, 5029]], [], "open-one"))
        # The mock backend: the default one asks a local model server whether it is there.
        self.assertEqual(self.declared("vlm_video", "--backend", "mock", "--seed0", "5000", "--seeds", "30",
                                       "--confirmatory", "open-one"), ([[5000, 5029]], [], "open-one"))
        self.assertEqual(self.declared("vlm_video", "--backend", "mock"), ([[0, 2]], [], None))
        self.assertEqual(self.declared("priority_search", "--seeds", "20"), ([[0, 19]], [], None))

    def test_a_refused_study_leaves_no_history(self):
        import vlm_video
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(seed_registry, "load", lambda path=None: ledger()), \
                mock.patch.dict(os.environ), \
                mock.patch.object(sys, "argv", ["vlm_video.py", "--binary", sys.executable, "--backend", "mock",
                                                "--seed0", "5000", "--seeds", "2", "--out", os.path.join(tmp, "out")]):
            with self.assertRaises(SystemExit) as stopped:
                quiet(vlm_video.main)
            self.assertIn("reserved for the confirmatory experiment 'open-one'", str(stopped.exception))
            self.assertFalse(os.path.exists(os.path.join(tmp, "out")))  # not even the list of invocations


def _has_generator_dependencies():
    try:
        import numpy  # noqa: F401
        import PIL  # noqa: F401
        return True
    except ImportError:
        return False


@unittest.skipUnless(_has_generator_dependencies(), "the scene generator needs numpy and Pillow")
class TestGenerator(unittest.TestCase):
    """The generator applies the rule to every scene, for the scripts that call
    it without going through a study's check. It reads the ledger that lies
    beside it, so the test gives it a tree of its own."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp)
        os.makedirs(os.path.join(self.tmp, "tools"))
        os.makedirs(os.path.join(self.tmp, "eval"))
        self.generator = shutil.copy(GENERATOR, os.path.join(self.tmp, "tools"))
        shutil.copy(os.path.join(EVAL, "seed_registry.py"), os.path.join(self.tmp, "eval"))
        with open(os.path.join(self.tmp, "eval", "seed_registry.json"), "w") as handle:
            json.dump(ledger(), handle)

    def generate(self, seed, experiment=None, environment=None):
        out = os.path.join(self.tmp, "scene_%d_%s_%s" % (seed, experiment, environment))
        env = {k: v for k, v in os.environ.items() if k != seed_registry.ENVIRONMENT}
        if environment:
            env[seed_registry.ENVIRONMENT] = environment
        done = subprocess.run([sys.executable, self.generator, "--out", out, "--seed", str(seed), "--frames", "2",
                               "--objects", "2"] + (["--experiment", experiment] if experiment else []),
                              capture_output=True, text=True, env=env)
        truth = None
        if os.path.exists(os.path.join(out, "gt.json")):
            with open(os.path.join(out, "gt.json")) as handle:
                truth = json.load(handle)
        return done, truth

    def test_a_reserved_seed_is_generated_for_its_experiment_only(self):
        done, truth = self.generate(5001)
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("reserved for the confirmatory experiment 'open-one'", done.stderr)
        self.assertIsNone(truth)  # nothing was written
        done, truth = self.generate(5001, experiment="someone-else")
        self.assertNotEqual(done.returncode, 0)

        done, truth = self.generate(5001, experiment="open-one")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual((truth["seed"], truth["experiment"]), (5001, "open-one"))  # the scene says whose it is
        done, truth = self.generate(5001, environment="open-one")  # as the studies pass it
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(truth["experiment"], "open-one")

    def test_an_experiment_gets_no_seed_outside_its_claim(self):
        for seed in (1001, 8000):  # spent, in no block
            done, truth = self.generate(seed, environment="open-one")
            self.assertNotEqual(done.returncode, 0, seed)
            self.assertIn("$ATTENTION_EXPERIMENT", done.stderr)  # where the name came from is said
            self.assertIsNone(truth)

    def test_an_open_experiment_may_tune_on_development_seeds(self):
        # A confirmatory invocation that tunes first (h7_baselines --stage all,
        # dynamic_ior_robustness all) generates its development scenes under
        # the experiment's name too: what the study's check lets through, the
        # generator has to let through.
        done, truth = self.generate(3, environment="open-one")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual((truth["seed"], truth["experiment"]), (3, "open-one"))
        # A name without an open claim gets nothing, development seeds included.
        for name in ("closed-one", "no-such-experiment"):
            done, truth = self.generate(3, environment=name)
            self.assertNotEqual(done.returncode, 0, name)
            self.assertIsNone(truth)

    def test_other_seeds_are_generated_as_before(self):
        for seed in (3, 1001, 8000):
            done, truth = self.generate(seed)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertEqual(truth["seed"], seed)
            self.assertNotIn("experiment", truth)  # an additive field: absent unless the scene has an experiment

    def test_without_a_ledger_beside_it_the_generator_checks_nothing(self):
        os.remove(os.path.join(self.tmp, "eval", "seed_registry.json"))
        done, truth = self.generate(5001)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(truth["seed"], 5001)


if __name__ == "__main__":
    unittest.main()
