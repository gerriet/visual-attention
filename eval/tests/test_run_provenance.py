"""The Python side of the provenance record: what a summary says about the run
that wrote it, and the check that keeps --resume from mixing results."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest

import run_provenance
from run_provenance import fingerprint, guard_resume, provenance


def record(revision="a" * 40, dirty=False, profiles=None):
    return {"git": {"revision": "f" * 40, "dirty": False}, "command_line": ["x.py"], "python": "3", "seeds": {},
            "binary": {"git": {"revision": revision, "dirty": dirty}, "build": {"type": "Release"}},
            "profiles": {name: {"sha256": digest} for name, digest in (profiles or {"configs/a.yaml": "1" * 64}).items()}}


class TestProvenance(unittest.TestCase):
    def test_arguments_are_read_without_being_named(self):
        with tempfile.TemporaryDirectory() as tmp:
            profile = os.path.join(tmp, "arm.yaml")
            other = os.path.join(tmp, "other.yaml")
            for path, text in ((profile, "pipeline: {fusion: max}\n"), (other, "pipeline: {fusion: mean}\n")):
                with open(path, "w") as handle:
                    handle.write(text)
            args = argparse.Namespace(config=profile, configs=[other, os.path.join(tmp, "missing.yaml")], seeds=5,
                                      seed0=100, fresh_seed0=None, out="results/x", frames=24)
            got = provenance(args)
        self.assertEqual(got["seeds"], {"seeds": 5, "seed0": 100})  # every seed argument that was given, by name
        self.assertEqual(sorted(got["profiles"]), sorted([profile, other]))  # the missing file is no profile
        self.assertEqual(got["profiles"][profile]["sha256"],
                         hashlib.sha256(b"pipeline: {fusion: max}\n").hexdigest())  # of the file's bytes
        self.assertNotEqual(got["profiles"][profile]["sha256"], got["profiles"][other]["sha256"])
        self.assertNotIn("binary", got)  # no binary argument, so none is claimed
        self.assertEqual(got["command_line"][1:], sys.argv[1:])

    def test_the_checkout_is_this_repository(self):
        got = provenance()
        here = os.path.dirname(os.path.abspath(run_provenance.__file__))
        head = subprocess.run(["git", "-C", here, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        if not head:
            self.skipTest("not a git checkout")
        self.assertEqual(got["git"]["revision"], head)
        self.assertIn(got["git"]["dirty"], (True, False))

    def test_outside_a_checkout_the_revision_is_unknown(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(run_provenance.git_state(tmp)["revision"], "unknown")

    def test_a_binary_that_does_not_answer_is_recorded_as_none(self):
        self.assertIsNone(run_provenance.binary_build(sys.executable))  # prints a version, but no JSON
        self.assertIsNone(run_provenance.binary_build("/no/such/binary"))
        self.assertIsNone(provenance(binary="/no/such/binary")["binary"])

    def test_home_is_written_as_tilde(self):
        home = os.path.expanduser("~")
        self.assertEqual(run_provenance._home_as_tilde(os.path.join(home, "data", "x.avi")), "~/data/x.avi")
        self.assertEqual(run_provenance._home_as_tilde(home + "x/y"), home + "x/y")  # shares the prefix only
        self.assertEqual(run_provenance._home_as_tilde("configs/attend.yaml"), "configs/attend.yaml")


class TestGuardResume(unittest.TestCase):
    def test_a_fresh_run_starts_the_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs = guard_resume(tmp, record(), resume=False)
            self.assertEqual(len(runs), 1)
            with open(os.path.join(tmp, run_provenance.HISTORY_FILE)) as handle:
                self.assertEqual(json.load(handle)["runs"], runs)
            # Without --resume the directory is started over, and so is its history.
            self.assertEqual(len(guard_resume(tmp, record(revision="b" * 40), resume=False)), 1)

    def test_resume_with_the_same_binary_and_profiles_continues(self):
        with tempfile.TemporaryDirectory() as tmp:
            guard_resume(tmp, record(), resume=False)
            later = record()
            later["command_line"] = ["x.py", "--resume", "--seeds", "40"]  # what a resumed run changes on purpose
            later["seeds"] = {"seeds": 40}
            later["git"] = {"revision": "e" * 40, "dirty": True}  # the checkout moved, the binary did not
            runs = guard_resume(tmp, later, resume=True)
            self.assertEqual(len(runs), 2)
            self.assertNotIn("mixed_resume", runs[-1])

    def test_resume_across_a_changed_binary_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            guard_resume(tmp, record(), resume=False)
            with self.assertRaises(SystemExit) as caught:
                guard_resume(tmp, record(revision="b" * 40), resume=True)
            self.assertIn("binary", str(caught.exception))
            self.assertIn("--allow-mixed-resume", str(caught.exception))
            with open(os.path.join(tmp, run_provenance.HISTORY_FILE)) as handle:
                self.assertEqual(len(json.load(handle)["runs"]), 1)  # the refused run left no trace

    def test_resume_across_a_changed_or_added_profile_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            guard_resume(tmp, record(), resume=False)
            with self.assertRaises(SystemExit) as caught:
                guard_resume(tmp, record(profiles={"configs/a.yaml": "2" * 64}), resume=True)
            self.assertIn("profile configs/a.yaml", str(caught.exception))
            with self.assertRaises(SystemExit):
                guard_resume(tmp, record(profiles={"configs/a.yaml": "1" * 64, "configs/b.yaml": "3" * 64}),
                             resume=True)
            with self.assertRaises(SystemExit):
                guard_resume(tmp, record(dirty=True), resume=True)  # built from changed sources since

    def test_a_knowing_mix_is_allowed_and_recorded(self):
        with tempfile.TemporaryDirectory() as tmp:
            guard_resume(tmp, record(), resume=False)
            runs = guard_resume(tmp, record(revision="b" * 40), resume=True, allow_mixed=True)
            self.assertEqual(len(runs), 2)
            self.assertTrue(any("binary" in line for line in runs[-1]["mixed_resume"]))

    def test_results_without_a_history_can_be_resumed_and_say_so(self):
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "rows.json"), "w") as handle:
                handle.write("[]")
            runs = guard_resume(tmp, record(), resume=True)
            self.assertTrue(runs[-1]["resumed_without_history"])
        with tempfile.TemporaryDirectory() as tmp:  # a staged study: never stops, always records
            guard_resume(tmp, record("aaa"), resume=True, allow_mixed=True)
            staged = guard_resume(tmp, record("bbb"), resume=True, allow_mixed=True)
            self.assertEqual(len(staged), 2)
            self.assertIn("binary", staged[-1]["mixed_resume"][0])
            self.assertNotIn("mixed_resume", guard_resume(tmp, record("bbb"), resume=True, allow_mixed=True)[-1])
        with tempfile.TemporaryDirectory() as tmp:  # --resume on an empty directory is a fresh start
            self.assertNotIn("resumed_without_history", guard_resume(tmp, record(), resume=True)[-1])

    def test_the_fingerprint_ignores_what_a_resumed_run_changes(self):
        a, b = record(), record()
        b["command_line"], b["seeds"], b["git"] = ["other"], {"seeds": 9}, {"revision": "0" * 40, "dirty": True}
        self.assertEqual(fingerprint(a), fingerprint(b))
        self.assertNotEqual(fingerprint(a), fingerprint(record(revision="b" * 40)))
        no_binary = record()
        del no_binary["binary"]
        self.assertIsNone(fingerprint(no_binary)["binary"])


if __name__ == "__main__":
    unittest.main()
