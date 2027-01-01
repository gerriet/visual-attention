"""The binary's side of "runs that describe themselves", through its command
line: the provenance block of its outputs, --print-config, the second stage's
choices as keys of the profile, and the refusal of keys without effect.

Needs the built binary: CTest passes its path in ATTENTION_BINARY. Without the
variable the tests are skipped, since the unit tests also run without a build.
"""

import hashlib
import json
import os
import subprocess
import tempfile
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BINARY = os.environ.get("ATTENTION_BINARY")
MOTION = os.path.join(REPO, "data", "test_images", "motion_seq")
IMAGE = os.path.join(REPO, "data", "test_images", "input.png")


def profile(name):
    return os.path.join(REPO, "configs", name)


def run(*arguments, expect=0, cwd=None):
    """Run the binary, in a scratch directory unless one is given; returns (stdout, stderr)."""
    with tempfile.TemporaryDirectory() as scratch:
        done = subprocess.run([BINARY] + [str(a) for a in arguments], capture_output=True, text=True,
                              cwd=cwd or scratch)
    if done.returncode != expect:
        raise AssertionError("exit %d, expected %d: %s\n%s" % (done.returncode, expect, done.stdout[-400:],
                                                               done.stderr[-600:]))
    return done.stdout, done.stderr


def sha256(text):
    return hashlib.sha256(text.encode()).hexdigest()


def as_recorded(argument):
    """An argument as the provenance block holds it: the home directory is "~"."""
    home = os.path.expanduser("~")
    return "~" + argument[len(home):] if argument == home or argument.startswith(home + os.sep) else argument


@unittest.skipUnless(BINARY, "ATTENTION_BINARY is not set")
class CliTest(unittest.TestCase):
    def setUp(self):
        if not os.path.isfile(BINARY):
            self.fail("ATTENTION_BINARY names no file: %s" % BINARY)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def path(self, name):
        return os.path.join(self.tmp.name, name)

    def write(self, name, text):
        with open(self.path(name), "w") as handle:
            handle.write(text)
        return self.path(name)

    def attend(self, *options, name="scan.json"):
        """--attend over the three-frame test stream; returns the scanpath JSON."""
        run("--attend", MOTION, "--no-save-frames", "--output", self.path("out"), "--emit-scanpath", self.path(name),
            *options)
        with open(self.path(name)) as handle:
            return json.load(handle)


class TestProvenanceBlock(CliTest):
    def test_version_names_the_build(self):
        report = json.loads(run("--version")[0])
        revision = report["git"]["revision"]
        self.assertTrue(revision == "unknown" or (len(revision) == 40 and set(revision) <= set("0123456789abcdef")))
        self.assertIn(report["git"]["dirty"], (True, False))
        self.assertTrue(report["build"]["opencv"])

    def test_a_first_stage_result_describes_its_run(self):
        arguments = [IMAGE, "--config", profile("default.yaml"), "--no-display", "--emit-json", self.path("r.json")]
        run(*arguments)
        with open(self.path("r.json")) as handle:
            block = json.load(handle)["provenance"]
        self.assertEqual(block["git"], json.loads(run("--version")[0])["git"])
        self.assertEqual(block["command_line"][1:], [as_recorded(a) for a in arguments])
        self.assertNotIn(os.path.expanduser("~"), json.dumps(block["command_line"]))
        self.assertIsNone(block["seed"])
        # The hash is of exactly the quoted text, which is what --print-config prints.
        self.assertEqual(block["config"]["sha256"], sha256(block["config"]["resolved"]))
        printed = run(*arguments, "--print-config")[0]
        self.assertEqual(printed, block["config"]["resolved"])
        self.assertIn("\npeaks:\n", printed)
        self.assertNotIn("attention_system", printed)

    def test_print_config_prints_the_configuration_and_runs_nothing(self):
        out = self.path("never.json")
        printed, _ = run("--attend", "/no/such/stream", "--config", profile("attend.yaml"), "--emit-scanpath", out,
                         "--print-config")
        self.assertTrue(printed.startswith("pipeline:\n"))
        self.assertIn("\nattention_system:\n  behavior: exploration\n", printed)
        self.assertFalse(os.path.exists(out))
        # Anywhere on the line, and without an image in the single-image mode.
        self.assertEqual(run("--print-config", "--config", profile("default.yaml"))[0],
                         run("--config", profile("default.yaml"), "--print-config")[0])

    def test_the_printed_configuration_is_a_profile_for_the_same_mode(self):
        for mode, name in ((["--attend", MOTION], "attend.yaml"), (["--attend", MOTION], "thesis/attend_field.yaml"),
                           ([IMAGE], "thesis/thesis.yaml"), (["--live", MOTION], "live.yaml")):
            with self.subTest(profile=name):
                printed = run(*mode, "--config", profile(name), "--print-config")[0]
                again = run(*mode, "--config", self.write("printed.yaml", printed), "--print-config")[0]
                self.assertEqual(again, printed)

    def test_a_scanpath_a_trace_and_a_shadow_describe_their_run(self):
        scan = self.attend("--config", profile("attend.yaml"), "--behavior", "object-ior", "--seed", "5",
                           "--emit-trace", self.path("trace"), "--shadow", "wide=spatial-ior,radius=90",
                           "--shadow-dir", self.path("shadows"))
        block = scan["provenance"]
        self.assertEqual(block["seed"], 5)
        self.assertEqual(block["config"]["sha256"], sha256(block["config"]["resolved"]))
        self.assertIn("\n  behavior: object-ior\n", block["config"]["resolved"])
        self.assertIn("--behavior", block["command_line"])
        with open(os.path.join(self.path("trace"), "trace.json")) as handle:
            self.assertEqual(json.load(handle)["provenance"], block)
        with open(os.path.join(self.path("shadows"), "wide.json")) as handle:
            shadow = json.load(handle)["provenance"]
        self.assertIn("\n  behavior: spatial-ior\n", shadow["config"]["resolved"])  # its own, not the main run's
        self.assertIn("\n    radius: 90\n", shadow["config"]["resolved"])
        self.assertNotEqual(shadow["config"]["sha256"], block["config"]["sha256"])

    def test_the_seed_is_recorded_beside_the_configuration_not_in_it(self):
        one = self.attend("--config", profile("attend.yaml"), "--behavior", "random", "--seed", "1", name="a.json")
        two = self.attend("--config", profile("attend.yaml"), "--behavior", "random", "--seed", "2", name="b.json")
        self.assertEqual((one["provenance"]["seed"], two["provenance"]["seed"]), (1, 2))
        self.assertEqual(one["provenance"]["config"]["sha256"], two["provenance"]["config"]["sha256"])


class TestRunRecord(CliTest):
    """A mode that writes pictures leaves attention_run.json beside them."""

    def record(self, directory):
        with open(os.path.join(directory, "attention_run.json")) as handle:
            document = json.load(handle)
        self.assertEqual(document["schema"], "attention-run/v1")
        block = document["provenance"]
        self.assertEqual(block["config"]["sha256"], sha256(block["config"]["resolved"]))
        self.assertEqual(block["git"], json.loads(run("--version")[0])["git"])
        return block

    def test_picture_modes_record_the_run_in_their_directory(self):
        stills = os.path.dirname(IMAGE)
        for label, arguments in (("--sequence", ["--sequence", MOTION, "--config", profile("default.yaml")]),
                                 ("--batch", ["--batch", stills, "--config", profile("default.yaml")]),
                                 ("--live", ["--live", MOTION, "--config", profile("live.yaml"), "--no-display",
                                             "--frames", "2"]),
                                 ("--attend", ["--attend", MOTION, "--config", profile("attend.yaml"), "--seed", "4"])):
            with self.subTest(mode=label):
                out = self.path("out_" + label.strip("-"))
                run(*arguments, "--output", out)
                block = self.record(out)
                # The configuration is the one --print-config prints for the same arguments.
                self.assertEqual(block["config"]["resolved"], run(*arguments, "--output", out, "--print-config")[0])
                self.assertEqual(block["seed"], 4 if label == "--attend" else None)
                self.assertIn(label, block["command_line"])

    def test_a_single_image_records_the_run_beside_its_picture(self):
        run(IMAGE, "--no-display", cwd=self.tmp.name)
        block = self.record(self.path("results"))
        self.assertTrue(os.path.exists(os.path.join(self.path("results"), "pipeline_output.png")))
        self.assertIn("\n  selection: nms\n", block["config"]["resolved"])

    def test_no_record_where_no_picture_is_written(self):
        out = self.path("nothing")
        self.attend("--config", profile("attend.yaml"))  # --no-save-frames, into self.path("out")
        self.assertFalse(os.path.exists(os.path.join(self.path("out"), "attention_run.json")))
        run("--attend", MOTION, "--print-config", "--output", out)
        self.assertFalse(os.path.exists(out))


class TestProfileDecides(CliTest):
    OPTIONS = ["--behavior", "object-ior", "--ior-radius", "45", "--ior-decay", "0.7", "--processors",
               "roi-probe,region-descriptor", "--process-cadence", "frame", "--roi-margin", "0.1"]
    KEYS = ("attention_system:\n  behavior: object-ior\n  ior: {radius: 45, decay: 0.7}\n"
            "  processors: [roi-probe, region-descriptor]\n  process_cadence: frame\n  roi_margin: 0.1\n")

    def base(self):
        with open(profile("attend.yaml")) as handle:
            text = handle.read()
        self.assertNotIn("attention_system:", text)  # or the two sections below would collide
        return text

    def test_options_and_profile_keys_give_the_same_run(self):
        by_options = self.attend("--config", profile("attend.yaml"), *self.OPTIONS, name="options.json")
        by_profile = self.attend("--config", self.write("keys.yaml", self.base() + self.KEYS), name="profile.json")
        self.assertEqual(by_options["scanpath"], by_profile["scanpath"])
        self.assertTrue(by_options["scanpath"])
        self.assertEqual(len(by_options["annotations"]), len(by_profile["annotations"]))
        self.assertTrue(by_options["annotations"])  # the processors ran in both
        # One configuration, one hash, whichever way it was given.
        self.assertEqual(by_options["provenance"]["config"], by_profile["provenance"]["config"])
        plain = self.attend("--config", profile("attend.yaml"), name="plain.json")
        self.assertNotEqual(plain["provenance"]["config"]["sha256"], by_profile["provenance"]["config"]["sha256"])

    def test_an_option_overrides_the_profile_and_an_absent_one_does_not(self):
        path = self.write("keys.yaml", self.base() + self.KEYS)
        kept = run("--attend", MOTION, "--config", path, "--print-config")[0]
        for line in ("  behavior: object-ior\n", "    radius: 45\n", "    decay: 0.7\n", "  process_cadence: frame\n",
                     "  processors: [roi-probe, region-descriptor]\n", "  roi_margin: 0.1\n"):
            self.assertIn(line, kept)
        changed = run("--attend", MOTION, "--config", path, "--behavior", "greedy", "--ior-radius", "30",
                      "--processors", "roi-probe", "--process-cadence", "dwell", "--roi-margin", "0.3",
                      "--print-config")[0]
        for line in ("  behavior: greedy\n", "    radius: 30\n", "    decay: 0.7\n", "  process_cadence: dwell\n",
                     "  processors: [roi-probe]\n", "  roi_margin: 0.3\n"):
            self.assertIn(line, changed)

    def test_controller_keys_reach_the_run(self):
        text = self.base() + ("attention_system:\n  controller: mog2\n  processors: [roi-probe]\n"
                              "  mog2_max_rois: 3\n  mog2_width: 160\n")
        scan = self.attend("--config", self.write("mog2.yaml", text))
        self.assertEqual(scan["processing"]["controller"], "mog2")
        self.assertEqual(scan["scanpath"], [])  # this controller builds no object files
        self.assertEqual(self.attend("--config", profile("attend.yaml"), "--processors", "roi-probe", "--controller",
                                     "mog2", "--mog2-max-rois", "3", name="b.json")["processing"]["controller"],
                         "mog2")

    def test_a_baseline_controller_runs_with_frame_saving_left_on(self):
        stdout, _ = run("--attend", MOTION, "--config", profile("attend.yaml"), "--controller", "mog2",
                        "--processors", "roi-probe", "--output", self.path("frames"))
        self.assertIn("no per-frame objects.png is written", stdout)
        self.assertIn("Attend complete", stdout)

    def test_live_takes_its_processors_from_the_profile(self):
        with open(profile("live.yaml")) as handle:
            text = handle.read() + "attention_system:\n  processors: [roi-probe]\n  roi_margin: 0.1\n"
        path = self.write("live.yaml", text)
        printed = run("--live", MOTION, "--config", path, "--print-config")[0]
        self.assertIn("  processors: [roi-probe]\n", printed)
        self.assertIn("  roi_margin: 0.1\n", printed)
        self.assertNotIn("process_cadence", printed)  # the demonstrator has its own loop
        self.assertNotIn("controller", printed)
        self.assertIn("  processors: [region-descriptor]\n",
                      run("--live", MOTION, "--config", path, "--processors", "region-descriptor",
                          "--print-config")[0])
        # Without either, the demonstrator's own default.
        self.assertIn("  processors: [region-descriptor]\n",
                      run("--live", MOTION, "--config", profile("live.yaml"), "--print-config")[0])
        stdout, _ = run("--live", MOTION, "--config", path, "--no-display", "--frames", "2", "--output",
                        self.path("live"))
        self.assertIn("Live complete: 2 frames", stdout)


class TestKeysWithoutEffect(CliTest):
    def refused(self, *arguments):
        _, stderr = run(*arguments, expect=1)
        self.assertIn("have no effect under", stderr)
        return stderr

    def test_the_first_stages_selection_is_refused_where_the_second_stage_selects(self):
        for mode in (["--attend", MOTION], ["--live", MOTION]):
            for name, key in (("modern.yaml", "pipeline.selection: 'selection: neural-field'"),
                              ("find_red.yaml", "pipeline.selection: 'selection: ior'"),
                              ("kalman.yaml", "pipeline.selection: 'selection: kalman-mot'"),
                              ("control_random_roi.yaml", "selection: random' cannot take effect"),
                              ("default.yaml", "peaks: the peak budget")):
                with self.subTest(mode=mode[0], profile=name):
                    self.assertIn(key, self.refused(*mode, "--config", profile(name), "--print-config"))
        stderr = self.refused("--attend", MOTION, "--config", profile("modern.yaml"))
        self.assertIn("pipeline.selection_params", stderr)  # every key, not the first only
        self.assertIn("peaks: the peak budget", stderr)
        self.assertIn("cluster_source: field", stderr)       # ... and where the setting lives in this mode

    def test_the_legacy_alias_is_refused_too(self):
        path = self.write("alias.yaml", "peaks:\n  enable_ior: true\n")
        self.assertIn("selection: ior", self.refused("--attend", MOTION, "--config", path))

    def test_what_claims_nothing_is_accepted(self):
        for name in ("attend.yaml", "thesis/attend.yaml", "thesis/attend_esab2.yaml", "thesis/attend_field.yaml",
                     "thesis/attend_field128.yaml", "attend_identity.yaml", "attend_proto.yaml",
                     "attend_fixed_scale.yaml", "control_motion_roi.yaml", "demo_stereo.yaml", "live.yaml"):
            with self.subTest(profile=name):
                printed = run("--attend", MOTION, "--config", profile(name), "--print-config")[0]
                self.assertRegex(printed, r"\n  selection: (nms|none)\n")
                self.assertNotIn("\npeaks:\n", printed)
        # selection_params are the second stage's field parameters with field clusters, and only then.
        self.assertIn("  selection_params:\n", run("--attend", MOTION, "--config",
                                                   profile("thesis/attend_field.yaml"), "--print-config")[0])
        path = self.write("params.yaml", "pipeline:\n  selection: nms\n  selection_params: {alpha: 0.5}\n")
        self.assertIn("pipeline.selection_params", self.refused("--attend", MOTION, "--config", path))

    def test_without_a_profile_the_first_stage_selects_nothing(self):
        self.assertIn("\n  selection: none\n", run("--attend", MOTION, "--print-config")[0])
        self.assertIn("\n  selection: none\n", run("--live", MOTION, "--print-config")[0])
        self.assertIn("\n  selection: nms\n", run(IMAGE, "--print-config")[0])  # where peaks are the output

    def test_a_second_stage_profile_is_refused_where_no_second_stage_runs(self):
        for mode, label in (([IMAGE], "a single image"), (["--batch", os.path.dirname(IMAGE)], "--batch"),
                            (["--sequence", MOTION], "--sequence")):
            with self.subTest(mode=label):
                stderr = self.refused(*mode, "--config", profile("attend_proto.yaml"), "--print-config")
                self.assertIn("no effect under " + label, stderr)
                self.assertIn("attention_system: read by the second stage only", stderr)
        history = self.write("history.yaml", "priority:\n  location_history_weight: 0.2\n  top_down_weight: 1.0\n")
        stderr = self.refused(IMAGE, "--config", history, "--print-config")
        self.assertIn("priority.location_history_weight", stderr)
        self.assertNotIn("priority.top_down_weight", stderr)  # the first stage applies this one
        # --learn-weights reads a profile written for another mode, on purpose.
        run("--learn-weights", "--config", profile("attend_proto.yaml"), "--print-config")

    def test_live_refuses_the_keys_that_schedule_processors_under_attend(self):
        with open(profile("live.yaml")) as handle:
            text = handle.read() + "attention_system:\n  process_cadence: frame\n  controller: mog2\n"
        stderr = self.refused("--live", MOTION, "--config", self.write("live.yaml", text), "--print-config")
        self.assertIn("attention_system.process_cadence", stderr)
        self.assertIn("attention_system.controller", stderr)

    def test_the_input_and_output_sections_are_not_judged(self):
        # They say where things go, not what is computed, and the frozen profiles carry them.
        path = self.write("io.yaml", "input:\n  image: nowhere.png\noutput:\n  display: false\n  output_dir: x/\n")
        run("--attend", MOTION, "--config", path, "--print-config")
        run("--batch", os.path.dirname(IMAGE), "--config", path, "--print-config")


if __name__ == "__main__":
    unittest.main()
