"""Unit tests for the recognition-scheduler pilot (eval/recognition_scheduler.py):
geometry, the simulated recogniser, belief models, policies on toy cases, metrics."""

import json
import os
import random
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import recognition_scheduler as rs


def cand(label, sal=0.5, gid=0, cov=1.0, event=False, kinds=()):
    return rs.Cand(label, sal, [0, 0, 10, 10], (0, 0, 10, 10), gid, cov, (gid,) if gid is not None else (),
                   gid, event, 0, kinds=kinds)


def toy(frames=30, files=((1, 0), (2, 1), (3, 2)), n_ids=3):
    """Static scene: file label -> identity, all visible and observed every frame."""
    cands = [[cand(label, 0.5 + 0.1 * label, gid) for label, gid in files] for _ in range(frames)]
    vis = [[gid for _, gid in files] for _ in range(frames)]
    return rs.Prepared(n_ids, list(range(n_ids)), frames, cands, vis, {}, [], "toy")


def view(*labels, sal=None, last=None, beliefs=None):
    cs = []
    for i, label in enumerate(labels):
        fb = rs.FileBelief(rs.Posterior, 3, {0: 0, 1: 1, 2: 2}, [0, 1, 2], rs.HAZARD)
        fb.last_call = (last or {}).get(label, -1)
        fb.calls = 0 if fb.last_call < 0 else 1
        cs.append((cand(label, (sal or {}).get(label, 0.5)), fb))
    return cs


class TestGeometry(unittest.TestCase):
    def test_coverage(self):
        self.assertAlmostEqual(rs.coverage((0, 0, 10, 10), (5, 0, 15, 10)), 0.5)
        self.assertEqual(rs.coverage((0, 0, 1, 1), (5, 5, 6, 6)), 0.0)

    def test_roi_margin_and_clip(self):
        self.assertEqual(rs.roi_of([20, 20, 40, 40], (100, 100)), (10, 10, 70, 70))
        self.assertEqual(rs.roi_of([0, 0, 40, 40], (50, 50)), (0, 0, 50, 50))


class TestRecogniser(unittest.TestCase):
    def test_nothing_when_no_object(self):
        p = toy()
        self.assertEqual(rs.recognise(p, cand(1, gid=None, cov=0.1), 0.9, 0, 0, "k"), (None, 0.0))

    def test_accuracy_matches_q(self):
        p = toy()
        c = cand(1, gid=0, cov=0.5)
        hits = sum(rs.recognise(p, c, 0.8, t, 0, "k")[0] == 0 for t in range(4000))
        self.assertAlmostEqual(hits / 4000, 0.4, delta=0.03)  # q = 0.8 * 0.5

    def test_wrong_answers_are_wrong_and_deterministic(self):
        p = toy()
        c = cand(1, gid=0)
        outs = [rs.recognise(p, c, 0.0, t, 0, "k")[0] for t in range(50)]
        self.assertTrue(all(o in (1, 2) for o in outs))
        self.assertEqual(outs, [rs.recognise(p, c, 0.0, t, 0, "k")[0] for t in range(50)])


class TestBeliefs(unittest.TestCase):
    def test_majority_is_permanent_and_confidence_only_breaks_ties(self):
        m = rs.Majority(3)
        for _ in range(3):
            m.observe(1, 0.1)
        for _ in range(2):
            m.observe(2, 0.99)
        self.assertEqual(m.best(), 1)  # count wins over confidence (SYS-3)
        self.assertIsNone(m.claim())  # mean confidence 0.1 < 0.5: not settled
        m2 = rs.Majority(3)
        for _ in range(2):
            m2.observe(1, 0.9)
        for _ in range(50):
            m2.tick()
        self.assertEqual(m2.claim(), 1)  # no forgetting, ever

    def test_posterior_converges_and_forgets(self):
        b = rs.Posterior(3, hazard=0.05)
        for _ in range(4):
            b.observe(1, 0.9, idx={0: 0, 1: 1, 2: 2})
        self.assertEqual(b.claim_idx(), 1)
        for _ in range(200):
            b.tick()
        self.assertIsNone(b.claim_idx())
        self.assertLess(abs(b.p[0] - b.prior[0]), 0.01)

    def test_negative_evidence_moves_mass_to_no_object(self):
        b = rs.Posterior(3)
        for _ in range(3):
            b.observe(None, 0.0, idx={})
        self.assertGreater(b.p[3], rs.NULL_PRIOR)

    def test_entropy_gain_is_larger_for_uncertain_belief(self):
        fresh, sure = rs.Posterior(3), rs.Posterior(3)
        for _ in range(4):
            sure.observe(0, 0.9, idx={0: 0, 1: 1, 2: 2})
        self.assertGreater(fresh.entropy_gain(0.9), sure.entropy_gain(0.9))
        self.assertGreaterEqual(sure.entropy_gain(0.9), 0.0)

    def test_likelihood_rows_are_distributions(self):
        L = rs.likelihood_matrix(5, 0.7)
        np.testing.assert_allclose(L.sum(1), 1.0)


class TestPolicies(unittest.TestCase):
    def setUp(self):
        self.ctx = rs.Ctx(10, random.Random(0), 0.9)

    def test_round_robin_picks_least_recently_called(self):
        self.assertEqual(rs.pol_round_robin(view(1, 2, 3, last={1: 5, 2: 2, 3: 8}), self.ctx), 2)
        self.assertEqual(rs.pol_round_robin(view(1, 2, last={1: 5}), self.ctx), 2)  # never called first

    def test_salience_picks_most_salient(self):
        self.assertEqual(rs.pol_salience(view(1, 2, 3, sal={1: 0.2, 2: 0.9, 3: 0.4}), self.ctx), 2)

    def test_exploration_never_attended_first_then_oldest(self):
        v = view(1, 2, 3, last={1: 9, 2: 3}, sal={3: 0.1})
        self.assertEqual(rs.pol_exploration(v, self.ctx), 3)  # never attended, despite low saliency
        v = view(1, 2, last={1: 9, 2: 3})
        self.assertEqual(rs.pol_exploration(v, self.ctx), 2)

    def test_identification_skips_settled_and_given_up(self):
        v = view(1, 2, 3)
        for _ in range(2):
            v[0][1].m.observe(0, 0.9, idx={0: 0, 1: 1, 2: 2})  # settled
        for _ in range(rs.GIVE_UP):
            v[1][1].m.observe(None, 0.0, idx={})  # inspected to the limit, nothing found
        self.assertEqual(rs.pol_identification(v, self.ctx), 3)
        for _ in range(rs.GIVE_UP):
            v[2][1].m.observe(None, 0.0, idx={})
        self.assertIsNone(rs.pol_identification(v, self.ctx))

    def test_voi_prefers_uncertain_file(self):
        v = view(1, 2)
        for _ in range(4):
            v[0][1].m.observe(0, 0.9, idx={0: 0, 1: 1, 2: 2})
        self.assertEqual(rs.pol_voi(v, self.ctx), 2)

    def test_voi_ties_by_staleness(self):
        v = view(1, 2, last={1: 8, 2: 1})
        self.assertEqual(rs.pol_voi(v, self.ctx), 2)

    def test_random_picks_a_candidate(self):
        self.assertIn(rs.pol_random(view(1, 2, 3), self.ctx), (1, 2, 3))


class TestSimulation(unittest.TestCase):
    def test_all_identifies_everything_and_none_memory_does_not(self):
        p = toy()
        a = rs.simulate(p, "all", "posterior", 0.0, 0.9)
        self.assertGreater(a["knowledge"], 0.9)
        self.assertAlmostEqual(a["calls_per_frame"], 3.0)
        n = rs.simulate(p, "none-memory", "posterior", 0.5, 0.9)
        self.assertLess(n["knowledge"], 0.2)

    def test_budget_is_respected(self):
        p = toy()
        for pol in ("round-robin", "voi", "periodic-all"):
            r = rs.simulate(p, pol, "posterior", 0.5, 0.9)
            self.assertLessEqual(r["calls_per_frame"], 0.5 + 0.1, pol)

    def test_memory_beats_no_memory_at_low_budget(self):
        p = toy(frames=60)
        m = rs.simulate(p, "round-robin", "posterior", 0.5, 0.9)
        n = rs.simulate(p, "none-memory", "posterior", 0.5, 0.9)
        self.assertGreater(m["knowledge"], n["knowledge"] + 0.3)

    def test_stale_binding_is_wrong_for_majority_but_not_for_hazard_posterior(self):
        # file 1 is identity 0 for 30 frames, then (a tracker switch) identity 1.
        frames = 90
        cands = [[cand(1, gid=0 if t < 30 else 1)] for t in range(frames)]
        vis = [[0 if t < 30 else 1] for t in range(frames)]
        p = rs.Prepared(2, [0, 1], frames, cands, vis, {}, [], "switch")
        maj = rs.simulate(p, "round-robin", "majority", 1.0, 0.9)
        post = rs.simulate(p, "round-robin", "posterior", 1.0, 0.9)
        self.assertGreater(post["knowledge"], maj["knowledge"])
        self.assertLess(post["wrong"], maj["wrong"] + 1e-9)

    def test_reset_on_event_drops_stale_belief(self):
        frames = 40
        cands = [[cand(1, gid=0 if t < 20 else 1, event=(t == 20))] for t in range(frames)]
        vis = [[0 if t < 20 else 1] for t in range(frames)]
        p = rs.Prepared(2, [0, 1], frames, cands, vis, {}, [], "ev")
        plain = rs.simulate(p, "round-robin", "posterior", 0.1, 0.9)
        reset = rs.simulate(p, "round-robin", "posterior+reset", 0.1, 0.9)
        self.assertLessEqual(reset["wrong"], plain["wrong"])

    def test_time_to_identify_censors(self):
        p = toy(frames=10)
        p.late, p.onset = [0], {0: 4}
        r = rs.time_to_identify(p, {})
        self.assertEqual(r["time_to_identify"], 10)  # visible span, never identified
        self.assertEqual(r["identified_late"], 0.0)
        r = rs.time_to_identify(p, {0: 6})
        self.assertEqual(r["time_to_identify"], 2)

    def test_tracker_facts(self):
        f = rs.tracker_facts(toy())
        self.assertAlmostEqual(f["tracked_fraction"], 1.0)
        self.assertAlmostEqual(f["files_per_object"], 1.0)
        self.assertAlmostEqual(f["switches_per_track"], 0.0)

    def test_summary_of_a_run_with_budgets_of_its_own(self):
        # --budgets 0.5,1: the area under the curve is over the budgets that
        # ran, not over the default list (which stopped the summary).
        budgets, q0s = (0.5, 1.0), (0.9,)
        key, res = rs.job(("t/s", tracks(), budgets, q0s, rs.HAZARD, "real", None))
        summary = rs.summarize({"t": {"s": res}}, budgets, q0s)
        self.assertIn("round-robin|posterior+reset|0.9", summary["trackers"]["t"]["auc"])
        self.assertEqual(summary["trackers"]["t"]["n_scenes"], 1)

    def test_auc_of_constant_knowledge(self):
        res = {"t": {"s": {"runs": {"p|m|%s|0.9" % b: {"knowledge": 1.0} for b in rs.BUDGETS}}}}
        self.assertAlmostEqual(rs.auc(res, "t", "p", "m", 0.9)[0], 0.975)


def tracks(events=True):
    """One file on one object. It is seen on frames 0, 1 and 3: the gap before
    frame 3 is what the inferred rule flags. The store reports an event on
    frame 1, where the boxes show nothing."""
    box = [10, 10, 20, 20]
    seen = (0, 1, 3)
    out = {"size": [100, 100], "n_ids": 1, "onset": {"0": 0}, "frames": 4,
           "gt": {str(f): [[0, [10, 10, 30, 30]]] for f in range(4)},
           "files": {str(f): ([[1, box, 0.5, 0, f]] if f in seen else []) for f in range(4)}}
    if events:
        out["events"] = {"0": [], "1": [["revival", 1]], "2": [], "3": []}
    return out


def flags(prepared, name):
    return [[getattr(c, name) for c in row] for row in prepared.cands]


class TestEventSources(unittest.TestCase):
    """What resets a posterior+reset belief: the discontinuities inferred from
    the boxes (the pilot as published) or the store's own tracking events."""

    def test_the_default_is_the_inferred_rule_of_the_pilot(self):
        p = rs.prepare(tracks())
        self.assertEqual(flags(p, "event"), [[False], [False], [], [True]])

    def test_real_events_are_the_ones_the_store_reported(self):
        p = rs.prepare(tracks(), events="real")
        self.assertEqual(flags(p, "event"), [[False], [True], [], [False]])

    def test_both_signals_stay_on_the_candidate_whichever_is_used(self):
        for source in rs.EVENT_SOURCES:
            p = rs.prepare(tracks(), events=source)
            self.assertEqual(flags(p, "inferred"), [[False], [False], [], [True]], source)
            self.assertEqual(flags(p, "real"), [[False], [True], [], [False]], source)

    def test_an_event_on_another_file_is_not_this_files(self):
        tr = tracks()
        tr["events"]["1"] = [["duplicate_fold", 7]]
        self.assertEqual(flags(rs.prepare(tr, events="real"), "event"), [[False], [False], [], [False]])

    def test_real_events_need_tracks_that_carry_them(self):
        with self.assertRaises(ValueError):
            rs.prepare(tracks(events=False), events="real")
        with self.assertRaises(ValueError):
            rs.prepare(tracks(), events="guessed")
        rs.prepare(tracks(events=False))  # the inferred rule needs nothing but the boxes

    def test_tracker_facts_say_how_often_each_signal_fires(self):
        facts = rs.tracker_facts(rs.prepare(tracks()))
        self.assertAlmostEqual(facts["events_real"], 1 / 3)  # three file-frames
        self.assertAlmostEqual(facts["events_inferred"], 1 / 3)
        self.assertAlmostEqual(facts["events_inferred_only"], 1 / 3)
        self.assertAlmostEqual(facts["events_real_only"], 1 / 3)

    def test_an_event_of_a_kind_the_harness_does_not_know_stops_it(self):
        tr = tracks()
        tr["events"]["1"] = [["teleport", 1]]
        with self.assertRaises(ValueError) as stopped:
            rs.prepare(tr, events="real")
        self.assertIn("teleport", str(stopped.exception))

    def test_a_real_event_relaxes_by_the_amount_of_its_kind(self):
        # One file; on frame 5 the store reports events on it. The replay hands
        # each to the belief with the amount of its kind, in the store's order.
        def amounts(kinds, relaxation, events="real"):
            cands = [[cand(1, gid=0, event=(f == 5), kinds=kinds if f == 5 else ())] for f in range(8)]
            p = rs.Prepared(4, [0, 1, 2, 3], 8, cands, [[0]] * 8, {}, [], "kinds", events,
                            rs.parse_relaxation(relaxation))
            with mock.patch.object(rs.Posterior, "relax", autospec=True) as relax, \
                    mock.patch.object(rs.Posterior, "reset", autospec=True) as reset:
                rs.simulate(p, "round-robin", "posterior+reset", 1.0, 0.9)
            return [call.args[1] for call in relax.call_args_list], reset.call_count

        self.assertEqual(amounts(("revival",), None), ([0.8], 0))
        self.assertEqual(amounts(("reidentification", "duplicate_fold"), None), ([0.15, 0.2], 0))
        self.assertEqual(amounts(("size_jump",), "all=1,size_jump=0.25"), ([0.25], 0))
        self.assertEqual(amounts((), None), ([], 0))
        # The inferred signal has no kind: it resets, as in the pilot.
        self.assertEqual(amounts(("revival",), None, events="inferred"), ([], 1))

    def test_a_relaxation_is_the_mixture_with_the_prior(self):
        belief = rs.Posterior(4)
        belief.observe(0, 0.9, idx={0: 0, 1: 1, 2: 2, 3: 3})
        belief.observe(0, 0.9, idx={0: 0, 1: 1, 2: 2, 3: 3})
        before = belief.p.copy()
        belief.relax(0.0)
        np.testing.assert_allclose(belief.p, before)
        belief.relax(0.25)
        np.testing.assert_allclose(belief.p, 0.75 * before + 0.25 * belief.prior)
        self.assertAlmostEqual(float(belief.p.sum()), 1.0)
        belief.relax(1.0)
        np.testing.assert_allclose(belief.p, belief.prior)

    def test_relaxation_is_read_over_the_defaults(self):
        self.assertEqual(rs.parse_relaxation(None), rs.EVENT_RELAXATION)
        self.assertEqual(rs.parse_relaxation("all=1"), {kind: 1.0 for kind in rs.EVENT_KINDS})
        mixed = rs.parse_relaxation("all=1,size_jump=0,position_jump=0.25")
        self.assertEqual((mixed["revival"], mixed["size_jump"], mixed["position_jump"]), (1.0, 0.0, 0.25))
        for bad in ("vanished=1", "revival=2", "revival", "revival=much"):
            with self.assertRaises(ValueError, msg=bad):
                rs.parse_relaxation(bad)

    @unittest.skipUnless(os.environ.get("ATTENTION_BINARY"), "needs the built binary (ATTENTION_BINARY)")
    def test_the_default_amounts_are_the_stores(self):
        # The profile the harness derives, as the binary resolves it.
        with tempfile.TemporaryDirectory() as scratch:
            profile = rs.profile_with_events("configs/attend_identity.yaml", scratch)
            amounts = rs.binary_relaxation(os.environ["ATTENTION_BINARY"], profile)
        self.assertEqual(amounts, rs.EVENT_RELAXATION)
        self.assertEqual(tuple(amounts), rs.EVENT_KINDS)  # in the store's order

    def test_a_binary_that_reports_other_kinds_is_not_run(self):
        # A stand-in for a binary from before the box jumps: it prints four kinds.
        with tempfile.TemporaryDirectory() as scratch:
            old = os.path.join(scratch, "attention")
            with open(old, "w") as handle:
                handle.write("#!/bin/sh\nprintf '  belief:\\n    event_relaxation:\\n      merge: 1\\n"
                             "      revival: 1\\n      reidentification: 1\\n      duplicate_fold: 1\\n'\n")
            os.chmod(old, 0o755)
            with self.assertRaises(ValueError) as stopped:
                rs.run_attend(old, scratch, None, [], "object-ior", scratch)
            self.assertIn("size_jump", str(stopped.exception))
            self.assertFalse(os.path.exists(os.path.join(scratch, "trace_object-ior")))

    def test_tracks_cached_with_other_kinds_of_event_are_made_again(self):
        with tempfile.TemporaryDirectory() as scratch:
            path = os.path.join(scratch, "tracks.json")
            current = dict(tracks(), event_kinds=list(rs.EVENT_KINDS))
            for written, kept in ((current, True), (tracks(), False), (tracks(events=False), False),
                                  (dict(current, event_kinds=list(rs.EVENT_KINDS[:4])), False)):
                with open(path, "w") as handle:
                    json.dump(written, handle)
                self.assertEqual(rs.cached_tracks(path), written if kept else None)
            self.assertIsNone(rs.cached_tracks(os.path.join(scratch, "absent.json")))

    def test_switches_are_counted_by_the_signal_that_saw_them(self):
        # File 1 covers object 0, then object 1 from frame 2 (a switch, with a
        # store event), then object 0 again from frame 4 (a switch nobody saw).
        objects = [0, 0, 1, 1, 0]
        kinds = [(), (), ("size_jump",), ("reidentification",), ()]
        cands = [[rs.Cand(1, 0.5, [0, 0, 10, 10], (0, 0, 10, 10), g, 1.0, (g,), g, bool(k), 0, False, bool(k), k)]
                 for g, k in zip(objects, kinds)]
        n = rs.event_counts(rs.Prepared(2, [0, 1], 5, cands, [[g] for g in objects], {}, [], "sw"))
        self.assertEqual((n["file_frames"], n["switches"]), (5, 2))
        self.assertEqual((n["size_jump"], n["size_jump_switches"]), (1, 1))
        self.assertEqual((n["reidentification"], n["reidentification_switches"]), (1, 0))
        self.assertEqual((n["real"], n["real_switches"]), (2, 1))
        self.assertEqual((n["quiet"], n["quiet_switches"]), (3, 1))
        pooled = rs.pooled_events([n, n])
        self.assertEqual(pooled["size_jump"]["share"], 1.0)
        self.assertEqual(pooled["reidentification"]["share"], 0.0)
        self.assertAlmostEqual(pooled["quiet"]["share"], 1 / 3)
        self.assertEqual(pooled["real"]["of_switches"], 0.5)
        self.assertIsNone(pooled["merge"]["share"])

    def test_a_reset_follows_the_chosen_signal(self):
        # The object under the file changes on frame 20. Only a reset on that
        # frame lets the belief drop the old identity at once.
        def wrong(event_frame):
            cands = [[cand(1, gid=0 if f < 20 else 1, event=(f == event_frame))] for f in range(40)]
            p = rs.Prepared(2, [0, 1], 40, cands, [[0 if f < 20 else 1] for f in range(40)], {}, [], "ev")
            return rs.simulate(p, "round-robin", "posterior+reset", 0.5, 0.9)["wrong"]

        self.assertEqual(wrong(20), 0.0)
        self.assertGreater(wrong(None), 0.0)



class TestProfileWithEvents(unittest.TestCase):
    """The system writes tracking events into a trace only with the belief key."""

    def derived(self, text):
        with tempfile.TemporaryDirectory() as folder:
            source = os.path.join(folder, "profile.yaml")
            with open(source, "w") as handle:
                handle.write(text)
            with open(rs.profile_with_events(source, folder)) as handle:
                return handle.read()

    def test_a_profile_without_a_second_stage_block_gets_one(self):
        text = self.derived("pipeline:\n  fusion: weighted-sum\n")
        self.assertTrue(text.startswith("pipeline:\n  fusion: weighted-sum\n"))
        self.assertTrue(text.endswith("attention_system:\n  belief:\n    model: posterior\n"))

    def test_the_key_joins_an_existing_block(self):
        text = self.derived("attention_system:\n  persistent_identity: true\noutput:\n  display: false\n")
        self.assertEqual(text, "attention_system:\n  belief:\n    model: posterior\n  persistent_identity: true\n"
                               "output:\n  display: false\n")

    def test_a_profile_that_sets_the_belief_itself_is_left_alone(self):
        own = "attention_system:\n  belief:\n    model: posterior\n    hazard: 0.05\n"
        self.assertEqual(self.derived(own), own)

    def test_the_key_takes_the_layout_of_the_block_it_joins(self):
        text = self.derived("attention_system:  # the second stage\n    persistent_identity: true\n"
                            "output:\n  belief: not a key of the second stage\n")
        self.assertEqual(text, "attention_system:  # the second stage\n    belief:\n        model: posterior\n"
                               "    persistent_identity: true\noutput:\n  belief: not a key of the second stage\n")

    def test_a_block_on_one_line_is_refused_and_not_doubled(self):
        with self.assertRaises(ValueError) as stopped:
            self.derived("attention_system: {persistent_identity: true}\n")
        self.assertIn("not a plain block", str(stopped.exception))

    def test_no_profile_is_the_key_alone(self):
        with tempfile.TemporaryDirectory() as folder:
            with open(rs.profile_with_events(None, folder)) as handle:
                self.assertEqual(handle.read(), "\nattention_system:\n  belief:\n    model: posterior\n")


if __name__ == "__main__":
    unittest.main()
