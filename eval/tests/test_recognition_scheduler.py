"""Unit tests for the recognition-scheduler pilot (eval/recognition_scheduler.py):
geometry, the simulated recogniser, belief models, policies on toy cases, metrics."""

import os
import random
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import recognition_scheduler as rs


def cand(label, sal=0.5, gid=0, cov=1.0, event=False):
    return rs.Cand(label, sal, [0, 0, 10, 10], (0, 0, 10, 10), gid, cov, (gid,) if gid is not None else (),
                   gid, event, 0)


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

    def test_auc_of_constant_knowledge(self):
        res = {"t": {"s": {"runs": {"p|m|%s|0.9" % b: {"knowledge": 1.0} for b in rs.BUDGETS}}}}
        self.assertAlmostEqual(rs.auc(res, "t", "p", "m", 0.9)[0], 0.975)


if __name__ == "__main__":
    unittest.main()
