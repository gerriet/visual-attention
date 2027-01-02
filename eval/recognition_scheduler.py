#!/usr/bin/env python3
"""Recognition-budget scheduling pilot (docs/RECOGNITION_SCHEDULER_PILOT.md).

Question: with a hard budget of B recogniser calls per frame (B < number of
objects, even B < 1), which policy for choosing *which object file* gets
recognised now yields the most correct, current knowledge per call -- and how
much does binding results to persistent object files save over not remembering?

PILOT. Offline policy evaluation over REAL tracker output: the C++ system
(`build/attention --attend ... --emit-trace`) produces, per frame, every active
object file. Which file is recognised does not feed back into the tracker in
the configs used (priority.object_value_weight = 0, no processors; checked by
`--check` and by `tracks_independent_of_behavior`), so policies are replayed on
the same trace. The ONE simulated component is the recogniser, an explicit noisy
oracle (see `recognise`): it returns the true identity of the GT object its ROI
covers with probability q0 * coverage, else a uniformly random wrong identity.

Pipeline:  scenes/clips -> tracks (C++ trace -> compact JSON, cached)
           -> replay every (policy, belief, budget, q0) on the tracks
           -> metrics per scene -> paired bootstrap over scenes -> summary.json

Belief models on an object file:
  majority    LabelMemory as it is today: count majority, never forgets
  posterior   Bayes over identities (+ "no object") with the recogniser's
              confusion model, negative evidence counted, hazard h per frame
              relaxing it toward the prior
  posterior+reset   the same, plus a reset when the file may now be a different
              physical object. --events says how that is known: `inferred`
              (the pilot as published: reappearance after a gap, size/position
              discontinuity, read off the file's boxes) or `real` (the tracking
              events the object-file store reports: revival, re-identification,
              duplicate fold, merge, size jump, position jump;
              docs/IDENTITY_CORE.md). A real event relaxes the belief by the
              amount of its kind (--relaxation), which is what the store does;
              an inferred one resets it.

Policies (each picks one file under a token bucket of B calls/frame): random,
round-robin, salience, exploration, identification, voi, voi-sal; and the
non-bucket references all (every file every frame, no budget), periodic-all
(all files every k-th frame, k from the budget) and none-memory (budgeted,
beliefs forgotten every frame).

Examples:
  recognition_scheduler.py --check
  recognition_scheduler.py --binary build/attention --seed0 6000 --seeds 30 --out results/recognition_scheduler
"""

import argparse
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import seed_registry  # noqa: E402
from run_provenance import guard_resume, provenance  # noqa: E402
from study_common import bootstrap_ci, paired_bootstrap  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---------------------------------------------------------------- parameters
ROI_MARGIN = 0.25  # AttentionSystem::Config::roi_margin: bbox expansion per side
MIN_COVER = 0.2  # ROI covering no GT object by this much -> "nothing here"
FILE_COVERS = 0.5  # a file's bbox "covers" a GT object at this coverage
NULL_PRIOR = 0.1  # posterior prior mass on "this file is on no object"
EPS_NOTHING = 0.1  # P(nothing | file on an object): the likelihood's miss rate
THETA = 0.7  # posterior needed to make a claim (fixed on development seeds)
HAZARD = 0.02  # per-frame relaxation toward the prior (fixed on development seeds)
SETTLED_VOTES, SETTLED_CONF, GIVE_UP = 2, 0.5, 6  # Identification::is_settled, max_inspections
BUCKET_CAP = 2.0
BUDGETS = (0.1, 0.25, 0.5, 1.0, 2.0, 4.0)
Q0S = (0.6, 0.9)

# name -> (config file, extra CLI flags); "strong" is chosen on the development
# seeds (docs: tracker choice), "weak" is the position-only correspondence.
TRACKERS = {
    "strong": ("configs/attend_identity.yaml", []),
    "weak": ("configs/attend.yaml", []),
}
# Candidates compared on the development seeds to pick "strong" (--dev-trackers);
# module-level so spawned worker processes see them.
DEV_CANDIDATES = {
    "dev_position-only": ("configs/attend.yaml", []),
    "dev_motion+appearance": ("configs/attend.yaml", ["--motion-prediction", "--appearance-matching"]),
    "dev_persistent-identity": ("configs/attend_identity.yaml", []),
}
TRACKERS.update(DEV_CANDIDATES)
# synthetic cells: name -> (objects, late arrivals, speed)
CELLS = {
    "n6-slow": (6, 2, 6.0),
    "n6-fast": (6, 2, 20.0),
    "n12-slow": (12, 3, 6.0),
    "n12-fast": (12, 3, 20.0),
}
FRAMES = 120
# What resets a posterior+reset belief: the discontinuities inferred from a
# file's boxes (the pilot as published), or the store's own tracking events.
EVENT_SOURCES = ("inferred", "real")
# The store's kinds of tracking event and how much a belief forgets at each:
# the defaults of LabelBelief::Params::event_relaxation (a unit test compares
# them with the binary's). An amount is the probability that such an event
# moved the file to another object; `event_counts` measures it.
EVENT_RELAXATION = {"merge": 1.0, "revival": 0.8, "reidentification": 0.15, "duplicate_fold": 0.2,
                    "size_jump": 0.5, "position_jump": 0.9}
EVENT_KINDS = tuple(EVENT_RELAXATION)


def parse_relaxation(spec):
    """'all=1,size_jump=0' -> {kind: amount}, read left to right over the
    store's defaults. `all` sets every kind."""
    out = dict(EVENT_RELAXATION)
    for item in filter(None, (spec or "").split(",")):
        name, _, value = item.partition("=")
        try:
            amount = float(value)
        except ValueError:
            raise ValueError("relaxation %r: expected KIND=AMOUNT" % item) from None
        if not 0.0 <= amount <= 1.0:
            raise ValueError("relaxation %r: the amount is in [0, 1]" % item)
        if name == "all":
            out = {kind: amount for kind in out}
        elif name in out:
            out[name] = amount
        else:
            raise ValueError("relaxation %r: unknown kind (known: all, %s)" % (item, ", ".join(EVENT_KINDS)))
    return out


# ------------------------------------------------------------------ geometry
def box_area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def inter(a, b):
    return box_area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))


def coverage(roi, gt):
    """area(GT ∩ ROI) / area(GT); boxes are (x0, y0, x1, y1)."""
    a = box_area(gt)
    return inter(roi, gt) / a if a > 0 else 0.0


def roi_of(bbox, size):
    """The system's attended ROI: bbox [x, y, w, h] grown by ROI_MARGIN per side,
    clipped to the image -> (x0, y0, x1, y1)."""
    x, y, w, h = bbox
    mx, my = int(w * ROI_MARGIN), int(h * ROI_MARGIN)
    return (max(0, x - mx), max(0, y - my), min(size[0], x + w + mx), min(size[1], y + h + my))


# ------------------------------------------------------------ tracks (C++ side)
def synthetic_gt(gt):
    """dynamic-scene-gt/v1 -> {frame: [(gid, (x0,y0,x1,y1))]} of visible objects, plus onsets."""
    frames = {}
    onset = {}
    for obj in gt["objects"]:
        for p in obj["positions"]:
            if p["visible"]:
                onset.setdefault(obj["id"], p["frame"])
                frames.setdefault(p["frame"], []).append(
                    (obj["id"], (p["x"] - p["w"] / 2, p["y"] - p["h"] / 2, p["x"] + p["w"] / 2, p["y"] + p["h"] / 2)))
    return frames, onset


def mot_gt(path, first, last):
    """MOT15 gt.txt rows (frame,id,x,y,w,h,...; 1-based) -> frames re-based to 0."""
    frames, onset = {}, {}
    with open(path) as fh:
        for line in fh:
            f = line.strip().split(",")
            fr = int(f[0])
            if not first <= fr <= last or float(f[6]) <= 0:
                continue
            x, y, w, h = (float(v) for v in f[2:6])
            gid = int(f[1])
            frames.setdefault(fr - first, []).append((gid, (x, y, x + w, y + h)))
            onset.setdefault(gid, fr - first)
    return frames, onset


def read_trace(trace_dir):
    """Per frame, every ACTIVE object file: [label, bbox, saliency, created,
    last_seen], and the store's tracking events of that frame as [kind, label]
    (the file the event happened to)."""
    index = json.load(open(os.path.join(trace_dir, "trace.json")))
    out = []
    for i in range(index["frames"]):
        st = json.load(open(os.path.join(trace_dir, "frame_%04d" % i, "state.json")))
        if "events" not in st:
            # Written only with attention_system.belief.model: posterior, which
            # run_attend() sets; a binary from before the identity core ignores
            # nothing and stops on the key, so this is a trace from elsewhere.
            raise ValueError("%s: the trace has no tracking events (docs/IDENTITY_CORE.md)" % trace_dir)
        out.append({"frame": st["frame"], "files": [
            [o["label"], o["bbox"], o["saliency"], o["created_frame"], o["last_seen_frame"]]
            for o in st["objects"] if o.get("active", True)],
            "events": [[e["kind"], e["label"]] for e in st["events"]]})
    return index.get("size", st["size"]), out


def profile_with_events(config, workdir):
    """A copy of the profile `config` (a path relative to the repository, or
    None) that makes the trace carry the store's tracking events.

    The system writes them only with attention_system.belief.model: posterior.
    The key does not change which files the tracker makes when no processor
    runs, and the harness runs none (the --check smoke compares the files of
    both variants).
    """
    text = ""
    if config:
        with open(os.path.join(REPO, config)) as handle:
            text = handle.read()
    lines = text.split("\n")
    heads = [i for i, line in enumerate(lines) if line.startswith("attention_system:")]
    if not heads:
        text += "\nattention_system:\n  belief:\n    model: posterior\n"
    else:
        head = heads[0]
        if len(heads) > 1 or not re.match(r"attention_system:[ \t]*(#.*)?$", lines[head]):
            # A block written on one line ({...}) cannot take a key by text.
            raise ValueError("%s: attention_system is not a plain block; add belief.model: posterior to the "
                             "profile by hand" % config)
        # The block's own lines: up to the next key at the left margin.
        end = next((i for i in range(head + 1, len(lines)) if re.match(r"[^\s#]", lines[i])), len(lines))
        keys = [line for line in lines[head + 1:end] if line.strip() and not line.lstrip().startswith("#")]
        indent = re.match(r"[ \t]*", keys[0]).group(0) if keys else "  "
        if not any(re.match(re.escape(indent) + r"belief:", line) for line in keys):
            lines[head + 1:head + 1] = [indent + "belief:", indent + indent + "model: posterior"]
            text = "\n".join(lines)
    path = os.path.join(workdir, "profile_with_events.yaml")
    with open(path, "w") as handle:
        handle.write(text)
    return path


def binary_relaxation(binary, profile):
    """{kind: amount} as `binary` resolves `profile`: the kinds of tracking
    event it reports and how much its store forgets at each."""
    printed = subprocess.run([binary, "--attend", "/no/such/stream", "--config", profile, "--print-config"],
                             capture_output=True, text=True)
    if printed.returncode != 0:
        raise ValueError("%s --print-config: %s" % (binary, printed.stderr.strip()[-300:]))
    amounts = {}
    for line in printed.stdout.partition("    event_relaxation:\n")[2].split("\n"):
        if not line.startswith("      "):
            break
        kind, _, value = line.strip().partition(": ")
        amounts[kind] = float(value)
    return amounts


def run_attend(binary, frames_dir, config, flags, behavior, workdir, threads=2, events=True):
    """Run the C++ system on a frame directory and return its trace. With
    `events` False the profile is used as it is (for comparing the two)."""
    trace = os.path.join(workdir, "trace_" + behavior)
    cmd = [binary, "--attend", frames_dir, "--behavior", behavior, "--emit-trace", trace,
           "--output", os.path.join(workdir, "out_" + behavior)]
    if events:
        profile = profile_with_events(config, workdir)
        # A binary from before a kind existed would leave it out of the trace
        # without a word, and the tracks would read as "no such event".
        kinds = tuple(binary_relaxation(binary, profile))
        if kinds != EVENT_KINDS:
            raise ValueError("%s reports the tracking events (%s); this harness expects (%s). Build the binary "
                             "from this checkout" % (binary, ", ".join(kinds) or "none", ", ".join(EVENT_KINDS)))
        cmd += ["--config", profile]
    elif config:
        cmd += ["--config", os.path.join(REPO, config)]
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), OMP_WAIT_POLICY="passive")
    subprocess.run(cmd + flags, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
    return read_trace(trace)


def tracks_from_trace(size, trace, gt_frames, onset, n_ids):
    return {"size": list(size), "n_ids": n_ids, "onset": {str(k): v for k, v in onset.items()},
            "gt": {str(f): [[g, list(b)] for g, b in v] for f, v in gt_frames.items()},
            "files": {str(t["frame"]): t["files"] for t in trace},
            "events": {str(t["frame"]): t["events"] for t in trace}, "event_kinds": list(EVENT_KINDS),
            "frames": len(trace)}


def cached_tracks(path):
    """The tracks cached at `path`, or None if there are none or they were
    written when the store reported other kinds of tracking event than it does
    now (none at all, or without the box jumps): such tracks are made again."""
    if not os.path.exists(path):
        return None
    with open(path) as handle:
        tr = json.load(handle)
    return tr if "events" in tr and tr.get("event_kinds") == list(EVENT_KINDS) else None


def make_synthetic_tracks(binary, cell, seed, tracker, cache, behavior="object-ior"):
    """Tracks for one synthetic scene under one tracker config (cached JSON)."""
    path = os.path.join(cache, tracker, "%s_%d.json" % (cell, seed))
    cached = cached_tracks(path)
    if cached is not None:
        return cached
    n, late, speed = CELLS[cell]
    work = tempfile.mkdtemp(prefix="rs_")
    try:
        scene = os.path.join(work, "scene")
        subprocess.run([sys.executable, os.path.join(REPO, "tools", "make_dynamic_scene.py"), "--out", scene,
                        "--seed", str(seed), "--objects", str(n), "--frames", str(FRAMES), "--speed", str(speed),
                        "--occlude", "--occlude-len", "10", "--late", str(late)],
                       check=True, stdout=subprocess.DEVNULL)
        gt = json.load(open(os.path.join(scene, "gt.json")))
        config, flags = TRACKERS[tracker]
        size, trace = run_attend(binary, scene, config, flags, behavior, work)
        frames, onset = synthetic_gt(gt)
        tr = tracks_from_trace(size, trace, frames, onset, n)
        tr["late"] = [str(o["id"]) for o in gt["objects"] if o.get("onset", 0) > 0]
    finally:
        shutil.rmtree(work, ignore_errors=True)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(tr, open(path, "w"))
    return tr


def make_mot_tracks(binary, seq_dir, name, first, last, tracker, cache):
    """Tracks for a MOT15 sequence prefix (frames first..last, 1-based) read in place."""
    path = os.path.join(cache, tracker, "mot_%s.json" % name)
    cached = cached_tracks(path)
    if cached is not None:
        return cached
    work = tempfile.mkdtemp(prefix="rs_mot_")
    try:
        sub = os.path.join(work, "img")  # symlinked prefix; the originals are not copied
        os.makedirs(sub)
        for i in range(first, last + 1):
            os.symlink(os.path.join(seq_dir, "img1", "%06d.jpg" % i), os.path.join(sub, "%06d.jpg" % (i - first + 1)))
        config, flags = TRACKERS[tracker]
        size, trace = run_attend(binary, sub, config, flags, "object-ior", work, threads=4)
        frames, onset = mot_gt(os.path.join(seq_dir, "gt", "gt.txt"), first, last)
        ids = {g for v in frames.values() for g, _ in v}
        tr = tracks_from_trace(size, trace, frames, onset, len(ids))
        tr["late"] = [str(g) for g, o in onset.items() if o > 0]
    finally:
        shutil.rmtree(work, ignore_errors=True)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(tr, open(path, "w"))
    return tr


# --------------------------------------------------------- replay preparation
@dataclass
class Cand:
    """One object file as seen on one frame (everything a policy or the recogniser may use)."""
    label: int
    saliency: float
    bbox: list
    roi: tuple
    rec_gid: object  # GT object the ROI best covers (None = nothing)
    rec_cov: float
    covers: tuple  # GT ids whose box the file's bbox covers >= FILE_COVERS
    dominant: object  # the single best-covered GT id by bbox (tracker facts)
    event: bool  # the file may now be on another object: what posterior+reset resets on (see prepare)
    gap: int  # frames since the file was last seen (0 = seen last frame)
    inferred: bool = False  # discontinuity read off the boxes (gap / size jump / position jump)
    real: bool = False  # the store reported a tracking event on the file on this frame
    kinds: tuple = ()  # the kinds of those events (EVENT_KINDS), in the store's order


@dataclass
class Prepared:
    n_ids: int
    ids: list
    frames: int
    cands: list  # per frame: list[Cand]
    visible: list  # per frame: list of gids
    onset: dict
    late: list
    key: str = ""
    events: str = "inferred"  # which signal a candidate's `event` is (EVENT_SOURCES)
    relaxation: dict = None  # with real events: how much a belief forgets at each kind (None = the defaults)


def prepare(tr, key="", events="inferred", relaxation=None):
    """Tracks JSON -> per-frame candidate lists. Candidates are the active files
    observed on that frame (last_seen == frame). `events` (EVENT_SOURCES) says
    which of the two signals a candidate's `event` is; both are kept on it.
    `relaxation` ({kind: amount}, default EVENT_RELAXATION) goes with real events."""
    if events not in EVENT_SOURCES:
        raise ValueError("events: %r (known: %s)" % (events, ", ".join(EVENT_SOURCES)))
    if events == "real" and "events" not in tr:
        raise ValueError("these tracks carry no tracking events; generate them again")
    size = tr["size"]
    gt_frames = {int(f): [(g, tuple(b)) for g, b in v] for f, v in tr["gt"].items()}
    ids = sorted({g for v in gt_frames.values() for g, _ in v})
    cands, visible = [], []
    last = {}  # label -> (frame, bbox)
    for t in range(tr["frames"]):
        gts = gt_frames.get(t, [])
        visible.append([g for g, _ in gts])
        row = []
        reported = {}
        for kind, label in tr.get("events", {}).get(str(t), []):
            if kind not in EVENT_RELAXATION:
                raise ValueError("tracking event %r: unknown kind (known: %s)" % (kind, ", ".join(EVENT_KINDS)))
            reported.setdefault(label, []).append(kind)
        for label, bbox, sal, _created, seen in tr["files"][str(t)]:
            if seen != t:
                continue
            x, y, w, h = bbox
            roi = roi_of(bbox, size)
            xyxy = (x, y, x + w, y + h)
            rc = [(coverage(roi, b), g) for g, b in gts]
            best = max(rc, default=(0.0, None))
            rec_gid, rec_cov = (best[1], best[0]) if best[0] >= MIN_COVER else (None, best[0])
            bc = [(coverage(xyxy, b), g) for g, b in gts]
            covers = tuple(g for c, g in bc if c >= FILE_COVERS)
            top = max(bc, default=(0.0, None))
            inferred, gap = False, 0
            if label in last:
                pf, pb = last[label]
                gap = t - pf - 1
                a0, a1 = max(pb[2] * pb[3], 1), max(w * h, 1)
                jump = math.hypot(x + w / 2 - pb[0] - pb[2] / 2, y + h / 2 - pb[1] - pb[3] / 2)
                inferred = gap > 0 or not 0.5 <= a1 / a0 <= 2.0 or jump > 1.5 * max(pb[2], pb[3])
            last[label] = (t, bbox)
            kinds = tuple(reported.get(label, ()))
            real = bool(kinds)
            row.append(Cand(label, sal, bbox, roi, rec_gid, rec_cov, covers,
                            top[1] if top[0] >= FILE_COVERS else None, real if events == "real" else inferred, gap,
                            inferred, real, kinds))
        cands.append(row)
    late = [int(g) for g in tr.get("late", [])]
    return Prepared(tr["n_ids"], ids, tr["frames"], cands, visible, {int(k): v for k, v in tr["onset"].items()}, late, key,
                    events, dict(relaxation or EVENT_RELAXATION))


def event_counts(p):
    """Against ground truth, per scene: how often the object under a file
    changes (a switch: the object the file covers is another than the last one
    it covered), and how many of the file-frames each signal flags are
    switches. Summed over scenes (pooled_events) the share of switches among
    the events of a kind is the probability the relaxation of that kind stands
    for. `quiet` are the file-frames without a store event: what only the
    hazard covers."""
    n = {name: 0 for base in ("real", "inferred", "quiet") + EVENT_KINDS for name in (base, base + "_switches")}
    n["file_frames"] = n["switches"] = 0
    last = {}
    for row in p.cands:
        for c in row:
            before = last.get(c.label)
            switched = before is not None and c.dominant is not None and c.dominant != before
            n["file_frames"] += 1
            n["switches"] += switched
            flagged = [name for name, flag in (("real", c.real), ("inferred", c.inferred), ("quiet", not c.real)) if flag]
            for name in flagged + sorted(set(c.kinds)):
                n[name] += 1
                n[name + "_switches"] += switched
            if c.dominant is not None:
                last[c.label] = c.dominant
    return n


def pooled_events(counts, iterations=2000, seed=0):
    """event_counts of several scenes -> per signal the file-frames it flags,
    how many of them are switches, that share with a 95% interval from
    resampling scenes, and the part of all switches it sees."""
    total = {name: sum(c[name] for c in counts) for name in counts[0]}
    out = {"file_frames": total["file_frames"], "switches": total["switches"]}
    rng = random.Random(seed)
    draws = [[rng.randrange(len(counts)) for _ in counts] for _ in range(iterations)]
    for name in ("real", "inferred", "quiet") + EVENT_KINDS:
        shares = []
        for draw in draws:
            flagged = sum(counts[i][name] for i in draw)
            if flagged:
                shares.append(sum(counts[i][name + "_switches"] for i in draw) / flagged)
        shares.sort()
        out[name] = {"n": total[name], "switches": total[name + "_switches"],
                     "share": total[name + "_switches"] / total[name] if total[name] else None,
                     "ci": [shares[int(0.025 * len(shares))], shares[int(0.975 * len(shares))]] if shares else None,
                     "of_switches": total[name + "_switches"] / total["switches"] if total["switches"] else None}
    return out


def tracker_facts(p):
    """What bounds everything: how much of the GT the tracker follows, how many
    object files per GT object, identity switches per GT track."""
    labels = {}
    seen = visible = 0
    for t in range(p.frames):
        owner = {}
        for c in p.cands[t]:
            if c.dominant is not None:
                owner.setdefault(c.dominant, []).append(c.label)
        for g in p.visible[t]:
            visible += 1
            if g in owner:
                seen += 1
                labels.setdefault(g, []).append(owner[g][0])
    files_per = [len(set(v)) for v in labels.values()]
    switches = [sum(1 for a, b in zip(v, v[1:]) if a != b) for v in labels.values()]
    n_files = len({c.label for row in p.cands for c in row})
    # How often the two event signals fire, per file-frame, and how often the
    # inferred one fires where the store reported nothing.
    every = [c for row in p.cands for c in row]
    share = (lambda flags: float(np.mean(flags)) if flags else 0.0)
    return {"tracked_fraction": seen / visible if visible else 0.0,
            "files_per_object": float(np.mean(files_per)) if files_per else 0.0,
            "switches_per_track": float(np.mean(switches)) if switches else 0.0,
            "files_total": n_files, "active_per_frame": float(np.mean([len(r) for r in p.cands])),
            "events_real": share([c.real for c in every]), "events_inferred": share([c.inferred for c in every]),
            "events_inferred_only": share([c.inferred and not c.real for c in every]),
            "events_real_only": share([c.real and not c.inferred for c in every])}


# ----------------------------------------------------------------- recogniser
def recognise(p, c, q0, t, k, seed_key):
    """THE SIMULATED COMPONENT. A call on file `c` at frame t (its k-th call on
    that frame) returns (identity or None, confidence). None = ROI covers no GT
    object by MIN_COVER. Otherwise the true identity of the best-covered GT
    object with probability q = q0 * coverage, else a uniformly random wrong
    identity. The reported confidence is the calibrated q. Draws are keyed by
    (scene, q0, frame, file, k) so every policy that makes the same call sees the
    same outcome (common random numbers)."""
    if c.rec_gid is None:
        return None, 0.0
    q = q0 * min(1.0, c.rec_cov)
    r = random.Random("%s/%s/%d/%d/%d" % (seed_key, q0, t, c.label, k))
    if r.random() < q:
        return c.rec_gid, q
    wrong = [g for g in p.ids if g != c.rec_gid]
    return (r.choice(wrong) if wrong else c.rec_gid), q


# ---------------------------------------------------------------- belief models
class Majority:
    """LabelMemory (object_file.h) as it is today: count majority, confidence
    only breaks ties, mean confidence of the winner, no decay, no negatives
    beyond an inspection counter. `claim` = best label once settled."""

    def __init__(self, n_ids, **_):
        self.votes = {}
        self.inspections = 0

    def observe(self, ident, conf, **_):
        self.inspections += 1
        if ident is not None:
            n, s = self.votes.get(ident, (0, 0.0))
            self.votes[ident] = (n + 1, s + conf)

    def best(self):
        if not self.votes:
            return None
        return max(self.votes, key=lambda i: (self.votes[i][0], self.votes[i][1]))

    def settled(self):
        b = self.best()
        return b is not None and self.votes[b][0] >= SETTLED_VOTES and self.votes[b][1] / self.votes[b][0] >= SETTLED_CONF

    def claim(self):
        return self.best() if self.settled() else None

    def tick(self):
        pass

    def reset(self):
        pass  # a vote count is not resettable by trace events in the system either

    def entropy_gain(self, q):
        return None


def likelihood_matrix(n, q, eps=EPS_NOTHING):
    """L[state, obs]; states = n identities + 'no object'; obs = n identities + 'nothing'."""
    L = np.zeros((n + 1, n + 1))
    off = (1 - q) / max(n - 1, 1)
    for i in range(n):
        L[i, :n] = (1 - eps) * off
        L[i, i] = (1 - eps) * q
        L[i, n] = eps
    L[n, :n] = eps / n
    L[n, n] = 1 - eps
    return L


_L_CACHE = {}


def lik(n, q):
    key = (n, round(q, 3))
    if key not in _L_CACHE:
        _L_CACHE[key] = likelihood_matrix(n, q)
    return _L_CACHE[key]


def entropy(p):
    p = p[p > 1e-12]
    return float(-(p * np.log(p)).sum())


class Posterior:
    """Bayesian belief over identities (+ 'no object'), with a hazard rate that
    relaxes it toward the prior each frame (the file may no longer be the same
    physical object)."""

    def __init__(self, n_ids, hazard=HAZARD, **_):
        self.n = n_ids
        self.prior = np.full(n_ids + 1, (1 - NULL_PRIOR) / n_ids)
        self.prior[n_ids] = NULL_PRIOR
        self.p = self.prior.copy()
        self.hazard = hazard
        self.inspections = 0
        self.votes = {}  # bookkeeping only (the Identification policy's settled rule)

    def observe(self, ident, conf, idx=None, **_):
        self.inspections += 1
        o = self.n if ident is None else idx[ident]
        if ident is not None:
            n, s = self.votes.get(ident, (0, 0.0))
            self.votes[ident] = (n + 1, s + conf)
            q = conf
        else:
            q = 0.5
        post = self.p * lik(self.n, q)[:, o]
        self.p = post / post.sum()

    def tick(self):
        self.p = (1 - self.hazard) * self.p + self.hazard * self.prior

    def relax(self, amount):
        """A tracking event that moved the file to another object with
        probability `amount`: the belief is then the mixture of what it was
        and the prior (LabelBelief::relax in the system)."""
        self.p = (1 - amount) * self.p + amount * self.prior

    def reset(self):
        self.p = self.prior.copy()

    def claim_idx(self):
        i = int(np.argmax(self.p[:self.n]))
        return i if self.p[i] >= THETA else None

    def entropy_gain(self, q):
        """Expected reduction in the entropy of the belief from one more call
        (the mutual information between identity and the call's outcome)."""
        joint = self.p[:, None] * lik(self.n, q)
        po = joint.sum(0)
        return max(0.0, entropy(self.p) + entropy(po) - entropy(joint.ravel()))


class FileBelief:
    """Adapter: one object file's belief + call bookkeeping, for any model."""

    def __init__(self, model, n_ids, idx, ids, hazard):
        self.m = model(n_ids, hazard=hazard)
        self.idx, self.ids = idx, ids
        self.calls = 0
        self.last_call = -1

    def claim(self):
        if isinstance(self.m, Posterior):
            i = self.m.claim_idx()
            return None if i is None else self.ids[i]
        return self.m.claim()

    def settled(self):
        """Identification's rule, on the vote bookkeeping every model keeps."""
        v = self.m.votes
        if not v:
            return False
        b = max(v, key=lambda i: (v[i][0], v[i][1]))
        return v[b][0] >= SETTLED_VOTES and v[b][1] / v[b][0] >= SETTLED_CONF


MODELS = {"majority": (Majority, False), "posterior": (Posterior, False), "posterior+reset": (Posterior, True)}


# -------------------------------------------------------------------- policies
# A policy sees the candidate files of this frame as (cand, FileBelief, ctx) and
# returns the label to recognise, or None (nothing worth a call).
@dataclass
class Ctx:
    t: int
    rng: random.Random
    q_plan: float


def pol_random(cs, ctx):
    return ctx.rng.choice(cs)[0].label


def pol_round_robin(cs, ctx):
    return min(cs, key=lambda x: (x[1].last_call, x[0].label))[0].label


def pol_salience(cs, ctx):
    return max(cs, key=lambda x: (x[0].saliency, -x[0].label))[0].label


def pol_exploration(cs, ctx):
    """Thesis behaviour: never-attended first, then longest-unattended; saliency within class."""
    return min(cs, key=lambda x: (x[1].calls > 0, x[1].last_call, -x[0].saliency))[0].label


def pol_identification(cs, ctx):
    """Repository rule: least-inspected unsettled file first; give up after GIVE_UP."""
    open_ = [x for x in cs if not x[1].settled() and x[1].m.inspections < GIVE_UP]
    return min(open_, key=lambda x: (x[1].m.inspections, -x[0].saliency))[0].label if open_ else None


def _voi_index(cs, ctx, weight):
    gain = [x[1].m.entropy_gain(ctx.q_plan) or 0.0 for x in cs]
    key = [(g * weight(x[0]), ctx.t - x[1].last_call, -x[0].label) for g, x in zip(gain, cs)]
    return cs[max(range(len(cs)), key=lambda i: key[i])][0].label


def pol_voi(cs, ctx):
    """Myopic value of information per unit cost (cost 1): expected entropy
    reduction of the file's identity belief; ties by staleness."""
    return _voi_index(cs, ctx, lambda c: 1.0)


def pol_voi_sal(cs, ctx):
    """voi x saliency as the relevance weight (bottom-up value of the object)."""
    return _voi_index(cs, ctx, lambda c: c.saliency)


POLICIES = {"random": pol_random, "round-robin": pol_round_robin, "salience": pol_salience,
            "exploration": pol_exploration, "identification": pol_identification, "voi": pol_voi,
            "voi-sal": pol_voi_sal}
NEEDS_POSTERIOR = {"voi", "voi-sal"}
REFERENCES = ("all", "periodic-all", "none-memory")


# ------------------------------------------------------------------ simulation
def simulate(p, policy, model, budget, q0, hazard=HAZARD, theta=None, seed=0):
    """Replay `policy` on prepared tracks. `policy` is a POLICIES key or one of
    REFERENCES; `model` a MODELS key. Returns per-scene metrics."""
    global THETA
    if theta is not None:
        THETA, saved = theta, THETA
    try:
        return _simulate(p, policy, model, budget, q0, hazard, seed)
    finally:
        if theta is not None:
            THETA = saved


def _simulate(p, policy, model_name, budget, q0, hazard, seed):
    cls, resets = MODELS[model_name]
    idx = {g: i for i, g in enumerate(p.ids)}
    beliefs = {}
    rng = random.Random("%s/%s/%s/%s" % (p.key, policy, budget, seed))
    base = "%s/%s" % (p.key, seed)
    choose = POLICIES.get(policy) or POLICIES["round-robin"]  # none-memory orders round-robin
    forget = policy == "none-memory"
    tokens, calls, pixels = 0.0, 0, 0.0
    k_in_frame = {}
    know, wrong, nvis = 0.0, 0.0, 0
    first_correct = {}
    precision_hit = precision_n = 0
    for t in range(p.frames):
        cs = p.cands[t]
        for b in beliefs.values():
            b.m.tick()
        for c in cs:
            b = beliefs.get(c.label)
            if b is None:
                b = beliefs[c.label] = FileBelief(cls, max(p.n_ids, 1), idx, p.ids, hazard)
            elif resets and c.event:
                if p.events == "real":
                    for kind in c.kinds:  # as the store: one relaxation per event, in its order
                        b.m.relax(p.relaxation[kind])
                else:
                    b.m.reset()
        view = [(c, beliefs[c.label]) for c in cs]
        tokens = min(tokens + budget, max(BUCKET_CAP, budget) if policy != "periodic-all" else max(BUCKET_CAP, len(cs) + 1.0))

        def call(c):
            nonlocal calls, pixels
            k = k_in_frame.get((t, c.label), 0)
            k_in_frame[(t, c.label)] = k + 1
            ident, conf = recognise(p, c, q0, t, k, base)
            b = beliefs[c.label]
            b.m.observe(ident, conf, idx=idx)
            b.calls += 1
            b.last_call = t
            calls += 1
            pixels += box_area(c.roi)

        if policy == "all":
            for c in cs:
                call(c)
        elif policy == "periodic-all":
            if cs and tokens >= len(cs):
                tokens -= len(cs)
                for c in cs:
                    call(c)
        elif cs:
            ctx = Ctx(t, rng, q0)
            while tokens >= 1.0:
                label = choose(view, ctx)
                if label is None:
                    break
                call(next(c for c, _ in view if c.label == label))
                tokens -= 1.0
        vis = p.visible[t]
        if vis:
            nvis += len(vis)
            for g in vis:
                right = wrongly = False
                for c, b in view:
                    if g in c.covers:
                        cl = b.claim()
                        if cl == g:
                            right = True
                        elif cl is not None:
                            wrongly = True
                if right:
                    know += 1
                    first_correct.setdefault(g, t)
                elif wrongly:
                    wrong += 1
            for c, b in view:
                if c.dominant is not None:
                    cl = b.claim()
                    if cl is not None:
                        precision_n += 1
                        precision_hit += cl == c.dominant
        if forget:
            for b in beliefs.values():
                b.m = cls(max(p.n_ids, 1), hazard=hazard)
    return {"knowledge": know / nvis if nvis else 0.0, "wrong": wrong / nvis if nvis else 0.0,
            "claim_precision": precision_hit / precision_n if precision_n else float("nan"),
            "calls_per_frame": calls / p.frames, "pixels_per_frame": pixels / p.frames,
            **time_to_identify(p, first_correct)}


def time_to_identify(p, first_correct):
    """Frames from onset to the first correct belief for objects that arrive
    after frame 0 (censored at the end of their visible span)."""
    times, hit = [], 0
    for g in (p.late or [g for g, o in p.onset.items() if o > 0]):
        o = p.onset[g]
        span = sum(1 for t in range(p.frames) if g in p.visible[t])
        if span == 0:
            continue
        if g in first_correct:
            times.append(first_correct[g] - o)
            hit += 1
        else:
            times.append(span)
    return {"time_to_identify": float(np.mean(times)) if times else float("nan"),
            "identified_late": hit / len(times) if times else float("nan")}


# ----------------------------------------------------------------- the study
def arms():
    """(policy, model) combinations of the study."""
    out = []
    for model in MODELS:
        for pol in POLICIES:
            if pol in NEEDS_POSTERIOR and model == "majority":
                continue  # an entropy index needs a posterior
            out.append((pol, model))
        out += [("all", model), ("periodic-all", model), ("none-memory", model)]
    return out


def job(args):
    """One scene on all arms (module-level for multiprocessing)."""
    key, tr, budgets, q0s, hazard, events, relaxation = args
    p = prepare(tr, key, events, relaxation)
    res = {"facts": tracker_facts(p), "events": event_counts(p), "runs": {}}
    for pol, model in arms():
        for q0 in q0s:
            for b in ((0.0,) if pol in ("all",) else budgets):
                res["runs"]["%s|%s|%s|%s" % (pol, model, b, q0)] = simulate(p, pol, model, b, q0, hazard)
    return key, res


def run_study(trackers_tracks, budgets, q0s, hazard, workers, events="inferred", relaxation=None):
    """trackers_tracks: {tracker: {scene key: tracks JSON}} -> {tracker: {key: result}}."""
    jobs = [("%s/%s" % (name, k), tr, budgets, q0s, hazard, events, relaxation)
            for name, d in trackers_tracks.items() for k, tr in d.items()]
    with Pool(workers) as pool:
        done = dict(pool.imap_unordered(job, jobs))
    return {name: {k: done["%s/%s" % (name, k)] for k in d} for name, d in trackers_tracks.items()}


METRICS = ("knowledge", "wrong", "time_to_identify", "calls_per_frame", "claim_precision", "identified_late",
           "pixels_per_frame")


def column(results, tracker, run, metric, keys=None):
    rows = results[tracker]
    keys = keys or sorted(rows)
    return [rows[k]["runs"][run][metric] for k in keys]


def mean_ci(v):
    v = [x for x in v if x == x]
    return (float(np.mean(v)), *bootstrap_ci(v)) if v else (float("nan"),) * 3


def auc(results, tracker, pol, model, q0, metric="knowledge", keys=None, budgets=BUDGETS, top=2.0):
    """Area under metric-vs-budget over B in [0, top], per scene (0 at B = 0),
    divided by `top` so it reads as a mean over the budget range."""
    bs = [b for b in budgets if b <= top]
    cols = [column(results, tracker, "%s|%s|%s|%s" % (pol, model, b, q0), metric, keys) for b in bs]
    out = []
    for i in range(len(cols[0])):
        xs, ys = [0.0] + bs, [0.0] + [c[i] for c in cols]
        out.append(sum((xs[j + 1] - xs[j]) * (ys[j] + ys[j + 1]) / 2 for j in range(len(bs))) / top)
    return out


def contrast(results, tracker, a, b, metric, budget, q0, keys=None):
    """Paired difference a - b (each 'policy|model') over scenes: (mean, lo, hi)."""
    ca = column(results, tracker, "%s|%s|%s|%s" % (a[0], a[1], budget, q0), metric, keys)
    cb = column(results, tracker, "%s|%s|%s|%s" % (b[0], b[1], budget, q0), metric, keys)
    return paired_bootstrap(ca, cb)


def summarize(results, budgets, q0s):
    """Machine-readable summary: per tracker / q0 / run the mean and CI of every metric,
    tracker facts, and the paired contrasts the predictions name."""
    s = {"hyper": {"hazard": HAZARD, "theta": THETA, "null_prior": NULL_PRIOR, "eps_nothing": EPS_NOTHING,
                   "roi_margin": ROI_MARGIN, "min_cover": MIN_COVER}, "trackers": {}}
    for tracker, rows in results.items():
        keys = sorted(rows)
        t = {"n_scenes": len(keys), "facts": {m: mean_ci([rows[k]["facts"][m] for k in keys])
                                               for m in next(iter(rows.values()))["facts"]}, "table": {}}
        runs = next(iter(rows.values()))["runs"]
        for run in runs:
            t["table"][run] = {m: mean_ci(column(results, tracker, run, m, keys)) for m in METRICS}
        if all("events" in rows[k] for k in keys):  # a raw file from before 2027-01 has none
            t["events"] = pooled_events([rows[k]["events"] for k in keys])
        t["auc"] = {}
        for q0 in q0s:
            for pol, model in arms():
                if pol in ("all",):
                    continue
                t["auc"]["%s|%s|%s" % (pol, model, q0)] = mean_ci(
                    auc(results, tracker, pol, model, q0, keys=keys, budgets=budgets))
        s["trackers"][tracker] = t
    return s


# --------------------------------------------------------------------- report
MAIN_POLICIES = ("random", "round-robin", "salience", "exploration", "identification", "voi", "voi-sal",
                 "periodic-all", "none-memory")


def fmt_ci(t):
    return "%+.3f [%+.3f, %+.3f]" % t


def table(results, tracker, model, q0, metric, budgets=BUDGETS, extra=None, keys=None):
    """Markdown table: policy x budget (mean over scenes), plus `all` as the unbudgeted upper bound."""
    lines = ["| policy | " + " | ".join("B=%g" % b for b in budgets) + " |", "|---|" + "---|" * len(budgets)]
    for pol in MAIN_POLICIES:
        if pol in NEEDS_POSTERIOR and model == "majority":
            continue
        cells = ["%.3f" % mean_ci(column(results, tracker, "%s|%s|%s|%s" % (pol, model, b, q0), metric, keys))[0]
                 for b in budgets]
        lines.append("| %s | %s |" % (pol, " | ".join(cells)))
    a = mean_ci(column(results, tracker, "all|%s|0.0|%s" % (model, q0), metric, keys))[0]
    lines.append("| all (no budget, %.1f calls/frame) | %.3f |" % (
        mean_ci(column(results, tracker, "all|%s|0.0|%s" % (model, q0), "calls_per_frame", keys))[0], a))
    return "\n".join(lines)


def contrasts(results, tracker, q0, keys=None):
    """The paired contrasts the four predictions name, as markdown lines."""
    out = []
    ref = ("round-robin", "posterior")

    def row(name, a, b, metric, budgets):
        cells = [fmt_ci(contrast(results, tracker, a, b, metric, bd, q0, keys)) for bd in budgets]
        out.append("| %s | %s |" % (name, " | ".join(cells)))

    for title, items, metric, budgets in (
        ("P1b: memory minus none-memory, knowledge", [("round-robin posterior - none-memory posterior", ref, ("none-memory", "posterior"))], "knowledge", BUDGETS),
        ("P2: voi minus others, knowledge (posterior)", [("voi - round-robin", ("voi", "posterior"), ref),
                                                         ("voi - periodic-all", ("voi", "posterior"), ("periodic-all", "posterior")),
                                                         ("voi - exploration", ("voi", "posterior"), ("exploration", "posterior")),
                                                         ("voi - random", ("voi", "posterior"), ("random", "posterior"))], "knowledge", BUDGETS),
        ("P3: wrong-belief, posterior minus majority (negative = fewer errors)",
         [("round-robin: posterior - majority", ref, ("round-robin", "majority")),
          ("round-robin: posterior+reset - majority", ("round-robin", "posterior+reset"), ("round-robin", "majority")),
          ("identification: posterior - majority", ("identification", "posterior"), ("identification", "majority")),
          ("identification: posterior+reset - majority", ("identification", "posterior+reset"), ("identification", "majority"))],
         "wrong", BUDGETS),
        ("P3 (knowledge side), posterior minus majority",
         [("round-robin: posterior - majority", ref, ("round-robin", "majority")),
          ("round-robin: posterior+reset - majority", ("round-robin", "posterior+reset"), ("round-robin", "majority"))],
         "knowledge", BUDGETS),
        ("P4: time to identify late arrivals, minus round-robin (negative = sooner)",
         [("voi - round-robin", ("voi", "posterior"), ref), ("identification - round-robin", ("identification", "posterior"), ref),
          ("exploration - round-robin", ("exploration", "posterior"), ref)], "time_to_identify", BUDGETS),
    ):
        out += ["", "**%s**" % title, "", "| contrast | " + " | ".join("B=%g" % b for b in budgets) + " |",
                "|---|" + "---|" * len(budgets)]
        for name, a, b in items:
            row(name, a, b, metric, budgets)
    return "\n".join(out)


def report(results, q0s=Q0S, figure=None):
    """Markdown report of a raw results file (all tracker x q0 x belief tables)."""
    out = []
    for tracker in results:
        keys = sorted(results[tracker])
        out += ["", "### Tracker facts: %s (%d scenes)" % (tracker, len(keys)), "",
                "| cell | tracked fraction | files per GT object | switches per GT track | active files / frame |",
                "|---|---|---|---|---|"]
        for cell in list(CELLS) + ["all"]:
            ks = [k for k in keys if cell in k or cell == "all"]
            if not ks:
                continue
            f = lambda m: np.mean([results[tracker][k]["facts"][m] for k in ks])  # noqa: E731
            out.append("| %s | %.2f | %.2f | %.2f | %.1f |" % (cell, f("tracked_fraction"), f("files_per_object"),
                                                               f("switches_per_track"), f("active_per_frame")))
        for q0 in q0s:
            for model in MODELS:
                for metric in ("knowledge", "wrong", "time_to_identify"):
                    out += ["", "#### %s tracker, q0 = %s, belief = %s: %s" % (tracker, q0, model, metric), "",
                            table(results, tracker, model, q0, metric, keys=keys)]
            out += ["", "#### %s tracker, q0 = %s: paired contrasts (scene-paired bootstrap, mean [95%% CI])" % (tracker, q0),
                    contrasts(results, tracker, q0, keys)]
            out += ["", "#### %s tracker, q0 = %s: AUC of knowledge over B in [0, 2]" % (tracker, q0), "",
                    "| policy x belief | AUC |", "|---|---|"]
            for pol, model in arms():
                if pol != "all":
                    m, lo, hi = mean_ci(auc(results, tracker, pol, model, q0, keys=keys))
                    out.append("| %s x %s | %.3f [%.3f, %.3f] |" % (pol, model, m, lo, hi))
    if figure:
        plot(results, figure, q0s)
    return "\n".join(out)


def plot(results, path, q0s=Q0S):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    trackers = list(results)
    fig, axes = plt.subplots(len(q0s), len(trackers), figsize=(5.2 * len(trackers), 4.0 * len(q0s)), squeeze=False)
    arms_ = [("round-robin", "posterior", "C0", "-"), ("voi", "posterior", "C3", "-"), ("exploration", "posterior", "C2", "--"),
             ("periodic-all", "posterior", "C1", "-"), ("round-robin", "majority", "C0", ":"),
             ("identification", "majority", "C4", ":"), ("none-memory", "posterior", "0.5", "-"),
             ("round-robin", "posterior+reset", "C0", "-.")]
    for i, q0 in enumerate(q0s):
        for j, tk in enumerate(trackers):
            ax = axes[i][j]
            for pol, model, col, ls in arms_:
                xs = [0.0] + [mean_ci(column(results, tk, "%s|%s|%s|%s" % (pol, model, b, q0), "calls_per_frame"))[0] for b in BUDGETS]
                ys = [0.0] + [mean_ci(column(results, tk, "%s|%s|%s|%s" % (pol, model, b, q0), "knowledge"))[0] for b in BUDGETS]
                ax.plot(xs, ys, color=col, ls=ls, marker="o", ms=3, label="%s / %s" % (pol, model))
            ax.axhline(mean_ci(column(results, tk, "all|posterior|0.0|%s" % q0, "knowledge"))[0], color="k", lw=0.8, ls="--")
            ax.set_xscale("symlog", linthresh=0.1)
            ax.set_title("%s tracker, q0 = %s" % (tk, q0), fontsize=10)
            ax.set_xlabel("recogniser calls per frame")
            ax.set_ylabel("knowledge")
            ax.set_ylim(0, 0.9)
            ax.set_xlim(0, 4.5)
    axes[0][0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


# ------------------------------------------------------------------------ cli
def development_choice(binary, cache, workers, seeds=(0, 1)):
    """Tracker facts of candidate configs on development scenes (to pick 'strong')."""
    cands = {n[4:]: v for n, v in DEV_CANDIDATES.items()}
    out = {}
    jobs = [(binary, c, s, "dev_" + n, cache) for n in cands for c in CELLS for s in seeds]
    with Pool(workers) as pool:
        trs = pool.starmap(make_synthetic_tracks, jobs)
    for (_, c, s, tn, _), tr in zip(jobs, trs):
        f = tracker_facts(prepare(tr))
        out.setdefault(tn[4:], []).append(f)
    return {n: {m: float(np.mean([f[m] for f in fs])) for m in fs[0]} for n, fs in out.items()}


def tracks_independent_of_behavior(binary, cache_work=None):
    """The offline-replay premise: object files do not depend on which one is
    attended (priority.object_value_weight = 0, no processors). Runs two
    behaviours on one scene under both trackers; True iff the files agree."""
    for name, (config, flags) in TRACKERS.items():
        if name.startswith("dev_"):
            continue
        a = make_synthetic_tracks_nocache(binary, "n6-slow", 0, name, "object-ior")
        b = make_synthetic_tracks_nocache(binary, "n6-slow", 0, name, "greedy")
        if a["files"] != b["files"]:
            return False
    return True


def make_synthetic_tracks_nocache(binary, cell, seed, tracker, behavior):
    d = tempfile.mkdtemp(prefix="rs_nc_")
    try:
        return make_synthetic_tracks(binary, cell, seed, tracker, d, behavior)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def make_plain_tracks(binary, cell, seed, tracker):
    """The files per frame of one synthetic scene with the tracker's profile as
    it is shipped (no belief key, so no events in the trace)."""
    n, late, speed = CELLS[cell]
    work = tempfile.mkdtemp(prefix="rs_plain_")
    try:
        scene = os.path.join(work, "scene")
        subprocess.run([sys.executable, os.path.join(REPO, "tools", "make_dynamic_scene.py"), "--out", scene,
                        "--seed", str(seed), "--objects", str(n), "--frames", str(FRAMES), "--speed", str(speed),
                        "--occlude", "--occlude-len", "10", "--late", str(late)],
                       check=True, stdout=subprocess.DEVNULL)
        config, flags = TRACKERS[tracker]
        trace = os.path.join(work, "trace")
        subprocess.run([binary, "--attend", scene, "--behavior", "object-ior", "--emit-trace", trace, "--output",
                        os.path.join(work, "out"), "--config", os.path.join(REPO, config)] + flags,
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       env=dict(os.environ, OMP_NUM_THREADS="2", OMP_WAIT_POLICY="passive"))
        index = json.load(open(os.path.join(trace, "trace.json")))
        files = {}
        for i in range(index["frames"]):
            st = json.load(open(os.path.join(trace, "frame_%04d" % i, "state.json")))
            files[str(st["frame"])] = [[o["label"], o["bbox"], o["saliency"], o["created_frame"], o["last_seen_frame"]]
                                       for o in st["objects"] if o.get("active", True)]
        return files
    finally:
        shutil.rmtree(work, ignore_errors=True)


def check(binary):
    """Tiny end-to-end smoke: one short scene, one tracker, a few arms."""
    global FRAMES
    FRAMES = 24
    cache = tempfile.mkdtemp(prefix="rs_check_")
    try:
        tr = make_synthetic_tracks(binary, "n6-slow", 0, "strong", cache)
        p = prepare(tr, "check")
        facts = tracker_facts(p)
        assert p.frames == 24 and sum(len(r) for r in p.cands) > 0, "no object files in the trace"
        # The profile key that puts the tracking events into the trace must not
        # change the files: the replay rests on it.
        plain = make_plain_tracks(binary, "n6-slow", 0, "strong")
        assert plain == tr["files"], "the tracker's files differ with belief.model: posterior"
        real = prepare(tr, "check", "real")
        assert [[c.label for c in row] for row in real.cands] == [[c.label for c in row] for row in p.cands]
        res = {}
        for pol, model in (("all", "posterior"), ("round-robin", "majority"), ("voi", "posterior"),
                           ("none-memory", "posterior")):
            res[pol] = simulate(p, pol, model, 0.5, 0.9)
        assert res["all"]["knowledge"] >= res["none-memory"]["knowledge"], res
        assert res["all"]["calls_per_frame"] > res["voi"]["calls_per_frame"], res
        print("check: tracked %.2f, files/object %.2f, knowledge all %.2f voi %.2f none-memory %.2f"
              % (facts["tracked_fraction"], facts["files_per_object"], res["all"]["knowledge"],
                 res["voi"]["knowledge"], res["none-memory"]["knowledge"]))
        print("check passed")
    finally:
        shutil.rmtree(cache, ignore_errors=True)


def collect_synthetic(binary, cache, seed0, seeds, trackers, workers):
    jobs = [(binary, cell, seed0 + i, tk, cache) for i in range(seeds) for cell in CELLS for tk in trackers]
    with Pool(workers) as pool:
        trs = pool.starmap(make_synthetic_tracks, jobs)
    out = {tk: {} for tk in trackers}
    for (_, cell, seed, tk, _), tr in zip(jobs, trs):
        out[tk]["%s_%d" % (cell, seed)] = tr
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--binary", default=os.path.join(REPO, "build", "attention"))
    ap.add_argument("--out", default=os.path.join(REPO, "results", "recognition_scheduler"))
    ap.add_argument("--seed0", type=int, default=0,
                    help="first scene seed (the default block is development seeds; eval/seed_registry.json "
                         "lists the blocks that are spent)")
    ap.add_argument("--seeds", type=int, default=10, help="seeds per synthetic cell")
    ap.add_argument("--trackers", default="strong,weak", help="comma-separated: strong, weak")
    ap.add_argument("--budgets", default=",".join(str(b) for b in BUDGETS))
    ap.add_argument("--q0", default=",".join(str(q) for q in Q0S))
    ap.add_argument("--hazard", type=float, default=HAZARD)
    ap.add_argument("--events", choices=EVENT_SOURCES, default="inferred",
                    help="what resets a posterior+reset belief: discontinuities inferred from a file's boxes (the "
                         "pilot as published), or the tracking events the object-file store reports "
                         "(docs/IDENTITY_CORE.md). Default: %(default)s")
    ap.add_argument("--relaxation", default=None, metavar="KIND=AMOUNT,...",
                    help="with --events real: how much a belief forgets at a tracking event of each kind, 0 to 1, "
                         "over the store's defaults (%s). all=1 resets at every event; size_jump=0,position_jump=0 "
                         "ignores the two kinds read off the boxes"
                         % ", ".join("%s=%g" % item for item in EVENT_RELAXATION.items()))
    ap.add_argument("--mot", default=None, metavar="DIR",
                    help="MOT15 train directory: add PETS09-S2L1 and TUD-Stadtmitte prefixes as real clips")
    ap.add_argument("--mot-frames", type=int, default=240, help="frames per MOT clip prefix")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--dev-trackers", action="store_true", help="compare candidate tracker configs on development scenes")
    ap.add_argument("--verify-independence", action="store_true", help="check tracks do not depend on the behaviour")
    ap.add_argument("--report", default=None, metavar="RAW.json",
                    help="print the markdown tables of a raw results file and write --figure")
    ap.add_argument("--figure", default=None, help="with --report: knowledge-vs-calls figure (png)")
    ap.add_argument("--check", action="store_true", help="tiny end-to-end smoke on one scene")
    seed_registry.add_argument(ap)
    args = ap.parse_args()
    cache = os.path.join(args.out, "tracks")
    if args.report:
        print(report(json.load(open(args.report)), figure=args.figure))
        return
    if args.check:
        return check(args.binary)
    if args.dev_trackers:
        print(json.dumps(development_choice(args.binary, os.path.join(args.out, "dev_tracks"), args.workers), indent=1))
        return
    if args.verify_independence:
        ok = tracks_independent_of_behavior(args.binary)
        print("tracks independent of behaviour:", ok)
        sys.exit(0 if ok else 1)
    if args.relaxation and args.events != "real":
        ap.error("--relaxation has no effect without --events real: an inferred event resets the belief")
    try:
        relaxation = parse_relaxation(args.relaxation)
    except ValueError as problem:
        ap.error(str(problem))
    trackers = args.trackers.split(",")
    budgets = tuple(float(b) for b in args.budgets.split(","))
    q0s = tuple(float(q) for q in args.q0.split(","))
    # Tracks are cached under <out>/tracks and reused by a later invocation: the
    # history is continued, and a binary that changed in between is recorded.
    record = seed_registry.guard(provenance(args), [(args.seed0, args.seeds)], args.confirmatory)
    record = guard_resume(args.out, record, resume=True, allow_mixed=True)[-1]
    tr = collect_synthetic(args.binary, cache, args.seed0, args.seeds, trackers, args.workers)
    results = run_study(tr, budgets, q0s, args.hazard, args.workers, args.events, relaxation)
    summary = summarize(results, budgets, q0s)
    summary["provenance"] = record
    summary["events"] = args.events
    summary["relaxation"] = relaxation if args.events == "real" else None
    os.makedirs(args.out, exist_ok=True)
    tag = "seed%d_n%d" % (args.seed0, args.seeds) + ("" if args.events == "inferred" else "_%s-events" % args.events)
    if args.relaxation:
        tag += "_" + re.sub(r"[^a-z0-9.]+", "-", args.relaxation.lower()).strip("-")
    if args.mot:
        mot = run_mot(args, trackers, budgets, q0s, cache)
        json.dump(mot, open(os.path.join(args.out, "raw_mot.json"), "w"))
        summary["mot"] = mot
    json.dump(results, open(os.path.join(args.out, "raw_%s.json" % tag), "w"))
    json.dump(summary, open(os.path.join(args.out, "summary_%s.json" % tag), "w"), indent=1)
    print("summary:", os.path.join(args.out, "summary_%s.json" % tag))


def run_mot(args, trackers, budgets, q0s, cache):
    """Real clips: {tracker: {clip: result}} (two clips, so per-clip numbers, no CI)."""
    out = {tk: {} for tk in trackers}
    clips = {"PETS09-S2L1": (1, args.mot_frames), "TUD-Stadtmitte": (1, args.mot_frames)}
    jobs = []
    for name, (first, last) in clips.items():
        seq = os.path.join(args.mot, name)
        last = min(last, len(os.listdir(os.path.join(seq, "img1"))))
        for tk in trackers:
            tr = make_mot_tracks(args.binary, seq, name, first, last, tk, cache)
            jobs.append(("%s/mot_%s" % (tk, name), tr, budgets, q0s, args.hazard, args.events,
                         parse_relaxation(args.relaxation)))
    with Pool(min(args.workers, len(jobs))) as pool:
        done = dict(pool.imap_unordered(job, jobs))
    for name in clips:
        for tk in trackers:
            out[tk]["mot_" + name] = done["%s/mot_%s" % (tk, name)]
    return out


if __name__ == "__main__":
    main()
