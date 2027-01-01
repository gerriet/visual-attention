#!/usr/bin/env python3
"""H9 oracle on DAVIS 2017: does H1 become decidable when the object source is perfect?

H1 (object-based IOR beats space-based IOR in dynamic scenes) is inconclusive on
real video, and the project's explanation is that the only object source -
thresholded saliency blobs - lands 42-61 % of fixations on things DAVIS does not
annotate. This script tests that causal story with an oracle: the second stage
gets the ground-truth instance masks as its object source
(`attention_system: {cluster_source: external, ...}`, docs/H9_ORACLE.md).

Object-source factor (what the second stage's clusters are):
  saliency      thresholded saliency blobs (the study's source), tracker correspondence
  gt-masks      one cluster per annotated object; saliency/features/colour taken under
                its mask; the tracker still does correspondence (tracker error remains)
  gt-masks+id   the same clusters, the object file's label is the ground-truth id (a
                perfect tracker, also across gaps)

Arms per source (inhibition domain; behaviors of src/system/behavior.cpp):
  spatial-ior, spatial-ior-mc, object-ior, and - where the tracker is not already
  perfect - object-ior+id (tracker with persistent identity). Under gt-masks+id
  identity is perfect by construction, so object-ior and object-ior+id are one arm
  (only object-ior is run); the spatial arms ignore labels.

Reference policies, computed without the C++ system from the ground truth alone
(one fixation per frame, on a visible annotated object, scored by the same
`score()` as the model arms):
  round-robin   stalest-first among the visible objects (lowest id on ties)
  random        uniform among the visible objects, mean over --random-seeds seeds

Metrics are those of eval/dynamic_ior.py (off-object share, coverage, latency,
staleness, revisit waste, perseveration); the unit is the sequence and every
difference is a paired bootstrap over sequences (eval/study_common.py).

Sets (docs/H9_ORACLE.md): `dev` the eight development sequences, `test` the
validation sequences with >= 2 annotated objects, `secondary` the remaining
training sequences with >= 2 objects.

  eval/h9_oracle.py --set test --out results/h9_oracle        # one set
  eval/h9_oracle.py --set all --out results/h9_oracle         # everything, then summary.json
"""

import argparse
import json
import multiprocessing
import os
import random
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dynamic_ior  # noqa: E402
from datasets import davis  # noqa: E402
from run_provenance import MIXED_RESUME_HELP, guard_resume, provenance  # noqa: E402
from study_common import bootstrap_ci, paired_bootstrap  # noqa: E402

REPO = dynamic_ior.REPO

DEV_SEQUENCES = ["crossing", "dog-gooses", "dancing", "horsejump-low", "schoolgirls", "scooter-gray",
                 "swing", "tractor-sand"]
SOURCES = ("saliency", "gt-masks", "gt-masks+id")
# Arms run per source; object-ior+id is the same arm as object-ior under gt-masks+id.
SOURCE_ARMS = {
    "saliency": ("spatial-ior", "spatial-ior-mc", "object-ior", "object-ior+id"),
    "gt-masks": ("spatial-ior", "spatial-ior-mc", "object-ior", "object-ior+id"),
    "gt-masks+id": ("spatial-ior", "spatial-ior-mc", "object-ior"),
}
POLICIES = ("round-robin", "random")
METRICS = dynamic_ior.METRICS
MIN_OBJECT_PIXELS = davis.MIN_VISIBLE_PIXELS  # a mask smaller than this is not an object (GT visibility)
MASK_MARGIN = 12.0  # as in the original study


def sequence_sets(root, min_objects=2):
    """{set: [sequence]} - dev, test (val with >= 2 objects), secondary (rest of train with >= 2)."""
    def n_objects(seq):
        ids = set()
        for name in os.listdir(davis.mask_dir(root, seq)):
            if name.endswith(".png"):
                ids |= set(int(v) for v in np.unique(davis.load_mask(os.path.join(davis.mask_dir(root, seq), name))))
        ids.discard(0)
        return len(ids)
    test = [s for s in davis.sequences(root, "val") if n_objects(s) >= min_objects]
    secondary = [s for s in davis.sequences(root, "train") if s not in DEV_SEQUENCES and n_objects(s) >= min_objects]
    return {"dev": DEV_SEQUENCES, "test": test, "secondary": secondary}


def prepare_id_masks(root, seq, out_dir):
    """DAVIS palette PNGs -> 8-bit single-channel id images (pixel = object id, 0 = background).
    cv::imread on a palette PNG yields BGR colours, not ids; a grey-scale PNG survives
    IMREAD_UNCHANGED as CV_8UC1 with its values."""
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(davis.mask_dir(root, seq))):
        if name.endswith(".png"):
            ids = davis.load_mask(os.path.join(davis.mask_dir(root, seq), name))
            Image.fromarray(ids, mode="L").save(os.path.join(out_dir, name))


def system_block(mask_dir=None, identity=False, persistent=False, camera=False):
    """The attention_system: YAML block for a (source, variant)."""
    lines = ["attention_system:"]
    if mask_dir:
        lines += ["  cluster_source: external", "  external_masks: \"%s\"" % mask_dir,
                  "  external_identity: %s" % ("true" if identity else "false"),
                  "  external_min_pixels: %d" % MIN_OBJECT_PIXELS]
    if camera:
        lines.append("  camera_compensation: true")
    if persistent:
        lines += ["  object_files:", "    motion_prediction: true", "    appearance_matching: true",
                  "    persistent_identity: true"]
    return "\n".join(lines) + "\n"


def write_config(base, path, block):
    with open(base) as fh:
        text = fh.read()
    if "attention_system:" in text:
        sys.exit("%s already has an attention_system: block" % base)
    with open(path, "w") as fh:
        fh.write(text + ("\n" + block if block else ""))
    return path


def arm_spec(source, arm, mask_dir, camera):
    """(behavior, tracking flags, attention_system block or None)."""
    behavior, tracking, variant = dynamic_ior.STUDY_ARMS[arm]
    persistent = variant == "id"
    if source == "saliency":
        block = system_block(persistent=persistent, camera=camera) if (persistent or camera) else None
    else:
        block = system_block(mask_dir, identity=(source == "gt-masks+id"), persistent=persistent, camera=camera)
    return behavior, tracking, block


class Masks:
    """The annotation masks of one sequence, loaded once."""

    def __init__(self, root, seq, gt):
        self.gt = gt
        self.frames = [davis.load_mask(os.path.join(gt["masks"], name)) for name in gt["mask_files"]]

    def anchor(self, frame, oid):
        """A pixel of object `oid` in `frame`, the one nearest its centroid (the centroid itself
        may lie off a concave object, which would make the oracle policy miss its own object)."""
        ys, xs = np.nonzero(self.frames[frame] == oid)
        i = int(np.argmin((xs - xs.mean()) ** 2 + (ys - ys.mean()) ** 2))
        return int(xs[i]), int(ys[i])


def policy_scanpath(gt, masks, pick):
    """Scanpath of a ground-truth policy: per frame `pick(frame, visible_ids, staleness)` chooses
    one of the visible objects (or None)."""
    appeared = {o["id"]: dynamic_ior.first_visible_frame(o) for o in gt["objects"]}
    last_seen, path = {}, []
    for f in range(gt["frames"]):
        visible = [i for i, _, _ in dynamic_ior.visible_objects(gt, f)]
        if not visible:
            continue
        age = {i: f - last_seen.get(i, appeared[i]) for i in visible}
        choice = pick(f, sorted(visible), age)
        last_seen[choice] = f
        x, y = masks.anchor(f, choice)
        path.append({"frame": f, "x": x, "y": y})
    return path


def round_robin(f, visible, age):
    return max(visible, key=lambda i: (age[i], -i))  # stalest first, lowest id on ties


def staleness_lower_bound(gt):
    """Mean-staleness floor for one fixation per frame: the visible objects' last-seen frames are
    distinct, so their staleness values are distinct non-negative integers and sum to at least
    k(k-1)/2 per frame (k visible)."""
    total = count = 0
    for f in range(gt["frames"]):
        k = len(dynamic_ior.visible_objects(gt, f))
        total += k * (k - 1) / 2.0
        count += k
    return total / count if count else 0.0


def mean_metrics(rows):
    return {m: sum(r[m] for r in rows) / len(rows) for m in METRICS}


def run_sequence(job):
    """One sequence, every source x arm and both reference policies -> {key: metrics} (picklable)."""
    root, seq, out_dir, binary, base_config, camera, seeds, resume = job
    seq_dir = os.path.join(out_dir, seq)
    done = os.path.join(seq_dir, "result.json")
    if os.path.exists(done):  # finished earlier (also what --summarize-only reads)
        with open(done) as fh:
            return json.load(fh)
    gt = davis.write_ground_truth(root, seq, os.path.join(seq_dir, "gt.json"))
    lookup = davis.MaskLookup(gt, MASK_MARGIN)
    mask_dir = os.path.join(seq_dir, "id_masks")
    prepare_id_masks(root, seq, mask_dir)
    result = {"n_objects": len(gt["objects"]), "frames": gt["frames"], "metrics": {}}
    for source in SOURCES:
        for arm in SOURCE_ARMS[source]:
            behavior, tracking, block = arm_spec(source, arm, os.path.abspath(mask_dir), camera)
            config = base_config
            if block:
                config = write_config(base_config, os.path.join(seq_dir, "cfg_%s_%s.yaml" % (
                    source.replace("+", "_"), arm.replace("+", "_"))), block)
            arm_out = os.path.join(seq_dir, "arms", source, arm)
            scanpath = dynamic_ior.run_arm(binary, davis.frame_dir(root, seq), config, behavior, arm_out, None,
                                           tuple(tracking) + ("--no-save-frames",), resume)
            result["metrics"]["%s/%s" % (source, arm)] = dynamic_ior.score(gt, scanpath, 0.0, lookup)
    masks = Masks(root, seq, gt)
    result["metrics"]["policy/round-robin"] = dynamic_ior.score(
        gt, policy_scanpath(gt, masks, round_robin), 0.0, lookup)
    draws = []
    for seed in range(seeds):
        rng = random.Random(seed)
        draws.append(dynamic_ior.score(
            gt, policy_scanpath(gt, masks, lambda f, visible, age: rng.choice(visible)), 0.0, lookup))
    result["metrics"]["policy/random"] = mean_metrics(draws)
    result["staleness_lower_bound"] = staleness_lower_bound(gt)
    with open(done, "w") as fh:
        json.dump(result, fh)
    return result


def run_set(sequences, args, out_dir):
    jobs = [(args.davis, seq, out_dir, os.path.abspath(args.binary), os.path.abspath(args.config),
             args.camera_compensation, args.random_seeds, args.resume) for seq in sequences]
    if args.summarize_only:  # whatever has finished: a run cut short still yields its summary
        done = {}
        for seq in sequences:
            path = os.path.join(out_dir, seq, "result.json")
            if os.path.exists(path):
                with open(path) as fh:
                    done[seq] = json.load(fh)
        return done
    with multiprocessing.get_context("spawn").Pool(args.jobs) as pool:
        results = pool.map(run_sequence, jobs, chunksize=1)
    return dict(zip(sequences, results))


def stat(values):
    return {"mean": sum(values) / len(values), "ci": list(bootstrap_ci(values)), "n": len(values)}


def column(per_seq, key, metric):
    return [r["metrics"][key][metric] for r in per_seq.values()]


def contrast(per_seq, key_a, key_b, metric):
    mean, lo, hi = paired_bootstrap(column(per_seq, key_a, metric), column(per_seq, key_b, metric))
    return {"mean": mean, "ci": [lo, hi]}


def best_spatial(per_seq, source):
    """The spatial arm with the lower mean staleness in this source (a choice made on the same data,
    which can only make the object-vs-space contrast look worse for the object arm)."""
    arms = ["%s/spatial-ior" % source, "%s/spatial-ior-mc" % source]
    return min(arms, key=lambda k: sum(column(per_seq, k, "staleness")) / len(per_seq))


def summarize(per_seq):
    keys = list(next(iter(per_seq.values()))["metrics"])
    summary = {"n_sequences": len(per_seq), "sequences": list(per_seq),
               "objects_per_sequence": [r["n_objects"] for r in per_seq.values()],
               "staleness_lower_bound": stat([r["staleness_lower_bound"] for r in per_seq.values()]),
               "arms": {k: {m: stat(column(per_seq, k, m)) for m in METRICS} for k in keys},
               "contrasts": {}}
    c = summary["contrasts"]
    for source in SOURCES:
        ref = best_spatial(per_seq, source)
        c[source] = {"best_spatial": ref}
        for obj in [a for a in SOURCE_ARMS[source] if a.startswith("object-ior")]:
            okey = "%s/%s" % (source, obj)
            c[source]["%s - spatial-ior" % obj] = {m: contrast(per_seq, okey, "%s/spatial-ior" % source, m)
                                                    for m in METRICS}
            c[source]["%s - spatial-ior-mc" % obj] = {m: contrast(per_seq, okey, "%s/spatial-ior-mc" % source, m)
                                                       for m in METRICS}
            c[source]["%s - best spatial" % obj] = {m: contrast(per_seq, okey, ref, m) for m in METRICS}
    c["source"] = {}
    for arm in ("spatial-ior", "spatial-ior-mc", "object-ior", "object-ior+id"):
        for a, b in (("gt-masks", "saliency"), ("gt-masks+id", "gt-masks")):
            if "%s/%s" % (a, arm) in summary["arms"] and "%s/%s" % (b, arm) in summary["arms"]:
                c["source"]["%s: %s - %s" % (arm, a, b)] = {
                    m: contrast(per_seq, "%s/%s" % (a, arm), "%s/%s" % (b, arm), m) for m in METRICS}
    c["policy"] = {}
    for key in keys:
        if key.startswith("policy/"):
            continue
        for pol in POLICIES:
            c["policy"]["%s - %s" % (key, pol)] = {m: contrast(per_seq, key, "policy/" + pol, m) for m in METRICS}
    c["policy"]["round-robin - random"] = {m: contrast(per_seq, "policy/round-robin", "policy/random", m)
                                           for m in METRICS}
    # Where each model arm lies between random (0) and round-robin (1), on the mean staleness.
    rr = summary["arms"]["policy/round-robin"]["staleness"]["mean"]
    rnd = summary["arms"]["policy/random"]["staleness"]["mean"]
    summary["position_between_random_and_round_robin"] = {
        k: (rnd - summary["arms"][k]["staleness"]["mean"]) / (rnd - rr) if rnd != rr else None
        for k in keys if not k.startswith("policy/")}
    return summary


def fmt(entry, digits=2):
    return "%.*f [%+.*f, %+.*f]" % (digits, entry["mean"], digits, entry["ci"][0], digits, entry["ci"][1])


def format_summary(label, summary):
    arms = summary["arms"]
    lines = ["", "set: %s  (%d sequences; mean over sequences, 95%% bootstrap CI)" % (label, summary["n_sequences"]),
             "%-26s %7s %7s %8s %9s %9s %7s" % ("source/arm", "off-obj", "cover", "latency", "staleness", "revisit",
                                                   "labels")]
    for key, m in arms.items():
        lines.append("%-26s %7.3f %7.3f %8.2f %9.2f %9.3f %7.2f" % (
            key, m["off_object"]["mean"], m["coverage"]["mean"], m["mean_latency"]["mean"], m["staleness"]["mean"],
            m["revisit_waste"]["mean"], m["labels_per_object"]["mean"]))
    lines.append("staleness floor for one fixation per frame: %.2f" % summary["staleness_lower_bound"]["mean"])
    lines += ["", "object-ior minus spatial arms (paired over sequences)"]
    for source in SOURCES:
        for name, row in summary["contrasts"][source].items():
            if name == "best_spatial":
                continue
            lines.append("  %-12s %-34s staleness %s  latency %s" % (source, name, fmt(row["staleness"]),
                                                                    fmt(row["mean_latency"])))
    return "\n".join(lines)


def plot_staleness(summary, path, title):
    """Mean staleness per source/arm with its CI, and the two reference policies as lines."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    keys = [k for k in summary["arms"] if not k.startswith("policy/")]
    means = [summary["arms"][k]["staleness"]["mean"] for k in keys]
    err = [[m - summary["arms"][k]["staleness"]["ci"][0] for k, m in zip(keys, means)],
           [summary["arms"][k]["staleness"]["ci"][1] - m for k, m in zip(keys, means)]]
    colours = ["#999999" if k.startswith("saliency") else "#2a6fb0" if k.startswith("gt-masks/") else "#c8602a"
               for k in keys]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.bar(range(len(keys)), means, yerr=err, color=colours, capsize=2)
    for name, style in (("round-robin", "--"), ("random", ":")):
        ax.axhline(summary["arms"]["policy/" + name]["staleness"]["mean"], color="k", linestyle=style, label=name)
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels(keys, rotation=40, ha="right", fontsize=8)
    ax.set_ylabel("staleness (frames, lower is better)")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def combine(out_root, sets):
    """results/h9_oracle/summary.json from the per-set summaries found under out_root."""
    combined = {}
    for name in sets:
        path = os.path.join(out_root, name, "summary.json")
        if os.path.exists(path):
            with open(path) as fh:
                combined[name] = json.load(fh)
    with open(os.path.join(out_root, "summary.json"), "w") as fh:
        json.dump(combined, fh, indent=2)
    return combined


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", default="test", choices=["dev", "test", "secondary", "all"],
                    help="which sequences (see above); 'all' runs dev, test and secondary")
    ap.add_argument("--sequences", default="", help="comma-separated sequence names instead of a set (smoke runs)")
    ap.add_argument("--davis", default=os.path.join(REPO, "data", "DAVIS"), help="DAVIS 2017 root (default: %(default)s)")
    ap.add_argument("--binary", default=os.path.join(REPO, "build", "attention"))
    ap.add_argument("--config", default=os.path.join(REPO, "configs", "thesis", "attend.yaml"),
                    help="pipeline profile, as the original DAVIS study (default: %(default)s)")
    ap.add_argument("--out", default=os.path.join(REPO, "results", "h9_oracle"))
    ap.add_argument("--camera-compensation", action="store_true",
                    help="every arm with attention_system.camera_compensation on (output under <set>-camera)")
    ap.add_argument("--random-seeds", type=int, default=20, help="seeds of the random policy (default %(default)s)")
    ap.add_argument("--jobs", type=int, default=4, help="parallel sequences (default %(default)s)")
    ap.add_argument("--summarize-only", action="store_true",
                    help="summarize the sequences already finished under --out; run nothing")
    ap.add_argument("--resume", action="store_true", help="reuse the scanpaths already under --out")
    ap.add_argument("--allow-mixed-resume", action="store_true", help=MIXED_RESUME_HELP)
    args = ap.parse_args()

    # A shared machine: every attention subprocess (inherited from the pool workers) gets two
    # OpenMP threads that sleep instead of spin, and few sequences run at once.
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("OMP_WAIT_POLICY", "passive")
    if not os.path.exists(args.binary):
        sys.exit("binary not found: %s (build first)" % args.binary)
    if not os.path.exists(os.path.join(args.davis, "ImageSets")):
        sys.exit("DAVIS not found under %s" % args.davis)
    sets = sequence_sets(args.davis)
    chosen = ["dev", "test", "secondary"] if args.set == "all" else [args.set]
    if args.sequences:
        sets = {"custom": [s.strip() for s in args.sequences.split(",") if s.strip()]}
        chosen = ["custom"]
    suffix = "-camera" if args.camera_compensation else ""
    for name in chosen:
        out_dir = os.path.join(args.out, name + suffix)
        record = guard_resume(out_dir, provenance(args), args.resume, args.allow_mixed_resume)[-1]
        per_seq = run_set(sets[name], args, out_dir)
        summary = summarize(per_seq)
        summary["per_sequence"] = per_seq
        summary["config"] = {k: v for k, v in vars(args).items()}
        summary["provenance"] = record
        with open(os.path.join(out_dir, "summary.json"), "w") as fh:
            json.dump(summary, fh, indent=2)
        print(format_summary(name + suffix, summary))
    combine(args.out, [n + suffix for n in ["dev", "test", "secondary", "custom"]])
    print("\nsummary: %s" % os.path.join(args.out, "summary.json"))


if __name__ == "__main__":
    main()
