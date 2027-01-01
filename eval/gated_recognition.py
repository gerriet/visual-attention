#!/usr/bin/env python3
"""Gated-recognition study (roadmap M13): does recognition restricted to
attended ROIs reach near-full-frame accuracy at a fraction of the compute? [H2]

Both arms run the same detector (hog-person) over the same stream through the
same binary; only the gating differs:

  full-frame  --process-cadence full-frame   whole frame, every frame (baseline)
  gated       --process-cadence dwell|frame  only the attended ROI

vtest mode (self-relative, no external ground truth): the full-frame arm's
detections are the reference; the gated arm is scored on how many of them it
recovers — strict (same frame, IoU-matched) and within a ±window of frames
(attention doesn't look everywhere at once; the fair claim is recovery within
a small latency) — at what fraction of the pixels / wall-clock.

DAVIS mode (real ground truth): person boxes from the DAVIS-2017 masks
(eval/datasets/davis2017.py, hand-curated person ids); *both* arms are scored
on person-frame recall, so the baseline's own accuracy is measured too.

Controls mode (--controls): the H2 controls redone (docs/H2_CONTROLS_REDONE.md).
Arms: strided full-frame (detector only, no attention pipeline), attention,
random-blob (random focus among the same object files), random-window (the
attention arm's ROI schedule at random positions), MOG2 background-subtraction
gating. Per-run cost = detector + controller ms. Scored by windowed recovery of
the full-frame detections (vtest, MOT15) and by per-track recall / precision
against MOT15 ground truth. Everything from one command:
  eval/gated_recognition.py --controls --out results/h2_controls

One command each (the older studies):
  eval/gated_recognition.py --video data/samples/video/vtest.avi --frames 300
  eval/gated_recognition.py --davis            # all curated person sequences
"""

import argparse
import concurrent.futures
import json
import math
import os
import statistics
import subprocess
import sys
import time

from run_provenance import guard_resume, provenance

GATED_CADENCES = ["dwell", "frame"]


def load_json(path):
    with open(path) as fh:
        return json.load(fh)


def run_attend(binary, source, out_json, cadence, config, frames, processors="hog-person"):
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    cmd = [binary, "--attend", source, "--processors", processors,
           "--process-cadence", cadence, "--no-save-frames",
           "--emit-scanpath", out_json]
    if config:
        cmd += ["--config", config]
    if frames:
        cmd += ["--frames", str(frames)]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return load_json(out_json)


def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x0, y0 = max(ax, bx), max(ay, by)
    x1, y1 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def detections_by_frame(result, label, min_conf):
    """{frame: [box, ...]} of the run's detections with this label."""
    frames = {}
    for annotation in result.get("annotations", []):
        for det in annotation.get("detections", []):
            if det["label"] == label and det["confidence"] >= min_conf:
                frames.setdefault(annotation["frame"], []).append(tuple(det["box"]))
    return frames


def compute_cost(result):
    """Total processor compute of a run: (pixels, ms)."""
    processors = result.get("processing", {}).get("processors", [])
    return (sum(p["pixels"] for p in processors), sum(p["ms"] for p in processors))


def matched(box, candidates, iou_thr):
    return any(iou(box, c) >= iou_thr for c in candidates)


def score_recovery(reference, gated, iou_thr, window):
    """Fraction of reference detections the gated run recovers (strict / windowed)."""
    total = strict = windowed = 0
    for frame, boxes in reference.items():
        for box in boxes:
            total += 1
            if matched(box, gated.get(frame, []), iou_thr):
                strict += 1
            near = [c for f in range(frame - window, frame + window + 1)
                    for c in gated.get(f, [])]
            if matched(box, near, iou_thr):
                windowed += 1
    if total == 0:
        return {"reference": 0, "strict": 0.0, "windowed": 0.0}
    return {"reference": total, "strict": strict / total, "windowed": windowed / total}


def score_against_gt(gt_boxes, detections, iou_thr, window):
    """Person-frame recall vs ground truth: gt_boxes = {frame: {person: box}}."""
    total = strict = windowed = 0
    for frame, persons in gt_boxes.items():
        for person, box in persons.items():
            total += 1
            if matched(box, detections.get(frame, []), iou_thr):
                strict += 1
            for f in range(frame - window, frame + window + 1):
                other = gt_boxes.get(f, {}).get(person)
                if other is not None and matched(other, detections.get(f, []), iou_thr):
                    windowed += 1
                    break
    if total == 0:
        return {"person_frames": 0, "strict": 0.0, "windowed": 0.0}
    return {"person_frames": total, "strict": strict / total, "windowed": windowed / total}


def arm_summary(result, label, min_conf):
    pixels, ms = compute_cost(result)
    return {"pixels": pixels, "ms": ms,
            "detections": detections_by_frame(result, label, min_conf)}


def relative(value, reference):
    return value / reference if reference else 0.0


def study_video(binary, video, config, out_dir, frames, iou_thr, window, min_conf, cadences):
    """The self-relative vtest arm. Returns {cadence: metrics} + baseline cost."""
    full = run_attend(binary, video, os.path.join(out_dir, "full.json"), "full-frame", config, frames)
    reference = arm_summary(full, "person", min_conf)

    rows = {}
    for cadence in cadences:
        gated = run_attend(binary, video, os.path.join(out_dir, f"gated_{cadence}.json"),
                           cadence, config, frames)
        summary = arm_summary(gated, "person", min_conf)
        row = score_recovery(reference["detections"], summary["detections"], iou_thr, window)
        row["pixels_fraction"] = relative(summary["pixels"], reference["pixels"])
        row["ms_fraction"] = relative(summary["ms"], reference["ms"])
        rows[cadence] = row
    return {"reference_detections": sum(len(b) for b in reference["detections"].values()),
            "reference_pixels": reference["pixels"], "reference_ms": reference["ms"],
            "arms": rows}


def import_davis():
    """The DAVIS adapter needs numpy/PIL (eval venv); import it lazily so the
    vtest arm stays stdlib-only."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from datasets import davis2017
    return davis2017


def davis_gt_boxes(sequence, person_ids):
    davis2017 = import_davis()

    gt = {}
    for index, _, annotation in davis2017.iter_frames(sequence):
        if annotation is None:
            continue
        present = davis2017.load_person_boxes(annotation, person_ids)
        if present:
            gt[index] = present
    return gt


def study_davis(binary, config, out_dir, iou_thr, window, min_conf, cadences, sequences=None):
    davis2017 = import_davis()

    chosen = sequences or sorted(davis2017.PERSON_OBJECTS)
    results = {}
    for sequence in chosen:
        person_ids = davis2017.PERSON_OBJECTS[sequence]
        frames_dir = str(davis2017.frames_dir(sequence))
        gt = davis_gt_boxes(sequence, person_ids)
        seq_out = os.path.join(out_dir, sequence)

        rows = {}
        full = run_attend(binary, frames_dir, os.path.join(seq_out, "full.json"),
                          "full-frame", config, None)
        reference = arm_summary(full, "person", min_conf)
        rows["full-frame"] = score_against_gt(gt, reference["detections"], iou_thr, window)
        rows["full-frame"].update({"pixels_fraction": 1.0, "ms_fraction": 1.0})

        for cadence in cadences:
            gated = run_attend(binary, frames_dir, os.path.join(seq_out, f"gated_{cadence}.json"),
                               cadence, config, None)
            summary = arm_summary(gated, "person", min_conf)
            row = score_against_gt(gt, summary["detections"], iou_thr, window)
            row["pixels_fraction"] = relative(summary["pixels"], reference["pixels"])
            row["ms_fraction"] = relative(summary["ms"], reference["ms"])
            rows[cadence] = row
        results[sequence] = rows
    return results


def format_video_table(study):
    header = "%-12s %10s %10s %12s %12s" % ("cadence", "strict", "windowed", "px-fraction", "ms-fraction")
    lines = ["vtest (self-relative: recovery of %s full-frame detections)" %
             study["reference_detections"], header, "-" * len(header)]
    for cadence, m in study["arms"].items():
        lines.append("%-12s %10.3f %10.3f %12.3f %12.3f" % (
            cadence, m["strict"], m["windowed"], m["pixels_fraction"], m["ms_fraction"]))
    return "\n".join(lines)


def format_davis_table(results):
    header = "%-14s %-12s %10s %10s %12s" % ("sequence", "arm", "strict", "windowed", "px-fraction")
    lines = ["DAVIS person sequences (person-frame recall vs mask ground truth)",
             header, "-" * len(header)]
    for sequence, rows in results.items():
        for arm, m in rows.items():
            lines.append("%-14s %-12s %10.3f %10.3f %12.3f" % (
                sequence, arm, m["strict"], m["windowed"], m["pixels_fraction"]))
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Controls mode (docs/H2_CONTROLS_REDONE.md)
# --------------------------------------------------------------------------

STRIDES = [1, 3, 8, 16, 32]
CADENCES = ["frame", "dwell"]
MOT_SEQUENCES = ["PETS09-S2L1", "TUD-Stadtmitte", "TUD-Campus", "ADL-Rundle-6", "Venice-2", "KITTI-17"]
CLUTTERED = ["PETS09-S2L1", "TUD-Stadtmitte", "ADL-Rundle-6", "Venice-2"]  # fixed before running (P1)
STATIC_CAMERA = [s for s in MOT_SEQUENCES if s != "KITTI-17"]              # fixed before running (P4)
LARGE_HEIGHT = 80  # px: below this HOG cannot see a person; recall_large drops those GT boxes


def run_cli(binary, source, out_json, extra, frames):
    """One --attend run with hog-person; returns the scanpath JSON."""
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    cmd = [binary, "--attend", source, "--processors", "hog-person", "--no-save-frames",
           "--emit-scanpath", out_json] + extra
    if frames:
        cmd += ["--frames", str(frames)]
    # Small thread teams: several CLI runs share the machine, and an
    # oversubscribed OpenMP team distorts the very timings this mode reports.
    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", "2")
    env.setdefault("OMP_WAIT_POLICY", "passive")
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
    return load_json(out_json)


def arm_commands(config, strides):
    """{arm: extra CLI args} of the deterministic arms (random arms are added per seed)."""
    arms = {}
    for k in strides:
        arms["full-k%d" % k] = ["--controller", "none", "--process-cadence", "full-frame",
                                "--process-stride", str(k)]
    for cadence in CADENCES:
        arms["attention-" + cadence] = ["--config", config, "--process-cadence", cadence]
    arms["mog2"] = ["--controller", "mog2", "--process-cadence", "frame", "--mog2-max-rois", "8"]
    arms["mog2-1"] = ["--controller", "mog2", "--process-cadence", "frame", "--mog2-max-rois", "1"]
    return arms


def write_schedule(result, path):
    """The attention arm's ROI sizes per firing: frame,width,height."""
    with open(path, "w") as fh:
        for a in result.get("annotations", []):
            roi = a.get("roi")
            if roi:
                fh.write("%d,%d,%d\n" % (a["frame"], roi[2], roi[3]))


def mot_recall(gt, detections, iou_thr, fps, min_height=0):
    """Per-track recall in 1-second windows. A track is recovered in a window if
    >= 1 detection of that frame matches one of its boxes in the window; recall
    is averaged over the windows a track is present in, then over tracks."""
    present = {}    # track -> {window: recovered?}
    for frame, persons in gt.items():
        for track, box in persons.items():
            if box[3] < min_height:
                continue
            windows = present.setdefault(track, {})
            window = frame // fps
            hit = matched(box, detections.get(frame, []), iou_thr)
            windows[window] = windows.get(window, False) or hit
    if not present:
        return float("nan")
    return statistics.fmean(sum(w.values()) / len(w) for w in present.values())


def mot_precision(gt, detections, iou_thr):
    """Share of emitted detections matching any ground-truth box of their frame."""
    total = good = 0
    for frame, boxes in detections.items():
        truth = list(gt.get(frame, {}).values())
        for box in boxes:
            total += 1
            good += matched(box, truth, iou_thr)
    return good / total if total else float("nan")


def run_metrics(result, reference, gt, fps, min_conf):
    """Every score of one run (reference = full-k1 detections; gt may be None)."""
    dets = detections_by_frame(result, "person", min_conf)
    proc = result["processing"]
    m = {"detections": sum(len(b) for b in dets.values()),
         "detector_pixels": proc["detector_pixels"], "detector_calls": proc["detector_calls"],
         "detector_ms": proc["detector_ms"], "controller_ms": proc["controller_ms"],
         "total_ms": proc["total_ms"], "frames": proc["frames"], "frame_pixels": proc["frame_pixels"]}
    for window in (15, 5):
        m["recovery_w%d" % window] = score_recovery(reference, dets, 0.3, window)["windowed"]
    m["recovery_strict"] = score_recovery(reference, dets, 0.3, 0)["strict"]
    if gt is not None:
        for thr in (0.3, 0.5):
            tag = ("%.1f" % thr).replace(".", "")
            m["recall_" + tag] = mot_recall(gt, dets, thr, fps)
            m["recall_large_" + tag] = mot_recall(gt, dets, thr, fps, LARGE_HEIGHT)
            m["precision_" + tag] = mot_precision(gt, dets, thr)
    return m


def _sd(values):
    return statistics.stdev(values) if len(values) > 1 else 0.0


def aggregate(runs, deterministic):
    """Merge the runs of one arm. Deterministic arms (repeated for timing): the
    first run's accuracy, median ms. Random arms: mean and sd over seeds, for
    every metric."""
    keys = [k for k in runs[0] if isinstance(runs[0][k], (int, float))]
    out = {}
    if deterministic:
        for k in keys:
            vals = [r[k] for r in runs]
            out[k] = statistics.median(vals) if k.endswith("_ms") else vals[0]
        out["n_runs"] = len(runs)
        out["ms_spread"] = max(r["total_ms"] for r in runs) - min(r["total_ms"] for r in runs)
    else:
        for k in keys:
            vals = [r[k] for r in runs if not (isinstance(r[k], float) and math.isnan(r[k]))]
            out[k] = statistics.fmean(vals) if vals else float("nan")
            out[k + "_sd"] = _sd(vals)
        out["n_runs"] = len(runs)
    return out


def sources_for(args):
    """[(clip, source path, frame cap, fps or None, gt or None)]"""
    clips = []
    if args.video:
        clips.append(("vtest", args.video, args.frames or None, None, None))
    if args.mot15:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from datasets import mot15
        args.mot15_root = args.mot15_root or mot15.default_root()
        for seq in args.mot15_seq or MOT_SEQUENCES:
            cap = args.mot_frames or None
            clips.append((seq, mot15.frames_dir(args.mot15_root, seq), cap, mot15.FPS[seq],
                          mot15.load_gt(args.mot15_root, seq, cap)))
    return clips


def study_controls(args):
    clips = sources_for(args)
    seeds = list(range(args.seeds))
    arms = arm_commands(args.config, STRIDES)
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.jobs))

    def path(clip, name, tag=""):
        return os.path.join(args.out, clip, "%s%s.json" % (name, tag))

    def submit(clip, source, cap, name, extra, tag=""):
        return pool.submit(run_cli, args.binary, source, path(clip, name, tag), extra, cap)

    t0 = time.time()
    # Phase A: everything that needs no schedule. The pipeline arms are the slow
    # ones; submit them first so the pool stays busy to the end.
    futures = {}
    order = sorted(arms, key=lambda a: 0 if a.startswith("attention") else 1)
    for clip, source, cap, fps, gt in clips:
        for name in order:
            for r in range(args.timing_repeats):
                futures[(clip, name, r)] = submit(clip, source, cap, name, arms[name], "_r%d" % r)
        for cadence in CADENCES:
            for seed in seeds:
                extra = ["--config", args.config, "--process-cadence", cadence,
                         "--behavior", "random", "--seed", str(seed)]
                futures[(clip, "randblob-" + cadence, seed)] = submit(
                    clip, source, cap, "randblob-" + cadence, extra, "_s%d" % seed)
    for key, fut in futures.items():
        fut.result()
    print("phase A done in %.0fs" % (time.time() - t0), file=sys.stderr)

    # Phase B: random windows replay the attention arm's schedule (first run of each cadence).
    for clip, source, cap, fps, gt in clips:
        for cadence in CADENCES:
            schedule = path(clip, "randwin-%s" % cadence, "_schedule").replace(".json", ".csv")
            write_schedule(load_json(path(clip, "attention-" + cadence, "_r0")), schedule)
            for seed in seeds:
                extra = ["--controller", "random-window", "--window-schedule", schedule,
                         "--process-cadence", cadence, "--seed", str(seed)]
                futures[(clip, "randwin-" + cadence, seed)] = submit(
                    clip, source, cap, "randwin-" + cadence, extra, "_s%d" % seed)
    for key, fut in futures.items():
        fut.result()
    pool.shutdown()
    print("all runs done in %.0fs" % (time.time() - t0), file=sys.stderr)

    # Scoring
    summary = {"meta": {"jobs": args.jobs, "seeds": args.seeds, "timing_repeats": args.timing_repeats,
                        "min_conf": args.min_conf, "config": args.config, "mot_frames": args.mot_frames,
                        "vtest_frames": args.frames, "iou": 0.3, "wall_seconds": time.time() - t0},
               "clips": {}}
    for clip, source, cap, fps, gt in clips:
        reference = detections_by_frame(load_json(path(clip, "full-k1", "_r0")), "person", args.min_conf)
        rows = {}
        for name in arms:
            runs = [run_metrics(load_json(path(clip, name, "_r%d" % r)), reference, gt, fps, args.min_conf)
                    for r in range(args.timing_repeats)]
            rows[name] = aggregate(runs, True)
        for family in ("randblob", "randwin"):
            for cadence in CADENCES:
                name = "%s-%s" % (family, cadence)
                runs = [run_metrics(load_json(path(clip, name, "_s%d" % s)), reference, gt, fps, args.min_conf)
                        for s in seeds]
                rows[name] = aggregate(runs, False)
        base = rows["full-k1"]
        for row in rows.values():
            row["pixels_fraction"] = relative(row["detector_pixels"], base["detector_pixels"])
            row["detector_ms_per_frame"] = row["detector_ms"] / row["frames"]
            row["controller_ms_per_frame"] = row["controller_ms"] / row["frames"]
            row["total_ms_per_frame"] = row["total_ms"] / row["frames"]
        summary["clips"][clip] = {"fps": fps, "frames": base["frames"], "reference_detections":
                                  sum(len(b) for b in reference.values()),
                                  "gt_tracks": len({t for f in (gt or {}).values() for t in f}) if gt else None,
                                  "arms": rows}
    summary["paired"] = paired_differences(summary["clips"])
    summary["verdicts"] = verdicts(summary["clips"])
    return summary


def paired_differences(clips):
    """attention-frame / attention-dwell minus every other arm, per clip, per
    metric: the per-clip paired table (no CI at this n)."""
    out = {}
    for clip, info in clips.items():
        out[clip] = {}
        for ref in ("attention-frame", "attention-dwell"):
            out[clip][ref] = {}
            for name, row in info["arms"].items():
                if name == ref:
                    continue
                out[clip][ref][name] = {
                    k: info["arms"][ref][k] - row[k]
                    for k in ("recall_03", "recall_05", "recovery_w15", "recovery_w5", "precision_03",
                              "pixels_fraction", "total_ms_per_frame") if k in row}
    return out


def verdicts(clips):
    """P1-P4 exactly as written (docs/H2_CONTROLS_REDONE.md section 4)."""
    metric = "recall_03"
    out = {"P1": {}, "P2": {}, "P3": {}, "P4": {}}
    mot = {c: i for c, i in clips.items() if i["fps"] is not None}

    # P1: strided full-frame with the largest total ms not exceeding the attention arm's
    for cadence in CADENCES:
        rows = {}
        for clip in CLUTTERED:
            if clip not in mot:
                continue
            arms = mot[clip]["arms"]
            att = arms["attention-" + cadence]
            strided = sorted(((arms[a]["total_ms"], a) for a in arms if a.startswith("full-k")), reverse=True)
            affordable = [(ms, a) for ms, a in strided if ms <= att["total_ms"]]
            if not affordable:
                rows[clip] = {"comparable": False, "note": "attention is cheaper than every strided arm"}
                continue
            ms, name = affordable[0]
            rows[clip] = {"strided_arm": name, "strided_total_ms": ms, "attention_total_ms": att["total_ms"],
                          "strided_recall": arms[name][metric], "attention_recall": att[metric],
                          "attention_wins": att[metric] > arms[name][metric]}
        wins = sum(1 for r in rows.values() if r.get("attention_wins"))
        strided_ge = sum(1 for r in rows.values() if r.get("comparable", True) and not r["attention_wins"])
        # falsified: the affordable strided arm has equal or higher recall on >= 3 of the 4 clips
        out["P1"][cadence] = {"clips": rows, "attention_wins": wins, "strided_equal_or_better": strided_ge,
                              "of": len(rows), "falsified": strided_ge >= 3}

    for key, family in (("P2", "randwin"), ("P3", "randblob")):
        for cadence in CADENCES:
            rows = {}
            for clip, info in mot.items():
                att = info["arms"]["attention-" + cadence]
                ctl = info["arms"]["%s-%s" % (family, cadence)]
                margin = att[metric] - ctl[metric]
                rows[clip] = {"attention": att[metric], "control_mean": ctl[metric], "control_sd": ctl[metric + "_sd"],
                              "margin": margin, "wins": margin > 0 and margin > ctl[metric + "_sd"]}
            wins = sum(1 for r in rows.values() if r["wins"])
            out[key][cadence] = {"clips": rows, "attention_wins": wins, "of": len(rows),
                                 "falsified": wins <= len(rows) - 4}   # criterion fails on >= 4 of 6

    # P4: recall per total ms/frame, attention-frame vs both MOG2 variants, static-camera clips
    rows = {}
    for clip in STATIC_CAMERA:
        if clip not in mot:
            continue
        arms = mot[clip]["arms"]
        att = arms["attention-frame"]
        eff = lambda r: r[metric] / r["total_ms_per_frame"]
        rows[clip] = {"attention_recall_per_ms": eff(att),
                      "mog2_recall_per_ms": eff(arms["mog2"]), "mog2_1_recall_per_ms": eff(arms["mog2-1"]),
                      "mog2_matches_or_beats": max(eff(arms["mog2"]), eff(arms["mog2-1"])) >= eff(att)}
    beats = sum(1 for r in rows.values() if r["mog2_matches_or_beats"])
    out["P4"] = {"clips": rows, "mog2_matches_or_beats": beats, "of": len(rows), "falsified": beats >= 3}
    return out


def format_controls(summary):
    lines = []
    for clip, info in summary["clips"].items():
        gt = info["fps"] is not None
        lines.append("")
        lines.append("%s: %d frames, %d reference detections%s" % (
            clip, info["frames"], info["reference_detections"],
            ", %d GT tracks" % info["gt_tracks"] if gt else " (self-relative only)"))
        head = "%-18s %7s %7s %7s %7s %7s %8s %8s %8s %8s" % (
            "arm", "rec@.3", "rec@.5", "recov15", "recov5", "prec.3", "px-frac", "det ms", "ctl ms", "tot ms")
        lines.append(head)
        lines.append("-" * len(head))
        for name, r in info["arms"].items():
            def f(key, sd=True):
                v = r.get(key, float("nan"))
                s = "%.3f" % v
                if sd and r.get(key + "_sd", 0) > 0:
                    s += "±%.3f" % r[key + "_sd"]
                return s
            lines.append("%-18s %7s %7s %7s %7s %7s %8.3f %8.1f %8.1f %8.1f" % (
                name, f("recall_03") if gt else "-", f("recall_05") if gt else "-", f("recovery_w15"),
                f("recovery_w5"), f("precision_03") if gt else "-", r["pixels_fraction"],
                r["detector_ms"], r["controller_ms"], r["total_ms"]))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--binary", default="build/attention")
    ap.add_argument("--config", default="configs/attend.yaml")
    ap.add_argument("--out", default="results/gated_recognition")
    ap.add_argument("--video", default=None, help="video for the self-relative arm (e.g. vtest.avi)")
    ap.add_argument("--frames", type=int, default=300, help="frame cap for --video (0 = all)")
    ap.add_argument("--davis", action="store_true", help="run the DAVIS ground-truth arm")
    ap.add_argument("--sequence", action="append", help="restrict DAVIS to this sequence (repeatable)")
    ap.add_argument("--cadence", action="append", choices=GATED_CADENCES,
                    help="gated cadences to run (default: both)")
    ap.add_argument("--iou", type=float, default=0.3, help="IoU match threshold (HOG boxes are loose)")
    ap.add_argument("--window", type=int, default=15,
                    help="± frames for the windowed (recovery-within-latency) score")
    ap.add_argument("--min-conf", type=float, default=0.2,
                    help="detection confidence floor, applied to both arms")
    ap.add_argument("--json", action="store_true", help="also print raw metrics as JSON")
    ap.add_argument("--controls", action="store_true",
                    help="run the H2 controls (strided full-frame, random-blob, random-window, MOG2, "
                         "attention) with cost accounting; implies vtest and MOT15 unless restricted")
    ap.add_argument("--mot15-root", default=None,
                    help="MOT15 train directory, read in place (default: $MOT15_ROOT, else data/MOT15/2DMOT2015/train "
                         "of this or the main checkout)")
    ap.add_argument("--mot15-seq", action="append", help="restrict controls mode to this MOT15 sequence (repeatable)")
    ap.add_argument("--no-vtest", action="store_true", help="controls mode: skip vtest")
    ap.add_argument("--no-mot15", action="store_true", help="controls mode: skip MOT15")
    ap.add_argument("--mot-frames", type=int, default=200, help="controls mode: frame cap per MOT15 clip (0 = all)")
    ap.add_argument("--seeds", type=int, default=5, help="controls mode: seeds of the random arms")
    ap.add_argument("--timing-repeats", type=int, default=3,
                    help="controls mode: repeats of the deterministic arms (median ms is reported)")
    ap.add_argument("--jobs", type=int, default=5,
                    help="controls mode: parallel CLI runs (use 1 on a quiet machine for clean timing)")
    args = ap.parse_args()

    if args.controls:
        if not os.path.exists(args.binary):
            sys.exit("binary not found: %s (build first: cmake --build build)" % args.binary)
        args.video = None if args.no_vtest else (args.video or "data/samples/video/vtest.avi")
        args.mot15 = not args.no_mot15
        if args.out == "results/gated_recognition":
            args.out = "results/h2_controls"
        summary = study_controls(args)
        summary["provenance"] = guard_resume(args.out, provenance(args), False)[-1]
        with open(os.path.join(args.out, "summary.json"), "w") as fh:
            json.dump(summary, fh, indent=2)
        print(format_controls(summary))
        print("summary: %s" % os.path.join(args.out, "summary.json"))
        return

    if not os.path.exists(args.binary):
        sys.exit("binary not found: %s (build first: cmake --build build)" % args.binary)
    if not args.video and not args.davis:
        sys.exit("nothing to do: pass --video <file> and/or --davis")

    cadences = args.cadence or GATED_CADENCES
    everything = {}
    if args.video:
        study = study_video(args.binary, args.video, args.config, args.out,
                            args.frames or None, args.iou, args.window, args.min_conf, cadences)
        everything["video"] = study
        print(format_video_table(study))
    if args.davis:
        results = study_davis(args.binary, args.config, args.out, args.iou,
                              args.window, args.min_conf, cadences, args.sequence)
        everything["davis"] = results
        print(format_davis_table(results))

    everything["provenance"] = guard_resume(args.out, provenance(args), False)[-1]
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump(everything, fh, indent=2)
    print("summary: %s" % os.path.join(args.out, "summary.json"))
    if args.json:
        print(json.dumps(everything, indent=2))


if __name__ == "__main__":
    main()
