"""Min-max against fixed-scale fusion on real clips with empty stretches (exploratory).

For every clip prepared by quiet_real_prepare.py and every profile, runs

    attention --attend <frames> --config configs/<profile>.yaml \
        --processors hog-person --no-save-frames --emit-scanpath ... --emit-trace ...

and reduces the output to one record per frame: whether there was a focus,
where, how salient, whether it lay on an annotated object, how many object
files were active, the maximum and mean of the fused saliency map (the trace
stores it on a fixed [0, 1] scale), and the recogniser calls and detections.
The saliency maps are kept as 8-bit JPEGs for quiet_real_report.py; the rest of
the trace is deleted.

With --stage1 the first stage alone is run as well (--sequence with
configs/modern.yaml and configs/modern_fixed_scale.yaml) and the number of
peaks per frame is recorded.

A focus is "on an object" when its centre lies inside an annotated box grown by
--grow pixels, or the box's centre lies inside the focus rectangle.

usage (repository root, after building):
    eval/.venv/bin/python eval/exploratory/quiet_real_run.py \
        --clips data/quiet_real --out results/fixed-scale-real [--stage1] [clip ...]
"""
import argparse
import json
import re
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
from PIL import Image

PEAKS_RE = re.compile(r"\[(\d+)\] frame_\d+: (\d+) peaks")


def on_object(focus, boxes, grow):
    """True when the focus (x, y, bbox) lies on one of the annotated boxes."""
    fx, fy = focus["x"], focus["y"]
    bx, by, bw, bh = focus["bbox"]
    for x, y, w, h in boxes:
        if x - grow <= fx <= x + w + grow and y - grow <= fy <= y + h + grow:
            return True
        cx, cy = x + w / 2.0, y + h / 2.0
        if bx <= cx <= bx + bw and by <= cy <= by + bh:
            return True
    return False


def run_attend(binary, frames_dir, config, out_dir):
    """Run --attend with a trace; return (scanpath dict, trace directory, seconds)."""
    trace = out_dir / "trace"
    scanpath = out_dir / "scanpath.json"
    if trace.exists():
        shutil.rmtree(trace)
    start = time.time()
    subprocess.run([str(binary), "--attend", str(frames_dir), "--config", str(config), "--processors", "hog-person",
                    "--no-save-frames", "--output", str(out_dir / "o"), "--emit-scanpath", str(scanpath),
                    "--emit-trace", str(trace)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return json.load(open(scanpath)), trace, time.time() - start


def reduce_run(scanpath, trace, gt, saliency_dir, grow):
    """One record per frame from the scanpath, the trace and the ground truth."""
    saliency_dir.mkdir(parents=True, exist_ok=True)
    foci = {entry["frame"]: entry for entry in scanpath["scanpath"]}
    calls = {}
    for annotation in scanpath.get("annotations", []):
        calls.setdefault(annotation["frame"], []).append(annotation)
    records = []
    for index, truth in enumerate(gt["frames"]):
        frame_dir = trace / ("frame_%04d" % index)
        state = json.load(open(frame_dir / "state.json"))
        saliency = np.asarray(Image.open(frame_dir / "saliency.png"), np.float32) / 65535.0
        Image.fromarray(np.clip(saliency * 255.0 + 0.5, 0, 255).astype(np.uint8)).save(
            saliency_dir / ("frame_%05d.jpg" % index), quality=80)
        record = {"frame": index, "labelled": truth["labelled"], "empty": truth["empty"],
                  "objects": sum(1 for o in state["objects"] if o.get("active")),
                  "saliency_max": float(saliency.max()), "saliency_mean": float(saliency.mean()),
                  "calls": len(calls.get(index, [])),
                  "detections": sum(len(a.get("detections", [])) for a in calls.get(index, []))}
        focus = foci.get(index)
        if focus:
            record["focus"] = {"x": focus["x"], "y": focus["y"], "bbox": focus["bbox"],
                               "saliency": focus["saliency"], "label": focus["label"]}
            record["on_object"] = on_object(focus, truth["boxes"], grow)
        records.append(record)
    return records


def run_stage1(binary, frames_dir, config, out_dir):
    """Peaks per frame of the first stage alone (--sequence); output images are deleted."""
    images = out_dir / "sequence"
    if images.exists():
        shutil.rmtree(images)
    done = subprocess.run([str(binary), "--sequence", str(frames_dir), "--config", str(config), "--output",
                           str(images), "--no-display"], check=True, stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL, text=True)
    shutil.rmtree(images, ignore_errors=True)
    return [int(count) for _, count in PEAKS_RE.findall(done.stdout)]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--clips", default="data/quiet_real", help="directory written by quiet_real_prepare.py")
    parser.add_argument("--out", default="results/fixed-scale-real", help="output directory")
    parser.add_argument("--binary", default="build/attention", help="the attention binary")
    parser.add_argument("--configs", default="configs", help="directory with the profiles")
    parser.add_argument("--profiles", nargs="+", default=["attend", "attend_fixed_scale"])
    parser.add_argument("--stage1", action="store_true", help="also run the first stage alone")
    parser.add_argument("--stage1-profiles", nargs="+", default=["modern", "modern_fixed_scale"])
    parser.add_argument("--grow", type=int, default=8, help="pixels an annotated box is grown by for the hit test")
    parser.add_argument("clips_named", nargs="*", metavar="clip", help="clip names (default: all)")
    args = parser.parse_args()
    root, out, configs = Path(args.clips), Path(args.out), Path(args.configs)
    names = args.clips_named or sorted(p.name for p in root.iterdir() if (p / "gt.json").exists())
    for name in names:
        gt = json.load(open(root / name / "gt.json"))
        frames_dir = root / name / "frames"
        for profile in args.profiles:
            run_dir = out / name / profile
            run_dir.mkdir(parents=True, exist_ok=True)
            scanpath, trace, seconds = run_attend(args.binary, frames_dir, configs / (profile + ".yaml"), run_dir)
            records = reduce_run(scanpath, trace, gt, run_dir / "saliency", args.grow)
            shutil.rmtree(trace)
            json.dump({"clip": name, "profile": profile, "seconds": round(seconds, 1),
                       "processing": scanpath.get("processing"), "frames": records},
                      open(run_dir / "frames.json", "w"))
            empty = [r for r in records if r["empty"]]
            print("%-28s %-20s %5.0f s  focus on %d of %d empty frames, calls there %d"
                  % (name, profile, seconds, sum("focus" in r for r in empty), len(empty),
                     sum(r["calls"] for r in empty)), flush=True)
        if args.stage1:
            for profile in args.stage1_profiles:
                run_dir = out / name / ("stage1_" + profile)
                run_dir.mkdir(parents=True, exist_ok=True)
                peaks = run_stage1(args.binary, frames_dir, configs / (profile + ".yaml"), run_dir)
                if len(peaks) != len(gt["frames"]):
                    raise SystemExit("%s %s: %d peak lines for %d frames"
                                     % (name, profile, len(peaks), len(gt["frames"])))
                json.dump({"clip": name, "profile": profile, "peaks": peaks}, open(run_dir / "peaks.json", "w"))
                empty = [p for p, t in zip(peaks, gt["frames"]) if t["empty"]]
                print("%-28s %-20s stage 1: %.2f peaks per empty frame" % (name, profile, float(np.mean(empty))),
                      flush=True)


if __name__ == "__main__":
    main()
