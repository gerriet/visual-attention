"""Quiet periods under --attend (exploratory; docs/FIXED_SCALE_FUSION.md).

Builds a stream from tools/make_dynamic_scene.py (3 objects, all arriving late)
with +-1 grey level of sensor noise on every frame and N noise-only frames
appended (the objects have left). Runs --attend with --processors hog-person
for each profile and counts, on the frames where the ground truth has no
visible object, focus selections and recogniser calls.

Run it from the repository root after building.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("out_dir", type=Path, help="where the scene, the stream and the result files go")
parser.add_argument("profiles", metavar="profile", nargs="*",
                    help="names under configs/, without .yaml (default: attend attend_fixed_scale)")
args = parser.parse_args()
out = args.out_dir
profiles = args.profiles or ["attend", "attend_fixed_scale"]
scene = out / "scene"
stream = out / "stream"
stream.mkdir(parents=True, exist_ok=True)
FRAMES, EXTRA = 120, 40
subprocess.run([sys.executable, "tools/make_dynamic_scene.py", "--out", str(scene), "--frames", str(FRAMES),
                "--objects", "3", "--late", "3", "--seed", "1"], check=True, stdout=subprocess.DEVNULL)
gt = json.load(open(scene / "gt.json"))
visible = [any(o["positions"][f]["visible"] for o in gt["objects"]) for f in range(FRAMES)] + [False] * EXTRA
rng = np.random.default_rng(0)
for f in range(FRAMES + EXTRA):
    if f < FRAMES:
        image = np.array(Image.open(scene / ("frame_%04d.png" % f)).convert("RGB")).astype(np.int16)
    else:
        image = np.zeros((gt["height"], gt["width"], 3), np.int16)
    image = np.clip(image + rng.integers(-1, 2, size=image.shape), 0, 255).astype(np.uint8)
    Image.fromarray(image).save(stream / ("frame_%04d.png" % f))
quiet = [f for f, v in enumerate(visible) if not v]
env = dict(os.environ, OMP_NUM_THREADS="2", OMP_WAIT_POLICY="passive")
result = {"frames": len(visible), "quiet_frames": len(quiet)}
for profile in profiles:
    path = out / (profile + ".json")
    subprocess.run(["build/attention", "--attend", str(stream), "--config", "configs/%s.yaml" % profile,
                    "--processors", "hog-person", "--no-save-frames", "--output", str(out / ("o_" + profile)),
                    "--emit-scanpath", str(path)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
    data = json.load(open(path))
    foci = [x["frame"] for x in data["scanpath"]]
    calls = [a["frame"] for a in data.get("annotations", [])]
    q = set(quiet)
    result[profile] = {
        "focus_all": len(foci), "focus_quiet": sum(f in q for f in foci),
        "recogniser_calls_all": len(calls), "recogniser_calls_quiet": sum(f in q for f in calls),
        "focus_busy": sum(f not in q for f in foci), "recogniser_calls_busy": sum(f not in q for f in calls),
    }
    print(profile, result[profile])
print("quiet frames: %d of %d" % (len(quiet), len(visible)))
json.dump(result, open(out / "result.json", "w"), indent=1)
