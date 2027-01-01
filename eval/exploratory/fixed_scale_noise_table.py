"""Noise-frame table for docs/FIXED_SCALE_FUSION.md (exploratory).

Three 320x240 frames (flat grey; +-1 grey level of noise; the noise frame with
one saturated disk) through single-image mode (selection peaks) and through
--attend (a stream of length one: focus selections), for each profile pair.

Run it from the repository root after building.
"""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("out_dir", type=Path, nargs="?", default=Path("results/fixed_scale/noise"),
                    help="where the frames and the result files go (default: %(default)s)")
parser.add_argument("profiles", metavar="profile", nargs="*",
                    help="names under configs/, without .yaml (default: modern modern_fixed_scale attend attend_fixed_scale)")
args = parser.parse_args()
out = args.out_dir
profiles = args.profiles or ["modern", "modern_fixed_scale", "attend", "attend_fixed_scale"]
out.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(0)
noisy = np.clip(np.full((240, 320, 3), 128, np.int16) + rng.integers(-1, 2, size=(240, 320, 3)), 0, 255).astype(np.uint8)
one = noisy.copy()
yy, xx = np.mgrid[0:240, 0:320]
one[(yy - 120) ** 2 + (xx - 220) ** 2 < 18 ** 2] = (40, 40, 220)
frames = {"flat": np.full((240, 320, 3), 128, np.uint8), "faint_noise": noisy, "one_object": one}
for name, image in frames.items():
    (out / "stream" / name).mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(out / (name + ".png"))
    Image.fromarray(image).save(out / "stream" / name / "frame_000.png")

rows = {}
for profile in profiles:
    config = "configs/%s.yaml" % profile
    for name in frames:
        if profile.startswith("attend"):
            path = out / ("%s_%s_scanpath.json" % (profile, name))
            subprocess.run(["build/attention", "--attend", str(out / "stream" / name), "--config", config,
                            "--no-save-frames", "--output", str(out / "tmp"), "--emit-scanpath", str(path)],
                           check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            data = json.load(open(path))
            values = [round(f.get("saliency", f.get("value", -1)), 2) for f in data["scanpath"]]
        else:
            path = out / ("%s_%s.json" % (profile, name))
            subprocess.run(["build/attention", str(out / (name + ".png")), "--no-display", "--config", config,
                            "--emit-json", str(path)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            data = json.load(open(path))
            values = [round(f["value"], 2) for f in data["fixations"]]
        rows[(profile, name)] = values
        print("%-22s %-12s n=%2d values=%s" % (profile, name, len(values), values[:6]))
json.dump({"%s/%s" % k: v for k, v in rows.items()}, open(out / "table.json", "w"), indent=1)
