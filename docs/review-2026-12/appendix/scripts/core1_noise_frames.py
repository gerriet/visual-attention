"""CORE-1 check: does a frame with nothing in it produce fixations?

Writes three 320x240 frames (flat grey; grey with +-1 grey level of noise; the
noise frame with one saturated disk), runs the pipeline on each with several
profiles and prints the number of fixations and their saliency values.

usage (from the repository root, after building):
    eval/.venv/bin/python docs/review-2026-12/appendix/scripts/core1_noise_frames.py [out_dir]
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

out = Path(sys.argv[1] if len(sys.argv) > 1 else "results/review-2026-12/core1")
out.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(0)
base = np.full((240, 320, 3), 128, np.int16)
noise = rng.integers(-1, 2, size=base.shape)
noisy = np.clip(base + noise, 0, 255).astype(np.uint8)
Image.fromarray(np.full((240, 320, 3), 128, np.uint8)).save(out / "flat.png")
Image.fromarray(noisy).save(out / "faint_noise.png")
one = noisy.copy()
yy, xx = np.mgrid[0:240, 0:320]
one[(yy - 120) ** 2 + (xx - 220) ** 2 < 18 ** 2] = (40, 40, 220)
Image.fromarray(one).save(out / "one_object.png")

for config in (None, "configs/modern.yaml", "configs/normalization.yaml", "configs/attend.yaml"):
    for name in ("flat", "faint_noise", "one_object"):
        result = out / ("%s_%s.json" % (Path(config).stem if config else "default", name))
        cmd = ["build/attention", str(out / (name + ".png")), "--no-display", "--emit-json", str(result)]
        if config:
            cmd += ["--config", config]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        fixations = json.load(open(result))["fixations"]
        print("%-28s %-12s fixations=%2d values=%s" % (config or "default", name, len(fixations),
                                                       [round(f.get("value", -1), 2) for f in fixations[:6]]))
