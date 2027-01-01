"""CORE-1 check: does a frame with nothing in it produce fixations?

Writes three 320x240 frames (flat grey; grey with +-1 grey level of noise; the
noise frame with one saturated disk), runs the pipeline on each with several
profiles and prints the number of fixations and their saliency values.

Run it from the repository root after building: it calls build/attention and
reads configs/ relative to the working directory.
"""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("out_dir", type=Path, nargs="?", default=Path("results/review-2026-12/core1"),
                    help="where the frames and the result files go (default: %(default)s)")
out = parser.parse_args().out_dir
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
