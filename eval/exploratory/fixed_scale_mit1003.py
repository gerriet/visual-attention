"""Does the fixed-scale fusion cost anything on stills? (exploratory)

On N seeded random MIT1003 stimuli, runs two profiles (default modern vs
modern_fixed_scale), and reports per image the Spearman rank correlation of the
two saliency maps (an affine rescale of one map would give 1.0), the number of
fixations each emits, and NSS of each map against the fixation points
(*_fixPts.jpg).

Run it from the repository root after building, with data/MIT1003 present.
"""
import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.stats import rankdata

sys.path.insert(0, "eval")
from attention_eval.metrics import nss  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("out_dir", type=Path, help="where the maps and the per-image results go")
parser.add_argument("n", type=int, nargs="?", default=150, help="number of stimuli in the seeded sample (default: 150)")
parser.add_argument("seed", type=int, nargs="?", default=0, help="seed of the sample (default: 0)")
args = parser.parse_args()
out, n, seed = args.out_dir, args.n, args.seed
A, B = "modern", os.environ.get("FS_PROFILE", "modern_fixed_scale")
root = Path("data/MIT1003")
names = sorted(p.stem for p in (root / "ALLSTIMULI").glob("*.jpeg"))
rng = np.random.default_rng(seed)
names = [names[i] for i in sorted(rng.choice(len(names), size=n, replace=False))]
env = dict(os.environ, OMP_NUM_THREADS="2", OMP_WAIT_POLICY="passive")
out.mkdir(parents=True, exist_ok=True)


def run(args):
    name, profile = args
    path = out / ("%s_%s.json" % (name, profile))
    if not path.exists():
        subprocess.run(["build/attention", str(root / "ALLSTIMULI" / (name + ".jpeg")), "--no-display", "--config",
                        "configs/%s.yaml" % profile, "--emit-json", str(path)], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
    return path


with ThreadPoolExecutor(int(os.environ.get("POOL", "3"))) as pool:
    list(pool.map(run, [(nm, p) for nm in names for p in (A, B)]))

rows = []
for nm in names:
    pts = np.array(Image.open(root / "ALLFIXATIONMAPS" / (nm + "_fixPts.jpg")).convert("L"))
    ys, xs = np.where(pts > 128)
    fixations = list(zip(xs, ys))
    row = {"image": nm, "n_fixation_points": len(fixations)}
    maps = {}
    for p in (A, B):
        j = json.load(open(out / ("%s_%s.json" % (nm, p))))
        m = np.array(Image.open(out / j["saliency_map"])).astype(np.float64) / 65535.0
        maps[p] = m
        row["n_fix_" + p] = len(j["fixations"])
        row["max_" + p] = float(m.max())
        row["nss_" + p] = nss(m, fixations) if m.shape == pts.shape else float("nan")
    row["spearman"] = float(np.corrcoef(rankdata(maps[A].ravel()), rankdata(maps[B].ravel()))[0, 1])
    rows.append(row)
json.dump(rows, open(out / "rows.json", "w"), indent=1)


def stat(key):
    v = np.array([r[key] for r in rows], float)
    return {"mean": float(np.nanmean(v)), "median": float(np.nanmedian(v)), "min": float(np.nanmin(v))}


summary = {"n_images": n, "spearman": stat("spearman"), "n_fix_" + A: stat("n_fix_" + A), "n_fix_" + B: stat("n_fix_" + B),
           "max_" + B: stat("max_" + B), "nss_" + A: stat("nss_" + A), "nss_" + B: stat("nss_" + B),
           "images_without_fixation_" + A: sum(r["n_fix_" + A] == 0 for r in rows),
           "images_without_fixation_" + B: sum(r["n_fix_" + B] == 0 for r in rows)}
d = np.array([r["nss_" + B] - r["nss_" + A] for r in rows])
summary["nss_diff_B_minus_A"] = {"mean": float(d.mean()), "sem": float(d.std(ddof=1) / np.sqrt(len(d)))}
json.dump(summary, open(out / "summary.json", "w"), indent=1)
print(json.dumps(summary, indent=1))
