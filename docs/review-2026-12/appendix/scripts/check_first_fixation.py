"""EVAL-1 check: is the first human fixation per observer the pre-trial centre fixation?

For N MIT1003 stimuli, extract per-observer scanpaths with the repo's own adapter and
report, by fixation ordinal, the distance from the image centre (normalised by the
half-diagonal) and the fraction within 10% of the half-diagonal.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("repo", type=Path,
                    help="repository root; its eval/ directory provides the MIT1003 adapter")
parser.add_argument("n_stimuli", type=int, nargs="?", default=40,
                    help="number of stimuli to sample, seeded (default: 40)")
args = parser.parse_args()
repo = args.repo
n_stim = args.n_stimuli
sys.path.insert(0, str(repo / "eval"))
from datasets import mit1003  # noqa: E402

rng = np.random.default_rng(0)
stimuli = [s for s, _, _ in mit1003.iter_stimuli()]
pick = rng.choice(len(stimuli), size=n_stim, replace=False)

by_ord = {}
counts = []
for idx in sorted(pick):
    stim = stimuli[idx]
    w, h = Image.open(stim).size
    half_diag = 0.5 * np.hypot(w, h)
    for subject, fix in mit1003.iter_scanpaths(stim.stem, (w, h)):
        counts.append(len(fix))
        for k, (x, y) in enumerate(fix[:8]):
            by_ord.setdefault(k, []).append(np.hypot(x - w / 2, y - h / 2) / half_diag)

print(f"stimuli {n_stim}, scanpaths {len(counts)}, median fixations/scanpath {np.median(counts):.0f}")
print("ordinal  n     median_dist  mean_dist  frac<0.10  frac<0.05")
for k in sorted(by_ord):
    d = np.asarray(by_ord[k])
    print(f"{k + 1:>7}  {len(d):<5} {np.median(d):>10.3f}  {d.mean():>9.3f}  {np.mean(d < 0.10):>9.2f}  {np.mean(d < 0.05):>9.2f}")
