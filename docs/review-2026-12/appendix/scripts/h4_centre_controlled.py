"""H4 clause (i) with a centre-bias-controlled measure.

ScanMatch cannot separate "looks where people look" from "stays in the middle"
(a constant centre path scores at the human ceiling). The standard remedies are
map-level metrics that discount centre bias: shuffled AUC (negatives drawn from
other images' fixation locations) and the gain a map adds on top of a centre
prior. This script scores, per MIT1003 stimulus:

  thesis   configs/thesis/thesis.yaml saliency map (frozen profile)
  default  the binary's default profile
  sr       spectral residual (Python model in the repo)
  centre   Gaussian centre prior (the repo's CenterBias model)
  thesis*centre / default*centre   map multiplied by the centre prior

with NSS, AUC-Judd (repo implementations) and shuffled AUC. Fixations are the
dataset's *_fixPts.jpg points (Judd et al. drop the initial fixation there).
"""
import argparse
import json
import os
import random
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("repo", type=Path,
                    help="repository root, built; the script changes into it and uses build/attention")
parser.add_argument("n_stimuli", type=int, help="number of MIT1003 stimuli from the seeded shuffle; 0 takes all")
parser.add_argument("out", metavar="out.json", help="result file to write")
parser.add_argument("workers", type=int, nargs="?", default=4,
                    help="stimuli scored in parallel (default: 4)")
args = parser.parse_args()
repo = args.repo.resolve()
n_stim = args.n_stimuli
out_path = args.out
workers = args.workers
os.chdir(repo)
sys.path.insert(0, str(repo / "eval"))
import scanpath_vs_human as svh  # noqa: E402
from attention_eval import metrics  # noqa: E402
from attention_eval.models import get_model  # noqa: E402
from attention_eval.models.base import load_image_rgb  # noqa: E402
from datasets import mit1003  # noqa: E402
from study_common import bootstrap_ci, paired_bootstrap  # noqa: E402

BINARY = "build/attention"
PROFILES = {"thesis": "configs/thesis/thesis.yaml", "default": None}

stimuli = list(mit1003.iter_stimuli())
random.Random(0).shuffle(stimuli)
if n_stim:
    stimuli = stimuli[:n_stim]

# Normalised fixation coordinates of every stimulus: the shuffled-AUC negative pool.
fix_norm = {}
for stimulus, _m, pts in stimuli:
    with Image.open(stimulus) as im:
        w, h = im.size
    fx = mit1003.load_fixation_points(pts)
    fix_norm[stimulus.stem] = (np.asarray(fx, dtype=np.float64) / [w, h], (w, h))
stems = [s.stem for s, _m, _p in stimuli]


def resize_to(m, size):
    w, h = size
    if m.shape == (h, w):
        return np.asarray(m, dtype=np.float64)
    return np.asarray(Image.fromarray(np.asarray(m, dtype=np.float32)).resize((w, h), Image.BILINEAR), dtype=np.float64)


def auc_pos_neg(pos, neg):
    """Mann-Whitney AUC with tie correction: P(pos > neg) + 0.5 P(pos == neg)."""
    allv = np.concatenate([pos, neg])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv))
    sorted_v = allv[order]
    # average ranks for ties
    i = 0
    r = np.arange(1, len(allv) + 1, dtype=np.float64)
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and sorted_v[j + 1] == sorted_v[i]:
            j += 1
        r[i:j + 1] = (i + j + 2) / 2.0
        i = j + 1
    ranks[order] = r
    n_p, n_n = len(pos), len(neg)
    return float((ranks[:n_p].sum() - n_p * (n_p + 1) / 2.0) / (n_p * n_n))


def sauc(m, fix_xy, neg_xy):
    h, w = m.shape
    def vals(xy):
        xs = np.clip(np.round(xy[:, 0]).astype(int), 0, w - 1)
        ys = np.clip(np.round(xy[:, 1]).astype(int), 0, h - 1)
        return m[ys, xs]
    return auc_pos_neg(vals(fix_xy), vals(neg_xy))


centre_model = get_model("center-bias")
sr_model = get_model("spectral-residual")


def one(idx_stim):
    idx, (stimulus, _m, _pts) = idx_stim
    norm, size = fix_norm[stimulus.stem]
    w, h = size
    fix_xy = norm * [w, h]
    if len(fix_xy) < 5:
        return stimulus.stem, None
    rng = np.random.RandomState(idx)
    # negatives: 2000 fixation locations from 40 other images, in normalised coordinates
    others = [s for s in rng.choice(len(stems), size=min(40, len(stems) - 1), replace=False) if stems[s] != stimulus.stem]
    pool = np.concatenate([fix_norm[stems[s]][0] for s in others])
    neg_xy = pool[rng.choice(len(pool), size=min(2000, len(pool)), replace=False)] * [w, h]

    maps = {}
    with tempfile.TemporaryDirectory() as workdir:
        for name, config in PROFILES.items():
            maps[name] = resize_to(svh.pipeline_map(BINARY, stimulus, config, workdir, tag=name)[0], size)
    image = load_image_rgb(stimulus)
    maps["sr"] = resize_to(sr_model.compute(image), size)
    maps["centre"] = resize_to(centre_model.compute(image), size)
    for name in ("thesis", "default", "sr"):
        maps[name + "*centre"] = maps[name] * maps["centre"]

    fixations = [tuple(p) for p in fix_xy]
    row = {}
    for name, m in maps.items():
        row[name] = {"nss": metrics.nss(m, fixations), "auc": metrics.auc_judd(m, fixations),
                     "sauc": sauc(m, fix_xy, neg_xy)}
    return stimulus.stem, row


with ThreadPoolExecutor(workers) as pool:
    rows = {k: v for k, v in pool.map(one, enumerate(stimuli)) if v is not None}

arms = ["thesis", "default", "sr", "centre", "thesis*centre", "default*centre", "sr*centre"]
summary = {"n": len(rows), "means": {}, "paired": {}}
for a in arms:
    summary["means"][a] = {}
    for m in ("nss", "auc", "sauc"):
        v = [r[a][m] for r in rows.values() if not np.isnan(r[a][m])]
        lo, hi = bootstrap_ci(v)
        summary["means"][a][m] = [float(np.mean(v)), lo, hi]
for a, b in (("thesis", "centre"), ("default", "centre"), ("sr", "centre"), ("thesis", "sr"), ("thesis", "default"),
             ("thesis*centre", "centre"), ("default*centre", "centre"), ("sr*centre", "centre")):
    for m in ("nss", "auc", "sauc"):
        x = [r[a][m] for r in rows.values()]
        y = [r[b][m] for r in rows.values()]
        mean, lo, hi = paired_bootstrap(x, y)
        summary["paired"].setdefault("%s - %s" % (a, b), {})[m] = [mean, lo, hi]

with open(out_path, "w") as fh:
    json.dump({"summary": summary, "rows": rows}, fh)

print("n = %d stimuli" % len(rows))
print("%-16s %22s %22s %22s" % ("arm", "NSS", "AUC-Judd", "sAUC"))
for a in arms:
    print("%-16s " % a + " ".join("%6.3f [%6.3f,%6.3f]" % tuple(summary["means"][a][m]) for m in ("nss", "auc", "sauc")))
print("\npaired differences (mean [95% CI]):")
for name, d in summary["paired"].items():
    print("%-26s " % name + "  ".join("%s %+.3f [%+.3f,%+.3f]" % (m, *d[m]) for m in ("nss", "auc", "sauc")))
