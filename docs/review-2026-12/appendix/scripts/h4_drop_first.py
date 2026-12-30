"""EVAL-1 A/B: score the H4 arms against human scanpaths with and without the
initial (pre-trial, central) fixation. Uses the repo's own scoring functions
unchanged; the only manipulation is humans -> [h[1:] for h in humans].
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
parser.add_argument("n_stimuli", type=int, help="number of MIT1003 stimuli from the seeded shuffle")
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
from attention_eval import readout  # noqa: E402
from datasets import mit1003  # noqa: E402
from study_common import paired_bootstrap  # noqa: E402

BINARY = "build/attention"
CONFIG = "configs/thesis/thesis.yaml"   # the frozen profile the published run used
N = 10

stimuli = list(mit1003.iter_stimuli())
random.Random(0).shuffle(stimuli)       # same seeded sample rule as --limit
stimuli = stimuli[:n_stim]


def centre_gauss_map(size, sigma_frac=0.22):
    w, h = size
    yy, xx = np.mgrid[0:h, 0:w]
    return np.exp(-(((xx - w / 2) / (sigma_frac * w)) ** 2 + ((yy - h / 2) / (sigma_frac * h)) ** 2) / 2)


def one(idx_stim):
    idx, (stimulus, _m, _p) = idx_stim
    with Image.open(stimulus) as im:
        size = im.size
    humans_all = [seq for _s, seq in mit1003.iter_scanpaths(stimulus.stem, size)]
    with tempfile.TemporaryDirectory() as workdir:
        saliency, field = svh.pipeline_map(BINARY, stimulus, CONFIG, workdir)
    wta = readout.wta_ior(saliency, size, n=N)
    rng = np.random.RandomState(idx)
    rnd = svh.random_path(size, N, rng)
    centre = svh.center_path(size, N)
    centre_s = svh.center_sampled_path(size, N, rng)
    row = {"_k": min(len(field), N)}
    for tag, humans in (("with_first", humans_all), ("drop_first", [h[1:] for h in humans_all if len(h) > 2])):
        if len(humans) < 2:
            continue
        r = {"inter-observer": svh.interobserver_ceiling(humans, size),
             "thesis-field": svh.score_vs_humans(field[:N], humans, size),
             "thesis-wta": svh.score_vs_humans(wta, humans, size),
             "center": svh.score_vs_humans(centre, humans, size),
             "center-sampled": svh.score_vs_humans(centre_s, humans, size),
             "random": svh.score_vs_humans(rnd, humans, size)}
        k = min(len(field), N)
        if k >= 2:
            hk = [h[:k] for h in humans if len(h) >= k]
            if len(hk) >= 2:
                r["inter-observer@k"] = svh.interobserver_ceiling(hk, size)
                r["thesis-field@k"] = svh.score_vs_humans(field[:k], hk, size)
                r["thesis-wta@k"] = svh.score_vs_humans(readout.wta_ior(saliency, size, n=k), hk, size)
                r["center@k"] = svh.score_vs_humans(svh.center_path(size, k), hk, size)
                r["random@k"] = svh.score_vs_humans(svh.random_path(size, k, np.random.RandomState(idx)), hk, size)
        row[tag] = r
    return stimulus.stem, row


with ThreadPoolExecutor(workers) as pool:
    rows = dict(pool.map(one, enumerate(stimuli)))

METRICS = ("scanmatch", "position", "direction")
summary = {}
for tag in ("with_first", "drop_first"):
    arms = sorted({a for r in rows.values() if tag in r for a in r[tag]})
    summary[tag] = {"means": {}, "paired": {}}
    for a in arms:
        summary[tag]["means"][a] = {m: float(np.nanmean([r[tag][a][m] for r in rows.values() if tag in r and a in r[tag]]))
                                    for m in METRICS}
        summary[tag]["means"][a]["n"] = sum(1 for r in rows.values() if tag in r and a in r[tag])
    for a, b in (("thesis-field", "center"), ("thesis-field", "center-sampled"), ("thesis-field", "random"),
                 ("thesis-wta", "center"), ("thesis-wta", "random"), ("inter-observer", "center"),
                 ("inter-observer", "thesis-field"),
                 ("thesis-field@k", "center@k"), ("thesis-field@k", "random@k"), ("inter-observer@k", "center@k"),
                 ("inter-observer@k", "thesis-field@k")):
        for m in METRICS:
            both = [(r[tag][a][m], r[tag][b][m]) for r in rows.values()
                    if tag in r and a in r[tag] and b in r[tag]
                    and not (np.isnan(r[tag][a][m]) or np.isnan(r[tag][b][m]))]
            if both:
                mean, lo, hi = paired_bootstrap([x for x, _ in both], [y for _, y in both])
                summary[tag]["paired"].setdefault("%s - %s" % (a, b), {})[m] = [mean, lo, hi, len(both)]

with open(out_path, "w") as fh:
    json.dump({"n_stimuli": len(rows), "config": CONFIG, "summary": summary, "rows": rows}, fh)

for tag in ("with_first", "drop_first"):
    print("\n== %s ==" % tag)
    print("%-20s %10s %10s %10s %5s" % ("arm", "scanmatch", "position", "direction", "n"))
    for a, v in summary[tag]["means"].items():
        print("%-20s %10.3f %10.3f %10.3f %5d" % (a, v["scanmatch"], v["position"], v["direction"], v["n"]))
    print("paired (mean [lo, hi] n):")
    for name, d in summary[tag]["paired"].items():
        print("  %-34s " % name + "  ".join("%s %+.3f [%+.3f,%+.3f]" % (m, *d[m][:3]) for m in METRICS if m in d)
              + "  n=%d" % d["scanmatch"][3])
