#!/usr/bin/env python3
"""H7 baselines: is the video-token-cache result about *object files*?

H7 says identity-keyed crops (one per tracked object file) deliver more object
detail per visual token than location-keyed crops and budget-matched frames.
The published result (docs/VLM_VIDEO.md) lacked the baselines that decide
whether *object files* are the cause: scenes where every disk has its own flat
colour (identity == colour, which a colour hash gets for free), a budget that
did not bind (K = N), a location memory that never forgets, and a random-crop
floor. This script adds them and scores every arm model-free, on the quantity
H7 turns on: was each ground-truth object's code delivered *legibly* (the mock
VLM's own rule: code whole, shorter side >= --min-target-px on screen) in one of
the K views?

  delivery coverage  share of the scene's objects whose code reached a view legibly
  wasted views       crops that delivered no object not already delivered
  mock QA accuracy   the mock VLM's accuracy on one question per object (the same
                     information read per question; reported, not independent)

Arms (all spend at most K crops of --crop-side px plus the shared overview; the
tokens column is the mean actually spent; --pad fills short arms with random
crops so every arm spends exactly K):
  frames-uniform   existing: T frames downsampled to the budget of overview + K crops
  random-crops     K crops at uniform random times and positions (mean of --random-draws)
  motion-crops     crops at frame-difference blobs, location-never memory; no tracker
  location-never   existing space-ior: spatial-IOR fixations, never-decaying location dedup
  location-decay   the same, but a crop is forgotten after --loc-memory frames
  colour-keyed     the same fixations, one crop per new quantised colour; no object files
  colour-keyed-oior  the same, on the object-ior fixation stream
  object-ior       existing: one crop per object file (persistent identity)
  object-ior-gtid  one crop per ground-truth object on the object-ior stream (perfect tracker)
  space-ior-gtid   the same on the spatial-IOR stream
  oracle           one crop per object at its first visible frame (ceiling: min(K, N) / N)

Factors: objects N, budget K, colour condition (distinct = as published; two =
disks drawn from 2 colours; same = one colour, so only spatio-temporal
continuity can carry identity; codes stay distinct), late arrivals N/3.

  eval/h7_baselines.py all                  # dev build + sweep + freeze + fresh block + report
  eval/h7_baselines.py --help
  eval/h7_baselines.py --check              # CI smoke: tiny, plumbing only
"""

import argparse
import json
import math
import os
import random
import shutil
import sys
import types
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import dynamic_ior  # noqa: E402
import vlm_video  # noqa: E402
import seed_registry  # noqa: E402
from run_provenance import guard_resume, provenance  # noqa: E402
from study_common import bootstrap_ci, paired_bootstrap  # noqa: E402
from vlm_backends import VISUAL_TOKEN_PATCH, MockVLM  # noqa: E402

ARMS = ("frames-uniform", "random-crops", "motion-crops", "location-never", "location-decay", "colour-keyed",
        "colour-keyed-oior", "object-ior", "object-ior-gtid", "space-ior-gtid", "oracle")
COLOUR_CONDITIONS = {"distinct": 0, "two": 2, "same": 1}
BG_DIST = 40  # a fixation whose patch is this close to the frame's median colour is on background
GEOMETRY = {"frames": 40, "width": 1280, "height": 960, "radius": 64, "speed": 24.0, "tag_size": 8,
            "crop_side": 192, "global_side": 512, "frames_shown": 4, "proc_max_side": 320,
            "min_target_px": 5, "match_radius": 28.0}
DEFAULT_PARAMS = {"loc_radius": 96, "loc_memory": 8, "colour_bin": 32}


# ---------------------------------------------------------------- picking rules

def location_decay_picks(scanpath, k, radius, memory):
    """location_picks with a memory that forgets: a crop blocks fixations within
    `radius` for `memory` frames after it was taken (None = never forgets, the
    existing space-ior rule). A moving object that left its old crop's disc, or
    that was last sent more than `memory` frames ago, is sent again."""
    picks = []
    for e in scanpath:
        if len(picks) >= k:
            break
        if any(math.hypot(e["x"] - x, e["y"] - y) < radius and (memory is None or e["frame"] - f < memory)
               for f, x, y in picks):
            continue
        picks.append((e["frame"], e["x"], e["y"]))
    return picks


def colour_picks(scanpath, k, bin_width):
    """One crop per new quantised colour: no tracker, no object files, no
    location memory. Each fixation carries the colour sampled under it ("rgb",
    None when it is on background and so no object); a fixation whose colour bin
    was already sent is skipped, wherever the object now is."""
    seen, picks = set(), []
    for e in scanpath:
        if len(picks) >= k:
            break
        rgb = e.get("rgb")
        if rgb is None:
            continue
        key = tuple(int(c // bin_width) for c in rgb)
        if key in seen:
            continue
        seen.add(key)
        picks.append((e["frame"], e["x"], e["y"]))
    return picks


def motion_picks(blobs_by_frame, k, radius):
    """Crops at frame-difference blobs, one per frame at most: the largest blob
    farther than `radius` from every earlier crop (a never-decaying location
    memory). `blobs_by_frame[f]` is a list of (area, x, y) in native px."""
    picks = []
    for f in sorted(blobs_by_frame):
        if len(picks) >= k:
            break
        for _, x, y in sorted(blobs_by_frame[f], reverse=True):
            if all(math.hypot(x - px, y - py) >= radius for _, px, py in picks):
                picks.append((f, x, y))
                break
    return picks


def random_picks(n_frames, width, height, k, rng):
    """K crops at uniformly random times and positions, in time order."""
    return sorted((rng.randrange(n_frames), rng.uniform(0, width), rng.uniform(0, height)) for _ in range(k))


def pad_picks(picks, k, n_frames, width, height, rng):
    """Fill an arm that found fewer than k crops with random ones, so every arm
    spends the same budget. The padding is appended after the arm's own picks."""
    return list(picks) + random_picks(n_frames, width, height, max(0, k - len(picks)), rng)


# --------------------------------------------------------------------- metrics

def crop_source_box(width, height, cx, cy, side):
    """The native region vlm_video.crop_view would cut: a square shifted to stay inside."""
    x0 = int(max(0, min(width - side, cx - side / 2)))
    y0 = int(max(0, min(height - side, cy - side / 2)))
    return (x0, y0, min(width, x0 + side), min(height, y0 + side))


def geometry_views(gt, picks, side):
    """Image-free native-resolution crop views (only geometry matters for the legibility rule)."""
    return [{"frame": f, "source_box": crop_source_box(gt["width"], gt["height"], x, y, side), "scale": 1.0}
            for f, x, y in picks]


def delivery(gt, crops, min_px, extra_views=()):
    """Delivery coverage and wasted views of one arm on one scene.

    `crops` are the arm's views in the order sent. An object is delivered when
    some view (the crops, or `extra_views` such as the overview) shows its code
    whole and at least min_px on its shorter side (vlm_video.delivered). A crop
    is wasted when it delivers no object that an earlier crop or extra view had
    not already delivered."""
    objects = gt["objects"]
    done = {o["id"] for o in objects if vlm_video.delivered(list(extra_views), o, min_px)}
    wasted = 0
    for view in crops:
        new = {o["id"] for o in objects if o["id"] not in done and vlm_video.delivered([view], o, min_px)}
        wasted += not new
        done |= new
    return {"coverage": len(done) / len(objects), "delivered": len(done), "crops": len(crops), "wasted": wasted,
            "delivered_ids": sorted(done)}


def mock_accuracy(gt, delivered_ids, seed, mode):
    """The mock VLM's accuracy on one question per object, given which objects'
    codes were delivered (the mock reads a code iff it was; otherwise it picks a
    deterministic wrong option)."""
    backend, hits = MockVLM(), 0
    for q in vlm_video.make_questions(gt, seed, mode):
        payload = {"images": [], "question": "%s %s %s" % (mode, q["object"], q["answer"]),
                   "choices": q["choices"],
                   "oracle": {"target_visible": q["object"] in delivered_ids, "answer": q["answer"]}}
        letter = backend.answer(payload)
        hits += q["choices"][ord(letter) - 65] == q["answer"]
    return hits / len(gt["objects"])


def uniform_frame_views(gt, k, geo):
    """The frames-uniform arm's views and token spend, as vlm_video.build_arms
    budgets it: T frames downsampled so their tokens equal overview + K crops."""
    w, h, n = gt["width"], gt["height"], gt["frames"]
    patch = VISUAL_TOKEN_PATCH
    tok = lambda a, b: -(-a // patch) * -(-b // patch)  # noqa: E731
    overview = tok(round(w * geo["global_side"] / max(w, h)), round(h * geo["global_side"] / max(w, h)))
    budget = overview + k * tok(geo["crop_side"], geo["crop_side"])
    t = geo["frames_shown"]
    shown = sorted({round(i * (n - 1) / (t - 1)) for i in range(t)})
    r = min(1.0, patch * math.sqrt(budget / len(shown)) / math.sqrt(w * h))
    views = [{"frame": f, "source_box": (0, 0, w, h), "scale": r} for f in shown]
    spend = len(shown) * tok(max(1, round(w * r)), max(1, round(h * r)))
    return views, spend, overview


def tokens_of(crops_sent, overview, geo):
    patch = VISUAL_TOKEN_PATCH
    return overview + crops_sent * (-(-geo["crop_side"] // patch)) ** 2


# ----------------------------------------------------------------- scene build

def scene_args(n_objects, colours, seed, binary, config):
    geo = GEOMETRY
    return types.SimpleNamespace(
        frames=geo["frames"], objects=n_objects, width=geo["width"], height=geo["height"], radius=geo["radius"],
        speed=geo["speed"], tag_size=geo["tag_size"], late=n_objects // 3, occlude=False,
        colours=COLOUR_CONDITIONS[colours], binary=binary, config=config, proc_max_side=geo["proc_max_side"])


def fixation_colours(proc_dir, path, scale, n_frames):
    """Annotate each fixation of a native-coordinate scanpath with the colour under
    it in the processing copy (median of a 7x7 patch), or None on background (the
    patch is within BG_DIST of the frame's median colour)."""
    import numpy as np
    from PIL import Image
    frames = {}

    def load(f):
        if f not in frames:
            with Image.open(vlm_video.frame_path(proc_dir, f)) as im:
                frames[f] = np.asarray(im.convert("RGB"))
        return frames[f]

    out = []
    for e in path:
        img = load(e["frame"])
        x, y = int(round(e["x"] * scale)), int(round(e["y"] * scale))
        patch = img[max(0, y - 3):y + 4, max(0, x - 3):x + 4].reshape(-1, 3)
        rgb = np.median(patch, axis=0)
        bg = np.median(img.reshape(-1, 3), axis=0)
        out.append(dict(e, rgb=None if float(np.linalg.norm(rgb - bg)) < BG_DIST else [float(c) for c in rgb]))
    return out


def motion_blobs(proc_dir, scale, n_frames, min_area=12, threshold=40):
    """Frame-difference blobs per frame in native px: |f_t - f_{t-1}| > threshold,
    dilated 3 px to join an object's leading and trailing edges, labelled; (area, x, y)."""
    import numpy as np
    from PIL import Image
    from scipy import ndimage
    prev, blobs = None, {}
    for f in range(n_frames):
        with Image.open(vlm_video.frame_path(proc_dir, f)) as im:
            cur = np.asarray(im.convert("RGB")).astype(np.int16)
        if prev is not None:
            mask = ndimage.binary_dilation(np.abs(cur - prev).max(axis=2) > threshold, iterations=3)
            labels, n = ndimage.label(mask)
            found = []
            for i in range(1, n + 1):
                ys, xs = np.nonzero(labels == i)
                if len(ys) >= min_area:
                    found.append((int(len(ys)), float(xs.mean()) / scale, float(ys.mean()) / scale))
            blobs[f] = found
        prev = cur
    return blobs


def build_scene(job):
    """Generate one scene, run both stage-2 behaviors on its processing copy and
    cache everything the arms need (ground truth, annotated scanpaths, motion
    blobs). The native frames are deleted afterwards: scoring is geometric."""
    n_objects, colours, seed, root, binary, config = job
    scene_dir = os.path.join(root, "N%d_%s" % (n_objects, colours), "scene_%d" % seed)
    cache = os.path.join(scene_dir, "scene.json")
    if os.path.exists(cache):
        return cache
    args = scene_args(n_objects, colours, seed, binary, config)
    gt = vlm_video.make_scene(scene_dir, seed, args)
    proc_dir = os.path.join(scene_dir, "proc")
    scale = vlm_video.downscale(scene_dir, proc_dir, gt["frames"], args.proc_max_side)
    radius = GEOMETRY["match_radius"] / scale
    tracking = ("--motion-prediction", "--appearance-matching")
    paths, scores = {}, {}
    for arm, behavior in vlm_video.BEHAVIORS.items():
        path = vlm_video.attend(binary, proc_dir, config, behavior, os.path.join(scene_dir, "attend"), scale, tracking)
        scores[arm] = dict(dynamic_ior.score(gt, path, radius), **vlm_video.identity_stats(path, gt, radius))
        paths[arm] = fixation_colours(proc_dir, path, scale, gt["frames"])
    data = {"n_objects": n_objects, "colours": colours, "seed": seed, "gt": gt, "scanpaths": paths,
            "scanpath_scores": scores, "motion": {str(f): b for f, b in motion_blobs(proc_dir, scale, gt["frames"]).items()},
            "scale": scale, "match_radius_native": radius}
    for name in os.listdir(scene_dir):  # keep the cache, drop the frames
        if name.startswith("frame_") or name in ("proc", "attend"):
            full = os.path.join(scene_dir, name)
            shutil.rmtree(full) if os.path.isdir(full) else os.remove(full)
    with open(cache, "w") as fh:
        json.dump(data, fh)
    return cache


def build_block(root, seed0, seeds, n_list, colour_list, binary, config, jobs):
    todo = [(n, c, s, root, binary, config) for n in n_list for c in colour_list
            for s in range(seed0, seed0 + seeds)]
    if jobs <= 1:
        return [build_scene(t) for t in todo]
    with ProcessPoolExecutor(jobs) as pool:
        return list(pool.map(build_scene, todo))


def load_block(root, seed0, seeds, n_list, colour_list):
    out = {}
    for n in n_list:
        for c in colour_list:
            out[(n, c)] = [json.load(open(os.path.join(root, "N%d_%s" % (n, c), "scene_%d" % s, "scene.json")))
                           for s in range(seed0, seed0 + seeds)]
    return out


# ------------------------------------------------------------------ evaluation

def evaluate_scene(scene, k, params, pad=False, random_draws=8, arms=ARMS):
    """{arm: metrics} for one scene at budget k. The picking rules are the
    functions above; `params` freezes location-decay (loc_radius, loc_memory)
    and colour-keyed (colour_bin). Random draws are seeded by the scene."""
    gt, geo = scene["gt"], GEOMETRY
    n, w, h = gt["frames"], gt["width"], gt["height"]
    side, min_px = geo["crop_side"], geo["min_target_px"]
    sp, oi = scene["scanpaths"]["space-ior"], scene["scanpaths"]["object-ior"]
    radius = scene["match_radius_native"]
    motion = {int(f): [tuple(b) for b in blobs] for f, blobs in scene["motion"].items()}
    mode = "colour" if scene["colours"] == "distinct" else "presence"
    overview_view = {"frame": n // 2, "source_box": (0, 0, w, h),
                     "scale": geo["global_side"] / max(w, h)}
    rule_picks = {
        "motion-crops": motion_picks(motion, k, side / 2),
        "location-never": location_decay_picks(sp, k, side / 2, None),
        "location-decay": location_decay_picks(sp, k, params["loc_radius"], params["loc_memory"]),
        "colour-keyed": colour_picks(sp, k, params["colour_bin"]),
        "colour-keyed-oior": colour_picks(oi, k, params["colour_bin"]),
        "object-ior": vlm_video.object_picks(oi, k),
        "object-ior-gtid": vlm_video.identity_picks(oi, gt, k, radius),
        "space-ior-gtid": vlm_video.identity_picks(sp, gt, k, radius),
        "oracle": vlm_video.oracle_picks(gt, k),
    }
    result = {}
    for arm in arms:
        if arm == "frames-uniform":
            views, spend, _ = uniform_frame_views(gt, k, geo)
            d = delivery(gt, views, min_px)
            d["tokens"] = spend
            d["crops"] = len(views)  # frames, for the wasted count
            result[arm] = dict(d, qa=mock_accuracy(gt, d["delivered_ids"], scene["seed"], mode))
            continue
        overview = uniform_frame_views(gt, k, geo)[2]
        if arm == "random-crops":
            runs = []
            for draw in range(random_draws):
                rng = random.Random(scene["seed"] * 7919 + draw)
                picks = random_picks(n, w, h, k, rng)
                d = delivery(gt, geometry_views(gt, picks, side), min_px, [overview_view])
                runs.append(dict(d, qa=mock_accuracy(gt, d["delivered_ids"], scene["seed"], mode),
                                 tokens=tokens_of(len(picks), overview, geo)))
            result[arm] = {m: sum(r[m] for r in runs) / len(runs)
                           for m in ("coverage", "delivered", "crops", "wasted", "qa", "tokens")}
            continue
        picks = rule_picks[arm]
        if pad and len(picks) < k:
            picks = pad_picks(picks, k, n, w, h, random.Random(scene["seed"] * 104729 + k))
        d = delivery(gt, geometry_views(gt, picks, side), min_px, [overview_view])
        result[arm] = dict(d, qa=mock_accuracy(gt, d["delivered_ids"], scene["seed"], mode),
                           tokens=tokens_of(len(picks), overview, geo))
    return result


def mean(values):
    return sum(values) / len(values) if values else 0.0


def cell_table(scenes, k, params, pad=False):
    """Per-arm lists (one value per scene) of coverage / wasted / qa / tokens / crops."""
    per_scene = [evaluate_scene(s, k, params, pad) for s in scenes]
    table = {}
    for arm in ARMS:
        table[arm] = {m: [r[arm][m] for r in per_scene] for m in ("coverage", "wasted", "qa", "tokens", "crops")}
    return table


# --------------------------------------------------------------------- sweeps

def sweep(dev, ks, radii, memories, bins):
    """Grid over location-decay (radius x memory) on every dev cell and K, and
    colour-keyed's bin width on distinct-colour dev cells; returns the tables and
    the frozen best (highest mean coverage; ties -> the first listed)."""
    loc = {}
    for r in radii:
        for m in memories:
            params = dict(DEFAULT_PARAMS, loc_radius=r, loc_memory=m)
            vals = [mean(cell_table(sc, k, params)["location-decay"]["coverage"])
                    for (n, c), sc in dev.items() for k in ks]
            loc[(r, m)] = mean(vals)
    col = {}
    for b in bins:
        params = dict(DEFAULT_PARAMS, colour_bin=b)
        vals = [mean(cell_table(sc, k, params)["colour-keyed"]["coverage"])
                for (n, c), sc in dev.items() if c == "distinct" for k in ks]
        col[b] = mean(vals)
    best_loc = max(loc, key=lambda key: loc[key])
    best_col = max(col, key=lambda key: col[key])
    return loc, col, {"loc_radius": best_loc[0], "loc_memory": best_loc[1], "colour_bin": best_col}


# ---------------------------------------------------------------------- report

CONTRASTS = [("object-ior", b) for b in ("frames-uniform", "random-crops", "motion-crops", "location-never",
                                         "location-decay", "colour-keyed", "colour-keyed-oior", "object-ior-gtid",
                                         "oracle")]


def summarize(blocks, ks, params, n_list, colour_list):
    """Per cell (N, colour, K): per-arm means with bootstrap CIs, paired contrasts
    of object-ior vs every other arm on coverage, and the padded-budget coverage."""
    cells = {}
    for n in n_list:
        for c in colour_list:
            scenes = blocks[(n, c)]
            for k in ks:
                table, padded = cell_table(scenes, k, params), cell_table(scenes, k, params, pad=True)
                arms = {}
                for arm in ARMS:
                    cov = table[arm]["coverage"]
                    lo, hi = bootstrap_ci(cov)
                    arms[arm] = {"coverage": mean(cov), "coverage_ci": [lo, hi],
                                 "wasted": mean(table[arm]["wasted"]), "crops": mean(table[arm]["crops"]),
                                 "qa": mean(table[arm]["qa"]), "tokens": mean(table[arm]["tokens"]),
                                 "coverage_padded": mean(padded[arm]["coverage"]),
                                 "wasted_padded": mean(padded[arm]["wasted"]),
                                 "tokens_padded": mean(padded[arm]["tokens"])}
                contrasts = {}
                for a, b in CONTRASTS:
                    m, lo, hi = paired_bootstrap(table[a]["coverage"], table[b]["coverage"])
                    mp, lop, hip = paired_bootstrap(padded[a]["coverage"], padded[b]["coverage"])
                    contrasts["%s - %s" % (a, b)] = {"diff": m, "ci": [lo, hi], "diff_padded": mp,
                                                     "ci_padded": [lop, hip]}
                ident = {arm: {m: mean([s["scanpath_scores"][arm][m] for s in scenes])
                               for m in ("labels_per_object", "off_object", "coverage")}
                         for arm in ("space-ior", "object-ior")}
                cells["N%d/%s/K%d" % (n, c, k)] = {"n": n, "colours": c, "k": k, "scenes": len(scenes),
                                                   "arms": arms, "contrasts": contrasts, "scanpath": ident}
    return cells


def gap_growth(blocks, params, colour, k, arm_b):
    """object-ior - arm_b on coverage at fixed K: the gap at N = 12 minus at N = 6
    (independent scene sets, so the CI resamples each gap separately)."""
    gaps = {}
    for n in (6, 12):
        t = cell_table(blocks[(n, colour)], k, params)
        gaps[n] = [a - b for a, b in zip(t["object-ior"]["coverage"], t[arm_b]["coverage"])]
    rng, diffs = random.Random(0), []
    for _ in range(4000):
        diffs.append(mean([rng.choice(gaps[12]) for _ in gaps[12]]) - mean([rng.choice(gaps[6]) for _ in gaps[6]]))
    diffs.sort()
    return {"gap6": mean(gaps[6]), "gap12": mean(gaps[12]), "growth": mean(gaps[12]) - mean(gaps[6]),
            "ci": [diffs[100], diffs[3899]]}


def format_cells(cells):
    lines = []
    for key, cell in cells.items():
        lines.append("== %s (%d scenes; oracle ceiling %.2f)" % (key, cell["scenes"], min(1, cell["k"] / cell["n"])))
        lines.append("%-18s %8s %16s %7s %6s %7s %6s %9s" % (
            "arm", "coverage", "95% CI", "wasted", "crops", "mockQA", "tokens", "cov+pad"))
        for arm in ARMS:
            a = cell["arms"][arm]
            lines.append("%-18s %8.3f  [%5.3f,%5.3f] %7.2f %6.2f %7.3f %6.0f %9.3f" % (
                arm, a["coverage"], a["coverage_ci"][0], a["coverage_ci"][1], a["wasted"], a["crops"], a["qa"],
                a["tokens"], a["coverage_padded"]))
        for name, c in cell["contrasts"].items():
            if name.split(" - ")[1] in ("frames-uniform", "random-crops", "location-never", "location-decay",
                                        "colour-keyed", "object-ior-gtid"):
                lines.append("   %-36s %+.3f [%+.3f,%+.3f]" % (name, c["diff"], c["ci"][0], c["ci"][1]))
    return "\n".join(lines)


def plot(cells, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    arms = ["frames-uniform", "random-crops", "location-never", "location-decay", "colour-keyed", "object-ior",
            "object-ior-gtid", "oracle"]
    colours = ["distinct", "same"]
    ns = sorted({c["n"] for c in cells.values()})
    fig, axes = plt.subplots(len(colours), len(ns), figsize=(5.2 * len(ns), 3.6 * len(colours)), sharey=True)
    for i, col in enumerate(colours):
        for j, n in enumerate(ns):
            ax = axes[i][j]
            ks = sorted({c["k"] for c in cells.values() if c["n"] == n and c["colours"] == col})
            for arm in arms:
                ys = [cells["N%d/%s/K%d" % (n, col, k)]["arms"][arm]["coverage"] for k in ks]
                ax.plot(ks, ys, marker="o", label=arm, linestyle="--" if arm in ("oracle", "object-ior-gtid") else "-")
            ax.set_title("N=%d, %s colours" % (n, col))
            ax.set_xlabel("K crops")
            ax.set_ylabel("delivery coverage")
            ax.set_xticks(ks)
    axes[0][0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


# ------------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", nargs="?", default="all", choices=("all", "dev", "sweep", "fresh", "report"),
                    help="dev: build the development block; sweep: tune + freeze; fresh: build the fresh block; "
                         "report: score the fresh block with the frozen params; all: every stage (default)")
    ap.add_argument("--binary", default="build/attention")
    ap.add_argument("--config", default="configs/attend_proto.yaml")
    ap.add_argument("--out", default="results/h7_baselines")
    ap.add_argument("--dev-seeds", type=int, default=10, help="development scenes per cell (seeds 0..)")
    ap.add_argument("--fresh-seed0", type=int, default=9000)
    ap.add_argument("--fresh-seeds", type=int, default=30, help="fresh scenes per cell (spent once)")
    ap.add_argument("--objects", default="6,12")
    ap.add_argument("--budgets", default="4,6,8", help="K values (crops per video)")
    ap.add_argument("--summary", default="summary.json", help="report file name inside --out (a non-default "
                    "name, e.g. for a post-hoc --budgets run, skips the figure)")
    ap.add_argument("--colour-conditions", default="distinct,two,same")
    ap.add_argument("--jobs", type=int, default=5, help="parallel scene builds (keep <= 6)")
    ap.add_argument("--check", action="store_true",
                    help="CI smoke: one tiny scene per colour condition; non-zero exit unless the oracle delivers "
                         "everything, frames-uniform nothing, and same-colour collapses colour-keyed")
    seed_registry.add_argument(ap)
    args = ap.parse_args()
    if not os.path.exists(args.binary):
        sys.exit("binary not found: %s (build first: cmake --build build)" % args.binary)
    n_list = [int(x) for x in args.objects.split(",")]
    ks = [int(x) for x in args.budgets.split(",")]
    conds = args.colour_conditions.split(",")
    unknown = set(conds) - set(COLOUR_CONDITIONS)
    if unknown:
        sys.exit("unknown colour condition(s): %s" % ", ".join(sorted(unknown)))
    # The stages are separate invocations into one directory, each reading what
    # the one before wrote: the history is continued, and a binary that changed
    # between two stages is recorded in it.
    if args.check:
        tuning, fresh = [(0, 1)], []
    else:
        tuning = [(0, args.dev_seeds)] if args.stage in ("all", "dev", "sweep") else []
        fresh = [(args.fresh_seed0, args.fresh_seeds)] if args.stage in ("all", "fresh", "report") else []
    record = seed_registry.guard(provenance(args), fresh, args.confirmatory, development=tuning)
    record = guard_resume(args.out, record, resume=True, allow_mixed=True)[-1]

    if args.check:
        GEOMETRY["frames"] = 16
        root = os.path.join(args.out, "check")
        build_block(root, 0, 1, [6], ["distinct", "same"], args.binary, args.config, 1)
        block = load_block(root, 0, 1, [6], ["distinct", "same"])
        for key, scenes in block.items():
            t = cell_table(scenes, 6, DEFAULT_PARAMS)
            print(key, {a: round(mean(t[a]["coverage"]), 2) for a in ("frames-uniform", "colour-keyed", "object-ior", "oracle")})
            if mean(t["oracle"]["coverage"]) != 1.0:
                sys.exit("check failed: oracle coverage below 1 in %s" % (key,))
            if mean(t["frames-uniform"]["coverage"]) != 0.0:
                sys.exit("check failed: frames-uniform delivered a code in %s" % (key,))
        if mean(cell_table(block[(6, "same")], 6, DEFAULT_PARAMS)["colour-keyed"]["coverage"]) > 0.5:
            sys.exit("check failed: colour-keyed did not collapse on same-colour scenes")
        print("check ok")
        return

    dev_root, fresh_root = os.path.join(args.out, "dev"), os.path.join(args.out, "fresh")
    frozen_path = os.path.join(args.out, "frozen.json")
    if args.stage in ("all", "dev", "sweep"):
        build_block(dev_root, 0, args.dev_seeds, n_list, conds, args.binary, args.config, args.jobs)
    if args.stage in ("all", "sweep"):
        dev = load_block(dev_root, 0, args.dev_seeds, n_list, conds)
        loc, col, frozen = sweep(dev, ks, (48, 96, 144, 192), (2, 4, 8, 16, 32, None), (16, 24, 32, 48, 64, 96))
        print("location-decay dev coverage (mean over cells and K):")
        for (r, m), v in loc.items():
            print("  radius %3d memory %-5s %.3f" % (r, m, v))
        print("colour-keyed dev coverage (distinct cells), bin width:", {b: round(v, 3) for b, v in col.items()})
        print("frozen:", frozen)
        os.makedirs(args.out, exist_ok=True)
        with open(frozen_path, "w") as fh:
            json.dump({"frozen": frozen, "provenance": record,
                       "location_decay_grid": {"%d/%s" % key: v for key, v in loc.items()},
                       "colour_bin_grid": {str(b): v for b, v in col.items()}}, fh, indent=2)
    if args.stage in ("all", "fresh"):
        build_block(fresh_root, args.fresh_seed0, args.fresh_seeds, n_list, conds, args.binary, args.config,
                    args.jobs)
    if args.stage in ("all", "report"):
        with open(frozen_path) as fh:
            params = json.load(fh)["frozen"]
        params = dict(DEFAULT_PARAMS, **params)
        blocks = load_block(fresh_root, args.fresh_seed0, args.fresh_seeds, n_list, conds)
        cells = summarize(blocks, ks, params, n_list, conds)
        print(format_cells(cells))
        growth = {}
        if {6, 12} <= set(n_list):
            for c in conds:
                for k in ks:
                    for b in ("location-decay", "location-never", "colour-keyed"):
                        growth["%s/K%d/%s" % (c, k, b)] = gap_growth(blocks, params, c, k, b)
        with open(os.path.join(args.out, args.summary), "w") as fh:
            json.dump({"frozen": params, "provenance": record, "geometry": GEOMETRY, "fresh_seed0": args.fresh_seed0,
                       "fresh_seeds": args.fresh_seeds, "cells": cells, "gap_growth": growth}, fh, indent=2)
        if args.summary == "summary.json":
            os.makedirs(os.path.join(ROOT, "docs", "images"), exist_ok=True)
            plot(cells, os.path.join(ROOT, "docs", "images", "h7_baselines.png"))
        print("summary: %s" % os.path.join(args.out, args.summary))


if __name__ == "__main__":
    main()
