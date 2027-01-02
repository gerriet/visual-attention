#!/usr/bin/env python3
"""Robustness probe of H1 (object-based IOR beats space-based IOR): three audit
objections, tested on the existing dynamic-IOR harness. Exploratory, not
confirmatory. Design, predictions and results: docs/H1_ROBUSTNESS.md.

  O1  best-vs-best      sweep the spatial tag radius (and decay / strength; the
                        object arm's decay / strength / inhibition cap) per cell,
                        pick each cell's best setting on development seeds, report
                        it on a fresh block of scenes;
  O2  onset latency     scenes with late arrivals; frames from an object's first
                        visible frame to the first fixation on it, only for
                        objects that arrive after frame 0; plus the theoretical
                        floor of the existing mean-latency metric;
  O3  reference bounds  oracle policies on ground truth (NOT model arms): a
                        round-robin oracle, a novelty-first oracle (the exact
                        optimum for latency) and a random-object floor; every arm
                        is also expressed as a fraction of the floor-to-oracle gap.

One first-stage pass per scene and config scores many inhibition settings:
`attention --shadow` runs extra IOR behaviors on the same object files
(verified identical to separate runs). Two passes per scene: the study's profile
and the same with persistent identity ("+id").

Subcommands:
  run      generate scenes, run the arms, store per-scene scores   (--phase dev|fresh)
  report   read both blocks, select on dev, report on fresh        (summary.json, tables.md)
  all      run dev, run fresh, report
"""

import argparse
import concurrent.futures as cf
import itertools
import json
import math
import os
import random
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dynamic_ior as dio  # noqa: E402
import seed_registry  # noqa: E402
from run_provenance import guard_resume, provenance  # noqa: E402
from study_common import bootstrap_ci, paired_bootstrap  # noqa: E402

REPO = dio.REPO

RADII = [12, 18, 20, 30, 45, 60, 90, 130]
DEFAULT_RADIUS, DEFAULT_DECAY, DEFAULT_STRENGTH, DEFAULT_CAP = 60.0, 0.8, 1.0, 1.0
DECAYS = [0.6, 0.8, 0.9, 0.95]
STRENGTHS = [0.5, 1.0, 2.0]
CAPS = [1.0, 4.0]  # object arm only: 1.0 is the published behavior
METRICS = ("mean_latency", "staleness", "onset_latency", "revisit_waste", "perseveration", "coverage")
HEADLINE = ("mean_latency", "staleness", "onset_latency")
DEV_SEED0, DEV_SEEDS = 0, 10
FRESH_SEED0, FRESH_SEEDS = 7000, 30
N_RANDOM_DRAWS = 20

# Cells. `radius` is the hand-set tag radius of the study (None = default 60);
# cells that are not one of the study's regimes carry None.
CELLS = {}
for _name, _r in dio.REGIMES.items():
    CELLS[_name] = {"scene": _r["scene"], "study_radius": _r["ior_radius"], "speed": float(
        _r["scene"][_r["scene"].index("--speed") + 1]), "group": "regime"}
for _v in (3, 6, 12, 20, 30, 40):
    CELLS["speed-%d" % _v] = {"scene": ["--objects", "4", "--frames", "40", "--speed", str(_v)],
                              "study_radius": None, "speed": float(_v), "group": "ladder"}
for _n in (6, 10):
    for _v in (6, 20, 40):
        CELLS["late-n%d-s%d" % (_n, _v)] = {
            "scene": ["--objects", str(_n), "--frames", "120", "--speed", str(_v), "--late", str(_n - 2)],
            "study_radius": None, "speed": float(_v), "group": "onset"}


# ----------------------------------------------------------------------------
# metrics beyond dynamic_ior.score
# ----------------------------------------------------------------------------

def first_attended_frames(gt, scanpath, match_radius):
    """{object id: first frame a fixation landed on it} — the same attribution
    rule as dio.score (nearest visible centroid within match_radius)."""
    first = {}
    for entry in sorted(scanpath, key=lambda e: e["frame"]):
        oid = dio.attended_object(gt, entry["frame"], entry["x"], entry["y"], match_radius)
        if oid is not None:
            first.setdefault(oid, entry["frame"])
    return first


def onset_latency(gt, scanpath, match_radius):
    """(mean onset latency, share censored) over the objects that first appear
    after frame 0; (None, None) when there are none.

    Onset latency = frames from the object's first visible frame to the first
    fixation on it. A never-attended object is censored at the end of the clip
    (counted as frames - first_visible, a lower bound on its true latency)."""
    first = first_attended_frames(gt, scanpath, match_radius)
    values, censored = [], 0
    for obj in gt["objects"]:
        fv = dio.first_visible_frame(obj)
        if fv <= 0:
            continue
        if obj["id"] in first:
            values.append(max(0, first[obj["id"]] - fv))
        else:
            values.append(gt["frames"] - fv)
            censored += 1
    if not values:
        return None, None
    return sum(values) / len(values), censored / len(values)


def full_score(gt, scanpath, match_radius):
    m = dio.score(gt, scanpath, match_radius)
    m["onset_latency"], m["onset_censored"] = onset_latency(gt, scanpath, match_radius)
    return m


def closed_form_latency_floor(n_objects):
    """Floor of the existing mean-latency metric when every object is visible
    from frame 0 and attention makes one fixation per frame: the k-th object to
    be fixated is first seen at frame k, so the mean is (0+1+...+(N-1))/N."""
    return (n_objects - 1) / 2.0


# ----------------------------------------------------------------------------
# oracle / floor policies on ground truth (not model arms)
# ----------------------------------------------------------------------------

def oracle_scanpath(gt, policy, rng=None):
    """A scanpath with one fixation per frame on a visible ground-truth object,
    at its centroid. Policies:
      round-robin    visible objects in fixed cyclic id order (the optimum of mean
                     staleness for exchangeable objects)
      novelty-first  an unattended visible object (earliest arrival first) if any,
                     else the visible object attended longest ago — the exact
                     optimum of mean latency and of onset latency, and a good
                     staleness policy
      random-object  a uniformly random visible object (the floor)"""
    if policy not in ("round-robin", "novelty-first", "random-object"):
        raise ValueError("unknown oracle policy %r" % policy)
    rng = rng or random.Random(0)
    appeared = {o["id"]: dio.first_visible_frame(o) for o in gt["objects"]}
    last = {}
    prev = None
    scan = []
    for f in range(gt["frames"]):
        vis = dio.visible_objects(gt, f)
        if not vis:
            continue
        ids = sorted(i for i, _, _ in vis)
        if policy == "random-object":
            pick = rng.choice(ids)
        elif policy == "round-robin":
            later = [i for i in ids if prev is None or i > prev]
            pick = later[0] if later else ids[0]
        else:
            unseen = [i for i in ids if i not in last]
            if unseen:
                pick = min(unseen, key=lambda i: (appeared[i], i))
            else:
                pick = min(ids, key=lambda i: (last[i], i))
        last[pick] = f
        prev = pick
        x, y = next((x, y) for i, x, y in vis if i == pick)
        scan.append({"frame": f, "x": x, "y": y, "label": pick})
    return scan


def oracle_scores(gt, match_radius, seed):
    """{policy: metric dict}; random-object is the mean over N_RANDOM_DRAWS draws."""
    out = {}
    for policy in ("round-robin", "novelty-first"):
        out[policy] = full_score(gt, oracle_scanpath(gt, policy), match_radius)
    draws = [full_score(gt, oracle_scanpath(gt, "random-object", random.Random(seed * 1000 + k)), match_radius)
             for k in range(N_RANDOM_DRAWS)]
    mean = {}
    for key in draws[0]:
        vals = [d[key] for d in draws if d[key] is not None]
        mean[key] = sum(vals) / len(vals) if vals else None
    out["random-object"] = mean
    return out


def gap_fraction(value, floor, oracle):
    """Where `value` lies between the floor (0.0) and the oracle (1.0); lower-is-
    better metrics. Values beyond the oracle exceed 1, worse than the floor go
    below 0. None when the gap is not positive."""
    gap = floor - oracle
    if gap <= 1e-9:
        return None
    return (floor - value) / gap


# ----------------------------------------------------------------------------
# arms
# ----------------------------------------------------------------------------

def key_for(family, variant, radius=None, decay=DEFAULT_DECAY, strength=DEFAULT_STRENGTH, cap=DEFAULT_CAP):
    """Stable arm key, e.g. `spatial-ior[r=20,d=0.8,s=1]`, `object-ior+id[d=0.9,s=1,c=1]`."""
    name = family + ("+id" if variant == "id" else "")
    if family.startswith("spatial"):
        return "%s[r=%g,d=%g,s=%g]" % (name, radius, decay, strength)
    if family == "object-ior":
        return "%s[d=%g,s=%g,c=%g]" % (name, decay, strength, cap)
    return name


def arm_table():
    """{pass: [(key, behavior, shadow option string)]}; `plain` = the study's
    profile, `id` = + persistent identity."""
    plain, ident = [("greedy", "greedy", "")], []
    for d, s, c in itertools.product(DECAYS, STRENGTHS, CAPS):
        for variant, bucket in (("plain", plain), ("id", ident)):
            bucket.append((key_for("object-ior", variant, decay=d, strength=s, cap=c), "object-ior",
                           ",decay=%g,strength=%g,cap=%g" % (d, s, c)))
    for family in ("spatial-ior", "spatial-ior-mc"):
        for r, d, s in itertools.product(RADII, DECAYS, STRENGTHS):
            plain.append((key_for(family, "plain", r, d, s), family, ",radius=%g,decay=%g,strength=%g" % (r, d, s)))
        for r in RADII:  # same first stage as the +id object arm; default decay / strength
            ident.append((key_for(family, "id", r), family, ",radius=%g,decay=%g,strength=%g"
                          % (r, DEFAULT_DECAY, DEFAULT_STRENGTH)))
    return {"plain": plain, "id": ident}


def run_pass(binary, scene_dir, config, arms, out_dir):
    """One first-stage pass with every arm as a shadow behavior; {key: scanpath}."""
    os.makedirs(out_dir, exist_ok=True)
    shadow_dir = os.path.join(out_dir, "shadow")
    cmd = [binary, "--attend", scene_dir, "--behavior", "greedy", "--config", config, "--no-save-frames",
           "--output", os.path.join(out_dir, "frames"), "--shadow-dir", shadow_dir]
    for i, (_, behavior, opts) in enumerate(arms):
        cmd += ["--shadow", "a%d=%s%s" % (i, behavior, opts)]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return {key: dio.load_json(os.path.join(shadow_dir, "a%d.json" % i))["scanpath"]
            for i, (key, _, _) in enumerate(arms)}


def run_scene(task):
    """Generate one scene of one cell, run both passes, score everything, write
    <out>/<cell>/seed_<n>.json. Returns the path."""
    binary, config, id_config, out, cell, seed, match_radius = task
    path = os.path.join(out, "scores", cell, "seed_%d.json" % seed)
    if os.path.exists(path):
        try:
            dio.load_json(path)
            return path
        except ValueError:
            pass
    scene = os.path.join(out, "scenes", cell, "scene_%d" % seed)
    subprocess.run([sys.executable, os.path.join(REPO, "tools", "make_dynamic_scene.py"), "--out", scene,
                    "--seed", str(seed)] + CELLS[cell]["scene"], check=True, stdout=subprocess.DEVNULL)
    gt = dio.load_json(os.path.join(scene, "gt.json"))
    table = arm_table()
    scores = {}
    for name, cfg in (("plain", config), ("id", id_config)):
        paths = run_pass(binary, scene, cfg, table[name], os.path.join(scene, "pass_" + name))
        for key, scan in paths.items():
            scores[key] = full_score(gt, scan, match_radius)
    result = {"cell": cell, "seed": seed, "n_objects": len(gt["objects"]),
              "n_late": sum(1 for o in gt["objects"] if dio.first_visible_frame(o) > 0),
              "frames": gt["frames"], "scores": scores, "oracles": oracle_scores(gt, match_radius, seed),
              "latency_floor_closed_form": closed_form_latency_floor(len(gt["objects"]))}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(result, fh)
    os.replace(tmp, path)
    # frames and shadow scanpaths are bulky and regenerable from the seed
    subprocess.run(["rm", "-rf", scene])
    return path


def run_block(args, cells, seed0, seeds):
    # shared machine: few threads, passive waiting (results do not depend on it)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OMP_WAIT_POLICY", "passive")
    id_config = dio.identity_config(args.config)
    try:
        tasks = [(args.binary, os.path.abspath(args.config), id_config, args.out, c, s, args.match_radius)
                 for c in cells for s in range(seed0, seed0 + seeds)]
        done = 0
        with cf.ProcessPoolExecutor(max_workers=args.jobs) as pool:
            for _ in pool.map(run_scene, tasks):
                done += 1
                if done % 20 == 0 or done == len(tasks):
                    print("  %d/%d scenes" % (done, len(tasks)), flush=True)
    finally:
        os.unlink(id_config)


# ----------------------------------------------------------------------------
# analysis
# ----------------------------------------------------------------------------

def load_block(out, cell, seed0, seeds):
    rows = []
    for s in range(seed0, seed0 + seeds):
        rows.append(dio.load_json(os.path.join(out, "scores", cell, "seed_%d.json" % s)))
    return rows


def column(rows, key, metric):
    return [r["scores"][key][metric] for r in rows]


def oracle_column(rows, policy, metric):
    return [r["oracles"][policy][metric] for r in rows]


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def paired(a, b):
    """paired_bootstrap over scenes where both values exist."""
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    if not pairs:
        return None
    return list(paired_bootstrap([p[0] for p in pairs], [p[1] for p in pairs]))


def best_setting(dev_rows, keys, metric):
    """The key of `keys` with the lowest dev mean of `metric` (ties: first listed)."""
    scored = [(mean(column(dev_rows, k, metric)), i, k) for i, k in enumerate(keys)]
    scored = [t for t in scored if t[0] is not None]
    return min(scored)[2] if scored else None


def radius_keys(family, variant):
    return [key_for(family, variant, r) for r in RADII]


def grid_keys(family):
    return [key_for(family, "plain", r, d, s) for r in RADII for d in DECAYS for s in STRENGTHS]


def object_grid_keys(variant):
    return [key_for("object-ior", variant, decay=d, strength=s, cap=c)
            for d in DECAYS for s in STRENGTHS for c in CAPS]


def cell_report(out, cell, dev_block, fresh_block):
    dev = load_block(out, cell, *dev_block)
    fresh = load_block(out, cell, *fresh_block)
    info = CELLS[cell]
    n_obj, n_late = fresh[0]["n_objects"], fresh[0]["n_late"]
    study_r = info["study_radius"] if info["study_radius"] is not None else DEFAULT_RADIUS
    metrics = [m for m in HEADLINE if m != "onset_latency" or n_late]
    rep = {"cell": cell, "group": info["group"], "speed": info["speed"], "study_radius": study_r,
           "n_objects": n_obj, "n_late": n_late, "frames": fresh[0]["frames"], "n_fresh": len(fresh),
           "n_dev": len(dev)}

    # reference rows on the fresh block
    ref = {}
    for policy in ("round-robin", "novelty-first", "random-object"):
        ref[policy] = {m: mean(oracle_column(fresh, policy, m)) for m in METRICS}
    rep["references"] = ref
    rep["latency_floor_closed_form"] = fresh[0]["latency_floor_closed_form"]

    # full radius x arm table (fresh), default decay/strength
    table = {}
    for family in ("spatial-ior", "spatial-ior-mc"):
        for variant in ("plain", "id"):
            for k in radius_keys(family, variant):
                table[k] = {m: mean(column(fresh, k, m)) for m in METRICS}
    for k in (key_for("object-ior", "plain"), key_for("object-ior", "id"), "greedy"):
        table[k] = {m: mean(column(fresh, k, m)) for m in METRICS}
    rep["fresh_table"] = table
    rep["dev_table"] = {k: {m: mean(column(dev, k, m)) for m in METRICS} for k in table}

    def frac(arm_means, metric):
        floor = ref["random-object"][metric]
        oracle = ref["novelty-first" if metric in ("mean_latency", "onset_latency") else "round-robin"][metric]
        return gap_fraction(arm_means[metric], floor, oracle) if arm_means[metric] is not None and floor is not None \
            and oracle is not None else None
    rep["gap_fraction"] = {k: {m: frac(v, m) for m in HEADLINE} for k, v in table.items()}
    rep["gap_fraction_references"] = {p: {m: frac(v, m) for m in HEADLINE} for p, v in ref.items()}

    # best-vs-best contrasts. Spatial setting chosen on dev for the metric in question.
    objects = {"object-ior": key_for("object-ior", "plain"), "object-ior+id": key_for("object-ior", "id")}
    contrasts = []
    for metric in metrics:
        for family in ("spatial-ior", "spatial-ior-mc"):
            for variant in ("plain", "id"):
                keys = radius_keys(family, variant)
                chosen = best_setting(dev, keys, metric)
                study_key = key_for(family, variant, study_r)
                for oname, okey in objects.items():
                    if variant == "plain" and oname == "object-ior+id" or variant == "id" and oname == "object-ior":
                        continue  # compare like with like: same first-stage profile
                    for label, skey in (("best-radius", chosen), ("study-radius", study_key)):
                        a, b = column(fresh, skey, metric), column(fresh, okey, metric)
                        contrasts.append({
                            "metric": metric, "spatial": skey, "spatial_family": family + ("+id" if variant == "id"
                                                                                           else ""),
                            "selection": label, "object": oname,
                            "spatial_minus_object": paired(a, b), "spatial_mean": mean(a), "object_mean": mean(b)})
    rep["contrasts_radius_only"] = contrasts

    # full-grid best-vs-best: radius x decay x strength (spatial) vs decay x strength x cap (object), dev-selected
    full = []
    for metric in metrics:
        obj_best = {v: best_setting(dev, object_grid_keys(v), metric) for v in ("plain", "id")}
        for family in ("spatial-ior", "spatial-ior-mc"):
            sk = best_setting(dev, grid_keys(family), metric)
            for oname, variant in (("object-ior", "plain"), ("object-ior+id", "id")):
                ok = obj_best[variant]
                a, b = column(fresh, sk, metric), column(fresh, ok, metric)
                full.append({"metric": metric, "spatial": sk, "object": ok, "object_arm": oname,
                             "spatial_minus_object": paired(a, b), "spatial_mean": mean(a), "object_mean": mean(b)})
    rep["contrasts_full_grid"] = full
    # object arm's own parameter sensitivity on fresh (default vs dev-best)
    sens = []
    for metric in metrics:
        for variant in ("plain", "id"):
            best = best_setting(dev, object_grid_keys(variant), metric)
            default = key_for("object-ior", variant)
            sens.append({"metric": metric, "variant": variant, "dev_best": best,
                         "best_minus_default": paired(column(fresh, best, metric), column(fresh, default, metric))})
    rep["object_parameter_sensitivity"] = sens
    return rep


def trend_report(cells_rep):
    """Does the object advantage grow with speed? Ladder cells, best-radius plain
    spatial-ior vs object-ior (and mc), on latency and staleness, paired by seed."""
    ladder = sorted((r for r in cells_rep.values() if r["group"] == "ladder"), key=lambda r: r["speed"])
    out = {}
    for metric in ("mean_latency", "staleness"):
        for family in ("spatial-ior", "spatial-ior-mc"):
            pts = []
            for r in ladder:
                c = next((c for c in r["contrasts_radius_only"]
                          if c["metric"] == metric and c["spatial_family"] == family and c["selection"] == "best-radius"
                          and c["object"] == "object-ior"), None)
                if c:
                    pts.append((r["speed"], c["spatial_minus_object"]))
            out["%s|%s" % (metric, family)] = [{"speed": s, "advantage": v} for s, v in pts]
    return out


def report(args, record=None):
    cells = [c for c in args.cells if os.path.isdir(os.path.join(args.out, "scores", c))]
    dev_block, fresh_block = (args.dev_seed0, args.dev_seeds), (args.fresh_seed0, args.fresh_seeds)
    cells_rep = {c: cell_report(args.out, c, dev_block, fresh_block) for c in cells}
    summary = {"experiment": "h1-robustness", "status": "exploratory (not confirmatory)",
               "dev_seeds": list(range(dev_block[0], dev_block[0] + dev_block[1])),
               "fresh_seeds": [fresh_block[0], fresh_block[0] + fresh_block[1] - 1],
               "radii": RADII, "decays": DECAYS, "strengths": STRENGTHS, "caps": CAPS,
               "config": os.path.abspath(args.config), "cells": cells_rep, "trend": trend_report(cells_rep)}
    summary["verdict_inputs"] = verdict_inputs(cells_rep)
    summary["provenance"] = record
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    with open(os.path.join(args.out, "tables.md"), "w") as fh:
        fh.write(render_markdown(summary))
    print(render_markdown(summary))
    print("\nsummary: %s" % os.path.join(args.out, "summary.json"))


def verdict_inputs(cells_rep):
    """The pre-registered decision rules of docs/H1_ROBUSTNESS.md, evaluated."""
    def pick(rep, metric, family, selection, obj):
        return next((c for c in rep["contrasts_radius_only"] if c["metric"] == metric and c["spatial_family"] == family
                     and c["selection"] == selection and c["object"] == obj), None)

    def status(est, thresh):  # advantage (spatial - object) vs a threshold
        mid, lo, hi = est
        return "holds" if mid < thresh else ("refuted" if lo >= thresh else "inconclusive")

    out = {"A1": {}, "A2": {}, "A3": {}}
    for cell, rep in cells_rep.items():
        if rep["group"] in ("regime", "ladder"):
            for family in ("spatial-ior", "spatial-ior-mc"):
                for obj, fam in (("object-ior", family), ("object-ior+id", family + "+id")):
                    c = pick(rep, "mean_latency", fam, "best-radius", obj)
                    if c:
                        out["A1"]["%s|%s vs %s" % (cell, fam, obj)] = {"advantage": c["spatial_minus_object"],
                                                                        "status": status(c["spatial_minus_object"], 0.5)}
            for fam, obj in (("spatial-ior-mc", "object-ior"), ("spatial-ior-mc+id", "object-ior+id")):
                parts = {}
                for metric in ("mean_latency", "staleness"):
                    c = pick(rep, metric, fam, "best-radius", obj)
                    est = c["spatial_minus_object"]
                    parts[metric] = {"diff": est, "within_half_frame": est[1] > -0.5 and est[2] < 0.5,
                                     "object_clearly_better": est[1] >= 0.5, "spatial_clearly_better": est[2] <= -0.5}
                out["A2"]["%s|%s vs %s" % (cell, fam, obj)] = parts
        if rep["group"] == "onset":
            for fam, obj in (("spatial-ior", "object-ior"), ("spatial-ior-mc", "object-ior"),
                             ("spatial-ior+id", "object-ior+id"), ("spatial-ior-mc+id", "object-ior+id")):
                c = pick(rep, "onset_latency", fam, "best-radius", obj)
                if not c:
                    continue
                radius = float(c["spatial"].split("r=")[1].split(",")[0])
                est = c["spatial_minus_object"]
                out["A3"]["%s|%s vs %s" % (cell, fam, obj)] = {
                    "advantage": est, "speed": rep["speed"], "best_radius": radius,
                    "speed_exceeds_radius": rep["speed"] > radius, "advantage_at_least_1_frame": est[1] >= 1.0,
                    "violates_A3": est[1] >= 1.0 and rep["speed"] <= radius}
    return out


def fmt(v, nd=2):
    return "-" if v is None else ("%.*f" % (nd, v))


def fmt_ci(est):
    return "-" if est is None else "%+.2f [%+.2f, %+.2f]" % tuple(est)


def render_markdown(summary):
    lines = ["# H1 robustness: generated tables", "",
             "Fresh block %s; dev seeds %s. Exploratory." % (summary["fresh_seeds"], summary["dev_seeds"][:1] +
                                                              summary["dev_seeds"][-1:]), ""]
    for cell, rep in summary["cells"].items():
        lines += ["", "## %s  (N=%d objects, %d late, %d frames, speed %g, study radius %g; %d fresh scenes)"
                  % (cell, rep["n_objects"], rep["n_late"], rep["frames"], rep["speed"], rep["study_radius"],
                     rep["n_fresh"]), ""]
        cols = ["mean_latency", "staleness"] + (["onset_latency"] if rep["n_late"] else [])
        lines.append("| arm | " + " | ".join(cols) + " | " + " | ".join("gap " + c for c in cols) + " |")
        lines.append("|---|" + "---|" * (2 * len(cols)))
        for p, v in rep["references"].items():
            lines.append("| *%s (reference)* | " % p + " | ".join(fmt(v[c]) for c in cols) + " | " +
                         " | ".join(fmt(rep["gap_fraction_references"][p][c]) for c in cols) + " |")
        for k, v in rep["fresh_table"].items():
            lines.append("| %s | " % k + " | ".join(fmt(v[c]) for c in cols) + " | " +
                         " | ".join(fmt(rep["gap_fraction"][k][c]) for c in cols) + " |")
        lines += ["", "closed-form latency floor (all visible at frame 0): %s; novelty-first oracle: %s"
                  % (fmt(rep["latency_floor_closed_form"]), fmt(rep["references"]["novelty-first"]["mean_latency"])), ""]
        lines.append("Best-vs-best (spatial minus object; positive = object better), radius chosen on dev:")
        lines.append("")
        lines.append("| metric | spatial arm | setting | object arm | spatial | object | spatial - object [95% CI] |")
        lines.append("|---|---|---|---|---|---|---|")
        for c in rep["contrasts_radius_only"]:
            lines.append("| %s | %s | %s | %s | %s | %s | %s |" % (
                c["metric"], c["spatial_family"], c["selection"] + " " + c["spatial"].split("[")[1].rstrip("]"),
                c["object"], fmt(c["spatial_mean"]), fmt(c["object_mean"]), fmt_ci(c["spatial_minus_object"])))
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["run", "report", "all"])
    ap.add_argument("--cells", default=",".join(CELLS), help="comma-separated cells (default: all)")
    ap.add_argument("--phase", choices=["dev", "fresh"], default="dev", help="run: which seed block")
    ap.add_argument("--dev-seed0", type=int, default=DEV_SEED0)
    ap.add_argument("--dev-seeds", type=int, default=DEV_SEEDS)
    ap.add_argument("--fresh-seed0", type=int, default=FRESH_SEED0, help="first seed of the fresh block (spent once run)")
    ap.add_argument("--fresh-seeds", type=int, default=FRESH_SEEDS)
    ap.add_argument("--jobs", type=int, default=4, help="parallel scenes (the machine is shared: keep <= 6)")
    ap.add_argument("--binary", default="build/attention")
    ap.add_argument("--config", default="configs/thesis/attend.yaml")
    ap.add_argument("--out", default="results/h1_robustness")
    ap.add_argument("--match-radius", type=float, default=28.0)
    seed_registry.add_argument(ap)
    args = ap.parse_args()
    args.cells = [c.strip() for c in args.cells.split(",") if c.strip()]
    unknown = [c for c in args.cells if c not in CELLS]
    if unknown:
        sys.exit("unknown cell(s): %s (available: %s)" % (", ".join(unknown), ", ".join(CELLS)))
    if args.jobs > 6:
        sys.exit("--jobs > 6 is refused: the machine is shared")
    if args.command in ("run", "all") and not os.path.exists(args.binary):
        sys.exit("binary not found: %s" % args.binary)
    # Scores are cached per scene and "report" is a command of its own, so the
    # summary is built from what earlier invocations computed: the history is
    # continued, and a binary or profile that changed in between is recorded.
    # "all" and "report" rest on both blocks; "run" on the one its --phase names.
    both = args.command != "run"
    record = seed_registry.guard(
        provenance(args),
        [(args.fresh_seed0, args.fresh_seeds)] if both or args.phase == "fresh" else [],
        args.confirmatory,
        development=[(args.dev_seed0, args.dev_seeds)] if both or args.phase == "dev" else [])
    record = guard_resume(args.out, record, resume=True, allow_mixed=True)[-1]
    if args.command in ("run", "all"):
        phases = ["dev", "fresh"] if args.command == "all" else [args.phase]
        for phase in phases:
            seed0, seeds = ((args.dev_seed0, args.dev_seeds) if phase == "dev"
                            else (args.fresh_seed0, args.fresh_seeds))
            print("running %s block: seeds %d..%d, %d cells" % (phase, seed0, seed0 + seeds - 1, len(args.cells)),
                  flush=True)
            run_block(args, args.cells, seed0, seeds)
    if args.command in ("report", "all"):
        report(args, record)


if __name__ == "__main__":
    main()
