#!/usr/bin/env python3
"""Figures for docs/H1_ROBUSTNESS.md from results/h1_robustness/summary.json:
(1) latency and staleness vs speed on the ladder — study-radius spatial,
best-radius spatial, motion-compensated, object arms, with the oracle/floor
bands; (2) the radius curves per ladder cell."""

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summary", default="results/h1_robustness/summary.json")
    ap.add_argument("--out", default="docs/images")
    args = ap.parse_args()
    s = json.load(open(args.summary))
    ladder = sorted((c for c in s["cells"].values() if c["group"] == "ladder"), key=lambda c: c["speed"])
    if not ladder:
        raise SystemExit("no ladder cells in %s" % args.summary)
    os.makedirs(args.out, exist_ok=True)

    def best_key(cell, metric, family):
        c = next(x for x in cell["contrasts_radius_only"] if x["metric"] == metric and x["spatial_family"] == family
                 and x["selection"] == "best-radius" and x["object"] == ("object-ior" if "id" not in family
                                                                        else "object-ior+id"))
        return c["spatial"]

    def study_key(family, r):
        return "%s[r=%g,d=0.8,s=1]" % (family, r)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    speeds = [c["speed"] for c in ladder]
    for ax, metric, title in zip(axes, ("mean_latency", "staleness"), ("mean latency (frames)", "staleness (frames)")):
        series = {
            "spatial-ior, radius 60 (default)": [c["fresh_table"][study_key("spatial-ior", 60)][metric] for c in ladder],
            "spatial-ior, best radius (dev)": [c["fresh_table"][best_key(c, metric, "spatial-ior")][metric]
                                               for c in ladder],
            "spatial-ior-mc, best radius (dev)": [c["fresh_table"][best_key(c, metric, "spatial-ior-mc")][metric]
                                                  for c in ladder],
            "object-ior": [c["fresh_table"]["object-ior[d=0.8,s=1,c=1]"][metric] for c in ladder],
            "object-ior+id": [c["fresh_table"]["object-ior+id[d=0.8,s=1,c=1]"][metric] for c in ladder],
        }
        styles = {"spatial-ior, radius 60 (default)": ("tab:gray", ":"), "spatial-ior, best radius (dev)": ("tab:orange", "-"),
                  "spatial-ior-mc, best radius (dev)": ("tab:red", "-"), "object-ior": ("tab:blue", "-"),
                  "object-ior+id": ("tab:green", "-")}
        for name, ys in series.items():
            ax.plot(speeds, ys, marker="o", color=styles[name][0], ls=styles[name][1], label=name)
        oracle = "novelty-first" if metric == "mean_latency" else "round-robin"
        ax.plot(speeds, [c["references"][oracle][metric] for c in ladder], "k--", label="oracle (%s)" % oracle)
        ax.plot(speeds, [c["references"]["random-object"][metric] for c in ladder], "k:", label="random-object floor")
        ax.set_xlabel("speed (px/frame)")
        ax.set_ylabel(title)
        ax.set_title("%s, fresh block (n=%d)" % (title, ladder[0]["n_fresh"]))
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "h1_robustness_speed.png"), dpi=130)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    radii = s["radii"]
    for ax, metric in zip(axes, ("mean_latency", "staleness")):
        for c in ladder:
            ys = [c["fresh_table"]["spatial-ior[r=%g,d=0.8,s=1]" % r][metric] for r in radii]
            ax.plot(radii, ys, marker=".", label="speed %g" % c["speed"])
        ax.set_xscale("log")
        ax.set_xlabel("spatial tag radius (px)")
        ax.set_ylabel(metric)
        ax.set_title("spatial-ior radius curves (fresh)")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "h1_robustness_radius.png"), dpi=130)
    print("wrote figures to %s" % args.out)


if __name__ == "__main__":
    main()
