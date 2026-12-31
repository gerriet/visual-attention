#!/usr/bin/env python3
"""Accuracy vs TOTAL cost for the H2 controls (docs/H2_CONTROLS_REDONE.md).

One panel per clip: x = total ms per frame (detector + controller, log scale),
y = per-track recall at IoU 0.3 (MOT15) or windowed recovery of the full-frame
detections (vtest, no ground truth). Strided full-frame is the line; random arms
show mean ± sd over seeds.

  eval/plot_h2_controls.py results/h2_controls/summary.json --out docs/images/h2_controls_tradeoff.png
"""

import argparse
import json

STYLE = {  # arm prefix -> (label, colour, marker)
    "full-k": ("full-frame every k-th frame", "#444444", "o"),
    "attention-frame": ("attention (frame)", "#d62728", "*"),
    "attention-dwell": ("attention (dwell)", "#ff9896", "*"),
    "randblob-frame": ("random blob (frame)", "#1f77b4", "s"),
    "randblob-dwell": ("random blob (dwell)", "#aec7e8", "s"),
    "randwin-frame": ("random window (frame)", "#2ca02c", "^"),
    "randwin-dwell": ("random window (dwell)", "#98df8a", "^"),
    "mog2": ("MOG2 gate (8 ROIs)", "#9467bd", "D"),
    "mog2-1": ("MOG2 gate (1 ROI)", "#c5b0d5", "D"),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("summary", help="summary.json written by gated_recognition.py --controls")
    ap.add_argument("--out", default="docs/images/h2_controls_tradeoff.png")
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with open(args.summary) as fh:
        clips = json.load(fh)["clips"]
    cols = 4
    rows = (len(clips) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.6 * rows), squeeze=False)
    handles = {}
    for ax, (clip, info) in zip(axes.flat, clips.items()):
        gt = info["fps"] is not None
        metric = "recall_03" if gt else "recovery_w15"
        strided = sorted(((r["total_ms_per_frame"], r[metric], a) for a, r in info["arms"].items()
                          if a.startswith("full-k")))
        line, = ax.plot([s[0] for s in strided], [s[1] for s in strided], "-o", color=STYLE["full-k"][1],
                        label=STYLE["full-k"][0], ms=4)
        handles[STYLE["full-k"][0]] = line
        for arm, row in info["arms"].items():
            if arm.startswith("full-k"):
                ax.annotate(arm.replace("full-", ""), (row["total_ms_per_frame"], row[metric]),
                            textcoords="offset points", xytext=(3, 3), fontsize=6)
                continue
            label, colour, marker = STYLE[arm]
            h = ax.errorbar(row["total_ms_per_frame"], row[metric], yerr=row.get(metric + "_sd", 0),
                            fmt=marker, color=colour, ms=10 if marker == "*" else 6, capsize=2, label=label)
            handles[label] = h
        ax.set_xscale("log")
        ax.set_title(clip, fontsize=10)
        ax.set_xlabel("total ms / frame (detector + controller)", fontsize=8)
        ax.set_ylabel("per-track recall @IoU0.3" if gt else "windowed recovery ±15", fontsize=8)
        ax.set_ylim(-0.03, 1.03)
        ax.grid(alpha=0.3)
    for ax in list(axes.flat)[len(clips):]:
        ax.axis("off")
    fig.legend(handles.values(), handles.keys(), loc="lower right", fontsize=8, ncol=2)
    fig.suptitle("H2 controls: accuracy vs total cost (timings from a loaded machine)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(args.out, dpi=130)
    print("saved", args.out)


if __name__ == "__main__":
    main()
