#!/usr/bin/env python3
"""Print markdown tables from a bench_all.py result file.

Usage: tools/bench_table.py <results.json> [baseline|compare|threads|features|temporal ...]
(median / min in milliseconds; "cpu" is process CPU time per frame, all threads).
"""
import json
import sys

STAGES = ["pyramid", "gabor_banks", "features_block", "fusion", "selection", "log_output", "tail_prev_gray",
          "s2_clusters", "s2_objectfile_update", "s2_behavior_history", "s2_processors", "outside_timed_stages",
          "wall_per_frame", "cpu_per_frame"]


def cell(d):
    return "-" if d is None else f"{d['median']:.2f} / {d['min']:.2f}"


def baseline(res):
    for iname in sorted({i for c in res.values() for i in c}):
        print(f"\n### {iname}  (median / min ms per frame)\n")
        cfgs = list(res)
        print("| stage | " + " | ".join(cfgs) + " |")
        print("|---|" + "---|" * len(cfgs))
        for st in STAGES:
            row = [cell(res[c][iname]["stages"].get(st)) if iname in res[c] else "-" for c in cfgs]
            if all(r == "-" for r in row):
                continue
            print(f"| {st} | " + " | ".join(row) + " |")
        feats = sorted({f for c in cfgs if iname in res[c] for f in res[c][iname]["features"]})
        for f in feats:
            row = [cell(res[c][iname]["features"].get(f)) if iname in res[c] else "-" for c in cfgs]
            print(f"| feature: {f} | " + " | ".join(row) + " |")


def compare(res):
    print("| config | input | metric | A median/min | B median/min | speed-up (median) | speed-up (min) |")
    print("|---|---|---|---|---|---|---|")
    for c, byin in res.items():
        for i, ab in byin.items():
            for st in ("wall_per_frame", "cpu_per_frame", "gabor_banks", "features_block", "s2_clusters"):
                a = ab["A"]["stages"].get(st)
                b = ab["B"]["stages"].get(st)
                if not a or not b or a["median"] < 0.005:
                    continue
                print(f"| {c} | {i} | {st} | {cell(a)} | {cell(b)} | {a['median'] / max(b['median'], 1e-9):.2f}x | "
                      f"{a['min'] / max(b['min'], 1e-9):.2f}x |")
            for f in sorted(ab["A"]["features"]):
                a = ab["A"]["features"].get(f)
                b = ab["B"]["features"].get(f)
                if a and b and (abs(a["median"] - b["median"]) / max(a["median"], 1e-9) > 0.1):
                    print(f"| {c} | {i} | feature {f} | {cell(a)} | {cell(b)} | {a['median'] / max(b['median'], 1e-9):.2f}x | "
                          f"{a['min'] / max(b['min'], 1e-9):.2f}x |")


def threads(res):
    for c, byl in res.items():
        print(f"\n### {c}\n")
        print("| setting | wall | cpu | features block | feature times |")
        print("|---|---|---|---|---|")
        for label, s in byl.items():
            ft = ", ".join(f"{k} {v['median']:.1f}" for k, v in s["features"].items())
            st = s["stages"]
            print(f"| {label} | {cell(st['wall_per_frame'])} | {cell(st['cpu_per_frame'])} | "
                  f"{cell(st['features_block'])} | {ft} |")


def features(res):
    sizes = ["160x120", "320x240", "640x480", "1080p", "roi128"]
    print("| feature | " + " | ".join(sizes) + " |  (median / min ms, feature alone)")
    print("|---|" + "---|" * len(sizes))
    for f, bys in res.items():
        row = []
        for s in sizes:
            d = bys.get(s)
            ft = None
            if d:
                ft = d["features"].get(f) or next(iter(d["features"].values()), None)
            row.append(cell(ft))
        print(f"| {f} | " + " | ".join(row) + " |")


def main():
    data = json.load(open(sys.argv[1]))
    which = sys.argv[2:] or list(data)
    for w in which:
        print(f"\n## {w}")
        if w == "baseline":
            baseline(data[w])
        elif w == "compare" or w.startswith("quick_threads"):
            compare(data[w])
        elif w == "threads":
            threads(data[w])
        elif w == "features":
            features(data[w])
        else:
            print(json.dumps(data[w], indent=1))


if __name__ == "__main__":
    main()
