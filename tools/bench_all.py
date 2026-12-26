#!/usr/bin/env python3
"""Re-measure the pipeline's per-stage cost: one driver for every table in
docs/PERFORMANCE_2026-12.md.

  quick     (the one to rerun) baseline vs new binary, interleaved, 1 thread and all cores,
            ~2-4 minutes: tools/bench_all.py quick --bin-a <baseline bench_pipeline> --bin build/bench_pipeline
Suites (run from the repository root, after building build/bench_pipeline):

  baseline  configs x inputs, stage table (ms median / min per frame)
  compare   binary A vs binary B, interleaved A B A B ... (--bin-a/--bin-b)
  threads   thread scaling: OpenCV threads x OMP threads x serial/concurrent features
  features  every feature alone at 640x480 / 1080p / 128x128 ROI (step-3 estimates)
  temporal  fraction of pixels changing between consecutive vtest frames
  equiv     binary A vs B must give identical hashes of every feature map, saliency, peaks, scanpath
  all       baseline + threads + features + temporal

The machine is shared and noisy: every case is one bench_pipeline process
(>= 15 timed frames inside), repeated --repeats times; the reported number is
the median over the pooled per-process medians, and the min of the minima is
shown beside it. Quiet-machine rerun: `tools/bench_all.py all --repeats 7`.
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IMAGES = {
    "art": "data/test_images/art.jpg",
    "fruits": "data/samples/images/fruits.jpg",
    "soccer": "data/samples/images/soccer.jpg",
}
VIDEO = "data/samples/video/vtest.avi"
CONFIGS = [
    ("default", "configs/default.yaml", False),
    ("thesis", "configs/thesis/thesis.yaml", False),
    ("modern", "configs/modern.yaml", False),
    ("attend", "configs/attend.yaml", True),
    ("attend_field", "configs/thesis/attend_field.yaml", True),
]


def run_bench(binary, args, env_extra=None):
    out = tempfile.NamedTemporaryFile(suffix=".json", delete=False)
    out.close()
    env = dict(os.environ)
    env.update(env_extra or {})
    cmd = [str(binary), *args, "--json", out.name]
    subprocess.run(cmd, cwd=ROOT, env=env, check=True, stdout=subprocess.DEVNULL)
    with open(out.name) as f:
        data = json.load(f)
    os.unlink(out.name)
    return data


def pool(results, key, sub="stages_ms"):
    """Median of per-process medians, min of per-process minima."""
    med = [r[sub][key]["median"] for r in results if key in r[sub]]
    mn = [r[sub][key]["min"] for r in results if key in r[sub]]
    if not med:
        return None
    return {"median": statistics.median(med), "min": min(mn), "n": len(med)}


def case_args(cfg, attend, inp, frames, size=None, only=None, crop=None, extra=None):
    a = ["--config", cfg, "--input", inp, "--frames", str(frames), "--warmup", "3"]
    if attend:
        a.append("--attend")
    if size:
        a += ["--size", size]
    if crop:
        a += ["--crop", crop]
    if only:
        a += ["--only", only]
    return a + (extra or [])


def summarize(results):
    keys = set()
    for r in results:
        keys |= set(r["stages_ms"])
    out = {"stages": {k: pool(results, k) for k in sorted(keys)}, "features": {}}
    fkeys = set()
    for r in results:
        fkeys |= set(r["features_ms"])
    for k in sorted(fkeys):
        out["features"][k] = pool(results, k, "features_ms")
    out["frame_size"] = results[0]["frame_size"]
    out["cv_threads_effective"] = results[0]["cv_threads_effective"]
    return out


def suite_baseline(binary, repeats, threads, out):
    inputs = []
    for name, path in IMAGES.items():
        inputs.append((f"still640_{name}", path, ["--size", "640x480"], 20))
    inputs.append(("still1080p_fruits", IMAGES["fruits"], ["--size", "1920x1080"], 15))
    inputs.append(("vtest_768x576", VIDEO, [], 100))
    res = {}
    # interleave over repeats so slow drifts hit every case alike
    raw = {}
    for rep in range(repeats):
        for cname, cfg, attend in CONFIGS:
            for iname, inp, extra, frames in inputs:
                a = case_args(cfg, attend, inp, frames, extra=extra + ["--cv-threads", str(threads)])
                raw.setdefault((cname, iname), []).append(
                    run_bench(binary, a, {"OMP_NUM_THREADS": str(threads)})
                )
        print(f"baseline repeat {rep + 1}/{repeats} done", file=sys.stderr)
    for (cname, iname), results in raw.items():
        res.setdefault(cname, {})[iname] = summarize(results)
    out["baseline"] = res


def suite_compare(bin_a, bin_b, repeats, threads, out, cases, quick=False, out_key="compare"):
    raw = {"A": {}, "B": {}}
    hashes = {}
    for rep in range(repeats):
        for cname, cfg, attend in CONFIGS:
            if cases and cname not in cases:
                continue
            inputs = [
                ("still640_fruits", IMAGES["fruits"], ["--size", "640x480"], 20),
                ("still1080p_fruits", IMAGES["fruits"], ["--size", "1920x1080"], 12),
                ("vtest", VIDEO, [], 60),
            ]
            if quick:  # one still, one stream, short: the whole table in about two minutes
                inputs = [("still640_fruits", IMAGES["fruits"], ["--size", "640x480"], 12),
                          ("vtest", VIDEO, [], 30)]
            for iname, inp, extra, frames in inputs:
                for tag, b in (("A", bin_a), ("B", bin_b)):
                    a = case_args(cfg, attend, inp, frames, extra=extra + ["--cv-threads", str(threads)])
                    r = run_bench(b, a, {"OMP_NUM_THREADS": str(threads)})
                    raw[tag].setdefault((cname, iname), []).append(r)
        print(f"compare repeat {rep + 1}/{repeats} done", file=sys.stderr)
    res = {}
    for key in raw["A"]:
        a = summarize(raw["A"][key])
        b = summarize(raw["B"][key])
        res.setdefault(key[0], {})[key[1]] = {"A": a, "B": b}
    out[out_key] = res


def suite_threads(binary, repeats, out):
    res = {}
    cases = [
        ("default", "configs/default.yaml", False, IMAGES["fruits"], ["--size", "640x480"], 20),
        ("modern", "configs/modern.yaml", False, IMAGES["fruits"], ["--size", "640x480"], 20),
        ("attend_field", "configs/thesis/attend_field.yaml", True, VIDEO, [], 40),
    ]
    settings = []
    for t in (1, 2, 4, 8, 18):
        settings.append((f"cv{t}_omp{t}_concurrent", t, t, False))
    for t in (1, 4, 8, 18):
        settings.append((f"cv{t}_omp{t}_serial", t, t, True))
    # the oversubscription question: many OpenCV threads inside concurrent features
    settings.append(("cv1_omp1_concurrent_fixed", 1, 1, False))
    raw = {}
    for rep in range(repeats):
        for cname, cfg, attend, inp, extra, frames in cases:
            for label, cvt, omp, serial in settings:
                a = case_args(cfg, attend, inp, frames, extra=extra + ["--cv-threads", str(cvt)])
                if serial and not attend:
                    a.append("--serial-features")
                if serial and attend:
                    continue
                raw.setdefault((cname, label), []).append(run_bench(binary, a, {"OMP_NUM_THREADS": str(omp)}))
        print(f"threads repeat {rep + 1}/{repeats} done", file=sys.stderr)
    for (cname, label), results in raw.items():
        res.setdefault(cname, {})[label] = summarize(results)
    out["threads"] = res


FEATURES = [
    "color", "intensity", "orientation", "eccentricity", "symmetry", "color-munsell", "onset",
    "spectral-residual", "frequency-tuned", "boolean-map", "image-signature", "phase-spectrum",
    "minimum-barrier", "face",
]


def suite_features(binary, repeats, threads, out):
    """Each feature alone (so nothing overlaps): full frame, 1080p, and a 128x128 ROI."""
    res = {}
    raw = {}
    sizes = [("640x480", ["--size", "640x480"]), ("1080p", ["--size", "1920x1080"]),
             ("roi128", ["--size", "640x480", "--crop", "128x128"]),
             ("320x240", ["--size", "320x240"]), ("160x120", ["--size", "160x120"])]
    for rep in range(repeats):
        for feat in FEATURES:
            for label, extra in sizes:
                # features that need a previous frame (onset) run on the vtest stream
                if feat == "onset":
                    a = ["--config", "configs/default.yaml", "--input", VIDEO, "--frames", "40", "--warmup", "3",
                         "--only", feat] + (["--size", "128x128"] if label == "roi128" else extra)
                else:
                    a = ["--config", "configs/default.yaml", "--input", IMAGES["fruits"], "--frames", "15",
                         "--warmup", "3", "--only", feat] + extra
                a += ["--cv-threads", str(threads)]
                try:
                    raw.setdefault((feat, label), []).append(
                        run_bench(binary, a, {"OMP_NUM_THREADS": str(threads)}))
                except subprocess.CalledProcessError:
                    raw.setdefault((feat, label), [])
        print(f"features repeat {rep + 1}/{repeats} done", file=sys.stderr)
    for (feat, label), results in raw.items():
        if results:
            res.setdefault(feat, {})[label] = summarize(results)
    out["features"] = res


def suite_equiv(bin_a, bin_b, out, only=()):
    """Bit-identity check at --cv-threads 1 (the baseline is not run-to-run reproducible with
    more OpenCV threads: onset differs by 1 ulp, see PERFORMANCE_2026-12.md): FNV hashes of all outputs, A vs B, over every shipped config and
    three inputs, in plain and --attend mode. Prints mismatches; exit code 1 if any."""
    cfgs = sorted(str(p.relative_to(ROOT)) for p in list((ROOT / "configs").glob("*.yaml")) +
                  list((ROOT / "configs/thesis").glob("*.yaml")))
    cfgs.append(None)  # the built-in default feature set
    if only:  # --cases: keep configs whose path contains one of these substrings
        cfgs = [c for c in cfgs if c and any(o in c for o in only)]
    inputs = [("still640", IMAGES["fruits"], ["--size", "640x480"], 4),
              ("still1080p", IMAGES["art"], ["--size", "1920x1080"], 2),
              ("vtest", VIDEO, [], 14)]
    rows, bad = [], 0
    for cfg in cfgs:
        for attend in (False, True):
            for iname, inp, extra, frames in inputs:
                a = (["--config", cfg] if cfg else []) + ["--input", inp, "--frames", str(frames), "--warmup", "0",
                                                          "--hash", "--cv-threads", "1"] + extra
                if attend:
                    a.append("--attend")
                res = {}
                for tag, b in (("A", bin_a), ("B", bin_b)):
                    try:
                        r = run_bench(b, a, {"OMP_NUM_THREADS": "1"})
                        res[tag] = r["hashes"]
                    except subprocess.CalledProcessError:
                        res[tag] = "error"
                same = res["A"] == res["B"]
                bad += 0 if same else 1
                rows.append({"config": cfg or "(default)", "attend": attend, "input": iname, "same": same,
                             "errored": res["A"] == "error"})
                if not same:
                    print("MISMATCH", cfg, "attend" if attend else "", iname, file=sys.stderr)
    out["equiv"] = {"cases": len(rows), "mismatches": bad, "rows": rows}
    print(f"equiv: {len(rows)} cases, {bad} mismatches, "
          f"{sum(r['errored'] for r in rows)} errored identically in both", file=sys.stderr)
    return bad


def suite_temporal(out, binary):
    """Fraction of pixels / 16x16 tiles that change between consecutive vtest frames."""
    r = subprocess.run([str(binary), "--input", VIDEO, "--frames", "400", "--frame-diff"], cwd=ROOT,
                       capture_output=True, text=True, check=True)
    out["temporal"] = json.loads(r.stdout)


def main():
    global args
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("suite", choices=["baseline", "compare", "quick", "equiv", "threads", "features", "temporal", "all"])
    ap.add_argument("--bin", default="build/bench_pipeline", help="bench_pipeline binary (default build/bench_pipeline)")
    ap.add_argument("--bin-a", help="compare: reference binary (A)")
    ap.add_argument("--bin-b", help="compare: binary under test (B), default --bin")
    ap.add_argument("--repeats", type=int, default=3, help="separate processes per case (default 3)")
    ap.add_argument("--threads", type=int, default=8, help="OpenCV + OpenMP threads for baseline/features (default 8)")
    ap.add_argument("--cases", default="", help="compare: comma list of config names to restrict to")
    ap.add_argument("--out", default="bench_results.json", help="JSON result file (merged if it exists)")
    args = ap.parse_args()

    out = {}
    if os.path.exists(args.out):
        with open(args.out) as f:
            out = json.load(f)
    binary = ROOT / args.bin
    if args.suite in ("baseline", "all"):
        suite_baseline(binary, args.repeats, args.threads, out)
    if args.suite == "compare":
        if not args.bin_a:
            ap.error("compare needs --bin-a")
        suite_compare(Path(args.bin_a), Path(args.bin_b or binary), args.repeats, args.threads, out,
                      [c for c in args.cases.split(",") if c])
    if args.suite == "quick":
        # Before/after (A = baseline binary, B = new binary), interleaved A B A B, with the thread
        # count pinned (OpenCV and OpenMP) at 1 and at the machine's core count.
        if not args.bin_a:
            ap.error("quick needs --bin-a")
        cases = [c for c in args.cases.split(",") if c] or ["default", "modern", "attend_field"]
        for t in (1, os.cpu_count() or 8):
            suite_compare(Path(args.bin_a), Path(args.bin_b or binary), args.repeats, t, out, cases, True,
                          out_key=f"quick_threads{t}")
        with open(args.out, "w") as f:
            json.dump(out, f, indent=1)
        print(f"wrote {args.out}; print with: tools/bench_table.py {args.out}", file=sys.stderr)
        return
    if args.suite == "equiv":
        if not args.bin_a:
            ap.error("equiv needs --bin-a")
        bad = suite_equiv(Path(args.bin_a), Path(args.bin_b or binary), out,
                         [c for c in args.cases.split(",") if c])
        with open(args.out, "w") as f:
            json.dump(out, f, indent=1)
        sys.exit(1 if bad else 0)
    if args.suite in ("threads", "all"):
        suite_threads(binary, args.repeats, out)
    if args.suite in ("features", "all"):
        suite_features(binary, args.repeats, args.threads, out)
    if args.suite in ("temporal", "all"):
        suite_temporal(out, binary)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
