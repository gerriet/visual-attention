# First-stage performance, December 2026

Written on the branch `perf/first-stage`, which is on `main` since 2026-12-26.
Measure first, then change. Companion to `docs/PERFORMANCE.md`, which has the
current figures. The report was written by the AI agent that did the work
during the December 2026 audit; the section "Rerun on a quiet machine" was
added by the audit's main session ("I" there is that session).

**Read this first: every timing below was taken while the machine was heavily
oversubscribed** (load average 40 to 200 on 18 cores, other agents' batches). Wall
times carry that noise; the "min" columns approximate a quiet machine, and CPU time
per frame is the steadier number. The numbers are marked *(under load)* and are meant
to be replaced: `tools/bench_all.py quick` (below) re-measures the before/after table.
The addendum and the rerun that follow were measured on the idle machine.

## Addendum, 2026-12-26: the all-core figure was a race

Measured on the idle machine after the sections below were written. On all cores
the optimised build was bimodal: the default profile on vtest took 23 ms per frame
in most processes and 8 ms in some. The cause is in OpenCV, not in this code:
`cv::parallel_for_` keeps one process-wide flag for nested loops
(`flagNestedParallelFor` in `modules/core/src/parallel.cpp`), so a loop entered
while any other thread is inside one runs serially. The pipeline extracts each
feature on its own thread and most features open short parallel regions, so
symmetry's loop over orientations usually lost and ran on one core.

Symmetry now runs that loop on threads of its own
(`for_each_index_concurrently` in `src/features/symmetry_feature.cpp`). Output is
unchanged: every feature, saliency, peak and scanpath hash is identical with and
without it on six cases, all cores and one thread, apart from the onset feature,
whose map already differs between two all-core runs of one binary.

Milliseconds per frame, median of five processes, 768x576 video and a 512x480 still:

| case | baseline | optimised, `parallel_for_` | optimised, own threads |
|---|---|---|---|
| default, vtest, all cores | 87.5 | 22.9 | 7.9 |
| attend, vtest, all cores (with second stage) | 85.3 | 23.2 | 7.9 |
| modern, fruits still, all cores | 102.6 | 38.4 | 11.0 |
| modern, vtest, all cores | 68.7 | 9.2 | 10.2 |
| default, vtest, one thread | 89.3 | 30.3 | 30.3 |
| modern, vtest, one thread | 67.7 | 31.9 | 31.9 |

Against the baseline binary the fixation locations, labels and boxes are identical
on 120 frames of vtest under `configs/attend.yaml`, `configs/thesis/attend_field.yaml`
and `configs/attend_identity.yaml`, and on the four sample stills under the default,
modern and thesis profiles. Three of 360 scanpath saliency values differ in the sixth
digit, from the symmetry change described under "Optimisations".

## Rerun on a quiet machine (2026-12-25)

On the otherwise idle machine (18 cores, 6 fast and 12 slower; load average 4
to 6). Rows for the default, modern and attend_field profiles at 640×480 and on
`vtest.avi` come from `tools/bench_all.py quick`, three processes of the
baseline binary interleaved with three of the optimised one. The rows for the
attend profile with its second stage and the 1080p rows were run by hand with
the same two binaries. The optimised binary is the one **before** the fix of
the addendum above, so its all-core column still shows the race: where a best
process is given, most processes were slow and some fast.

**Wall time per frame, median, in ms** (baseline → optimised):

| Profile | Input | One thread | All 18 cores, before the race fix |
|---|---|---|---|
| default | 640×480 still | 86 → 38 (2.3×) | 88 → 15 (5.8×) |
| default | `vtest.avi`, 768×576 | 88 → 30 (3.0×) | 90 → 23 (3.9×; best process 6.6) |
| modern | 640×480 still | 67 → 31 (2.1×) | 69 → 26 (2.6×; best process 9.9) |
| modern | `vtest.avi` | 67 → 31 (2.1×) | 68 → 9 (7.6×) |
| attend_field | 640×480 still | 76 → 38 (2.0×) | 78 → 18 (4.3×) |
| attend_field | `vtest.avi` | 71 → 31 (2.3×) | 73 → 9 (8.3×) |
| attend, with second stage | `vtest.avi` | 84 → 30 (2.8×) | 84 → 23 (3.6×; best process 6.5) |
| default | 1920×1080 still | 147 → 45 (3.3×) | 150 → 21 (7.3×) |
| attend, with second stage | 1920×1080 still | 192 → 49 (4.0×) | 185 → 24 (7.7×) |

| Stage, one thread | Baseline | Optimised |
|---|---|---|
| symmetry | 62 ms | 26 to 27 ms |
| Gabor bank (default profile, 640×480 / 768×576) | 14 / 24 ms | 1.1 / 1.4 ms |
| second-stage clusters (attend_field, `vtest.avi`) | 7.2 ms | 2.6 ms |
| Gabor bank at 1080p | 82 ms | 7.2 ms |
| second-stage clusters at 1080p (attend) | 128 ms | 11.6 ms |
| CPU time per frame, default profile, all cores | 257 ms | 82 ms |

The baseline gained nothing from more cores and burned three times the CPU when
given them (257 against 91 ms). On one thread symmetry is still 26 of the
30 ms.

**The race, five processes each** (all cores, wall ms per frame):

| Case | Optimised, `parallel_for_` | Optimised, own threads |
|---|---|---|
| default, `vtest.avi` | 22.9, 22.8, 8.1, 23.0, 15.3 | 7.8, 7.9, 7.8, 7.8, 7.9 |
| default, 640×480 still | 15.0, 16.3, 14.9, 15.2, 15.0 | 15.8, 15.8, 16.0, 15.9, 15.9 |
| modern, `vtest.avi` | 9.1, 9.0, 9.1, 9.0, 9.1 | 10.0, 10.0, 10.0, 10.0, 10.1 |
| modern, 640×480 still | 26.0, 26.1, 26.1, 26.1, 26.1 | 10.7, 10.8, 10.8, 10.7, 10.8 |
| thesis attend profile, first stage only, `vtest.avi` | 6.1, 6.2, 6.2, 6.2, 6.1 | 7.2, 7.3, 7.2, 7.2, 7.1 |
| attend, with second stage, `vtest.avi` | 22.9, 22.8, 23.0, 22.9, 23.0 | 7.8, 7.9, 7.7, 7.8, 7.9 |
| default, 1920×1080 still | 20.8, 20.3, 20.8, 20.2, 20.4 | 21.5, 21.6, 21.5, 21.5, 21.6 |
| attend, with second stage, 1920×1080 still | 24.4, 23.9, 24.4, 24.1, 23.9 | 24.5, 24.6, 24.6, 24.6, 24.6 |

A process is fast or slow for nearly its whole run. With symmetry as the only
feature the loop always took the fast path; the OpenMP thread count and wait
policy made no difference; giving the loop its own threads removed the slow
mode. Own threads cost about 1 ms where the race was being won, because they
are started for every band of every frame; a small persistent pool would remove
that. The 1080p rows do not move: there the time is in the features that scale
with pixels, not in symmetry. The same trap waits for any other feature that
uses `cv::parallel_for_` from a feature thread; the Gabor bank avoids it only
because it runs before the feature threads start.

**What I verified on the optimised binary.**

- All 66 tests of the branch passed in my rerun (the 65 of the baseline and a help
  test for the new binary). No golden was regenerated and no thesis config changed.
- Fixation positions are identical between the baseline and the optimised
  binary on 12 still-image cases (default, modern, thesis and attend profiles
  on three images); the saliency maps differ by at most one step of the 16-bit
  output.
- Second-stage scanpaths are identical on 80 frames of `vtest.avi` for
  `configs/attend.yaml` and `configs/thesis/attend.yaml` (same frame, label,
  position and box on 80 of 80).
- `bench_all.py equiv` against the baseline reports 138 of 156 cases as
  different. That is the sparse-sum change: every profile that uses symmetry
  now differs in the last digits (at most 3.6e-7 on maps in [0, 1]), and the
  hash cannot tell 1e-7 from a real change. In the case I opened, every
  feature map other than symmetry hashes the same. The "bit-identical" labels
  under "Optimisations" below are from builds before the sparse-sum change went
  in; I could not repeat them on the final binary. For hash equality as a
  regression check, keep the sparse sums behind an option, or compare maps with
  a tolerance.

## Method and limits

- `build/bench_pipeline` (`examples/bench_pipeline.cpp`): monotonic nanosecond clock, per stage
  (pyramids, Gabor banks, the feature block, fusion, selection, console log, tail) and per feature;
  with `--attend` also the second stage (clusters, object-file update, behaviour, processors).
  Also process CPU time per frame (all threads), and FNV-1a hashes of every feature map, saliency,
  peaks and scanpath (`--hash`) for equivalence checks. The pipeline itself now records the same
  stages in `PipelineTiming::ns` (always on, a few clock reads per frame) and
  `AttentionSystem::second_stage_timing()`.
- Each case is one process with 12 to 100 timed frames after 3 warm-up frames; stills reset the
  state before each repetition. Reported: median over per-process medians, and min of minima.
  Before/after pairs are interleaved A B A B. Threads pinned with `--cv-threads` and
  `OMP_NUM_THREADS`.
- OpenCV here is 4.14 with TBB; OpenMP is only used by the stereo feature.
- Limits: noisy machine; features run concurrently, so per-feature times overlap in wall time;
  `wall` of a frame is not the sum of its parts.

Re-measure everything:

```
cmake --build build -j
tools/bench_all.py quick --bin-a <baseline bench_pipeline> --bin build/bench_pipeline   # before/after, 1 thread and all cores, a few minutes
tools/bench_all.py all --repeats 7                                                        # every table below (long)
tools/bench_all.py equiv --bin-a <baseline> --bin build/bench_pipeline                    # hash equality, all shipped configs
tools/bench_table.py bench_results.json                                                   # markdown tables
```

The baseline binary is `bench_pipeline` built from this branch before the three optimisations
(instrumentation only; its pipeline output is the unchanged `main` output). Build it from the commit
before the first change, or from `git stash`-free source by reverting `src/core/frame.cpp`,
`src/features/symmetry_feature.cpp`, `src/system/attention_system.cpp`.

## Baseline *(under load)*: ms per frame, median / min over 3 processes

Wall time of `process()` (plus the second stage with `--attend`); `cpu` is process CPU time.
640x480 is the median over three images (art, fruits, soccer); vtest is 768x576, 100 frames.

| config | input | wall med / min | cpu med | symmetry | Gabor banks | second-stage clusters | selection |
|---|---|---|---|---|---|---|---|
| default | 640x480 | 143 / 89 | 153 | 101 | 24 | - | 12.7 |
| default | 1080p | 260 / 221 | 283 | 88 | **143** | - | 7.6 |
| default | vtest | 146 / 93 | 151 | 101 | 40 | - | 1.4 |
| thesis | 640x480 | 110 / 68 | 117 | 104 | 0 | - | 1.7 |
| thesis | 1080p | 110 / 88 | 119 | 89 | 0 | - | 7.5 |
| thesis | vtest | 102 / 66 | 111 | 98 | 0 | - | 1.8 |
| modern | 640x480 | 109 / 69 | 116 | 102 | 0 | - | 5.1 |
| modern | 1080p | 109 / 93 | 123 | 88 | 0 | - | 11.0 |
| modern | vtest | 109 / 78 | 113 | 100 | 0 | - | 5.7 |
| attend | 640x480 | 136 / 84 | 136 | 105 | 0 | 13 | 13.3 |
| attend | 1080p | 266 / 193 | 276 | 83 | 0 | **160** | 8.4 |
| attend | vtest | 128 / 86 | 136 | 99 | 0 | 24 | 1.4 |
| attend_field | 640x480 | 124 / 80 | 134 | 104 | 0 | 5 | 12.5 |
| attend_field | 1080p | 128 / 101 | 133 | 89 | 0 | 16 | 7.5 |
| attend_field | vtest | 115 / 74 | 120 | 99 | 0 | 10 | 1.4 |

Full per-stage and per-feature tables for every cell: `14_perf_summary.json` of the audit's result files, which are not in the repository
(`baseline`), or `tools/bench_table.py` on a `bench_all.py baseline` result.

### Where the time goes

1. **Symmetry is the whole critical path of every profile**: 65 to 100 ms regardless of input size
   (it works on at most 256 px), while every other feature takes 0.2 to 11 ms. The five-feature
   frame is therefore "symmetry plus a little". Frame CPU time is nearly equal to wall time
   (110 vs 117 ms): symmetry ran effectively on one core. Sampling profile (`sample`, modern
   profile): ~2600 of ~3900 busy samples are `cv::DFT<double>` and its radix kernels. The
   cause: `filter2D` switches to a DFT for kernels over ~50 taps, and symmetry filters with 21x21
   Gabor kernels (24 per scale) and with dense 40 to 60 px box kernels (36 per scale 0). A
   split of scale 0 on 256x192 (one thread): Gabor energy 19.9 ms, box stage 31.6 ms, of a 65.8 ms
   total; `cv::setNumThreads` made no difference (8 threads: 65.7 ms). Rebuilding the kernels each
   frame (the review's claim) costs 0.02 ms: true but irrelevant.
2. **Gabor banks in the default profile** (orientation feature): 24 ms at 640x480, 40 ms at 768x576,
   **143 ms at 1080p, 55% of that frame**. They run serially on the calling thread before the
   feature threads start, so they sit fully on the critical path, and the pipeline's millisecond
   timers did not include them (the "untimed" part of `PERFORMANCE.md`).
3. **Second-stage segmentation** (`attend`, saliency clusters): 13 ms at 640x480, 24 ms on vtest,
   160 ms at 1080p; it is O(clusters x pixels) (a full-frame label mask, `mean` over saliency, colour
   and every feature map, per cluster). With the neural-field clusters (attend_field) it is 5 to 16 ms.
   Object-file update, behaviour and history: < 0.05 ms.

Smaller: NMS selection 12.7 ms at 640x480 on stills but 1.4 ms on vtest (unexplained, see
"Next"); eccentricity 10 ms in the thesis profile (full resolution up to 640 px, frozen).

### Unaccounted time and logging

Frame wall minus all timed stages ("outside_timed_stages"): **0.02 to 0.03 ms**. The thread spawn
and join is inside the feature-block timer (`features_block` minus the slowest feature is
small; spawn is not visible above noise). The console log block costs 0.01 ms (to `/dev/null`;
to a terminal it will cost more, not measured). The previous-frame grayscale: 0.05 ms at 640x480,
0.3 ms at 1080p. So the live frame's "130 ms untimed" of `PERFORMANCE.md` was Gabor banks, the
second stage and the overlay/PNG work, not hidden pipeline overhead.

### What the static review got right and wrong

| claim | verdict |
|---|---|
| Gabor bank filters two levels nobody reads (~94% of its pixels) | **Right.** 14x to 23x less bank time after skipping them. |
| "Cache Gabor banks across frames" (PERFORMANCE.md) is wrong, only kernels are cacheable | Right (responses depend on the image). |
| Only stereo uses OpenMP | Right; no OpenMP in symmetry; the CMake warning text is stale. |
| Symmetry rebuilds kernels every frame | True, but 0.02 ms: not a win by itself. The win is in what the kernels cost to *apply*. |
| Symmetry's dense box filter is wasteful, sparse sums 3-10x cheaper | **Right** for that stage (see below). |
| Thread spawn per feature per frame / oversubscription is likely a problem | **Not measured as a problem.** Spawn is invisible; features are short except symmetry. Oversubscription is real only for the *serial DFT-bound* symmetry, which is a different problem. TBB shares one pool across the concurrent features. |
| Colour conversions once per frame | Irrelevant here: in the shipped profiles at most two grayscale conversions occur (< 0.3 ms at 1080p). |
| Orientation: 24 full-res resize+add | Orientation is 2 to 3 ms at 640x480; not worth the output change. |
| Face is the most expensive channel on large frames | Right when enabled (14 ms at 640x480, 73 ms at 1080p alone) but not in any shipped profile. |
| Munsell scalar loop 100-200 ns/px | Wrong order of magnitude: 3 ms at 640x480 (it works on <=256 px). |

## Optimisations

Order = measured cost. Each equivalence claim is a hash comparison at `--cv-threads 1`:
**the baseline is not reproducible run to run with more than one OpenCV thread**. The onset map
differs by 1 ulp (7e-9) between identical runs (found while checking equivalence; the cause is in
an OpenCV multi-threaded kernel used by onset, reproduced with onset alone under TBB, absent at
1 thread). So multi-thread hashes cannot prove anything; single-thread hashes can, and the new
code's results do not depend on the thread count by construction (independent tasks, ordered sums).

### 1. Gabor bank: skip levels no feature reads, build kernels once, filter concurrently

`Frame::compute_gabor_bank(..., min_level)`, `GaborRequirement::min_level` (orientation: 2, from
its centre scales). Unfiltered levels keep empty placeholders so `[level][orientation]` indexing is
unchanged (a first version without them shifted the orientation maps: caught by the hash check).
Debug mode filters every level (debug images show level 0). Kernels are built once per
orientation, not once per level; the remaining (level, orientation) filters run in
`cv::parallel_for_`.

- Gabor bank time *(under load, interleaved, median of 5 processes)*: 640x480 21.9 -> 1.6 ms (14x);
  1080p 136.7 -> 6.0 ms (23x); vtest 37.4 -> 1.9 ms (19x).
- **Bit-identical**: 156 cases (every shipped config x {plain, --attend} x {640x480, 1080p, vtest}
  + the built-in default), 0 mismatches against the baseline binary. Test:
  `[perf][gabor]` in `tests/test_alt_features.cpp` (bank shape, skipped levels empty, orientation map
  identical, later request fills the levels in).

### 2. Symmetry: cached kernels, concurrent orientations, sparse box sums

(a) Gabor kernel pairs and box kernels (132 of them) built once in the constructor.
(b) Orientations of the edge-energy and band stages run in `cv::parallel_for_`; the band sums are
    added in orientation order afterwards, so float sums are unchanged. **Bit-identical** (same 156-case
    check; (a)+(b) together measured as "step A": wall-clock 1.3 to 1.8x median, 3 to 5x min under
    load; **CPU time unchanged** (same work), as expected).
(c) The two-box kernels have a few dozen non-zero taps in a window of 40+ px; filtering with the
    dense kernel goes through a DFT. The kernel is now stored as its taps and applied as shifted
    weighted adds (`SymmetryFeature::accumulate_taps`). **Not bit-identical**: float summation order
    differs from the DFT path. Measured against the old dense path on 5 images x 2 sizes x 3 scales:
    **max abs difference 3.6e-7** on maps in [0, 1] (the DFT's own error is of that size). All 66
    tests pass, including the characterization goldens and behavioural scanpath goldens, which were
    not regenerated. This is the only change in this branch that is not bit-identical.

Per frame on the 256x192 working image, one thread: symmetry 66 ms -> 33 ms (CPU, 2x); with 8 to 18
threads 9 to 5 ms (see thread scaling). Interleaved before/after table: see *Before/after* below.

### 3. Second stage: means inside the cluster's bounding box

`AttentionSystem::segment` and `field_clusters` computed `labels == label` and four to eight
`cv::mean`s over the whole frame per cluster. Now they work inside the component's bounding box
(masked means visit the same pixels in the same order, so the sums are the same).
**Bit-identical**: 84 cases (attend, thesis, modern, live, kalman configs, plain and --attend, three
inputs), scanpath + saliency + peaks + feature hashes equal. Timing, `attend.yaml` (saliency clusters) at
1080p, 8 threads, three interleaved pairs: second-stage clusters 128.9 / 128.7 / 129.1 ms -> 6.1 / 6.2 / 6.1 ms
(**21x**); attend_field (field clusters) 2 to 3x (before/after table).

### Not done, because the measurements do not justify it

- Per-frame `std::thread` spawn replaced by a pool: spawn cost is below the noise (feature block minus
  slowest feature < 0.5 ms). Concurrency is correct; the real issue was one serial feature.
- Colour conversions once per frame: < 0.3 ms.
- Neural-field separable DoG / cached kernel and border map: the field stage is inside `selection` and
  `s2_clusters` at 1 to 12 ms; measure it separately before touching it (the 41x41 kernel is a
  DFT filter at 128 px, the likely cost; the DoG is exactly separable per Gaussian but a separable
  filter changes rounding in a 55-cycle sigmoid iteration, so it would not be bit-identical).
- Per-frame log removal: 0.01 ms.

## Before/after *(under load)*


**OpenCV and OpenMP pinned to 1 thread**, A = baseline binary, B = new, interleaved, 2 processes each (wall / CPU / Gabor bank / second-stage clusters; median / min ms):

| config | input | metric | A median/min | B median/min | speed-up (median) | speed-up (min) |
|---|---|---|---|---|---|---|
| default | still640_fruits | wall_per_frame | 107.11 / 101.86 | 47.55 / 45.32 | 2.25x | 2.25x |
| default | still640_fruits | cpu_per_frame | 112.61 / 106.91 | 53.28 / 51.14 | 2.11x | 2.09x |
| default | still640_fruits | gabor_banks | 17.93 / 16.39 | 1.34 / 1.20 | 13.40x | 13.62x |
| default | vtest | wall_per_frame | 111.41 / 102.11 | 37.75 / 35.51 | 2.95x | 2.88x |
| default | vtest | cpu_per_frame | 116.86 / 107.84 | 43.53 / 41.16 | 2.68x | 2.62x |
| default | vtest | gabor_banks | 30.62 / 26.57 | 1.86 / 1.55 | 16.46x | 17.16x |
| modern | still640_fruits | wall_per_frame | 86.03 / 79.93 | 40.55 / 37.14 | 2.12x | 2.15x |
| modern | still640_fruits | cpu_per_frame | 92.04 / 85.79 | 46.55 / 42.96 | 1.98x | 2.00x |
| modern | vtest | wall_per_frame | 84.69 / 76.58 | 38.76 / 31.94 | 2.19x | 2.40x |
| modern | vtest | cpu_per_frame | 88.82 / 80.29 | 42.83 / 36.02 | 2.07x | 2.23x |
| attend_field | still640_fruits | wall_per_frame | 95.80 / 89.60 | 48.77 / 45.96 | 1.96x | 1.95x |
| attend_field | still640_fruits | cpu_per_frame | 106.81 / 100.95 | 60.04 / 56.80 | 1.78x | 1.78x |
| attend_field | still640_fruits | s2_clusters | 4.94 / 4.60 | 2.50 / 2.40 | 1.98x | 1.92x |
| attend_field | vtest | wall_per_frame | 88.08 / 82.32 | 38.81 / 35.69 | 2.27x | 2.31x |
| attend_field | vtest | cpu_per_frame | 92.31 / 86.64 | 43.44 / 40.20 | 2.13x | 2.16x |
| attend_field | vtest | s2_clusters | 8.79 / 8.14 | 3.25 / 3.03 | 2.71x | 2.68x |

**OpenCV and OpenMP pinned to 18 threads**, A = baseline binary, B = new, interleaved, 2 processes each (wall / CPU / Gabor bank / second-stage clusters; median / min ms):

| config | input | metric | A median/min | B median/min | speed-up (median) | speed-up (min) |
|---|---|---|---|---|---|---|
| default | still640_fruits | wall_per_frame | 102.55 / 100.47 | 28.86 / 18.16 | 3.55x | 5.53x |
| default | still640_fruits | cpu_per_frame | 202.33 / 193.96 | 90.07 / 67.95 | 2.25x | 2.85x |
| default | still640_fruits | gabor_banks | 16.94 / 16.23 | 0.39 / 0.29 | 43.98x | 56.31x |
| default | vtest | wall_per_frame | 103.97 / 96.31 | 22.99 / 8.90 | 4.52x | 10.82x |
| default | vtest | cpu_per_frame | 208.59 / 167.84 | 85.78 / 57.90 | 2.43x | 2.90x |
| default | vtest | gabor_banks | 28.14 / 25.33 | 0.47 / 0.37 | 60.46x | 69.11x |
| modern | still640_fruits | wall_per_frame | 80.26 / 73.17 | 29.29 / 12.52 | 2.74x | 5.84x |
| modern | still640_fruits | cpu_per_frame | 170.75 / 155.79 | 89.25 / 67.28 | 1.91x | 2.32x |
| modern | vtest | wall_per_frame | 79.31 / 75.50 | 12.57 / 9.80 | 6.31x | 7.71x |
| modern | vtest | cpu_per_frame | 170.75 / 156.21 | 68.92 / 60.40 | 2.48x | 2.59x |
| attend_field | still640_fruits | wall_per_frame | 89.87 / 86.91 | 21.33 / 20.14 | 4.21x | 4.31x |
| attend_field | still640_fruits | cpu_per_frame | 189.71 / 180.91 | 86.30 / 79.67 | 2.20x | 2.27x |
| attend_field | still640_fruits | s2_clusters | 4.77 / 4.49 | 2.27 / 2.12 | 2.10x | 2.12x |
| attend_field | vtest | wall_per_frame | 84.26 / 76.97 | 12.22 / 10.82 | 6.89x | 7.11x |
| attend_field | vtest | cpu_per_frame | 185.01 / 169.64 | 73.13 / 61.67 | 2.53x | 2.75x |
| attend_field | vtest | s2_clusters | 8.57 / 7.73 | 2.94 / 2.73 | 2.92x | 2.83x |

The whole `quick` run took 74 s.


## Thread scaling

New binary, 640x480 fruits (default, modern) and vtest (attend_field), median / min ms
*(under load; 1 process)*. `serial` = features one after another on the calling thread;
`concurrent` = the pipeline's thread per feature. OpenCV and OpenMP thread counts equal.


**Baseline binary**

default:

| setting | wall | cpu | features block | symmetry ms |
|---|---|---|---|---|
| cv1_omp1_concurrent | 146.52 / 124.49 | 136.18 / 124.83 | 111.02 / 89.86 | 109.3 |
| cv2_omp2_concurrent | 238.21 / 201.73 | 229.10 / 205.67 | 171.96 / 146.85 | 170.9 |
| cv4_omp4_concurrent | 101.13 / 92.43 | 126.31 / 120.87 | 73.11 / 65.67 | 73.0 |
| cv8_omp8_concurrent | 118.72 / 113.55 | 123.10 / 117.95 | 86.80 / 79.60 | 86.7 |
| cv18_omp18_concurrent | 111.29 / 107.69 | 132.42 / 125.53 | 82.74 / 74.49 | 82.5 |
| cv1_omp1_serial | 126.25 / 115.51 | 119.49 / 114.47 | 94.27 / 83.91 | 84.5 |
| cv4_omp4_serial | 125.36 / 118.38 | 127.40 / 118.57 | 92.98 / 88.10 | 86.4 |
| cv8_omp8_serial | 249.57 / 131.84 | 158.44 / 135.20 | 175.91 / 96.12 | 160.5 |
| cv18_omp18_serial | 199.29 / 142.85 | 180.84 / 158.49 | 150.21 / 106.60 | 140.8 |
| cv1_omp1_concurrent_fixed | 126.91 / 122.15 | 129.12 / 126.02 | 90.36 / 88.43 | 90.1 |

modern:

| setting | wall | cpu | features block | symmetry ms |
|---|---|---|---|---|
| cv1_omp1_concurrent | 94.95 / 91.93 | 99.42 / 97.46 | 89.02 / 86.21 | 89.0 |
| cv2_omp2_concurrent | 96.79 / 93.45 | 105.44 / 102.30 | 90.92 / 87.71 | 90.8 |
| cv4_omp4_concurrent | 97.70 / 93.99 | 113.04 / 108.41 | 91.69 / 88.72 | 91.6 |
| cv8_omp8_concurrent | 99.37 / 94.92 | 123.40 / 114.16 | 93.43 / 88.94 | 93.3 |
| cv18_omp18_concurrent | 98.14 / 94.93 | 153.15 / 128.53 | 92.53 / 89.15 | 92.4 |
| cv1_omp1_serial | 106.25 / 99.85 | 103.25 / 99.15 | 100.40 / 93.74 | 93.3 |
| cv4_omp4_serial | 104.82 / 99.30 | 121.54 / 115.78 | 98.46 / 92.88 | 91.4 |
| cv8_omp8_serial | 120.89 / 104.77 | 141.34 / 131.34 | 114.07 / 97.78 | 107.3 |
| cv18_omp18_serial | 104.52 / 102.25 | 163.27 / 153.82 | 98.34 / 96.75 | 91.5 |
| cv1_omp1_concurrent_fixed | 95.04 / 93.16 | 101.11 / 99.23 | 89.43 / 87.15 | 89.3 |

attend_field:

| setting | wall | cpu | features block | symmetry ms |
|---|---|---|---|---|
| cv1_omp1_concurrent | 99.15 / 93.83 | 102.52 / 98.19 | 87.50 / 81.27 | 87.4 |
| cv2_omp2_concurrent | 97.91 / 76.26 | 108.45 / 86.61 | 85.07 / 66.09 | 85.0 |
| cv4_omp4_concurrent | 96.29 / 93.05 | 119.65 / 112.17 | 84.45 / 80.65 | 84.4 |
| cv8_omp8_concurrent | 94.91 / 88.61 | 143.96 / 130.93 | 83.12 / 78.04 | 83.0 |
| cv18_omp18_concurrent | 93.80 / 77.78 | 176.22 / 160.87 | 82.76 / 67.22 | 82.7 |
| cv1_omp1_concurrent_fixed | 93.65 / 90.24 | 97.51 / 94.67 | 81.85 / 79.30 | 81.8 |

**New binary**

default:

| setting | wall | cpu | features block | symmetry ms |
|---|---|---|---|---|
| cv1_omp1_concurrent | 46.21 / 44.27 | 51.95 / 49.89 | 33.12 / 31.89 | 33.0 |
| cv2_omp2_concurrent | 40.22 / 29.32 | 57.88 / 55.03 | 28.47 / 18.04 | 28.4 |
| cv4_omp4_concurrent | 24.81 / 22.32 | 63.40 / 58.48 | 12.43 / 11.17 | 12.4 |
| cv8_omp8_concurrent | 22.04 / 19.71 | 75.58 / 68.61 | 11.26 / 8.60 | 11.2 |
| cv18_omp18_concurrent | 21.50 / 19.08 | 88.89 / 78.52 | 8.98 / 7.60 | 8.9 |
| cv1_omp1_serial | 51.55 / 47.80 | 51.33 / 47.79 | 38.97 / 36.34 | 33.4 |
| cv4_omp4_serial | 29.17 / 28.49 | 68.67 / 65.56 | 18.00 / 17.47 | 12.2 |
| cv8_omp8_serial | 27.27 / 25.71 | 80.57 / 76.61 | 15.36 / 14.56 | 9.2 |
| cv18_omp18_serial | 25.27 / 22.94 | 97.00 / 87.74 | 14.14 / 12.47 | 8.2 |
| cv1_omp1_concurrent_fixed | 46.00 / 43.91 | 51.61 / 49.70 | 33.22 / 31.54 | 33.1 |

modern:

| setting | wall | cpu | features block | symmetry ms |
|---|---|---|---|---|
| cv1_omp1_concurrent | 37.42 / 36.08 | 43.40 / 41.89 | 32.42 / 31.11 | 32.4 |
| cv2_omp2_concurrent | 31.60 / 20.38 | 46.02 / 41.17 | 26.89 / 15.88 | 26.8 |
| cv4_omp4_concurrent | 29.68 / 28.36 | 54.22 / 51.55 | 25.05 / 23.92 | 25.0 |
| cv8_omp8_concurrent | 28.04 / 12.57 | 65.40 / 59.06 | 23.54 / 8.12 | 23.5 |
| cv18_omp18_concurrent | 26.53 / 10.05 | 93.99 / 69.90 | 22.15 / 5.71 | 22.1 |
| cv1_omp1_serial | 38.14 / 37.30 | 38.13 / 37.29 | 33.62 / 32.87 | 28.3 |
| cv4_omp4_serial | 19.03 / 18.16 | 46.03 / 43.45 | 14.52 / 13.89 | 9.3 |
| cv8_omp8_serial | 16.84 / 16.26 | 57.96 / 56.34 | 12.46 / 12.02 | 7.0 |
| cv18_omp18_serial | 15.65 / 15.07 | 81.59 / 78.59 | 10.98 / 10.77 | 5.8 |
| cv1_omp1_concurrent_fixed | 32.23 / 32.01 | 37.48 / 37.17 | 27.90 / 27.69 | 27.8 |

attend_field:

| setting | wall | cpu | features block | symmetry ms |
|---|---|---|---|---|
| cv1_omp1_concurrent | 36.54 / 36.18 | 40.21 / 39.79 | 26.77 / 26.56 | 26.7 |
| cv2_omp2_concurrent | 26.42 / 23.97 | 48.01 / 43.36 | 16.05 / 14.31 | 16.0 |
| cv4_omp4_concurrent | 20.68 / 17.74 | 57.00 / 50.58 | 10.44 / 8.46 | 10.4 |
| cv8_omp8_concurrent | 17.72 / 16.90 | 66.66 / 64.19 | 7.42 / 6.87 | 7.4 |
| cv18_omp18_concurrent | 15.39 / 14.14 | 80.65 / 75.10 | 5.09 / 4.44 | 5.0 |
| cv1_omp1_concurrent_fixed | 39.87 / 38.66 | 44.44 / 42.78 | 29.43 / 28.46 | 29.4 |


Reading: with one thread the concurrent and serial runs coincide (the feature threads cost nothing
measurable). With more threads, concurrent extraction beats serial by about 10 ms in the default
profile (other features hide behind symmetry), and CPU time grows (default 52 ms at 1 thread to 89 ms
at 18): extra threads buy latency with CPU. Interaction of the std::thread spawn with OpenCV's pool and
OpenMP: no oversubscription penalty is visible; wall time does not get worse at 18 threads, while the
`cv1_omp1_concurrent_fixed` row (OpenCV on one thread inside each feature thread) shows the
concurrency alone (46 vs 51 ms serial in default).

## Step-3 estimates (measured, not built)

### (a) Cost against working resolution, each feature alone, median ms *(under load, 2 processes)*

| feature | 160x120 | 320x240 | 640x480 | 1080p | roi128 |  (median / min ms, feature alone)
|---|---|---|---|---|---|
| color | 0.11 / 0.08 | 0.32 / 0.28 | 0.93 / 0.79 | 4.31 / 3.88 | 0.09 / 0.08 |
| intensity | 0.02 / 0.02 | 0.07 / 0.06 | 0.14 / 0.11 | 0.44 / 0.40 | 0.02 / 0.01 |
| orientation | 0.22 / 0.17 | 0.68 / 0.57 | 2.12 / 1.83 | 9.09 / 7.81 | 0.19 / 0.17 |
| eccentricity | 0.58 / 0.44 | 1.91 / 1.59 | 2.90 / 2.67 | 8.89 / 8.32 | 0.43 / 0.32 |
| symmetry | 3.17 / 2.22 | 9.28 / 6.77 | 10.71 / 8.57 | 15.51 / 13.64 | 3.18 / 2.20 |
| color-munsell | 0.80 / 0.70 | 2.35 / 2.03 | 3.14 / 2.86 | 9.23 / 8.80 | 0.66 / 0.57 |
| onset | 0.10 / 0.08 | 0.30 / 0.23 | 0.91 / 0.66 | 3.70 / 2.26 | 0.10 / 0.08 |
| spectral-residual | 0.16 / 0.14 | 0.17 / 0.14 | 0.31 / 0.22 | 1.02 / 0.74 | 0.11 / 0.09 |
| frequency-tuned | 0.17 / 0.14 | 0.59 / 0.50 | 1.48 / 1.12 | 7.16 / 5.86 | 0.15 / 0.13 |
| boolean-map | 2.89 / 2.73 | 6.32 / 5.78 | 7.63 / 6.61 | 13.18 / 11.88 | 2.40 / 2.12 |
| image-signature | 0.20 / 0.18 | 0.23 / 0.19 | 0.40 / 0.34 | 1.64 / 1.46 | 0.15 / 0.12 |
| phase-spectrum | 0.23 / 0.19 | 0.26 / 0.21 | 0.46 / 0.36 | 1.66 / 1.48 | 0.21 / 0.17 |
| minimum-barrier | 1.49 / 1.34 | 2.02 / 1.83 | 2.92 / 2.75 | 9.42 / 8.58 | 1.88 / 1.75 |
| face | 1.14 / 0.85 | 3.94 / 2.97 | 13.94 / 12.71 | 73.29 / 64.17 | 1.29 / 0.89 |


Features that already cap their working size are flat: symmetry (256), boolean-map (256),
minimum-barrier (256), image-signature and phase-spectrum (64), spectral-residual (64), munsell and
eccentricity (256 on the modern track). The ones that scale with pixels: face (14 ms at 640x480, 73 ms at
1080p, 1.1 ms at 160x120), orientation, colour, frequency-tuned, onset.

### (b) Multi-rate channels

After the optimisations the stage-1 critical path is no longer one feature. In `modern` at 640x480,
one thread: symmetry 33 ms of 43 ms CPU per frame. Running symmetry every 3rd frame and holding the
map saves 2/3 x 33 = 22 ms CPU per frame (51%). In wall terms with enough cores the saving is small
(symmetry 5 to 9 ms against colour/eccentricity 3 ms), so multi-rate pays on CPU/energy, not
latency. For `default` at 1080p, orientation (9 ms) and eccentricity (9 ms) are the next ones.
Face, if enabled, is the best candidate: 14 to 73 ms at k = 3 to 5 gives 10 to 60 ms per frame.

### (c) Foveated (ROI) computation: 128x128 ROI against 640x480 and 1080p

Ratio full 640x480 : ROI128 from the table: colour 10x, intensity 7x, orientation 11x, frequency-tuned 10x,
onset 9x, face 11x (57x against 1080p), munsell 4.8x, eccentricity 6.7x. **Capped features gain little**:
symmetry 3.4x, boolean-map 3.2x, minimum-barrier 1.5x: their cost is a fixed budget per call
(they already run on a 256 px copy), so ROI computation does not pay; a lower-resolution run does.
At k = 3 ROIs of 128x128 the high-resolution channels (face, orientation, colour) cost ~3/11 = 27%
(640x480) or ~3/57 = 5% (face at 1080p) of the full-frame cost, plus the cost of the coarse pass.

### (d) Temporal coherence on vtest (403 frame pairs)

| change threshold (grey levels of 255) | pixels changed, median | 16x16 tiles touched (+1 tile margin), median | mean |
|---|---|---|---|
| 4 | 4.1% | 70% | 72% |
| 8 | 2.2% | 37% | 38% |
| 16 | 1.5% | 16% | 16% |
| 32 | 1.1% | 13% | 13% |


Reading: at a 16-grey-level change threshold 1.5% of pixels change and 16% of the 16x16 tiles (with
a one-tile margin) are touched, so a tile-wise recompute could skip up to ~84% of tiles; at 8 levels
37% are touched; at 4 levels (sensor noise) 70%. This is an upper bound: symmetry's reach (radius up
to 15 px at 3 scales) and global min-max normalisation widen what must be recomputed.

### Recommendation

1. Stop here on first-stage per-frame cost for the shipped profiles: the frame is now ~15 to 40 ms (see
   table) from ~100 to 260 ms. The next largest item is the second stage at high resolution and NMS.
2. If the argument "attention saves compute" is the point of the work, the strongest evidence-backed lever
   is *foveated recognition-class channels* (face, high-resolution orientation/colour): 10 to 57x cheaper
   on an ROI. Do not foveate the capped features.
3. Temporal tile skipping has the highest ceiling for video (63 to 84% of tiles static) but needs the
   normalisation and the symmetry reach handled; prototype with onset-gated tiles on the cheap channels first.
4. Multi-rate symmetry (every 3rd frame) halves CPU in `modern`; cheap to try, needs a stale-age rule in
   fusion.

## Next, ranked

0. Give the features one shared thread pool, so that no feature depends on winning OpenCV's
   (see the addendum), and symmetry stops starting threads for every band of every frame.
1. NMS selection takes 12.7 ms at 640x480 stills against 1.4 ms on vtest: find out why (peak count?
   `distanceTransform`/dilation on the full mask) before anything else in `selection`.
2. Neural-field selection: time the DoG `filter2D` (41x41 at 128 px, up to 50 cycles) and the per-frame
   border-suppression loop; cache the border map by size. Decide on separable filtering only with a golden
   regeneration plan, since it is not bit-identical.
3. Gabor energy stage of symmetry (24 DFT-based 21x21 filters per scale, ~20 ms single thread of the 33 left):
   share one forward FFT across orientations and keep the kernels' spectra cached.
4. Run the face channel, when enabled, on a downscaled frame at a lower rate.
5. Onset is not run-to-run reproducible with more than one OpenCV thread (1 ulp). Find the kernel and
   decide whether reproducibility matters for the experiments (it does for any hash-based regression test).
6. Fix the stale CMake warning ("symmetry feature will run sequentially" mentions OpenMP, which only stereo uses).
7. `Frame::compute_pyramids` builds an RGB float pyramid even when no feature reads it (not measured as
   significant: pyramid stage 0.6 ms at 640x480, 4 ms at 1080p).

## Edits to `docs/PERFORMANCE.md`

Applied on 2026-12-29, as its section "Current performance (2026-12)": the untimed per-frame work
is named (Gabor banks and the second stage; `PipelineTiming::ns` and `second_stage_timing()` now cover
them), "caching Gabor banks across frames" is withdrawn as a candidate (responses depend on the image;
the fix was skipping unread levels), the per-profile figures are given, and it is noted that symmetry,
not the feature count, sets the stage-1 latency and that stage-1 outputs are reproducible only to one
unit in the last place with more than one OpenCV thread.

## Files

Benchmark: `examples/bench_pipeline.cpp` (`build/bench_pipeline`, `help_bench_pipeline` test);
driver `tools/bench_all.py`, tables `tools/bench_table.py`. Instrumentation: `PipelineTiming::ns`,
`AttentionSystem::second_stage_timing()`, `AttentionPipeline::set_serial_features()`. Changes:
`src/core/frame.cpp`, `src/features/symmetry_feature.cpp`, `src/features/orientation_feature.cpp`,
`src/system/attention_system.cpp`. Test: `tests/test_alt_features.cpp`.
