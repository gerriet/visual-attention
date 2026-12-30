# Performance

Where the first stage spends its time, what a local branch does about it, and
what to do next. The branch is `perf/first-stage`
(`.worktrees/perf-first-stage`). Its own report, with every table,
is `docs/PERFORMANCE_2026-12.md` in that worktree.

The static audit ([appendix/03_features_perf.md](appendix/03_features_perf.md))
only estimated costs. This document replaces its estimates with measurements,
and lists where the estimates were wrong.

## Summary

- Before: 67 to 90 ms per frame at 640×480 to 768×576 for every profile, 147
  to 192 ms at 1080p, and no gain from more cores. One feature, symmetry, was
  the whole critical path, on a single core.
- The branch: **30 to 38 ms on one thread, 2.0 to 3.0 times faster**, with
  identical fixations and scanpaths in my comparison and symmetry maps that
  differ by at most 3.6e-7.
- On all cores the branch is 6 to 26 ms (2.6 to 8 times faster), and which end
  of that range a run gets is partly luck: symmetry's parallel loop falls back
  to serial whenever another feature thread is inside OpenCV at that moment. A
  ten-line patch found at the end of this review removes the luck: **7 to 16 ms
  on all cores in every run** at 640×480 to 768×576, with identical output
  ([below](#the-all-core-figure-is-a-race)).
- At 1080p on one thread: the default profile 147 → 45 ms and the attend
  profile 192 → 49 ms. The two worst stages there fall from 82 to 7 ms (Gabor
  bank) and from 128 to 12 ms (second-stage segmentation).
- The controller is still not cheap next to a cheap recogniser: on the same
  video, 30 ms on one thread and 8 ms on all cores with the patch, against 9 ms
  for a full-frame HOG pass.

## Method

A new benchmark binary, `build/bench_pipeline` (`examples/bench_pipeline.cpp`),
times each stage and each feature with a monotonic clock, reports process CPU
time per frame, and hashes every feature map, the saliency map, the peaks and
the scanpath, so that two binaries can be compared for identical output.
`tools/bench_all.py` drives it: each case is one process with at least 15 timed
frames after warm-up, before and after are interleaved, and thread counts are
pinned. The pipeline itself now records the same stages
(`PipelineTiming::ns`, `AttentionSystem::second_stage_timing()`).

The agent took its measurements while other experiments loaded the machine.
The figures below are from my reruns afterwards, on the otherwise idle machine
(18 cores, 6 fast and 12 slower; load average 4 to 6). Rows for the default,
modern and attend_field profiles at 640×480 and on `vtest.avi` come from the
branch's driver, three processes of the baseline binary interleaved with three
of the new one (`21_perf_quick_quiet_machine.json`, see
[appendix/](appendix/)). The rows for the attend profile with its second stage,
the 1080p rows and the all-core repeats were run by hand with the same two
binaries and are not in a file.

## Where the time went

1. **Symmetry was the whole critical path of every profile.** About 62 ms per
   frame whatever the image size (it works at a fixed size), against 0.2 to
   11 ms for every other feature, and on one core: CPU time equalled wall time.
   Two thirds of the busy samples were inside OpenCV's DFT. `filter2D` switches
   to a DFT for large kernels, and symmetry filters with 21×21 Gabor kernels
   and with dense box kernels of 40 to 60 px that have only a few dozen
   non-zero taps.
2. **The Gabor bank in the default profile**: 14 ms at 640×480, 24 ms at
   768×576 and 82 ms at 1080p, more than half of that frame. It ran serially
   before the feature threads started, filtered two pyramid levels no feature
   reads, and was not included in the pipeline's own timers. This is the
   "untimed work" that `docs/PERFORMANCE.md` could not account for.
3. **Second-stage segmentation** under `--attend`: 7 to 20 ms on `vtest.avi`
   depending on the profile, and 128 ms at 1080p. For each cluster it built a
   full-frame mask and took four to eight full-frame means.

What was not a problem, although the audit suspected it: starting a thread per
feature per frame (not measurable), rebuilding the symmetry kernels each frame
(0.02 ms), the per-frame log line (0.01 ms), repeated colour conversions
(under 0.3 ms), and the Munsell loop (3 ms, not the 30 to 60 ms estimated).

## What the branch changes

| Change | Output | Effect |
|---|---|---|
| The Gabor bank skips levels no feature reads, builds its kernels once, and filters concurrently | bit-identical | bank time down 11 to 17 times on one thread |
| Symmetry builds its kernels once and filters its orientations concurrently | bit-identical | wall time only; same CPU |
| Symmetry applies its box kernels as sparse shifted sums instead of a DFT | **not bit-identical**: largest difference 3.6e-7 on maps in [0, 1]; all goldens pass unchanged | symmetry 62 → 26 ms on one thread |
| Second-stage means are taken inside each cluster's bounding box | bit-identical | segmentation at 1080p 128 → 12 ms on one thread |

**Wall time per frame, median, in ms** (baseline → branch):

| Profile | Input | One thread | All 18 cores |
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

| Stage, one thread | Baseline | Branch |
|---|---|---|
| symmetry | 62 ms | 26 to 27 ms |
| Gabor bank (default profile, 640×480 / 768×576) | 14 / 24 ms | 1.1 / 1.4 ms |
| second-stage clusters (attend_field, `vtest.avi`) | 7.2 ms | 2.6 ms |
| Gabor bank at 1080p | 82 ms | 7.2 ms |
| second-stage clusters at 1080p (attend) | 128 ms | 11.6 ms |
| CPU time per frame, default profile, all cores | 257 ms | 82 ms |

Two things to read from this. The baseline gained nothing from more cores and
burned three times the CPU when given them (257 against 91 ms). And on one
thread symmetry is still 26 of the 30 ms.

### The all-core figure is a race

Three all-core rows above show a best process far below the median. Repeating
them on the idle machine showed that this is not noise. A process is fast or
slow for nearly its whole run, and for some cases almost always slow:

| All cores, wall ms per frame, five processes each | Branch | Branch with the patch below |
|---|---|---|
| default, `vtest.avi` | 22.9, 22.8, 8.1, 23.0, 15.3 | 7.8, 7.9, 7.8, 7.8, 7.9 |
| default, 640×480 still | 15.0, 16.3, 14.9, 15.2, 15.0 | 15.8, 15.8, 16.0, 15.9, 15.9 |
| modern, `vtest.avi` | 9.1, 9.0, 9.1, 9.0, 9.1 | 10.0, 10.0, 10.0, 10.0, 10.1 |
| modern, 640×480 still | 26.0, 26.1, 26.1, 26.1, 26.1 | 10.7, 10.8, 10.8, 10.7, 10.8 |
| thesis attend profile, first stage only, `vtest.avi` | 6.1, 6.2, 6.2, 6.2, 6.1 | 7.2, 7.3, 7.2, 7.2, 7.1 |
| attend, with second stage, `vtest.avi` | 22.9, 22.8, 23.0, 22.9, 23.0 | 7.8, 7.9, 7.7, 7.8, 7.9 |
| default, 1920×1080 still | 20.8, 20.3, 20.8, 20.2, 20.4 | 21.5, 21.6, 21.5, 21.5, 21.6 |
| attend, with second stage, 1920×1080 still | 24.4, 23.9, 24.4, 24.1, 23.9 | 24.5, 24.6, 24.6, 24.6, 24.6 |

The cause, as far as I can establish it. The branch spreads symmetry's
orientations with `cv::parallel_for_`. As I know OpenCV's implementation, it
runs such a loop serially whenever any other thread of the process is already
inside one; the rule is meant for nested loops and is process-wide. I did not
read its source on this machine. The pipeline extracts every feature on its own
thread, and most features call OpenCV functions that open short parallel
regions. So symmetry's loop would lose that race in many runs and execute
serially: about 20 ms where 4 ms was available. The measurements fit: with
symmetry as the only feature the loop always takes the fast path (5.8 ms per
frame in four of four processes); the OpenMP thread count and wait policy make
no difference; and giving the loop its own threads removes the slow mode.

The patch, `appendix/patches/symmetry_own_threads.patch`, gives symmetry's two
loops their own threads, one per orientation, and keeps them sequential when
OpenCV is set to one thread. Checked in a throwaway copy of the combined tree
(`integration/fix-perf-fusion`): all 70 tests and the 116 Python tests pass,
and every output hash (each feature map, saliency, peaks, scanpath) is
identical on ten cases, apart from the onset map's own run-to-run variation
described below. It applies cleanly to `perf/first-stage` and to
`integration/fix-perf-fusion`; I left both branches as they were tested.

It costs about 1 ms where the race was being won, because it starts threads
for every band of every frame. A small persistent pool would remove that. The
1080p rows do not move: there the time is in the features that scale with
pixels, not in symmetry. The same trap waits for any other feature that uses
`cv::parallel_for_` from a feature thread, and the Gabor bank avoids it only
because it runs before the feature threads start.

**What I verified.**

- All 66 tests of the branch pass in my rerun (the 65 of the baseline and a help
  test for the new binary). No golden was regenerated and no thesis config
  changed.
- Fixation positions are identical between the baseline and the branch on 12
  still-image cases (default, modern, thesis and attend profiles on three
  images); the saliency maps differ by at most one step of the 16-bit output.
- Second-stage scanpaths are identical on 80 frames of `vtest.avi` for
  `configs/attend.yaml` and `configs/thesis/attend.yaml` (same frame, label,
  position and box on 80 of 80).
- The branch's own hash comparison (`bench_all.py equiv`) against the baseline
  reports 138 of 156 cases as different. That is the sparse-sum change:
  every profile that uses symmetry now differs in the last digits, and the hash
  cannot tell 1e-7 from a real change. In the case I opened, every feature map
  other than symmetry hashes the same. The "bit-identical" entries in the table
  above are the agent's, from builds before the sparse-sum change went in; I
  could not repeat them on the final binary. If you want hash equality as a
  regression check, keep the sparse sums behind an option, or compare maps with
  a tolerance.

One finding beside the point of speed: **the baseline is not reproducible from
run to run with more than one OpenCV thread.** The onset map differs by one unit
in the last place between identical runs. It does not change a fixation in any
test, but it means hash-based regression checks must pin OpenCV to one thread,
and it is worth finding the kernel responsible.

## What this means for the cost argument

The H2 controls ([EXPERIMENTS.md](EXPERIMENTS.md)) charge the controller for
the first time. On `vtest.avi`, 100 frames, on the idle machine (my own two
runs of the `exp/h2-controls` binary, which reports detector and controller
time separately, and the benchmark runs above):

| | ms per frame |
|---|---|
| HOG person detector on the whole frame, every frame | 8.9 |
| the same on every 8th frame (8.9 / 8, not measured) | 1.1 |
| attention-gated: detector on attended regions (9% of the pixels) | 0.9 |
| attention-gated: saliency pipeline and second stage, baseline | 83.7 |
| the same with this branch, one thread | 30 |
| the same with this branch, all cores | 23 in most runs, 7 in some |
| the same with the patch above, all cores | 7.8 |

Gating saves 8 ms of detector time per frame and, before this branch, spent 84
to do it. With the branch and the patch the controller costs about one
full-frame pass of this detector on all cores, and more than three on one
thread. So the speed-up changes the argument from hopeless to open, and it
stays true that attention can only pay for a recogniser that costs far more
than the controller: tens of milliseconds per region and upward, which is where
learned recognisers and language models are. That is the case to test
([ROADMAP.md](ROADMAP.md), step 4).

## What to do next

First, apply the patch above, or better, give the features one shared pool so
that no feature depends on winning OpenCV's.

Then, ranked by measured size. The first two are loose ends, the rest are the
ideas that use the second stage to save work in the first
([OPPORTUNITIES.md](OPPORTUNITIES.md), step 7). The figures in this list are
the agent's and were taken while the machine was loaded, so read the ratios and
not the milliseconds.

1. **NMS selection takes 12.7 ms on 640×480 stills and 1.4 ms on video
   frames.** Unexplained. Find out before touching anything else in selection.
2. **Time the neural field separately** (a 41×41 kernel at 128 px, up to 50
   cycles) and cache its border map. A separable filter would not be
   bit-identical in a 50-cycle iteration, so it needs a decision about goldens.
3. **Share one forward FFT across symmetry's orientations.** By the agent's
   estimate about three fifths of what symmetry still costs on one thread
   (26 ms on the quiet machine).
4. **Move the face detector out of the first stage.** It is the one channel
   whose cost grows with the frame: 14 ms at 640×480, 73 ms at 1080p, 1.3 ms on
   a 128×128 region. As a stage-1 feature it runs on the whole frame every
   frame, which is the opposite of gating. As a scheduled recogniser on attended
   regions it costs 11 to 57 times less per call.
5. **Foveate the channels that scale with pixels, not the capped ones.** On a
   128×128 region against 640×480: colour 10×, orientation 11×, onset 9×,
   eccentricity 6.7×, Munsell 4.8×. Symmetry, boolean-map and minimum-barrier
   already work on a 256 px copy and gain 1.5 to 3.4×.
6. **Channels at different rates.** Symmetry every third frame halves the CPU of
   the modern profile (symmetry is 33 of its 43 ms, so two frames in three
   skipped save 22). With enough cores it saves little latency,
   so this is a CPU and energy saving. It needs a rule in fusion for a map that
   is a frame or two old, and fusion on a fixed scale
   ([BUGS.md](BUGS.md) 1.2).
7. **Recompute only where something changed.** On `vtest.avi`, with a change
   threshold of 16 grey levels, 1.5% of the pixels change between frames and
   16% of 16×16 tiles are touched; at 8 levels 37%; at 4 levels, which is
   sensor noise, 70%. So up to five sixths of the tiles could be skipped on a
   fixed camera. This is an upper bound: symmetry's reach and any global
   normalisation widen what must be recomputed.

## Reproduce

```bash
cd .worktrees/perf-first-stage
cmake --build build -j
python3 tools/bench_all.py quick --bin-a <baseline bench_pipeline> --bin build/bench_pipeline   # before and after
python3 tools/bench_all.py equiv --bin-a <baseline bench_pipeline> --bin build/bench_pipeline   # identical output?
python3 tools/bench_all.py all --repeats 7                                                      # every table of the branch report
```

The baseline binary is the same benchmark built without the four
optimisations, which live in three files (revert `src/core/frame.cpp`,
`src/features/symmetry_feature.cpp` and `src/system/attention_system.cpp` in a
copy of the branch). The one used
here is kept as `build/bench_pipeline_baseline` in that worktree.
