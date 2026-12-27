# H2 controls, redone (exp/h2-controls)

*Track: **modern** (docs/adr/0005). First pass on development clips — not a
confirmatory run. Written 2026-12-25. Sections 1-4 (what was wrong, design,
predictions) were written before any comparison between arms was run; section 4
is frozen and later changes go in the dated "after the fact" notes at the end.*

*Added to `main` on 2026-12-27 as the record behind the H2 row of
[STATUS.md](STATUS.md). Where the wording proposed in this document and that
table differ, STATUS.md is the current statement. The controllers, the cost accounting and the harness described here are on the branch
`exp/h2-controls`, which is not part of `main` and was unpublished at the time of
writing, so the commands under "Reproduce" need that branch; the files under
`results/` are not in the repository. The text was written by the AI agent
that ran the experiment during the December 2026 audit ("I" is that agent).
Apart from this note, one path in section 5 and the addendum in section 10,
it is unchanged.*

**H2** (docs/GATED_RECOGNITION.md): *recognition restricted to attended ROIs
reaches near-full-frame accuracy at a fraction of the compute.*

## 1. What was wrong with the published controls

The "controls" section of docs/GATED_RECOGNITION.md reports attention 0.609
windowed recovery at 0.075 of the pixels, "random" 0.464 at 0.155, "motion"
0.000. Four problems, in order of weight.

1. **The "random ROI floor" is not random.** `--attend` never reads the
   pipeline's selected peaks: the second stage segments the fused saliency map
   (`AttentionSystem::segment()`), object files are built from those segments
   and the `exploration` behavior picks the focus among them. The
   `selection: random` strategy in `configs/control_random_roi.yaml` therefore
   changes nothing. Runtime proof (40 frames of vtest, `--process-cadence frame`,
   hog-person): the scanpath of `control_random_roi.yaml` with `seed: 0`, with
   `seed: 12345` and with `selection: nms` are identical (same foci, same
   boxes, same ROIs, same detections; only the order of HOG's detection list
   within one frame differs between runs). The control config also has no
   `features:` block, so it ran the *default* feature set against
   `attend.yaml`'s tuned stack: the published "floor" is an untuned bottom-up
   saliency arm, compared with the tuned one. The 0.464 says "an untuned
   saliency stack recovers 76% of what the tuned one does", not "chance
   recovers 76%".
2. **Compute was charged to the detector only.** The saliency pipeline plus
   second stage, which the gated arm needs to decide where to look, was charged
   zero. "A fraction of the compute" was never measured.
3. **No temporal-subsampling control.** Recovery is scored within ±15 frames
   against the full-frame detector's own detections, so a full-frame detector
   run on every 16th frame (about 6% of the pixels) is a competitor the study
   never ran.
4. **The "motion" arm is not a motion-gating baseline.** It is the `onset`
   feature (rectified change of edge energy) pushed through the saliency
   segmenter; it scored 0.000 because its boxes sit on motion edges, not
   because frame differencing cannot find people. The standard baseline for a
   fixed camera is background subtraction plus connected components.

Smaller ones: the reference set is the full-frame detector's own detections
(false positives included), scored per detection rather than per track; n = 1
clip.

## 2. Design

All arms run the same detector (`hog-person`, confidence floor 0.2) through the
same binary; they differ only in *which pixels the detector is given* and in
what that decision costs. New, all opt-in (`--attend`):

| arm | how |
|---|---|
| `full-k{1,3,8,16,32}` | `--controller none --process-cadence full-frame --process-stride k`: detector-only, whole frame every k-th frame, **no saliency pipeline** (costed "as deployed"); ⌈N/k⌉ detector runs |
| `attention-{frame,dwell}` | the published system (`configs/attend.yaml`, `exploration`), cadence `frame` or `dwell` |
| `randblob-{frame,dwell}` | same pipeline, same segmentation, same object files; the focus is drawn uniformly among the current object files (`--behavior random --seed s`, held 3 frames like exploration). Isolates "which blob" from "blob-shaped ROI". 5 seeds |
| `randwin-{frame,dwell}` | `--controller random-window --window-schedule csv --seed s`: the attention arm's schedule is replayed (same frames, same ROI width/height, one per firing) at uniformly random positions in the frame. Detector pixels match the attention arm by construction. This is the chance floor. 5 seeds. Needs no saliency pipeline, so its controller cost is zero (an oracle schedule: it is a floor, not a deployable arm) |
| `mog2` / `mog2-1` | `--controller mog2`: `cv::BackgroundSubtractorMOG2` (500 frames, var 16, shadows off the mask) at ≤320 px width, 3×3 open, 7×7 close, connected components, minimum area `min_cluster_size` native pixels, same 25% ROI margin; every frame; `mog2` keeps the 8 largest components per frame, `mog2-1` the largest only (the attention arm's one-ROI-per-frame budget) |

The random generators are reset at the start of each run, so a run is
reproducible per seed (tests/test_h2_controls.cpp).

**Cost accounting.** Each run reports, in the `processing` block of the
scanpath JSON (docs/INTERCHANGE_FORMAT.md): `detector_pixels`, `detector_ms`
(the processors), `controller_ms` (everything else the arm needs to decide
where to run them: stage 1 + stage 2 for attention arms; MOG2 for the motion
arm; random-window and strided full-frame pay nothing), `total_ms`, plus
`frames`, `frame_pixels`, `detector_calls`, `controller`. Frame decode and
per-frame callbacks are excluded for every arm.

**Scoring** (`eval/gated_recognition.py --controls`):

- (i) the study's own windowed recovery of the full-frame-every-frame
  detections (`full-k1`) at ±15 and ±5 frames, IoU ≥ 0.3;
- (ii) on MOT15 (ground-truth person tracks): **per-track recall** — a GT track
  is recovered in a 1-second window (frame rate: PETS09 7, KITTI-17 10, TUD 25,
  ADL/Venice 30; non-overlapping windows) if at least one detection in the same
  frame matches one of its boxes at IoU ≥ 0.3 (also 0.5); recall is averaged
  over the windows each track is present in, then over tracks. **Precision** of
  emitted detections: share matching any GT box of the same frame (all GT with
  conf = 1 count, including small and occluded people). A secondary
  `recall_large` restricts the GT boxes to height ≥ 80 px, because HOG cannot
  see small people and they dilute every arm equally.
- Unit of analysis = clip. Per-clip tables, and paired per-clip differences;
  no CI is claimed at n = 6. Random arms: mean ± sd over 5 seeds.

**Clips.** `data/samples/video/vtest.avi` (300 frames, self-relative scoring
only, no GT) and six MOT15 train sequences (first 200 frames each; TUD-Campus 71 and KITTI-17 145
in full): PETS09-S2L1, TUD-Stadtmitte, TUD-Campus, ADL-Rundle-6, Venice-2,
KITTI-17. The "cluttered multi-pedestrian" set for P1 is fixed now:
PETS09-S2L1, TUD-Stadtmitte, ADL-Rundle-6, Venice-2. KITTI-17 has a moving
camera; the "static-camera" set for P4 is every clip but KITTI-17.

**Timing protocol.** Wall-clock on a shared 18-core machine is noisy. The
deterministic arms (attention, full-k*, mog2*) are run 3 times and the median
`*_ms` is reported; random arms report the mean over their 5 seeds. Accuracy is
identical across repeats (checked). Re-run with `--jobs 1` on a quiet machine
for clean timing.

## 3. Disclosure of what I had seen before writing the predictions

Before writing section 4 I ran 100-frame smoke runs on vtest to check that the
new arms work. They showed the attention arm's controller at roughly 88 ms per
frame on this (loaded) machine against roughly 1 ms per frame of detector time
on its small ROIs, and a full-frame HOG pass at roughly 9 ms per frame, so
I knew P1 was likely to fail on cost. I had not looked at any accuracy number
of any arm.

## 4. Predictions (frozen)

What I expect before running: the reviewers' prior — **P1 and P4 fail** for a
HOG detector on mostly fixed cameras — and, given the smoke-run costs, I expect
P1 to fail decisively, because attention's controller costs several times a
full-frame HOG pass. I expect attention to beat random-window (P2) because the
random windows land on background most of the time, and to beat random-blob
(P3) by less than it beats random-window, possibly within seed noise.

- **P1.** At equal TOTAL wall-clock (controller included), attention-gated
  recognition has higher per-track recall than strided full-frame on the
  cluttered multi-pedestrian clips. *Operationalised:* per clip, take the
  strided full-frame arm with the largest total ms that does not exceed the
  attention arm's total ms (k = 1 if it is affordable). *Falsified* if that
  strided arm has equal or higher per-track recall (IoU 0.3) on most
  (≥ 3 of 4) cluttered clips. Primary attention cadence: `frame`; `dwell` is reported.
- **P2.** Attention-gated beats random-window at matched detector pixels by a
  margin larger than the seed-to-seed sd (mean difference > sd of the random
  arm, > 0). *Falsified* otherwise on most clips (≥ 4 of 6 MOT15 clips).
- **P3.** Attention-gated beats random-blob by the same rule (difference >
  seed sd, > 0). If not, the saliency ranking adds nothing beyond the
  segmentation.
- **P4.** Attention-gated beats MOG2 gating on recall per total ms.
  *Falsified* if MOG2 (either variant) matches or beats it, recall per total
  ms, on most (≥ 3 of 5) static-camera clips.

Verdicts use per-track recall at IoU 0.3 on the MOT15 clips, all GT. vtest has
no GT and is reported self-relatively (windowed recovery ±15) and is not part
of the verdict counts.

---
*Everything below was written after the runs.*

## 5. Results

Run: `eval/gated_recognition.py --controls --out results/h2_controls --jobs 5`
(2066 s; vtest 300 frames, MOT15 first 200 frames, 5 seeds, 3 timing repeats).
Raw: `results/h2_controls/summary.json` (gitignored). Figure:
`docs/images/h2_controls_tradeoff.png`.

**All ms figures were measured under heavy load** (load average 125-165 on 18
cores, other jobs running, 5 parallel CLI runs with full OpenMP teams; the
timing-repeat medians do not remove that). Treat ms as ordering and rough
ratio, not as values; **pixel fractions and recall are load-independent**. The
controller/detector *ratio* is the least load-sensitive part, but it was not
verified on a quiet machine: see section 9 for the re-measure command.

### 5.1 Headline: mean over the six MOT15 clips (per-clip table below)

| arm | per-track recall @IoU0.3 | detector pixels (of full-k1) | total ms/frame (median over clips, under load) |
|---|---|---|---|
| full-frame, every frame (k=1) | 0.71 | 1.00 | 36 |
| full-frame, every 3rd | 0.64 | 0.34 | 11 |
| full-frame, every 8th | 0.58 | 0.13 | 4 |
| full-frame, every 16th | 0.48 | 0.07 | 2 |
| full-frame, every 32nd | 0.34 | 0.04 | 1 |
| **attention (frame)** | **0.34** | 0.13 | **163** |
| attention (dwell) | 0.28 | 0.06 | 159 |
| random blob (frame), 5 seeds | 0.20 | 0.12 | 161 |
| random window (frame), 5 seeds | 0.32 | 0.13 | 3 |
| random window (dwell), 5 seeds | 0.25 | 0.06 | 2 |
| MOG2 gate, 8 ROIs | 0.62 | 0.50 | 33 |
| MOG2 gate, 1 ROI | 0.47 | 0.14 | 9 |

Plainest reading: at the same detector pixels (0.13) attention-frame (0.34)
sits at about the same recall as a random window (0.32) and well below a
full-frame detector run every 8th frame (0.58); and it costs several times
more total time than running the detector on every frame.

### 5.2 Per-clip table, per-track recall @IoU 0.3 / @0.5 (precision @0.3), pixel fraction

(`recall_large` and the full table incl. detector/controller/total ms are in
summary.json and in `results/h2_controls/run.log`.)

| clip (fps, GT tracks) | full-k1 | full-k8 | attn-frame | attn-dwell | randblob-frame | randwin-frame | mog2 | mog2-1 |
|---|---|---|---|---|---|---|---|---|
| PETS09-S2L1 (7, 8) | .23 / .00 (.24) | .08 (px .13) | .18 / .08 (.64) px .08 | .12 px .03 | .08±.04 px .09 | .04±.01 px .08 | .78 / .54 px .31 | .43 px .05 |
| TUD-Stadtmitte (25, 10) | .81 / .28 (.74) | .79 px .13 | .56 / .10 (.77) px .20 | .49 px .10 | .61±.14 px .19 | .66±.03 px .20 | .55 / .18 px .63 | .39 px .08 |
| TUD-Campus (25, 8) | .88 / .58 (.94) | .79 px .13 | .10 / .00 (.67) px .13 | .00 px .05 | .25±.10 px .24 | .02±.02 px .13 | .77 / .65 px .76 | .77 px .13 |
| ADL-Rundle-6 (30, 13) | .91 / .73 (.62) | .72 px .13 | .79 / .50 (.61) px .20 | .78 px .12 | .14±.07 px .04 | .78±.01 px .20 | .81 / .60 px .64 | .70 px .41 |
| Venice-2 (30, 15) | .79 / .45 (.48) | .65 px .13 | .14 / .05 (.39) px .03 | .08 px .01 | .03±.04 px .02 | .17±.05 px .03 | .16 / .06 px .11 | .16 px .03 |
| KITTI-17 (10, 9) | .62 / .49 (.82) | .43 px .13 | .27 / .22 (.70) px .14 | .21 px .07 | .07±.07 px .11 | .21±.03 px .14 | .66 / .51 px .54 | .35 px .13 |

Self-relative scores (study's own metric: windowed recovery ±15 / ±5 of
`full-k1` detections, IoU 0.3), vtest 300 frames: attention-frame 0.570 / 0.420
at 0.078 of the pixels (the published 0.609 / 0.075 on a slightly different
code path of the same config); attention-dwell 0.499 at 0.032; **random
window 0.283±0.059 (frame) and 0.143±0.027 (dwell)** at the same pixels;
random blob 0.383±0.051 (frame, 0.110 px) and 0.267±0.076 (dwell, 0.055 px);
**full-frame every 16th frame 0.759 at 0.063 px, every 8th 0.933 at 0.127 px**;
MOG2 0.772 at 0.340 px, MOG2-1 0.389 at 0.051 px. On the study's own metric
the strided full-frame control dominates attention on both axes.

Scored against ground truth, `full-k1` itself reaches only 0.23-0.91 per-track
recall (HOG at 0.2 confidence; small people, 1080p clips) and precision
0.24-0.94: the self-relative reference contains many false positives (e.g.
PETS09 0.24), which the published study scored as "detections to recover".

### 5.3 Paired per-clip differences (attention-frame minus arm, recall@0.3)

Full set in summary.json `paired`. Selected:

| clip | - full-k1 | - full-k8 | - randwin-frame | - randblob-frame | - mog2 |
|---|---|---|---|---|---|
| PETS09-S2L1 | -.05 | +.10 | +.14 | +.10 | -.60 |
| TUD-Stadtmitte | -.26 | -.23 | -.11 | -.05 | .00 |
| TUD-Campus | -.77 | -.69 | +.09 | -.15 | -.67 |
| ADL-Rundle-6 | -.12 | +.07 | +.01 | +.66 | -.02 |
| Venice-2 | -.65 | -.51 | -.04 | +.11 | -.02 |
| KITTI-17 | -.34 | -.16 | +.06 | +.20 | -.39 |

## 6. Verdicts (rules exactly as frozen in section 4; recall@IoU0.3, MOT15)

- **P1 — falsified.** For every one of the 4 cluttered clips the strided arm
  affordable at attention's total ms is k=1 (attention costs 4-8x a full-frame
  pass here: total 3.9-7.9x the k=1 total on these clips), and k=1 has
  higher recall on 4/4 clips (0.23 vs 0.18, 0.81 vs 0.56, 0.91 vs 0.79, 0.79 vs
  0.14); same for dwell. This verdict does not hinge on timing precision: the
  gap is a factor of several. Also at matched *pixels* (not time): k=8 (0.13)
  vs attention-frame: attention wins on 2/6 clips (PETS09, ADL).
- **P2 — not falsified by the frozen rule, but weakly.** Attention beats the
  random window by more than the seed sd on 4/6 clips (frame cadence) and 3/6
  (dwell), the rule needing ≥3. Margins are small (frame: +.14, +.09, +.01, +.06
  on the wins; -.11 and -.04 on the losses); on ADL-Rundle-6 the margin is
  +.007 = 1.1 sd. Mean over clips 0.34 vs 0.32. Pixel matching holds by
  construction (same frames, same ROI sizes), but note on 1080p clips the
  attention ROIs are so large that a random window of the same size covers
  most of the scene anyway.
- **P3 — not falsified by the rule, with a confound.** Attention beats the
  random-blob arm on 4/6 clips; the +0.66 on ADL-Rundle-6 comes from a
  pixel-budget difference (random blob 0.04 vs attention 0.20 of the pixels:
  a uniform choice among many small object files picks small ROIs, whereas
  the exploration behavior favours salient, larger ones), not from ranking
  quality. On the two clean TUD clips random blob is on par with or better than
  attention (0.61 vs 0.56; 0.25 vs 0.10). Random blob was not pixel-matched
  (not designed to be); a size-matched random-blob arm is untested.
- **P4 — falsified.** MOG2 (either variant) beats attention on recall per total
  ms on 5/5 static-camera clips, by a factor of roughly 4-150 (ms under load; the
  factor is dominated by attention's controller cost). On raw recall MOG2-8 is
  at or above attention on 5/5 of those clips (PETS09 .78 vs .18, Campus .77 vs
  .10, ADL .81 vs .79, Stadtmitte .55 vs .55 (tie), Venice-2 .16 vs .14, where
  both fail; on that 1080p clip HOG finds few people in any gated ROI).
  MOG2 spends more detector pixels (0.50 vs 0.13 for the 8-ROI variant).

Predictions vs what I expected: P1 and P4 failed as expected; P2 held, as
expected, but by a smaller margin than I had in mind; P3 held by the rule but
the pattern (excluding ADL) is a tie.

## 7. What this does to H2

The published number ("51% of full-frame detections at 5.8% of the pixels, and
a random floor of 0.464 at 0.155") was a comparison against an untuned saliency
arm, not a floor. With true controls: attention-gated HOG recall is roughly that
of random windows of the same size at the same pixel budget (0.34 vs 0.32
mean per-track recall on MOT15; vtest 0.57 vs 0.28), loses to a full-frame
detector run on every 8th frame at about the same pixels, and — once the
saliency pipeline and second stage are charged — costs several times more
total time than running the detector on every frame.

Proposed replacement for the H2 sentence in docs/STATUS.md:

> **H2 — not supported as stated (first pass, development clips, 2026-12).**
> Restricting a HOG person detector to attended ROIs recovers about as much as
> random windows of equal size and pixel budget on the MOT15 clips tested
> (per-track recall 0.34 vs 0.32; margin larger than seed sd on 4 of 6 clips),
> and less than the same detector run on every 8th frame at the same pixels
> (0.58); including the saliency pipeline and second stage, attention costs
> several times a full-frame pass for this cheap detector, and a MOG2 gate beats
> it on recall per ms on all five static-camera clips. The compute-saving claim
> is untested for an expensive recogniser, and the controls are n = 6 clips.

## 8. Limits

- First pass on development clips; n = 6 MOT15 clips + vtest; no CI is claimed.
  Frame caps (200) mean short clips; PETS09-S2L1 is 7 fps, so a 1-second window
  is 7 frames.
- **Timings measured under heavy load** (see 5); ms are ordinal. Pixels and
  recall are exact and deterministic (HOG's per-frame detection order varies
  between runs, scores do not).
- The detector is HOG only: cheap (about 9-40 ms per 768x576 frame under
  load), so a controller that costs more than it will never pay. H2's
  premise — gating pays more as the recogniser gets costlier — is **not**
  tested here (optional stretch, not done).
- The attention arm is the unmodified published configuration; no tuning. It
  has no size cap on object files (`max_cluster_fraction` 0): on vtest some
  ROIs cover most of the frame. A tuned or lower-cost front-end is a different
  experiment.
- Random-blob is not pixel-matched (see P3). Random-window replays the
  attention schedule (oracle schedule, zero controller cost: a floor).
- MOG2 works at 320 px width, parameters fixed a priori (history 500, var 16,
  open 3, close 7); not tuned. On Venice-2 it fails (0.16): not investigated.
- GT scoring counts all GT with conf = 1, including tiny and occluded people;
  `recall_large` (h ≥ 80 px) is in the summary. Precision is per detection
  against the same-frame GT.
- Pixel accounting is the detector's scanned pixels (HOG internal upscaling
  included), same as the study.

## 9. Reproduce

Everything (35 min under load with `--jobs 5`, which the numbers above used;
untimed on a quiet machine):

```bash
cmake --build build -j && eval/.venv/bin/python eval/gated_recognition.py --controls --out results/h2_controls \
  && eval/.venv/bin/python eval/plot_h2_controls.py results/h2_controls/summary.json
```

Timing arms only, one clip, 60 frames (full-frame k=1..32, attention, random
arms with one seed, MOG2; costs include the controller), median of 3 — meant
for a quiet machine:

```bash
eval/.venv/bin/python eval/gated_recognition.py --controls --no-vtest --mot15-seq TUD-Stadtmitte \
  --mot-frames 60 --seeds 1 --timing-repeats 3 --jobs 1 --out results/h2_controls_timing
```

The MOT15 root is `$MOT15_ROOT`, else `data/MOT15/2DMOT2015/train` of the
checkout (or of the main checkout when run from a worktree).

*After-the-fact notes:* none to the predictions. Parameters changed after a
look: none (smoke runs on vtest and TUD-Campus used the same settings).

*Timing-command check (2026-12-25, still under load):* the command above took
68 s wall-clock for TUD-Stadtmitte, 60 frames; full-k1 11.5 ms/frame total,
attention-frame 115 ms/frame (controller 112), MOG2-8 8.2, MOG2-1 2.3 — the same
ordering as the full run.

## 10. Addendum: timings on a quieter machine (2026-12-25 and 2026-12-27)

Added after the experiment by the audit's main session. Recall and pixel
fractions above are unaffected; this replaces the millisecond columns.

**The timing command of section 9, rerun on a quiet machine** (2026-12-25;
TUD-Stadtmitte, 640×480, 60 frames, median of three repeats):

| arm | total ms/frame | of which controller |
|---|---|---|
| full-frame, every frame (k=1) | 6.3 | 0 |
| full-frame, every 3rd | 2.1 | 0 |
| full-frame, every 8th | 0.86 | 0 |
| full-frame, every 16th | 0.45 | 0 |
| attention (frame) | 88 | 86 |
| attention (dwell) | 87 | 86 |
| random blob (frame) | 88 | 86 |
| random window (frame) | 1.4 | 0 |
| MOG2 gate, 8 ROIs | 5.2 | 1.1 |
| MOG2 gate, 1 ROI | 1.6 | 1.0 |

The ordering is that of the loaded runs, and P1 and P4 do not depend on which
set of timings is used: the attention arm costs about fourteen full-frame
passes of the detector on this clip.

**After the first-stage speed-up** (`docs/PERFORMANCE_2026-12.md`, on `main`
since 2026-12-26). Measured on `main` at `eb81543` on 2026-12-27, on
`data/samples/video/vtest.avi` (768×576, 100 frames, three runs, load average
13 to 16 from other programs):

| what | ms per frame |
|---|---|
| controller (`bench_pipeline --attend --config configs/attend.yaml`), all 18 threads, wall-clock | 8.1 |
| the same, CPU time summed over threads | 86 |
| controller with `--cv-threads 1`, wall-clock | 31 |
| controller before the speed-up, all threads, wall-clock (`docs/PERFORMANCE_2026-12.md`) | 85 |
| full-frame HOG pass (`--controller none --process-cadence full-frame`, binary of this branch) | 12.6 |

The full-frame detector pass on these frames took about 9 ms in the quiet
measurement of 2026-12-25. So in wall-clock time, on a machine with many cores,
the controller now costs about one full-frame pass of this detector instead of
about ten. It still cannot pay for itself with a detector this cheap, since it
can save at most the pass it costs; and it spends 86 ms of CPU time per frame
to do so. The case the hypothesis is about, a recogniser that costs far more
than the controller, remains untested.
