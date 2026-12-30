# Experiments run during this review

Nine experiments were run on 2026-12-25. Each exists to close a gap named in
[HYPOTHESES.md](HYPOTHESES.md) or to prove a defect in [BUGS.md](BUGS.md).

All of them are **exploratory**: designed and run in one session, by the same
party that wrote the critique. Where a fresh seed block was used, the
predictions were written into the experiment's own document before the block was
run, and that block is now spent. None of this replaces a confirmatory run
under the project's own rules. The agents took their timings while other jobs ran
on the same machine; the timing figures quoted here are from my reruns on the
quiet machine afterwards, and say so.

| # | Question | Where it lives | Section |
|---|---|---|---|
| 1 | Does H4's "not above centre" survive removing the pre-trial fixation? | scripts in [appendix/scripts/](appendix/scripts/) | [H4a](#h4a-the-pre-trial-fixation) |
| 2 | Does the thesis map predict fixations once centre bias is controlled? | same | [H4b](#h4b-a-centre-bias-controlled-measure) |
| 3 | Do true random, strided and motion baselines change H2? | branch `exp/h2-controls` | [H2](#h2-controls-redone) |
| 4 | Does H7 survive a tracker-free colour baseline, a binding budget and same-colour scenes? | branch `exp/h7-baselines` | [H7](#h7-missing-baselines) |
| 5 | Does H1 survive a tuned spatial radius, late arrivals and an oracle? | branch `exp/h1-robustness` | [H1](#h1-robustness) |
| 6 | Does scheduling recognition by value of information beat simple schedules? | branch `exp/recognition-scheduler` | [OPPORTUNITIES.md](OPPORTUNITIES.md) |
| 7 | Where does first-stage time go, and what is safe to remove? | branch `perf/first-stage` | [PERFORMANCE.md](PERFORMANCE.md) |
| 8 | Given perfect objects, is H1 decidable on real video? | branch `exp/h9-oracle` | [H9](#h9-the-oracle) |
| 9 | Does fusion without per-frame rescaling keep an empty frame empty, at no cost elsewhere? | branch `fix/fixed-scale-fusion` | [BUGS.md](BUGS.md) 1.2 |

Two defects were also proven by running: the inert random control and noise
read as full salience ([BUGS.md](BUGS.md) 1.1 and 1.2).

## H4a: the pre-trial fixation

Result and table in [BUGS.md](BUGS.md) 1.3. In short: 97% of human scanpaths
begin on the fixation cross; removing that fixation moves the matched-length gap
between the thesis model and the constant-centre path from −0.101 to −0.083
ScanMatch; the verdict stands; and the constant-centre path then scores above
human-to-human agreement.

Reproduce (about five minutes, needs `data/MIT1003` with `DATA/`):

```bash
eval/.venv/bin/python docs/review-2026-12/appendix/scripts/check_first_fixation.py . 60
eval/.venv/bin/python docs/review-2026-12/appendix/scripts/h4_drop_first.py . 1003 results/review-2026-12/h4_first_fixation.json 4
```

## H4b: a centre-bias-controlled measure

**Why.** H4's first clause is "above random and centre, toward the human
ceiling". ScanMatch cannot test it: a path that stays in the middle scores at
the ceiling. The usual remedy in saliency evaluation is shuffled AUC. The
saliency at this image's fixations is compared with the saliency at fixation
locations taken from *other* images. A pure centre prior then scores 0.5 by
construction, and only image-specific prediction counts.

**Setup.** All 1003 MIT1003 stimuli. Fixations from the dataset's
`*_fixPts.jpg` (the dataset authors drop the initial fixation there). Negatives:
2000 fixation locations from 40 other images, in normalised coordinates. Maps:
the frozen thesis profile (`configs/thesis/thesis.yaml`), the binary's default
profile, the repo's spectral-residual model, and the repo's Gaussian centre
prior; also each map multiplied by the centre prior. Paired bootstrap over
images.

**Result.**

| Map | NSS | AUC-Judd | Shuffled AUC |
|---|---|---|---|
| centre prior | 1.148 | 0.816 | 0.504 |
| **thesis** | 0.916 | 0.741 | **0.603** [0.595, 0.610] |
| default profile | 0.832 | 0.733 | 0.587 |
| spectral residual | 0.243 | 0.576 | 0.489 |
| thesis × centre | **1.267** | 0.801 | 0.585 |
| default × centre | 1.245 | 0.813 | 0.563 |

| Paired difference | NSS | Shuffled AUC |
|---|---|---|
| thesis − centre | −0.232 [−0.268, −0.195] | **+0.099 [+0.089, +0.109]** |
| thesis × centre − centre | **+0.119 [+0.089, +0.149]** | +0.081 [+0.073, +0.089] |
| thesis − default | +0.084 [+0.058, +0.110] | +0.016 [+0.010, +0.022] |
| thesis − spectral residual | +0.673 [+0.619, +0.730] | +0.114 [+0.102, +0.127] |

**Reading.**

- On metrics that reward centre bias (NSS, AUC-Judd, and ScanMatch before
  them) the centre prior beats the thesis map. This is the published finding,
  reproduced with a map metric.
- With centre bias discounted, the thesis map is clearly above chance: 0.603
  against 0.504. It predicts where people look in *this* image, which a centre
  prior cannot.
- The two are complementary: multiplying the thesis map by the centre prior
  beats the centre prior alone on NSS by +0.12.
- The thesis profile is slightly but consistently better than the default
  profile.

So the accurate statement for H4 clause (i) is not "the model is not above
centre". It is: *the model has no centre bias and people do; its map carries
image-specific information about fixations of modest size; a centre prior plus
the map beats either alone.* For scale, classical hand-built saliency models
score roughly 0.60 to 0.66 shuffled AUC on the MIT benchmark and deep models
roughly 0.7 to 0.8 (figures from memory, on another image set with another
negative-sampling protocol; indicative only).

**Limits.** Designed after seeing the ScanMatch results, so post hoc. The
fixation points come from a thresholded JPEG, which keeps about 66 points per
image where the raw gaze data yield about 180 fixations. (Checked: 3.5% of those
points lie within 0.05 of the centre, the rate of later fixations, so the
pre-trial fixation is not among them.)
The centre prior uses the repository's width (0.35 of each side), not a fitted
one. This says nothing about clause (ii), the ordering of fixations.

**Suggested rewording of the H4 row in `docs/STATUS.md`:** "Clause (i): on
measures that reward centre bias the model is below a centre prior; with centre
bias controlled its map predicts fixations above chance (shuffled AUC 0.60
against 0.50, n = 1003) and adds to a centre prior (NSS +0.12). Clause (ii)
was tested on stills, where the second stage has nothing to order; untested."

Reproduce (about nine minutes):

```bash
eval/.venv/bin/python docs/review-2026-12/appendix/scripts/h4_centre_controlled.py . 0 results/review-2026-12/h4_centre_controlled.json 4
```

## H2: controls redone

Full write-up, per-clip tables, the frozen predictions and the figure:
`docs/H2_CONTROLS_REDONE.md` in `.worktrees/exp-h2-controls` (branch
`exp/h2-controls`).

**Why.** The published control was not random ([BUGS.md](BUGS.md) 1.1), the
controller was not costed, there was no temporal-subsampling arm, the motion arm
was a straw baseline, the reference was the detector's own output, and there was
one clip.

**Setup.** One detector (`hog-person`) through one binary for every arm; the
arms differ only in which pixels the detector gets and what that decision costs.
New, all opt-in:

| Arm | What it is |
|---|---|
| full-frame, every k-th frame | The detector alone on the whole frame, with no saliency pipeline |
| attention | The published system (`configs/attend.yaml`), at frame or dwell cadence |
| random blob | Same pipeline and object files; the focus is drawn uniformly among them (five seeds) |
| random window | The attention arm's schedule replayed (same frames, same ROI sizes) at uniformly random positions: the chance floor at identical detector pixels (five seeds) |
| MOG2 gate | Background subtraction and connected components; the 8 largest blobs, or the largest only |

The scanpath JSON now reports detector time, controller time and total time per
run. Scoring: per-track recall against MOT15 ground truth (a track counts in a
one-second window if a detection matches it at IoU ≥ 0.3), on six MOT15
sequences of up to 200 frames, plus the study's own measure on `vtest.avi`.
Four predictions with falsification rules were written before the arms were
compared.

**Result** (mean over the six MOT15 clips; I recomputed this table from the
summary JSON):

| Arm | Per-track recall | Detector pixels | Total ms per frame (quiet machine, one clip, 640×480) |
|---|---|---|---|
| full-frame, every frame | 0.71 | 1.00 | 6.3 |
| full-frame, every 3rd | 0.64 | 0.34 | 2.1 |
| full-frame, every 8th | **0.58** | 0.13 | 0.86 |
| full-frame, every 16th | 0.48 | 0.07 | 0.45 |
| **attention, frame cadence** | **0.34** | 0.13 | **88** (controller 86) |
| attention, dwell cadence | 0.28 | 0.06 | 87 (controller 86) |
| random blob | 0.20 | 0.12 | 88 (controller 86) |
| **random window** | **0.32** | 0.13 | 1.4 |
| MOG2 gate, 8 blobs | 0.62 | 0.50 | 5.2 (controller 1.1) |
| MOG2 gate, 1 blob | 0.47 | 0.14 | 1.6 (controller 1.0) |

On `vtest.avi`, with the study's own measure (recovery of the full-frame
detections within ±15 frames): attention 0.57 at 0.078 of the pixels; random
window 0.28 at the same pixels; full-frame every 16th frame 0.76 at 0.063;
every 8th frame 0.93 at 0.127.

**Reading.**

1. **Temporal subsampling beats spatial gating for this detector.** At the same
   detector pixels, the detector run on the whole frame every 8th frame recovers
   0.58 of the tracks and attention 0.34. On the study's own clip and measure it
   is 0.93 against 0.57. The published saving was a temporal effect that the
   scoring window allowed.
2. **Against a true chance floor, attention's placement is worth little on these
   clips**: 0.34 against 0.32 for random windows of the same size at the same
   frames. It is ahead by more than the seed spread on four of six clips, with
   margins of 0.01 to 0.14, and behind on two. On `vtest.avi` it is clearly
   ahead (0.57 against 0.28). On the 1080p clips the regions are large enough
   that a random window of that size covers much of the scene.
3. **The controller costs more than the thing it gates.** I re-measured the
   costs on a quiet machine (last column; TUD-Stadtmitte, 60 frames, three
   repeats). The saliency pipeline and second stage take 86 ms per frame. A pass
   of the detector over the whole frame takes 6 ms, and 9 ms on the 768×576
   frames of `vtest.avi`. The attention arm therefore spends about ten times
   the cost of running the detector everywhere in order to avoid 90% of it.
   With the performance branch ([PERFORMANCE.md](PERFORMANCE.md)) the same
   controller takes 30 ms on one thread, and about 8 ms on all cores once a
   threading race is patched, which is one full-frame pass of the detector on
   `vtest.avi`. The recall and pixel columns
   do not depend on the machine; the agent's own timings were taken under load
   and showed the same order.
4. **Background subtraction is the stronger gate on fixed cameras**: equal or
   higher recall on all five static-camera clips, at a small fraction of the
   controller cost. It fails where attention fails too (Venice-2).
5. **Random blob below random window** (0.20 against 0.32) says the saliency
   segments are often small pieces that do not contain a whole person; the
   exploration behaviour's preference for salient, larger segments is what
   lifts the attention arm, not finer placement.
6. **The reference in the published study contained many false positives.**
   Against ground truth the full-frame detector's precision is 0.24 to 0.94 by
   clip.

Verdicts by the frozen rules: P1 (attention beats strided full-frame at equal
total time) **falsified** on 4 of 4 cluttered clips. P2 (beats random window)
not falsified, weakly. P3 (beats random blob) not falsified, with a pixel-budget
confound. P4 (beats MOG2 on recall per total time) **falsified** on 5 of 5.

**What this does and does not show.** It shows that H2 as worded is not
supported for a cheap detector on pedestrian video: the saving came from running
the detector less often, and the controller is the dominant cost. It does not
test the premise the project argues from, that gating pays as the recogniser
gets more expensive and the frame larger. A recogniser of a second per call
changes the cost side completely, and the comparison then is against "strided
full-frame plus a tracker that carries the labels", which is the scheduler
experiment of [OPPORTUNITIES.md](OPPORTUNITIES.md). It also shows where the
weakness is: the object source. Saliency blobs are not person-shaped.

**Checked by me.** The table agrees with the summary JSON. No golden and no
thesis config is changed. All 66 tests of the
branch pass in my rerun.

**Limits.** Six clips of 200 frames and no confidence intervals; first pass on
development clips. One detector. The attention arm is the published
configuration, untuned. The random-window arm replays the attention schedule,
so it is a floor and not a deployable arm. The agent had seen smoke-run costs
before freezing the predictions, and says so.

Reproduce (35 minutes with four jobs; the second command times one clip in
about a minute):

```bash
cd .worktrees/exp-h2-controls
eval/.venv/bin/python eval/gated_recognition.py --controls --out results/h2_controls --jobs 4
eval/.venv/bin/python eval/gated_recognition.py --controls --no-vtest --mot15-seq TUD-Stadtmitte \
  --mot-frames 60 --seeds 1 --timing-repeats 3 --jobs 1 --out results/h2_controls_timing
```

## H7: missing baselines

Full write-up, all cells, contrasts and the figure: `docs/H7_BASELINES.md` in
`.worktrees/exp-h7-baselines` (branch `exp/h7-baselines`).

**Why.** Five objections to the published H7 result were open: identity equals
colour by construction; the budget of 6 crops for 6 objects does not bind; the
location-keyed baseline never forgets; there is no random-crop floor; the
headline is on development seeds.

**Setup.** The published scene setting (40 frames, 1280×960, 8-px codes legible
only at native resolution, `configs/attend_proto.yaml`), with three factors
added: N ∈ {6, 12} objects, K ∈ {4, 6, 8} crops, and the colour condition
(distinct colours as published; two colours; all one colour, codes still
distinct). New arms: random crops, frame-difference blobs, a location memory
that forgets, and a **colour-keyed** arm that sends one crop per new colour
under the fixation and uses no tracker and no object files. Quantity: the share
of objects whose code is delivered legibly. Model-free; 30 fresh scenes per cell
(seeds 9000 to 9029, now spent); two tuned baselines frozen on seeds 0 to 9; the
object-file arm untuned. Predictions were written before the runs.

**Result** (delivery coverage at K = 6):

| Arm | N=6 distinct | N=6 same colour | N=12 distinct | N=12 same colour |
|---|---|---|---|---|
| frames, budget-matched | 0.00 | 0.00 | 0.00 | 0.00 |
| random crops | 0.14 | 0.14 | 0.15 | 0.15 |
| frame-difference blobs | 0.68 | 0.68 | 0.58 | 0.58 |
| location-keyed, never forgets (published baseline) | 0.67 | 0.67 | 0.52 | 0.56 |
| location-keyed, tuned | 0.74 | 0.74 | 0.53 | 0.57 |
| **colour-keyed, no tracker** | **1.00** | 0.21 | 0.55 | 0.13 |
| **object files** | 0.97 | **0.88** | 0.53 | 0.56 |
| object files, perfect identity | 1.00 | 1.00 | 0.53 | 0.57 |
| oracle | 1.00 | 1.00 | 0.52 | 0.52 |

**Reading.**

1. **On the published scenes the effect is an identity-key effect, not an
   object-file effect.** A colour hash with no tracker delivers 1.00 where object
   files deliver 0.97. It is within 3 points of object files in 6 of 7
   distinct-colour cells.
2. **Object files earn their place where appearance does not identify the
   object.** With all disks one colour, the colour hash collapses to one crop
   (0.21) and object files still deliver 0.88, against 0.67 for location memory
   (+0.21 [+0.17, +0.24]). This is the result to build the claim on.
3. **The tracker is the limit there.** A perfect tracker delivers 1.00. The loss
   from tracker error is 0.12 on same-colour scenes and 0.03 on distinct ones.
   Labels per attended object rise from 1.06 to 1.64 (N = 6) and to 2.02
   (N = 12) as the colour cue is removed.
4. **"The gap grows with object count" is not supported.** At N = 12 and K ≤ 8
   the budget caps every arm near K/N and object files do not beat location
   memory (−0.04 to +0.09). With the budget released post hoc (K = 12), the gap
   is +0.22, no larger than at N = 6.
5. **The published location baseline was weak, but only partly.** A tuned one
   closes 23% of the gap at K = 6 and 43% at K = 8. The gain came from a wider
   exclusion radius, not from forgetting.
6. **The scan order did not matter; the key did.** Deduplicating the
   *spatial*-IOR fixation stream by true identity is as good as deduplicating
   the object-IOR stream (1.00 and 1.00 at N = 6). And frame-difference blobs
   are as good a source of fixations as the saliency stream on these scenes
   (0.68 against 0.67).

Point 6 matters beyond H7. On scenes of moving disks on a plain background,
neither the saliency stage nor the object-based scan order is doing work that a
frame difference and a spatial memory could not do. The part of the system that
is hard to replace is the identity key under ambiguous appearance.

**Checked by me.** The table agrees with the summary JSON; all 67 tests of the
branch and its 22 new Python tests pass in my rerun; no golden and no thesis
config is changed; the generator change appends colours and leaves old seeds alone (the
agent reports byte-identical output for three old configurations; I read the
diff but did not repeat that comparison).

**Limits.** Synthetic flat disks. The "answer" is a geometric legibility rule,
so the mock question-answering accuracy equals coverage and adds nothing. No
real model was run: the machine was loaded and the run would not have finished.
The colour key is helped by flat colours; textured objects would hurt it more
than they hurt a tracker, and this study cannot show by how much. A cache that
sends each identity once misses a code that changes; that case was not tested.

**Suggested H7 row for `docs/STATUS.md`** is in the experiment's write-up. In
one sentence: *one native-resolution crop per identity key beats frames and
location memory when the budget allows; object files are needed for that key
only when appearance does not identify the object, and there the tracker loses
about 0.12 of the coverage a perfect one would deliver.*

Reproduce (about 40 minutes on six idle cores):

```bash
cd .worktrees/exp-h7-baselines
eval/.venv/bin/python eval/h7_baselines.py all --jobs 6
```

## H1: robustness

Full write-up, every cell, radius curves and figures: `docs/H1_ROBUSTNESS.md`
in `.worktrees/exp-h1-robustness` (branch `exp/h1-robustness`).

**Why.** Three objections were open. The spatial arm's tag radius was set by
hand in exactly the regimes where the object arm was predicted to win (20 px at
40 px per frame). "Novel-object latency" was measured with every object present
from frame 0, so it was the speed of the first sweep. And nothing said how good
any policy could be.

**Setup.** The study's own profile (`configs/thesis/attend.yaml`, segment-based)
and arm names. A new opt-in `--shadow` option runs several inhibition variants
as passive observers on the same object files in one pass; its output equals
that of separate runs exactly on the scenes checked. For both spatial arms
(plain, and motion-compensated, where the tag moves with the object file's
estimated velocity) the tag radius was swept over 12 to 130 px, chosen per cell
on development seeds 0 to 9, and scored once on 30 fresh scenes per cell (seeds
7000 to 7029, now spent). Sixteen cells: the four study regimes, a speed ladder
from 3 to 40 px per frame, and scenes with 6 or 10 objects of which all but two
arrive late. References: a round-robin and a novelty-first oracle on ground
truth, and a random-object floor. Predictions written first.

**First-sweep latency, four objects** (frames; lower is better; oracle 1.50,
random floor 2.9; I checked these against the summary JSON):

| Regime | Spatial, study radius | Spatial, best radius | Motion-compensated, best radius | Object | Object with persistent identity |
|---|---|---|---|---|---|
| standard, 6 px/frame | 2.88 | 1.86 | 1.85 | 1.77 | 1.82 |
| occlusion, 20 px/frame | 3.88 | 2.61 | 2.16 | 1.96 | 1.75 |
| fast, 40 px/frame | 5.06 | 3.31 | 2.37 | 2.17 | 1.57 |

Advantage of the object arm (spatial minus object, frames):

| Regime | Against the study radius | Against the best radius | Against the best motion-compensated tag |
|---|---|---|---|
| standard | +1.1 | +0.08 [−0.01, +0.21] | +0.07 [0.00, +0.17] |
| occlusion | +1.9 | +0.65 [+0.15, +1.23] | +0.20 [−0.07, +0.49] |
| fast | +2.9 | +1.13 [+0.28, +2.08] | +0.19 [−0.40, +0.83] |

**Onset latency with real late arrivals** (frames from an object's first
visible frame to the first fixation on it):

| Scene | Spatial, best radius | Motion-compensated, best radius | Object | Advantage over spatial | Advantage over motion-compensated |
|---|---|---|---|---|---|
| 6 objects, 6 px/frame | 1.24 | 0.69 | 0.80 | +0.44 [+0.16, +0.77] | −0.11 [−0.44, +0.26] |
| 6 objects, 20 px/frame | 1.78 | 0.69 | 0.46 | +1.32 [+0.89, +1.78] | +0.23 [−0.06, +0.56] |
| 10 objects, 6 px/frame | 2.59 | 1.20 | 1.38 | +1.20 [+0.58, +2.00] | −0.18 [−0.49, +0.11] |
| 10 objects, 20 px/frame | 5.17 | 2.70 | 1.59 | **+3.58 [+2.94, +4.29]** | **+1.10 [+0.60, +1.62]** |
| 10 objects, 40 px/frame | 4.47 | 3.93 | 3.91 | +0.55 [−0.55, +1.65] | +0.02 [−1.00, +1.01] |

**Reading.**

1. **Most of the published gap was the hand-set radius.** With the radius
   tuned, the first-sweep advantage falls from +2.9 to +1.1 frames at 40 px per
   frame, from +1.9 to +0.65 under occlusion, and to nothing at 6 px per frame,
   where the study's radius of 60 was simply a poor setting.
2. **A tag that moves with the object ties object-based inhibition on the first
   sweep** in every four-object cell. Note what that arm is: it moves the tag
   with the velocity of the object file. It is inhibition that travels with the
   object under another key. The result that survives is therefore the
   mechanism the project argues for, *inhibition has to follow the object*, and
   not the specific claim that the label is the right key.
3. **The direction of H1 survives on the measures that matter more.** On
   staleness the object arm keeps +0.3 to +0.6 frames over a tuned plain tag and
   +0.1 to +0.3 over the motion-compensated tag from 12 px per frame upward,
   with most intervals excluding zero.
4. **On genuinely new objects the advantage is larger, in crowded scenes.**
   With 10 objects at 20 px per frame it is +3.6 frames over the tuned plain
   tag and +1.1 over the motion-compensated one. The best plain radius there is
   large, and a large tag suppresses the neighbours. This is the first
   measurement of what the hypothesis names.
5. **Persistent identity is where the object arm pulls away at speed**: +0.9 to
   +1.7 frames over both tuned spatial arms at 40 px per frame.
6. **No arm reaches the oracle.** The object arms close 0.5 to 0.95 of the
   distance from the random floor to the oracle; the plain tag at its default
   radius sits on the random floor; `greedy` is far below it. What remains,
   about a third of the distance for the best arms, is the room for a policy
   that sweeps deterministically.
7. The object arm's own parameters (decay, strength, cap) move it by 0.1 frames
   or less. It was not under-tuned. The advantage does not rise monotonically
   with speed.

**Suggested H1 row for `docs/STATUS.md`** is in the experiment's write-up. In
one sentence: *supported, with a smaller effect than reported; against a tuned
spatial tag the object arm is better on staleness from 12 px per frame and on
onset latency for late arrivals in crowded scenes, and not better than a tuned
motion-compensated tag on the first sweep; the +4.4-frame headline came from
the hand-set radii.*

**Checked by me.** The tables above agree with the summary JSON. The 16 new
unit tests pass. No golden and no thesis config is changed. All 67
tests of the branch pass in my rerun.

**Limits.** Synthetic disks. The segment-based profile only: the thesis field
chain, where H1 is known to fail outside the field's range, was not probed, and
DAVIS was not rerun. The radius is chosen per cell and per metric on ten
development scenes, which is noisy (at 40 px per frame the choice of 45 px was
not the best on the fresh scenes, so the tuned gap there is slightly
overstated). With four objects the whole range from random to oracle is 1.4
frames.

Reproduce:

```bash
cd .worktrees/exp-h1-robustness
eval/.venv/bin/python eval/dynamic_ior_robustness.py all --jobs 4 --fresh-seed0 8000   # a new block
eval/.venv/bin/python eval/plot_h1_robustness.py
```

## H9: the oracle

Full write-up: `docs/H9_ORACLE.md` in `.worktrees/exp-h9-oracle` (branch
`exp/h9-oracle`).

**Why.** H1 is "inconclusive" on DAVIS, and the explanation given is that
saliency blobs are a poor object source: 42 to 61% of fixations fall on things
DAVIS does not annotate. The planned remedy is a real object source (M21, H9).
Nobody had tested the explanation. The cheapest test is an upper bound: give the
second stage the ground-truth masks and see whether the arms separate.

**Setup.** A new opt-in object source, `cluster_source: external`, reads one
label image per frame and emits one cluster per object; with
`external_identity: true` the object-file label is the true identity and the
tracker is bypassed. Three sources: saliency (as published), ground-truth masks
with the real tracker, ground-truth masks with true identity. The study's arms
and parameters (`configs/thesis/attend.yaml`, radius 60, nothing tuned). Two
reference policies on ground truth: stalest-first (round-robin) and a random
choice among the visible objects. The 17 DAVIS validation sequences with two or
more objects, run once after predictions and a decision rule were written; unit
is the sequence.

**Result** (means over 17 sequences; I recomputed them from the per-sequence
records):

| Object source, arm | Off-object share | Latency | Staleness |
|---|---|---|---|
| saliency, spatial | 0.61 | 8.7 | 6.5 |
| saliency, object | 0.43 | 8.7 | 5.9 |
| true masks, real tracker, spatial | 0.02 | 3.8 | 2.14 |
| true masks, real tracker, object | 0.01 | 3.2 | 1.89 |
| true masks and identity, spatial | 0.02 | 3.8 | 2.14 |
| true masks and identity, motion-compensated | 0.02 | 3.8 | 2.11 |
| true masks and identity, object | 0.01 | 3.1 | **1.87** |
| policy: random among visible objects | 0 | 1.9 | 1.69 |
| policy: stalest first | 0 | 1.5 | **0.86** |

The saliency rows reproduce the published DAVIS study to the digit.

| Contrast on staleness (object minus spatial; negative favours object) | Saliency source | True masks and identity |
|---|---|---|
| against the plain tag | −0.59 [−1.52, +0.38] | −0.27 [−0.48, −0.08] |
| against the best spatial arm | −0.34 [−1.53, +0.83] | **−0.24 [−0.45, −0.08]** |

**Reading.**

1. **The explanation holds.** With true objects the off-object share falls from
   0.43–0.61 to 0.01–0.02, staleness from about 6 frames to about 2, and the
   contrast that was uninformative becomes an interval a quarter as wide that
   excludes zero. By the rule fixed beforehand, **H1 is decidable on DAVIS given
   perfect objects, and the answer favours object-based inhibition**.
2. **The effect is small**: a quarter of a frame of staleness, about 11%. That
   is the best case. A real object source that reaches part of the oracle will
   not decide H1 on 17 sequences.
3. **The object source matters about sixteen times more than the inhibition
   key.** Changing the source moves staleness by 4.0 to 4.4 frames; changing
   the key moves it by 0.24 to 0.27.
4. **The tracker is not what limited H1 here.** On clean masks the real tracker
   does as well as true identity (1.89 against 1.87). The persistent-identity
   variant does worse on clean masks (2.65), apparently because its look-alike
   merging fuses distinct objects; that was not diagnosed.
5. **With perfect objects, every behaviour is on average no better than a random
   choice among them, and far from stalest-first.** Object-based inhibition
   scores 1.87, random 1.69 (difference +0.18 [−0.56, +1.25]), stalest-first
   0.86. Sequence by sequence the object arm beats random on 12 of 17 and loses
   badly on a few. The behaviours rank by saliency minus a fading inhibition,
   so on real objects of unequal saliency they keep returning to the salient
   ones. On the synthetic disks, which are equally salient, the same behaviours
   sit well above random ([H1](#h1-robustness)).

Point 5 is a statement about the metric as much as about the behaviours.
Staleness rewards uniform coverage, and a saliency-driven policy is not meant to
cover uniformly. Either the metric should weight objects by relevance, or the
policy should be told what it is for. The scheduler of
[OPPORTUNITIES.md](OPPORTUNITIES.md) makes that trade explicit: salience is the
prior on relevance, staleness is the hazard, and the product is the priority.

**What it means for M21.** It is worth building, and for a different reason
than H1. The inhibition question gains a quarter of a frame at best. Everything
else measured on real video gains several frames, because it depends on whether
real things become proposals at all. A secondary run on the 32 DAVIS training
sequences with two or more objects, which the published study did not use,
gives the same picture: object minus best spatial arm −0.33 [−0.77, −0.05]
with true objects, and still undecided with saliency blobs (−0.83
[−1.97, +0.27]). I did not recompute the secondary numbers.

**Checked by me.** The table agrees with the per-sequence records.
All 67 tests of the branch pass in my rerun, and no golden and no thesis config
is changed. The default path is unchanged according to the agent (identical
scanpath hashes before and after on three cases); I did not repeat that
comparison.

**Limits.** 17 sequences of 2 to 5 objects; small effects, one pre-declared
contrast among many reported, and the best spatial arm was picked on the same
data (which can only work against the object arm). DAVIS masks are an oracle of
annotated objects, not of objects. Nothing was tuned. Camera-motion compensation
was not repeated.

Reproduce:

```bash
cd .worktrees/exp-h9-oracle
eval/.venv/bin/python eval/h9_oracle.py --help
```
