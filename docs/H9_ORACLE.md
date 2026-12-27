# H9 oracle: is H1 decidable on DAVIS when the object source is perfect?

Exploratory, one session, 2026-12-25. Branch `exp/h9-oracle`.

*Added to `main` on 2026-12-27 as the record behind the real-video H1 row of
[STATUS.md](STATUS.md). Where the wording proposed in this document and that
table differ, STATUS.md is the current statement. The external object source and the harness described here are on the branch
`exp/h9-oracle`, which is not part of `main` and was unpublished at the time of
writing, so the commands under "Reproduce" need that branch; the files under
`results/` are not in the repository. The text was written by the AI agent
that ran the experiment during the December 2026 audit ("I" is that agent).
Its result went into the H1 row on real video; the H9 row itself is unchanged.
Apart from this note and one phrase under "Limits", the text is unchanged.*

## Question

H1 (object-based IOR beats space-based IOR in dynamic scenes) is "supported" on
synthetic disks and "inconclusive" on DAVIS 2017, where the project's
explanation is that 42-61 % of fixations land on things DAVIS does not annotate
because the only object source is thresholded saliency blobs. The planned
remedy (M21 / H9) is a real object source. That causal story was never tested.
The oracle gives the second stage the DAVIS ground-truth instance masks as its
object source. It is an upper bound on what any object source can deliver: if the
arms do not separate with perfect objects, M21 cannot rescue H1 on DAVIS.

## What was built

* `attention_system: {cluster_source: external, external_masks: <dir>,
  external_identity: false|true, external_min_pixels: 50}` (src/system/
  attention_system.cpp, `external_clusters`). Per frame it reads
  `<dir>/<frame stem>.png`, an **8-bit single-channel label image** (pixel = object
  id, 0 = background), and emits one `Cluster` per id with at least
  `external_min_pixels` pixels (default 50 = DAVIS' own visibility threshold in
  `eval/datasets/davis.py`): bbox, centroid, size from the mask; mean saliency,
  feature means and mean colour *under the mask* by the helpers the saliency source
  uses. A missing file means no objects that frame; a missing directory, a missing
  `external_masks` key, or a colour image is an error. A label image of another size
  is resized with nearest neighbour to the saliency grid.
* File format: DAVIS palette PNGs read as BGR colour through OpenCV, so
  `eval/h9_oracle.py` first converts them to grey id images
  (`prepare_id_masks`); ids survive `IMREAD_UNCHANGED` as `CV_8UC1`. Limits: at
  most 255 ids, one frame per file stem, no soft masks.
* `external_identity: true` sets `ObjectFileStore::Config::identity_from_clusters`:
  the file label *is* the id, correspondence is bypassed, a vanished object goes
  inactive and is revived with its selection history when its id returns (never
  aged out). With `false` the existing tracker (position-only correspondence,
  or with persistent identity for the `+id` arm) corresponds the GT clusters.
* Harness `eval/h9_oracle.py` (imports `dynamic_ior.py`'s `score`, arms and
  `eval/study_common.py`'s `paired_bootstrap`; metrics are not redefined) with the
  object-source factor `saliency | gt-masks | gt-masks+id` and the two
  GT-only policies `round-robin` and `random`.
* Default path untouched: the scanpaths of `--attend` on `data/test_images/motion_seq`
  (object-ior, spatial-ior) and on DAVIS `dancing` (object-ior) have identical md5
  before and after the change; ctest 67/67 (65 baseline + `help_h9_oracle`,
  `external_source_needs_masks`; six new Catch2 cases in `tests/test_system.cpp`).

## Design

* Arms per source: `spatial-ior`, `spatial-ior-mc`, `object-ior`, `object-ior+id`
  (tracker with persistent identity). Under `gt-masks+id` identity is perfect by
  construction, so `object-ior` and `object-ior+id` collapse into one arm (only
  `object-ior` runs); the spatial arms ignore labels, so they are *identical* in
  `gt-masks` and `gt-masks+id` except that the tracker may split/merge files.
* IOR parameters: the original study's (behaviour defaults: radius 60 px,
  strength 1, decay 0.8); no tuning per source. Mask margin 12 px; no camera
  compensation as primary. Profile `configs/thesis/attend.yaml` (the original
  segment-based study's).
* Reference policies on the ground truth only, one fixation per frame on a pixel
  of the chosen object's mask (so geometry cannot cost them anything), scored by
  the same `score()`: `round-robin` = stalest-first among the visible objects
  (lowest id on ties); `random` = uniform among visible objects, mean over 20 seeds.
* **Is round-robin optimal for staleness?** The study's staleness is the mean over
  frames and visible objects of frames since the object was last attended (since
  appearance, if never), the frame's own fixation counting as 0. With one fixation
  per frame the last-seen frames of different objects are distinct, so at any frame
  the k visible objects' staleness values are distinct non-negative integers and sum
  to at least k(k-1)/2. Cyclic order attains that bound when the visible set is
  constant and every object has been attended once. With objects appearing and
  disappearing, never-attended objects can tie (same appearance frame) and the
  bound is not always attainable, so stalest-first is the exact optimum only for a
  constant visible set and otherwise a greedy near-optimum; the harness reports the
  bound (`staleness_lower_bound`) next to it. It is not optimal for latency or
  coverage in general, only equal on a constant set.
* Sets: `dev` the eight original development sequences (used to get the plumbing
  right; every free choice above fixed on it); `test` the 17 validation sequences
  with >= 2 annotated objects (run once, after the predictions below); `secondary`
  the remaining 32 training sequences with >= 2 objects (not used by the original
  study), reported separately.
* Unit = sequence; every difference is a paired bootstrap over sequences, 95 % CI
  (4000 resamples). "Best spatial arm" = the spatial arm with the lower mean
  staleness in that source, chosen on the same data (this can only hurt the object arm).

## What the development set showed (before the predictions)

8 sequences, 2-7 objects. Saliency source: off-object 0.58-0.73. `gt-masks` and
`gt-masks+id`: off-object 0.010-0.013, every arm covers everything. Staleness:
spatial-ior 2.98, spatial-ior-mc 2.33, object-ior 2.05, round-robin 1.21,
random 2.34, floor 1.25. Object-ior minus spatial-ior-mc under `gt-masks+id`:
-0.29 [-0.57, +0.02]. So the oracle did not collapse the arms to the ceiling (my
earlier expectation); the arms differ, but little, and spatial-ior is *worse than
random*.

## Predictions (written 2026-12-25, after the development run, before the test run; not to be edited)

Test set, 17 sequences, no camera compensation.

* **P1 off-object share under `gt-masks` and `gt-masks+id`: about 0.01 (0.00-0.03).**
  By construction every cluster is a mask of >= 50 px and the focus is its
  centroid, so a focus is off-object only when the centroid of a concave or
  fragmented object lies more than 12 px outside every mask. A value above 0.05
  would mean a plumbing or geometry error (resolution mismatch, frame misalignment),
  or objects too concave for centroid fixation. Saliency source: 0.55-0.75.
* **P2 `gt-masks+id`, object-ior minus spatial arms, staleness:** minus
  `spatial-ior` about -0.9 (range -0.4 to -1.5), interval excluding zero; minus
  `spatial-ior-mc` about -0.3 (range -0.6 to 0), interval includes or just touches
  zero. Latency: -0.5 to -1.2 frames, intervals including zero. Probability that the
  decision rule's interval (object-ior minus the best spatial arm, staleness)
  excludes zero: about 40 %. The reason for a sign in favour of object-ior is
  mechanical: with perfect identity an object-keyed tag is exactly on its object,
  while a location tag decays on a moving object, and `-mc` only repairs part of that.
* **P3 `gt-masks` with the real tracker:** tracker error costs little because the
  clusters are clean and large: object-ior(`gt-masks`) minus object-ior(`gt-masks+id`)
  staleness within +-0.15 (dev: 0.00), and `object-ior+id` likewise. Labels per
  object slightly higher with the tracker (dev 1.87 vs 1.65; not 1.0 even with
  identity, because a focus within the 12 px margin of a neighbour's mask scores
  as the neighbour).
* **P4 policies against the brackets:** not near round-robin. On staleness the
  position (random - x)/(random - round-robin) is about 0.2-0.5 for object-ior
  (dev 0.26), about 0 for spatial-ior-mc, and negative (worse than random) for
  spatial-ior (dev -0.57). Round-robin staleness is within 0.1-0.3 of the floor; the
  gap between random and round-robin grows with the number of objects, so it is
  small on 2-object sequences and large on 5-object ones.
* **Decision rule (fixed now).** H1 is *decidable on DAVIS given perfect objects*
  if the paired 95 % CI of object-ior minus the best spatial arm on staleness
  excludes zero under `gt-masks+id`. If it includes zero there, M21 cannot make H1
  decidable on this dataset at this n (17 sequences). Direction in favour of H1 =
  negative. Latency, coverage and revisit waste are reported, not decisive.

## Results: test set (17 DAVIS validation sequences with >= 2 objects, 2-5 objects each)

`results/h9_oracle/test/summary.json`. Mean over sequences; latency and staleness in
frames. Figure: `docs/images/h9_oracle_staleness.png`.

| source/arm | off-object | coverage | latency | staleness | revisit waste | perseveration | labels/object |
|---|---|---|---|---|---|---|---|
| saliency/spatial-ior | 0.606 | 0.976 | 8.72 | 6.52 | 0.155 | 0.164 | 8.33 |
| saliency/spatial-ior-mc | 0.590 | 0.976 | 8.24 | 6.77 | 0.142 | 0.139 | 8.62 |
| saliency/object-ior | 0.434 | 0.949 | 8.73 | 5.93 | 0.284 | 0.296 | 12.38 |
| saliency/object-ior+id | 0.444 | 0.949 | 8.69 | 6.18 | 0.251 | 0.303 | 12.74 |
| gt-masks/spatial-ior | 0.024 | 1.000 | 3.81 | 2.14 | 0.108 | 0.188 | 1.72 |
| gt-masks/spatial-ior-mc | 0.024 | 1.000 | 3.77 | 2.09 | 0.104 | 0.157 | 1.75 |
| gt-masks/object-ior | 0.010 | 1.000 | 3.16 | 1.89 | 0.077 | 0.186 | 1.79 |
| gt-masks/object-ior+id | 0.010 | 1.000 | 4.23 | 2.65 | 0.121 | 0.273 | 1.99 |
| gt-masks+id/spatial-ior | 0.024 | 1.000 | 3.81 | 2.14 | 0.108 | 0.188 | 1.43 |
| gt-masks+id/spatial-ior-mc | 0.024 | 1.000 | 3.81 | 2.11 | 0.107 | 0.158 | 1.45 |
| gt-masks+id/object-ior (= object-ior+id) | 0.010 | 1.000 | 3.14 | 1.87 | 0.075 | 0.186 | 1.47 |
| policy round-robin | 0.000 | 1.000 | 1.50 | 0.86 | 0.026 | 0.022 | - |
| policy random (20 seeds) | 0.000 | 1.000 | 1.94 | 1.69 | 0.051 | 0.394 | - |

Staleness floor for one fixation per frame (k(k-1)/2 bound): 0.88 [0.69, 1.11];
round-robin reaches 0.86 (it is on the bound up to appearance ties, so here the
stalest-first policy is optimal to within noise of the bound). The saliency rows
reproduce the 2026-09-22 DAVIS study to the digit (6.52, 5.93, 8.72, 0.61, 0.43), which
checks that the harness, the later pipeline commits and this build agree.

**Object-based minus space-based**, paired over sequences, 95 % CI (negative favours
object-based IOR):

| source | contrast | staleness | latency | off-object |
|---|---|---|---|---|
| saliency | object-ior - spatial-ior | -0.59 [-1.52, +0.38] | +0.01 [-4.74, +4.52] | -0.17 [-0.23, -0.12] |
| saliency | object-ior - spatial-ior-mc | -0.84 [-2.88, +0.87] | +0.49 [-4.19, +4.56] | -0.16 [-0.22, -0.09] |
| saliency | object-ior+id - best spatial (spatial-ior) | -0.34 [-1.53, +0.83] | -0.03 [-4.07, +4.28] | -0.16 [-0.22, -0.10] |
| gt-masks (tracker) | object-ior - spatial-ior | -0.26 [-0.45, -0.08] | -0.65 [-1.73, +0.00] | -0.01 [-0.04, +0.00] |
| gt-masks (tracker) | object-ior - spatial-ior-mc | -0.20 [-0.41, -0.04] | -0.61 [-1.69, +0.02] | -0.01 [-0.04, +0.00] |
| gt-masks (tracker) | object-ior+id - best spatial (mc) | +0.56 [-0.21, +1.57] | +0.46 [-1.46, +3.03] | -0.02 [-0.04, +0.00] |
| **gt-masks+id** | object-ior - spatial-ior | -0.27 [-0.48, -0.08] | -0.67 [-1.77, +0.00] | -0.01 [-0.04, +0.00] |
| **gt-masks+id** | object-ior - spatial-ior-mc (= best spatial) | **-0.24 [-0.45, -0.08]** | -0.67 [-1.73, -0.04] | -0.02 [-0.04, +0.00] |

Revisit waste, object-ior minus best spatial, `gt-masks+id`: -0.032 [-0.069, -0.003];
perseveration +0.027 [-0.021, +0.091]; coverage 1.0 for every arm.

**Source effect** (same arm, paired): `gt-masks` minus `saliency` staleness -4.04
[-5.95, -2.11] for object-ior, -4.38 [-6.32, -2.58] for spatial-ior (latency -5.6 and
-4.9, intervals exclude zero); off-object -0.42 / -0.58. `gt-masks+id` minus
`gt-masks`: object-ior staleness -0.02 [-0.04, 0.00], spatial arms 0.00-0.02: a perfect
tracker buys nothing over the real one on clean masks, **except** that persistent
identity applied *to the GT clusters* hurts (`gt-masks/object-ior+id` 2.65, +0.76
over `object-ior`): its look-alike merging (`merge_duplicates`, re-identification by
colour) apparently fuses or re-attaches distinct GT objects (labels/object rises to
1.99). I did not test that explanation.

**Brackets.** Against round-robin, `gt-masks+id/object-ior` is +1.01 [+0.33, +2.08]
staleness and +1.64 [-0.66, +4.77] latency; against random +0.18 [-0.56, +1.25]
staleness. Position between random (0) and round-robin (1) on staleness: object-ior
-0.22, spatial-ior-mc -0.50, spatial-ior -0.54, saliency arms about -5 to -6. **Every
model policy is no better than a random choice among the visible objects**, on
staleness; it is better on perseveration (0.19 against 0.39) and revisit waste is
higher (0.075 against 0.051).

## Predictions, scored

* **P1 held.** Off-object 0.010 (object arms) and 0.024 (spatial arms) with GT
  masks, inside 0.00-0.03; the spatial arms are higher because their focus is a
  file's centroid like the others', but the location tags re-select concave objects
  whose centroid is farther than 12 px outside the mask more often (not analysed).
  Saliency 0.43-0.61 (predicted 0.55-0.75: the object arms were lower, as in the
  original study).
* **P2 direction held, size did not, interval half held.** Object-ior minus
  spatial-ior -0.27 (predicted about -0.9: three times too large); minus
  spatial-ior-mc -0.24 (predicted -0.3, within range) and its interval **excludes**
  zero [-0.45, -0.08] (I gave 40 % to that). Latency -0.67 (predicted -0.5 to -1.2) with the
  interval just excluding zero against `-mc`. The dev set had overstated the effect
  against spatial-ior (-0.94) from eight sequences.
* **P3 held for object-ior, not for the `+id` arm.** object-ior(`gt-masks`) minus
  (`gt-masks+id`): +0.02 staleness (within +-0.15; labels/object 1.79 vs 1.47, as
  predicted higher). Not predicted: `object-ior+id` on GT clusters is clearly worse
  (+0.76), see above.
* **P4 was wrong in an informative way.** I expected the model arms between random
  and round-robin (object-ior 0.2-0.5, mc about 0, spatial-ior negative). The
  actual positions are -0.22 / -0.50 / -0.54: all at or below random. The earlier
  expectation of a ceiling effect (everything near round-robin) is refuted; the
  opposite holds: the ceiling is 0.86, random is 1.69, and the model policies sit at
  1.9-2.1. Differences *between* the model arms (0.24 frames) are small against
  the distance to round-robin (1.0 frame).

## Verdict against the decision rule

Under `gt-masks+id` the paired 95 % interval of object-ior minus the best spatial arm
on staleness is **[-0.45, -0.08]: it excludes zero**, favouring object-based IOR. By the
rule fixed beforehand, H1 **is decidable on DAVIS given perfect objects**, at n = 17,
and the answer is in H1's favour, by 0.24 frames of staleness (about 11 % of 2.1),
0.67 frames of latency, and 0.03 of revisit waste. Qualifications, all in the numbers
above: (i) the effect is small next to the distance to round-robin and not larger
than the gap that random-vs-model leaves open; (ii) with the real tracker on the GT
clusters (`gt-masks`) the same contrast holds (-0.20 [-0.41, -0.04]), so tracker error
is not what limited H1 on DAVIS; (iii) the `+id` tracker variant reverses it
(+0.56, includes zero); (iv) the interval is the one for the *best* spatial arm
picked on the same data, and a single contrast out of the many reported (one
pre-registered), so one marginal-looking interval should be held loosely;
(v) saliency as a score on perfect proposals is the only ranking the behaviours have;
`round-robin` shows that ranking ignores staleness, which is what the study
measures.

## What it means for M21 / H9

* **H1 on DAVIS:** the causal story is supported. Perfect objects move off-object
  share from 0.43-0.61 to 0.01-0.02, staleness from 5.9-6.5 to 1.9-2.1 and latency from
  8.7 to 3.2-3.8 (source effect intervals exclude zero), and with them the
  object-vs-space contrast, which was uninformative with saliency blobs
  ([-1.52, +0.38] / [-2.88, +0.87]), becomes an interval that excludes zero
  with a quarter of the width. M21 is therefore *worth building for H1*, as a way
  to make the contrast decidable; the oracle says that the best case is an
  advantage of roughly a quarter of a frame, so a real proposal source that
  reaches say 70 % of the oracle will not decide H1 at n = 17 and needs the
  secondary sequences (or more) for power.
* **What else it is for:** on staleness, latency and coverage the largest effect
  by far is the object source (4 frames of staleness), not the inhibition domain
  (0.25). Any model-vs-model or behaviour comparison on DAVIS is dominated by
  whether annotated things become proposals; an `ExternalMaskSource` fed by a
  class-agnostic segmenter measures exactly that gap offline.
* **A finding the oracle exposed that M21 does not fix:** every behaviour tested is
  at or below a random choice among perfect objects on staleness. That is a
  property of the behaviours (saliency minus a decaying inhibition, one-step
  greedy), not of the object source; the mechanism that does reach the bound is
  trivial (stalest-first).

## Proposed replacement sentence for the H9 row of docs/STATUS.md

"Oracle (2026-12-25, `docs/H9_ORACLE.md`, 17 DAVIS validation sequences): with the
ground-truth masks as object source off-object share falls from 0.43-0.61 to 0.01-0.02
and the object-vs-space contrast on staleness becomes decidable (object-ior minus
best spatial arm -0.24 [-0.45, -0.08] frames, `gt-masks+id`), in H1's favour but
small; a real object source (M21) can at best deliver that, and every behaviour sits
at or below random among perfect objects."

## Limits

* Exploratory, one session, n = 17 sequences (2-5 objects, 34-99 frames): the effect
  sizes are small, intervals wide, one pre-declared contrast among many shown.
* DAVIS masks are an oracle of *annotated* objects, not of objects: other salient
  things are absent by construction, which is the point and also what makes
  absolute numbers incomparable with the saliency source.
* Staleness/latency saturate at small numbers (two-object sequences have floors
  near 0.5); effect sizes in frames should be read with that in mind.
* `+id` is two things in this study (the tracker's persistent identity, and the
  oracle identity); the tracker variant's failure on clean clusters was not diagnosed.
* No tuning of IOR parameters (radius 60, decay 0.8), by design; a different decay or
  strength changes how far above random the behaviours sit.
* Camera compensation was not repeated (cut for time; machine was oversubscribed).
  Camera compensation applies to the second stage's stored coordinates and so
  could matter for the spatial arms; the primary analysis is without it, as in the
  original study.
* The random policy is among visible annotated objects only; the model arms could
  also fixate between objects (there is no such frame here, since the GT source has
  no clusters off the objects).

## Secondary analysis (clearly separate; not pre-specified as confirmatory)

The 32 remaining training sequences with >= 2 annotated objects (60 training
sequences minus the 8 development ones minus those with a single object), 3.0 objects
per sequence on average, run after the test set with the same code and parameters.
`results/h9_oracle/secondary/summary.json`.

| source/arm | off-object | latency | staleness |
|---|---|---|---|
| saliency/spatial-ior | 0.621 | 12.56 | 9.49 |
| saliency/spatial-ior-mc | 0.607 | 12.02 | 8.99 |
| saliency/object-ior | 0.502 | 9.62 | 8.16 |
| gt-masks/spatial-ior-mc | 0.011 | 3.11 | 2.21 |
| gt-masks/object-ior | 0.012 | 2.88 | 1.91 |
| gt-masks/object-ior+id | 0.010 | 3.39 | 2.18 |
| gt-masks+id/spatial-ior | 0.011 | 3.14 | 2.52 |
| gt-masks+id/spatial-ior-mc | 0.011 | 3.11 | 2.22 |
| gt-masks+id/object-ior | 0.010 | 2.88 | 1.89 |
| round-robin | 0.000 | 1.63 | 0.89 |
| random | 0.000 | 2.31 | 1.81 |

`gt-masks+id`: object-ior minus best spatial (mc) staleness **-0.33 [-0.77, -0.05]**
(minus spatial-ior -0.63 [-1.16, -0.22]), latency -0.23 [-0.61, +0.06]; `gt-masks`
(tracker) -0.30 [-0.73, -0.03]: the test-set result replicates in sign and size
(and the interval again excludes zero). With the saliency source on the same 32
sequences the contrast is -0.83 [-1.97, +0.27] (best spatial = mc) and -1.32 [-2.83,
+0.08] against spatial-ior: n = 32 does not make H1 decidable with blobs either.
Position between random and round-robin: object-ior -0.09, mc -0.45, spatial-ior
-0.78 (again at or below random). Source effect for object-ior, staleness: -6.26
[-8.15, -4.35]. The `object-ior+id` tracker variant on GT clusters is +0.27 worse than
`object-ior`, not +0.76 as in the test set (weaker; the cause remains undiagnosed).
Off-object share with GT masks is 0.01 here.

## Reproduce

```bash
cmake -S . -B build && cmake --build build -j
eval/h9_oracle.py --set all --out results/h9_oracle      # dev, test, secondary; ~1 h on 4 cores
# one set: --set test; camera repeat: add --camera-compensation (not run here)
```

Per-sequence results are cached as `results/h9_oracle/<set>/<seq>/result.json`
(`--resume` reuses scanpaths, `--summarize-only` summarizes what has finished).
The runs here used `OMP_NUM_THREADS=2 OMP_WAIT_POLICY=passive` (set by the script
unless already in the environment) on a busy machine; the pipeline is
deterministic, so thread counts do not change results.

## Not done

* Camera-compensation repeat of the key contrast (cut for time; machine load).
* Diagnosis of why persistent identity (`+id` tracker) hurts on clean GT clusters.
* No object source other than the oracle: `external_masks` accepts any
  segmenter's id images, so SAM/proposal masks can now be tried by writing them as
  `<frame stem>.png` label images.
