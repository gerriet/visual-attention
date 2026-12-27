# H4: the pre-trial fixation, and a measure with centre bias controlled

*Exploratory and post hoc: both analyses were designed after the ScanMatch
results of [SCANPATH_VS_HUMAN.md](SCANPATH_VS_HUMAN.md) were known. Nothing in
the replication track (`configs/thesis/*`, `tests/golden/*`) changed.*

*Added to `main` on 2026-12-27 as the record behind the H4 row of
[STATUS.md](STATUS.md). The text is taken from the December 2026 audit of this
repository, written by the AI agent that ran the analyses ("I" is that agent).
The three scripts named under "Reproduce" are on the branch
`review/2026-12-audit`, which is not part of `main` and was unpublished at the
time of writing; the files under `results/` are not in the repository.*

**H4** has two clauses: (i) the model's scanpaths land above random and above
a centre baseline, toward the human ceiling; (ii) the second stage's ordering
of fixations helps. The published verdict is "above random weakly, not above
centre, no ordering benefit". Two things about the instrument were open.

## 1. The human scanpaths include the pre-trial centre fixation

`eval/datasets/mit1003.py` runs the fixation filter over the whole raw gaze
stream. MIT1003 trials start on a central fixation cross, and nothing drops it.
(The COCO-Search18 adapter does drop it.) This is still so on `main`.

Measured on 60 random stimuli, 898 observer scanpaths, distance from the image
centre as a fraction of the half-diagonal:

| Fixation | Median distance | Within 0.10 |
|---|---|---|
| 1st | 0.037 | **97%** |
| 2nd | 0.167 | 25% |
| 3rd–8th | 0.24–0.30 | 11–12% |

So every human sequence starts at the centre, and the constant-centre baseline
is given one matching fixation for free. I rescored all 1003 stimuli with and
without that fixation. The driver reproduces the published table to three
decimals before the change, so the comparison is like for like.

| ScanMatch | With first fixation (published) | First fixation dropped |
|---|---|---|
| inter-observer | 0.759 | 0.747 |
| centre (constant path) | 0.754 | 0.755 |
| thesis-wta | 0.675 | 0.681 |
| random | 0.636 | 0.641 |
| inter-observer@k | 0.866 | 0.841 |
| centre@k | 0.850 | 0.823 |
| thesis-field@k | 0.749 | 0.740 |
| thesis-field@k − centre@k | −0.101 [−0.105, −0.098] | **−0.083 [−0.087, −0.079]** |
| inter-observer − centre | +0.005 [+0.003, +0.008] | **−0.008 [−0.010, −0.005]** |

The defect is real, and it accounts for about a fifth of the gap to the centre
baseline at matched length. It does not overturn the verdict "not above
centre". It makes a different problem plainer: with the artefact removed, a
path that never leaves the centre scores **above** human-to-human agreement on
ScanMatch. The instrument cannot carry H4's first clause in either direction.

## 2. A measure with centre bias controlled

**Why.** ScanMatch cannot test "above centre, toward the human ceiling": a path
that stays in the middle scores at the ceiling. The usual remedy in saliency
evaluation is shuffled AUC. The saliency at this image's fixations is compared
with the saliency at fixation locations taken from *other* images. A pure
centre prior then scores 0.5 by construction, and only image-specific
prediction counts.

**Setup.** All 1003 MIT1003 stimuli. Fixations from the dataset's
`*_fixPts.jpg` (the dataset authors drop the initial fixation there). Negatives:
2000 fixation locations from 40 other images, in normalised coordinates. Maps:
the frozen thesis profile (`configs/thesis/thesis.yaml`), the binary's default
profile, the repository's spectral-residual model, and the repository's
Gaussian centre prior; also each map multiplied by the centre prior. Paired
bootstrap over images.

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

## What this changes about H4

The accurate statement for clause (i) is not "the model is not above centre".
It is: *the model has no centre bias and people do; its map carries
image-specific information about fixations, of modest size; a centre prior
plus the map beats either alone.* For scale, classical hand-built saliency
models score roughly 0.60 to 0.66 shuffled AUC on the MIT benchmark and deep
models roughly 0.7 to 0.8 (figures from memory, on another image set with
another negative-sampling protocol; indicative only).

Clause (ii), the ordering of fixations, is not touched by either analysis. The
published test of it ran the second stage on stills, where it has nothing to
order; it is untested.

## Limits

- Both analyses were designed after seeing the ScanMatch results.
- In section 1 the share of first fixations at the centre is from a sample of
  60 stimuli; the rescoring is on all 1003.
- In section 2 the fixation points come from a thresholded JPEG, which keeps
  about 66 points per image where the raw gaze data yield about 180 fixations.
  (Checked: 3.5% of those points lie within 0.05 of the centre, the rate of
  later fixations, so the pre-trial fixation is not among them.)
- The centre prior uses the repository's width (0.35 of each side), not a
  fitted one.
- The adapter was not changed: the published table in
  [SCANPATH_VS_HUMAN.md](SCANPATH_VS_HUMAN.md) still includes the pre-trial
  fixation.

## Reproduce

Needs `data/MIT1003` with `DATA/`, and the scripts from the branch named
above. About five minutes for the first two commands, about nine for the third.

```bash
eval/.venv/bin/python docs/review-2026-12/appendix/scripts/check_first_fixation.py . 60
eval/.venv/bin/python docs/review-2026-12/appendix/scripts/h4_drop_first.py . 1003 results/review-2026-12/h4_first_fixation.json 4
eval/.venv/bin/python docs/review-2026-12/appendix/scripts/h4_centre_controlled.py . 0 results/review-2026-12/h4_centre_controlled.json 4
```
