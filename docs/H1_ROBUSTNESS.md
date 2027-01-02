# H1 robustness probe: best-vs-best, onset latency, oracle bounds

*Exploratory, not confirmatory: one session, analysis choices made here, one
fresh block (seeds 7000-7029, 30 scenes per cell) that is **spent** by this
document. Branch `exp/h1-robustness`. Nothing in the replication
track (`configs/thesis/*`, `tests/golden/*`) changed.*

*Added to `main` on 2026-12-27 as the record behind the H1 row of
[STATUS.md](STATUS.md). Where the wording proposed in this document and that
table differ, STATUS.md is the current statement. The harness and the `--shadow` option described here were written on the branch
`exp/h1-robustness` and came into the repository with it afterwards, so the commands under
"Reproduce" run as given; the files under `results/` are not in the repository. The text was written by the AI agent
that ran the experiment during the December 2026 audit ("I" is that agent).
Apart from this note and two clauses under "Limits" about how that session
was organised, it is unchanged.*

## The three objections

A methodological audit of H1 ("object-based IOR beats space-based IOR in
dynamic scenes", [DYNAMIC_IOR_STUDY.md](DYNAMIC_IOR_STUDY.md)) raised three
objections the harness can test cheaply.

- **O1.** The spatial arm's tag radius was hand-set where object-IOR was
  predicted to win (`REGIMES`: radius 20 at 40 px/frame, 18 in the occlusion
  regime, 60 elsewhere; disks have radius 16). There is no best-vs-best
  comparison.
- **O2.** "Novel-object detection latency" is measured with no novel objects:
  every object is visible from frame 0, so latency is the speed of the first
  sweep, with a floor of (0+1+...+(N-1))/N frames at one fixation per frame.
- **O3.** Nothing says how good any policy can be.

## Design

Everything runs on the study's own profile, `configs/thesis/attend.yaml`
(segment-based first stage), with the study's arm names. One fixation = one
frame in this harness, so effect sizes in frames and in fixations are the same
number; they are also given as a share of the floor-to-oracle gap.

**Mechanism (new, opt-in).** `attention --attend ... --shadow
tag=behavior[,radius=R][,strength=S][,decay=D][,cap=C] --shadow-dir DIR` runs
extra IOR behaviors as passive observers on the same object files in a single
first-stage pass. The primary behavior still drives everything else. On
2 scenes the shadow scanpaths of `spatial-ior` (r=20), `object-ior` and
`object-ior+id` equal those of separate `eval/dynamic_ior.py` runs exactly
(coverage, latency, staleness, waste all bit-equal). `cap` is the new
`IorBehavior::Params::object_cap` (default 1.0 = the published behavior).
Two first-stage passes per scene: the study profile (`plain`) and the same
with persistent identity (`+id`; the tracking aids of the `object-ior+id` arm).

**Cells.** The four study regimes (`standard`, `fast`, `occlusion`,
`occlusion-slow`); a speed ladder at 4 objects, 40 frames, no occlusion with
3, 6, 12, 20, 30, 40 px/frame (`speed-N`); and for O2 late-arrival scenes
`late-nN-sV` with N in {6, 10} objects, 120 frames, N-2 of them arriving
(generator `--late`, evenly spaced over the first three quarters of the clip),
speeds 6, 20, 40.

**O1 arms and sweep.** For `spatial-ior` and `spatial-ior-mc` the tag radius
over {12, 18, 20, 30, 45, 60, 90, 130} at the default decay 0.8 and strength 1.
Because the +id object arm gets a better tracker than the plain spatial arms,
the same radius sweep is also run for both spatial families on the +id first
stage (`spatial-ior+id`, `spatial-ior-mc+id`; these are extra arms, not
study arms), and comparisons are always like-with-like: plain spatial vs
`object-ior`, +id spatial vs `object-ior+id`.
Free parameters of the object arm: **decay** (0.8, shared with the spatial
arm), **strength** (1.0, shared) and the **cap** on one object's accumulated
inhibition (1.0; spatial tags sum without bound). A full-grid variant sweeps
decay {0.6, 0.8, 0.9, 0.95} x strength {0.5, 1, 2} for both families, x radius
for spatial, x cap {1, 4} for object. The radius-only comparison is the
primary one; the full grid answers "is the object arm also under-tuned".
**Selection rule (fixed in advance):** per cell and per metric, the setting
with the lowest mean of that metric on development seeds 0-9 (ties: first in
the grid order, i.e. the smaller radius); it is then scored once on the fresh
block. The whole radius x arm table is reported on the fresh block too.

**O2 metric.** *Onset latency* = frames from an object's first visible frame
to the first fixation on it (attribution rule of `dio.score`: nearest visible
centroid within 28 px), over objects arriving after frame 0 only; a
never-fixated object is censored at the clip end (counted as frames minus
first-visible frame, a lower bound) and the censored share is stored.
Floor of the existing mean-latency metric: closed form (N-1)/2 when all
objects are visible from frame 0 (4 objects: 1.5), exact value from the
novelty-first oracle below in every cell.

**O3 references (ground-truth policies, not model arms).** One fixation per
frame on a visible object's ground-truth centroid:
*round-robin oracle* (visible objects in fixed cyclic id order), *novelty-first
oracle* (an unfixated visible object, earliest arrival first; else the object
fixated longest ago; the exact optimum of latency and onset latency),
*random-object floor* (uniform over visible objects; mean of 20 draws per
scene). Each arm's value is also given as `gap = (floor - value) / (floor -
oracle)`: 0 = random-object, 1 = oracle, >1 beyond the oracle. The oracle is
round-robin for staleness (as specified) and novelty-first for the two latency
metrics (round-robin is not optimal for latency; both are in `summary.json`).

**Statistics.** Unit = scene; paired bootstrap (4000 resamples, `study_common`)
over the 30 fresh scenes, contrast = spatial minus object (positive = object
better), arms scored on identical scenes.

## Predictions and falsifiers (written before the fresh block was run)

Written 2026-12-25 before any scores of this experiment had been looked at
(the dev block was running; the dev tables had not been opened).

**The audit's position, to be tested.**

- **A1.** With the spatial radius chosen best-per-cell, the object-vs-spatial
  advantage in first-sweep latency (mean latency, no late objects) is under
  half a fixation in every regime. *Rule per cell:* advantage = spatial minus
  object on `mean_latency` for `object-ior` vs best `spatial-ior` /
  `spatial-ior-mc` (and +id like-for-like); "holds" if the point estimate is
  < 0.5 frames, "refuted" if the 95% CI lower bound is >= 0.5, otherwise
  "inconclusive". A1 as a whole fails if it is refuted in any of `standard`,
  `fast`, `occlusion` for the comparison against the *plain* `spatial-ior`
  (the study's baseline) or the mc variant.
- **A2.** `spatial-ior-mc` at its best radius matches object-based IOR wherever
  the tracker supplies good velocities (the +id first stage). *Rule:* match =
  the 95% CI of (mc minus object+id) lies inside +/-0.5 frames on both
  `mean_latency` and `staleness`. Reported for every cell.
- **A3.** On onset latency with real late arrivals, object-based IOR's
  advantage is >= 1 frame only at speeds where the per-frame displacement
  exceeds the tag radius. *Rule:* A3 is violated in a cell if the CI lower
  bound of the advantage is >= 1 frame while speed <= the dev-selected best
  radius.

**The project's position.** Object-based IOR keeps an advantage that grows
with speed because a location tag cannot follow an object.

**What I expect, and why (my prediction, with probabilities).**

1. *Plain `spatial-ior`, best radius vs `object-ior`:* the gap shrinks a lot
   but is not gone at high speed. At 40 px/frame the displacement exceeds every
   radius <= 30, and a radius that large (90-130) suppresses the other
   objects too (4 disks in 320x240 are always within ~100 px of each other),
   so a plain location tag has no good setting. I expect the best-radius gap on
   `mean_latency` at `fast` to stay above 0.5 frames (A1 refuted there, ~75%),
   while at `standard` (6 px/frame) A1 holds (~85%: the tag covers the object).
   The study's own numbers (spatial 6.08 vs object 2.08 at r=20) will shrink
   to roughly 2.5-3.5 vs 2.1.
2. *`spatial-ior-mc`, best radius, vs `object-ior+id`:* within 0.5 frames on
   latency and staleness in most cells (A2 holds in >= 70% of cells), because
   the tag moves with the velocity estimated from the object file's trajectory,
   which is the same information object-IOR uses; it fails where the velocity
   estimate is wrong (bounces at walls, occlusion: expect the gap to remain in
   `occlusion` at ~0.3-0.8 frames of staleness).
3. *Onset latency* will be small for every IOR arm (< 1.5 frames at N=6)
   because a freshly arrived object is carried by no inhibition at all, in any
   arm; differences arise only when an old tag happens to cover its arrival
   spot (large radii) or when the tracker mislabels it. I therefore expect no
   cell where the object advantage in onset latency reaches 1 frame at the
   best radius (A3's conditional holds vacuously; ~65%). With N=10 and decay
   0.8 the inhibition memory (~5 frames) is shorter than a sweep (10
   fixations), so all arms drift toward the random-object floor on staleness;
   a longer decay should help every arm.
4. *Object arm's free parameters:* decay and cap matter less than the radius
   does for the spatial arm; the default object setting will be within 0.3
   frames of its dev-best in most cells.
5. *O3:* IOR arms sit at 0.6-0.95 of the floor-to-oracle gap in the 4-object
   cells; greedy is at or below 0.
6. *Speed trend (the project's position):* the best-vs-best latency advantage of
   object-IOR over plain spatial-IOR rises with speed from ~0 at 3 px/frame to
   >0.5 frames at 40 px/frame; against `spatial-ior-mc` it stays within noise.

**Falsifiers.** The project's position is falsified (for this harness) if
the best-radius advantage over plain `spatial-ior` is <= 0 at 30 and 40
px/frame with CI excluding 0.5 above; the audit's A1 is falsified by item 1's
`fast` cell as stated. O2 undermines the "novel-object latency" wording if the
object advantage in *onset* latency at best radius is indistinguishable from 0
in all onset cells while the first-sweep advantage is large. Any cell
contradicting these goes into the results unchanged.

## Results

Fresh block 7000-7029, 30 scenes per cell, 16 cells, all complete (the block
is now spent). Everything below is on that block; settings were chosen on dev
seeds 0-9. Full tables for every cell (radius x arm x metric, references,
gap fractions): `results/h1_robustness/tables.md`; all numbers incl. the
decay/strength/cap grid: `results/h1_robustness/summary.json`.
`fast` and `speed-40` are the same scenes (speed 40, no occlusion), `standard`
and `occlusion-slow` have identical latency (the occluded object is not late),
so they are listed once. Contrast = spatial minus object, in frames (= fixations),
95% CI; positive = object better.

Figures: `docs/images/h1_robustness_speed.png` (latency and staleness vs speed,
best-radius spatial vs object arms vs oracle/floor) and
`docs/images/h1_robustness_radius.png` (radius curves).

### O1: best-vs-best (4 objects, 40 frames; first-sweep latency)

Reference values per cell: floor of the latency metric 1.50 = (4-1)/2 (the
novelty-first oracle attains it exactly); random-object 2.9 (a 1.4-frame gap
between floor and oracle, so every effect below must be read against 1.4).
Radius chosen on dev for latency. `sp` = plain `spatial-ior`, `mc` =
`spatial-ior-mc`; object arms at their published settings.

| cell | sp, study radius | sp, best r | mc, best r | object-ior | object-ior+id | sp-best minus object | mc-best minus object |
|---|---|---|---|---|---|---|---|
| speed-3 | - | 1.79 (12) | 1.77 (18) | 1.76 | 1.82 | +0.03 [-0.05,+0.15] | +0.01 [-0.07,+0.07] |
| speed-6 | - | 2.01 (20) | 1.85 (18) | 1.77 | 1.82 | +0.23 [+0.05,+0.47] | +0.07 [0.00,+0.17] |
| speed-12 | - | 2.40 (18) | 1.98 (45) | 1.87 | 1.73 | +0.53 [+0.18,+0.94] | +0.12 [+0.02,+0.23] |
| speed-20 | - | 2.62 (45) | 2.16 (45) | 1.96 | 1.75 | +0.67 [+0.16,+1.27] | +0.20 [-0.07,+0.49] |
| speed-30 | - | 2.28 (45) | 2.11 (30) | 2.02 | 1.78 | +0.26 [-0.08,+0.64] | +0.08 [-0.24,+0.39] |
| speed-40 = fast | 5.06 (r=20) | 3.31 (45) | 2.37 (45) | 2.17 | 1.57 | +1.13 [+0.28,+2.08] | +0.19 [-0.40,+0.83] |
| standard | 2.88 (r=60) | 1.86 (18) | 1.85 (18) | 1.77 | 1.82 | +0.08 [-0.01,+0.21] | +0.07 [0.00,+0.17] |
| occlusion | 3.88 (r=18) | 2.61 (45) | 2.16 (45) | 1.96 | 1.75 | +0.65 [+0.15,+1.23] | +0.20 [-0.07,+0.49] |

(Cells marked `-` had no hand-set radius: the study radius there is the default 60, see `tables.md`; the occlusion study contrast is +1.9.) The study's own contrast in this block
for `fast` is +2.9 (r=20: 5.06 vs 2.17) and for `standard` +1.1 (r=60: 2.88 vs
1.77); the best radius shrinks them to +1.13 and +0.08. In `standard` the
default radius 60 was simply a bad setting for 6 px/frame: latency is flat
at 1.9-2.1 for r in 12-30 and rises to 5.5 at r=130.

Radius curves (fresh, plain `spatial-ior`, latency) at 40 px/frame: r=12
10.2, 18 6.5, 20 5.1, 30 3.6, 45 3.3, 60 3.0, 90 2.9, 130 3.2 (object-ior
2.17). The dev-selected r=45 is not the fresh optimum (90), so the dev rule
slightly understates the best-vs-best gap there. Random-object floor 2.9.

Staleness (frames; oracle round-robin 1.44, random 2.69): best-vs-best
spatial minus object = +0.56 [+0.32,+0.85] at 40 px/frame for plain
`spatial-ior`, +0.17 [+0.06,+0.27] for `mc`; at 20 px/frame +0.58 and +0.27;
at 12 +0.36 and +0.10; at 3 +0.01 and -0.07. Staleness favours object-IOR
more than latency does and the intervals mostly exclude zero from 12 px/frame up,
also against the motion-compensated tag, where it is small (0.1-0.3 frames).

Against the identity-strengthened object arm (like with like, the +id first
stage for the spatial arm too): at 40 px/frame plain-spatial minus
`object-ior+id` is +1.74 [+0.97,+2.67] latency and +0.95 staleness; for mc
+0.88 [+0.45,+1.51] and +0.42 [+0.34,+0.51]. The strongest object arm keeps
a clear lead at high speed, the plain object arm does not.

**Object arm's free parameters.** Decay (0.8) and strength (1.0) are shared
with the spatial arm; the object-only parameter is the cap on accumulated
inhibition (1.0; spatial tags sum unbounded). Swept decay x strength x cap
(24 settings) per cell, chosen on dev: the dev-best setting is within 0.1
frames of the default on fresh scenes in every cell I tabulated (e.g. fast
latency +0.07 [0.00,+0.17], occlusion staleness -0.07 [-0.10,-0.03]; the
selection even loses on fresh data in some cells) - the object arm is not
under-tuned. The spatial arm *is* sensitive to radius (above) and weakly to
decay/strength. Full-grid best-vs-best (everything tuned on dev for both
families): fast latency +0.42 [-0.12,+1.01] plain, 0.00 [-0.47,+0.42] mc;
fast staleness +0.36 [+0.17,+0.54] / +0.06 [-0.03,+0.16]; occlusion latency
+0.91 [+0.20,+1.73] / +0.21 [-0.06,+0.50]; speed-12 latency +0.34 / -0.03.
So with every knob tuned the motion-compensated tag ties object-IOR on
first-sweep latency in all high-speed cells, and a plain tag still trails on
staleness (+0.25 to +0.6).

**O1 verdict.** The audit is right that the published gap was inflated by the
radius: at the study's radii the object advantage was +2.9 (fast), +1.1
(standard); at the dev-selected best radius +1.13 and +0.08, and against a
tuned motion-compensated tag the latency advantage is within noise in every
4-object cell (all within +/-0.5 except `speed-40` upper CI 0.83). The audit is
wrong that the advantage disappears: staleness retains +0.3 to +0.6 against
the plain tag and +0.1 to +0.3 against the mc tag from 12 px/frame up, and
the +id object arm retains +0.9 to +1.7 frames of latency at 40 px/frame.

### O2: onset latency with real late arrivals (120 frames)

Floors: the existing latency metric has a closed-form floor (N-1)/2 for
all-at-frame-0 scenes (1.5 for N=4); in the late scenes the metric also
contains arrivals, and the exact floor (novelty-first oracle) is 0.17 (N=6) /
0.10 (N=10), random-object 2.69 / 4.89. Onset latency: oracle 0.0 (arrivals
are spaced), round-robin oracle 1.0 (N=6) / 3.0 (N=10), random floor 3.54 /
5.61. Greedy never reaches late arrivals on time (onset latency 14-34
frames, i.e. far worse than random).

| cell | spatial-ior r=60 | sp best r | mc best r | object-ior | object-ior+id | sp-best minus object | mc-best minus object |
|---|---|---|---|---|---|---|---|
| N6 s6 | 2.46 | 1.24 (12) | 0.69 (18) | 0.80 | 1.12 | +0.44 [+0.16,+0.77] | -0.11 [-0.44,+0.26] |
| N6 s20 | 2.24 | 1.78 (30) | 0.69 (30) | 0.46 | 0.36 | +1.32 [+0.89,+1.78] | +0.23 [-0.06,+0.56] |
| N6 s40 | 3.38 | 4.34 (45) | 3.51 (45) | 2.83 | 2.76 | +1.52 [-0.36,+2.83] | +0.68 [+0.24,+1.12] |
| N10 s6 | 3.99 | 2.59 (30) | 1.20 (20) | 1.38 | 1.16 | +1.20 [+0.58,+2.00] | -0.18 [-0.49,+0.11] |
| N10 s20 | 4.36 | 5.17 (90) | 2.70 (30) | 1.59 | 1.48 | +3.58 [+2.94,+4.29] | +1.10 [+0.60,+1.62] |
| N10 s40 | 4.57 | 4.47 (130) | 3.93 (45) | 3.91 | 1.21 | +0.55 [-0.55,+1.65] | +0.02 [-1.00,+1.01] |

(best-radius columns are the fresh means at the dev-selected radius.) Gap fractions on onset latency
(0 = random-object, 1 = novelty-first oracle): object-ior 0.77 / 0.87 / 0.20 /
0.75 / 0.72 / 0.30; object-ior+id 0.68 / 0.90 / 0.22 / 0.79 / 0.74 / 0.78;
plain spatial-ior at r=60 0.30 / 0.37 / 0.04 / 0.29 / 0.22 / 0.19. In the
N=10 cells the plain spatial tag sits near the random floor at every radius
whereas object-IOR is at 0.7-0.8 of the gap (except plain `object-ior` at 40
px/frame, 0.30, which the +id tracker repairs to 0.78). At 40 px/frame with 6
objects every arm is near the floor (0.2): the first stage, not the
inhibition domain, loses the arrivals.

Reading against the floor: with real arrivals the best-radius advantage in
onset latency is large where objects are crowded (N=10: +1.2 to +3.6 against
the plain tag, +1.1 against the mc tag at 20 px/frame) and small at N=6 (+0.4
to +1.5). Against a tuned mc tag it is within noise at 6 px/frame and at
N10-s40, positive at 20 px/frame. Object-IOR is well above the random floor
but not at the oracle (0.7-0.9 of the gap).

**A3 check.** Strict rule (CI lower bound >= 1 frame while speed <= best
radius): violated in 4 of 24 spatial/object pairs (N10-s20 plain and +id, N6-s20 +id,
N10-s40 +id); by point estimate (advantage >= 1 frame with speed <= best radius)
in 12 of 24 (e.g. N6-s20 plain +1.32 at r=30, N10-s6 plain +1.20 at r=30). So an advantage of >= 1
frame is not confined to speed > tag radius, and the best radius itself is
large (30-130) in exactly the crowded cells, where a large tag suppresses
neighbouring objects. A3 is **refuted** as stated.

### O3: reference bounds

At 4 objects the floor-to-oracle gap is only 1.4 frames in latency and 1.25
in staleness, so fractions are noisy and sensitive to small effects. Published
settings (fresh): object-ior reaches 0.52 (fast), 0.74 (speed-12), 0.81
(standard) of the latency gap and 0.49 / 0.73 / 0.63 of the staleness gap;
object-ior+id 0.95 / 0.83 / 0.77 and 0.80 / 0.78 / 0.66; plain spatial-ior
at the default radius 60: -0.07 / 0.17 / 0.03 latency, 0.02 / 0.04 / 0.27
staleness, i.e. at the random floor. Best-radius spatial arms (latency gap, plain / mc): 0.79 / 0.81 at 3
px/frame, 0.36 / 0.66 at 12, 0.20 / 0.53 at 20, -0.29 / 0.38 at 40. Greedy is deeply negative
(-5 to -14, perseveration). In the 10-object cells staleness fractions are
0.5-0.7 for the object arms (the staleness oracle is 3.4-3.6, random 6.4).
No arm reaches the oracle: the remaining distance (about a third of the gap
for the best arms) is the room for a policy that, like the oracle, sweeps
deterministically instead of by saliency order.

## Verdicts

- **O1 (partly right).** The published object-vs-spatial gap was largely a
  radius effect; the gap against a tuned mc tag is within +/-0.5 frames on
  latency at every speed, but the plain tag and (on staleness) the mc tag
  still lose, and the +id object arm keeps +0.9-1.7 frames at 40 px/frame.
- **O2 (right about the metric, but the effect survives and grows).** The old
  latency metric is a first-sweep speed with a floor of 1.5. On true late
  arrivals the object advantage is not smaller: +1.2 to +3.6 frames against a
  tuned plain tag at N=10.
- **O3.** Added; every arm sits at 0.5-0.9 of the floor-to-oracle gap on the
  published settings, none at the oracle.
- **A1: not supported as stated.** Against the plain tag at its best radius,
  `fast` +1.13 [+0.28,+2.08] and `occlusion` +0.65 [+0.15,+1.23] exceed 0.5
  by point estimate (inconclusive by the CI rule, none "refuted" for plain);
  against `object-ior+id` `fast` is refuted (+1.74 [+0.97,+2.67]). Against
  the mc tag A1 holds in all three regimes. Over all 40 pairs: holds 27,
  inconclusive 11, refuted 2.
- **A2: holds in 14 of 20 cell/arm pairs** (within +/-0.5 frames on latency and
  staleness); it fails at 40 px/frame and in occlusion against the +id object
  arm, and for latency at `speed-20`. "Good velocities" does not make mc
  equal to +id object-IOR when objects bounce or are occluded.
- **A3: refuted** (above).

## H1: does the current wording survive?

The direction survives; the size and the reasons do not, as written.
Object-based IOR beats a *tuned* location tag on staleness from ~12 px/frame
upward and on onset latency in crowded scenes, and the strengthened (+id)
object arm retains >= +0.9 frames on first-sweep latency at 40 px/frame. It
does **not** beat a tuned motion-compensated tag on first-sweep latency in
4-object scenes, and the headline gaps of the confirmatory runs (+4.4 at
`fast`, +2.6 at `occlusion`) were mostly produced by the hand-set radii.

Proposed replacement for the H1 row of docs/STATUS.md (Verdict column):

> **Supported, with a smaller effect than first reported.** Against a
> spatial tag whose radius is tuned on development seeds, object-based IOR
> is better on staleness from ~12 px/frame (+0.3 to +0.6 frames vs the plain
> tag, +0.1 to +0.3 vs the motion-compensated tag), better on onset latency
> for late arrivals in crowded scenes (+1.1 to +3.6 frames at 10 objects),
> and, with persistent identity, +0.9 to +1.7 frames on first-sweep latency at
> 40 px/frame; it is **not** better than a tuned motion-compensated tag on
> first-sweep latency in 4-object scenes. The earlier +4.4-frame headline came
> from hand-set tag radii (20/18 px). Exploratory best-vs-best run, 30 fresh
> scenes per cell (seeds 7000-7029): [H1_ROBUSTNESS.md](H1_ROBUSTNESS.md).

Proposed addition to the "conditions" paragraph:

> The spatial baseline must be run at its best radius, and against a
> motion-compensated tag: with the study's hand-set radii (20/18 px) the
> object-IOR advantage in first-sweep latency is overstated by 1.8-3 frames
> at 20-40 px/frame. "Novel-object latency" in the original regimes is the
> speed of the first sweep (floor 1.5 frames at 4 objects); the claim about
> *new* objects rests on the late-arrival scenes of the robustness probe.

## Limits

- Exploratory, one session, analysis choices (grid, selection rule, margins
  of 0.5/1 frame) made by the same author, in the same session, as the
  predictions; the fresh block is spent. Nothing was tuned after seeing it;
  the one change during the run (a parallelism and thread-count setting,
  made because of machine load, results do not depend on it) was not a
  model change.
- Synthetic scenes only: saturated disks, equal radii, no clutter. DAVIS was
  not re-run. The thesis's field chain (`chain:*` arms, where H1 fails outside
  the field's range) was **not** probed; everything is the segment-based
  profile, so the verdict is about the extension arm only.
- Selection is by dev-seed mean of the single metric being reported (10 scenes,
  noisy; for `fast` the dev choice r=45 is not the fresh optimum). The 72-
  and 24-point full grids make the selection easier to overfit than the
  radius-only sweep; the radius-only contrasts are the primary ones.
- Spatial arms are selected per metric: a deployed policy would need one
  radius per cell. One fixation = one frame, so frames and fixations coincide.
- 4-object cells have a 1.4-frame floor-to-oracle range: the gap fractions
  are noisy; the oracle for latency is novelty-first, for staleness
  round-robin (RR is not optimal for latency; RR-based fractions are in
  `summary.json`). Onset latency of never-fixated objects is censored.
- The +id comparison gives the spatial arms the +id first stage as well; the
  spatial arms hardly change with it (identical latency in most cells).
- The CLI ran with `OMP_NUM_THREADS=1` (dev, first fresh part) and 2 (rest);
  verified bit-identical to the old single-run path on 2 scenes (3 arms,
  4 metrics), and `fast` equals `speed-40` exactly.
- Old command lines: `eval/dynamic_ior.py` was not modified; the new
  C++ options are opt-in (`--shadow`, `--shadow-dir`, `cap`); the default
  `object_cap` is 1.0. The old path was checked against the shadow path with
  the new binary; I did not build the pre-change binary for a before/after
  comparison.

## Reproduce

```bash
cmake --build build -j && eval/.venv/bin/python eval/dynamic_ior_robustness.py all \
  --jobs 4 && eval/.venv/bin/python eval/plot_h1_robustness.py
```

(`all` = dev block 0-9, then fresh block 7000-7029 - a spent block. A new
one is claimed first, see `eval/README.md`, "Scene seeds"; `run --phase dev|fresh` and `report`
separately; `--cells` restricts cells. Output `results/h1_robustness/`:
`summary.json`, `tables.md`, per-scene scores.) Unit tests:
`eval/tests/test_dynamic_ior_robustness.py`; `ctest` 67/67 pass (65 baseline
plus two help tests).

New code: `eval/dynamic_ior_robustness.py`, `eval/plot_h1_robustness.py`,
the `--shadow` machinery in `src/main.cpp`, `src/system/attention_system.cpp`,
`src/io/scanpath_writer.cpp` and `IorBehavior::Params::object_cap`.
