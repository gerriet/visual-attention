# Hypotheses and the experiments that test them

For each hypothesis in `docs/STATUS.md`: what it claims, what its experiment
measures, where the two come apart, and the smallest change that would close
the gap. The full chain-by-chain notes are in
[appendix/05_hypothesis_coupling.md](appendix/05_hypothesis_coupling.md).
Results of the controls run during this review are in
[EXPERIMENTS.md](EXPERIMENTS.md) and summarised in the last section here.

The project's own standard (`docs/HYPOTHESIS_CLOSURE_PLAN.md`: frozen config,
fresh seeds, prediction written first, paired statistics over an independent
unit, n ≥ 20, a trivial baseline, one command) is better than most research
code has. The weaknesses below are what remains after it.

## Cross-cutting weaknesses

1. **The bar for "confirmatory" is procedural, not inferential.** It does not
   require a smallest effect of interest, a power calculation, or a rule for
   what a null does to the claim. H8 shows the cost: at n = 150 the paired
   standard deviation implies a minimum detectable effect of about 0.75
   fixations, and the effect argued for is about 0.4. "Not supported" cannot
   tell "no effect" from "an effect this test could not see".
2. **The same author builds the stimulus, the model and the metric.** H1, the
   synthetic half of H5, and H7 all use flat saturated disks on a dark
   background. The features were tuned on that family, and in one case repaired
   after a result disagreed.
3. **Cost and value are never on the same axis.** H2 counts detector pixels and
   charges the attention pipeline nothing. H6 and H7 count VLM tokens only. No
   experiment measures what the whole system costs against what the task gains.
4. **Instruments are adapted after a null.** Three instances: H1 negative →
   symmetry port repaired → positive. H7 positive on synthetic → null on DAVIS →
   "needs another task". H8 null → channels split → positive on development
   data → null on confirmation. Each step is disclosed, and each is reasonable
   alone. Together they are a pattern a reviewer will name.
5. **Dependencies between hypotheses are not stated.** H7 presupposes H1's
   identity machinery and H6's crops. H8 presupposed that H5's prior was a
   category signal, and half of it turned out to be layout. H9 presupposes that
   off-object fixations are why H1 is undecidable on real video, which nothing
   has shown.
6. **No experiment tests the core idea.** See the last table of this section.

| Experiment | Allocates a limited resource among objects? | Binds recognition results to object files? | Cost axis | Value axis |
|---|---|---|---|---|
| H1 synthetic | attention only, one fixation per frame | no | none | coverage, latency, staleness |
| H2 | gates one recogniser in space | no; label reuse is not scored | detector pixels, controller excluded | recovery of the detector's own detections |
| H5 | no | no | none | fixations to target |
| H6 | yes, tokens | no (stills; stage 2 idle) | tokens, controller excluded | question accuracy |
| H7 | yes, tokens over time | partly: identity is the cache key, but no recognition result is stored | tokens | code-reading accuracy |
| H8 | no | no | none | fixations to target |
| Label memory (M13) | claimed | claimed | none | **never scored** |

## Per hypothesis

Grades: **tight**, **loose**, **broken** for the link between claim and
evidence.

### H1: object-based inhibition beats space-based inhibition in dynamic scenes

*Status in the repo: supported, under stated conditions.* Coupling: loose.

- **"Novel-object latency" is measured without novel objects.** The H1 regimes
  do not use `--late`, so all four objects are present from frame 0. Latency is
  the time for the first sweep to reach each object. With one fixation per frame
  the floor is (0+1+2+3)/4 = 1.5 frames. The standard-regime effect of 0.5 frames
  is half a fixation.
- **The regimes are built to break the comparison arm.** `fast` pairs 40 px per
  frame with a spatial tag radius of 20 px; `occlusion` pairs 20 px per frame
  with 18 px. The disk radius is 16. The code comment says so: "the tight radii
  are what lets a fast object escape a location tag". The radius of the spatial
  arm was never swept, so the finding "space-based inhibition degrades badly" is
  partly a parameter choice.
- **The "spatial" arm is not pixel-space inhibition.** It selects among object
  files and differs only in the key of the inhibition. That is a clean ablation,
  but the claim it supports is "inhibition keyed by tracker label beats
  inhibition keyed by tag position, given the tracker".
- **No optimum is shown.** A round-robin visit order is the optimum for
  staleness. Without it, nobody knows how far any arm is from the best possible.
- Spatial inhibition sums without bound while object inhibition is capped at
  1.0.

Smallest redesign: late arrivals with onset-to-first-fixation latency; sweep the
spatial radius and compare best against best; add a round-robin oracle and a
random floor. Run in this review ([EXPERIMENTS.md](EXPERIMENTS.md), H1).
Outcome: with the radius tuned, the first-sweep advantage falls from +2.9 to
+1.1 frames at 40 px per frame and vanishes at 6; a tag that moves with the
object file ties the object arm on the first sweep; the object arm stays ahead
on staleness (+0.3 to +0.6) and, on real late arrivals in 10-object scenes, by
+3.6 frames over a tuned plain tag and +1.1 over the moving one. The direction
of H1 holds; its published size does not.

### H1 on real video (DAVIS)

*Inconclusive, for a stated reason.* Coupling: tight. This is the most honestly
worded verdict in the repository. The reason given (42 to 61% of fixations fall
off the annotated objects) is a hypothesis about the cause, which H9 would test.

### H2: gated recognition reaches near-full-frame accuracy at a fraction of the compute

*Status: supported.* Coupling: loose to broken.

- **The controller is not costed.** Recovery is set against detector pixels.
  The saliency pipeline, segmentation and object files are free in the
  accounting. For a claim that attention saves compute, the controller is the
  numerator. A full-frame HOG pass on a 768×576 frame may be cheaper than the
  saliency pipeline that gates it.
- **Temporal subsampling is the missing trivial baseline.** The gated arm runs
  the recogniser once per dwell; the reference runs every frame; a detection
  counts as recovered if matched within ±15 frames. A full-frame detector run
  every 16th frame costs 6% of the pixels and should recover nearly everything
  under that window on a fixed-camera pedestrian clip. If it does, the saving is
  temporal, not attentional.
- **The random control was not random** ([BUGS.md](BUGS.md) 1.1).
- **The motion control is a straw baseline.** It is the onset feature alone
  through the saliency segmenter, and scored 0.000 because its boxes sit on
  motion boundaries. The engineering incumbent is background subtraction with
  connected components, which gives person-shaped blobs for a few milliseconds
  a frame. "A motion-gated baseline recovers nothing matchable" is not a
  statement about motion gating.
- **The reference is the detector's own output**, false positives included, and
  is autocorrelated: one gated detection can match up to 31 reference boxes of
  the same person. Per-track recall was promised in the closure plan and not
  done.
- **n = 1 video**, a 2005 detector. The six DAVIS sequences, where gating was
  worse than full-frame everywhere, are not folded into the verdict. The
  "sharper H2" (wins where the scene is cluttered) was never tested by varying
  clutter.

Smallest redesign: all of the above as arms, on several fixed-camera sequences
with real ground truth, scored per track against total wall-clock. Run in this
review ([EXPERIMENTS.md](EXPERIMENTS.md), H2). Outcome, on six MOT15 clips: at
equal detector pixels the detector run on the whole frame every 8th frame
recovers 0.58 of the tracks, attention-gated 0.34, random windows of the same
size 0.32; the controller costs several times a full-frame pass of this
detector; a background-subtraction gate matches or beats attention on every
fixed-camera clip. H2 as worded is not supported for a cheap detector. Its
premise, that gating pays for an expensive recogniser, remains untested.

### H3: depth priority

*Parked.* No experiment. As worded it has no comparator ("than in the 2D
model") and no effect size.

### H4: scanpaths approach the human ceiling; the second stage's ordering helps

*Status: split.* Coupling: loose for clause (i), broken for clause (ii).

- **Clause (ii) is a category error.** The harness feeds a still to the second
  stage as a stream of identical frames. Object files, dwell and inhibition
  exist to follow things across frames; on a still they can only re-order the
  same blobs. "No ordering benefit" was guaranteed by the design. The clause
  should be removed or moved to video with human gaze, scored on the event
  statistics the neighbouring literature uses
  ([RESEARCH_LANDSCAPE.md](RESEARCH_LANDSCAPE.md)).
- **The metric cannot carry clause (i).** A path that never leaves the centre
  scores 0.754 against a human ceiling of 0.759. With the pre-trial fixation
  removed it scores above the ceiling ([BUGS.md](BUGS.md) 1.3). Adding a face
  channel moves fixations toward faces and lowers the score. These are results
  about ScanMatch at this grid, and the document says as much. The standard
  remedy, a map metric that discounts centre bias, was not used. Run in this
  review.
- The matched-length comparison that the verdict now rests on was added after
  seeing the data and exists only on one code path.
- The face follow-up scores the face arm against its own detector.

### H5: a priority map beats salience alone for search

*Status: supported on synthetic; weakened on COCO-Search18 after the pooled
control.* Coupling: broken for the synthetic half, loose for COCO.

- **The synthetic test is a tautology.** The target is the only red object, and
  the top-down channel is "similarity to red". 33.4 → 0.1 frames shows the code
  path runs.
- **The COCO control is not a centre prior.** The pooled prior is the blurred
  histogram of all training target positions: a dataset-specific layout prior.
  The claim "half is centre bias" needs a one-parameter centre Gaussian as a
  third arm. With n = 150 the category-specific increment (−0.58 [−1.21, +0.07])
  is inside the noise.
- The slot was never filled with a semantic source, which is what the milestone
  text said it was for.

### H6: attention as a token budget for a VLM

*Status: partly, pilot.* Coupling: loose. The wording in STATUS is careful.

- The claim has two halves the experiments do not separate. "Fewer tokens" is
  true by construction for K crops and a low-resolution overview. "Accuracy
  preserved" needs the crops to land. The oracle arm shows the first works;
  bottom-up attention fails the second.
- In the question-conditioned arm the controller is the VLM itself (a grounding
  call). The contribution of the saliency pipeline inside that arm is not
  isolated. The arm that isolates it is "crop at the VLM's own box centre, no
  saliency". If that ties, saliency adds nothing there.
- One budget point, n = 20 per category, no resolution sweep although the claim
  says the saving grows with resolution.
- The answer parser credits an abstention as "A"; the effect on V\*Bench is a
  few points at most ([BUGS.md](BUGS.md) 1.5).

### H7: object files as a token cache for video

*Status: supported on synthetic.* Coupling: broken to loose.

- **Identity equals colour by construction.** Each disk has its own flat colour,
  the question names the colour, and the tracker's appearance cue is mean
  colour. The experiment shows that deduplicating by colour beats deduplicating
  by position. A baseline with no tracker (one crop per new colour) was named in
  the closure plan and never run.
- **The budget does not bind.** K = 6 crops for 6 objects. "The gap grows with
  object count" needs K < N.
- **The location baseline never forgets**, and the uniform-frames arm is blind
  by design (the code size was calibrated until the model was at chance on
  downsampled frames).
- Reported on the ten development seeds. No real-video instance: DAVIS was a
  tie.
- The positive result is carried by the colour flood-fill proto-objects (0.45 →
  0.87), not by object-based inhibition (0.48 against 0.45).

Smallest redesign: tracker-free colour-keyed arm, decaying location memory,
random crops, same-colour scenes, K < N, fresh seeds. Run in this review
([EXPERIMENTS.md](EXPERIMENTS.md), H7). Outcome: the first objection is
confirmed (a colour hash with no tracker delivers 1.00 where object files
deliver 0.97); object files win only when the objects share a colour (0.88
against 0.21 for the colour hash and 0.74 for the best location memory); and
"the gap grows with object count" is not supported.

### H8: learned channel weights

*Status: closed, not supported.* Coupling: loose.

- The pre-stated rule was "if prediction 1 fails, H8 is refuted outright".
  Prediction 1 failed (−0.44 [−0.97, +0.09]). The write-up softens this to "small,
  not absent", citing the development-split result that did not replicate.
- The decisive evidence is the non-inferiority clause: weights are worse than
  the category prior by +0.87 [+0.27, +1.43]. That refutes the claim as worded
  on COCO. The verdict should rest on it.
- The construct the milestone exists for (guidance for targets with no training
  data) was never tested: every category had training examples.
- Which profile the confirmatory run used is not recorded
  ([BUGS.md](BUGS.md) 1.7).
- "A weight vector is worth as much as the independence of its channels" is a
  post hoc hypothesis, not a finding: channel correlation was not measured.
- A likely contributor nobody has ruled out: each split channel is min-max
  normalised per frame, so an absent feature still spans the full range
  ([BUGS.md](BUGS.md) 1.2).

### H9 and H10 (not started)

Both are underspecified as worded. "Decidable" and "separates" have no direction
or threshold. A class-agnostic segmenter also proposes crowds, trees and tents,
so the off-object share may not fall unless proposals are filtered to the
annotated set, which reintroduces the circularity. "Pays for the controller" in
H10 is a statement about a net cost that neither half measures.

**Do one thing before building M21:** run object-based against space-based
inhibition on DAVIS with the ground-truth masks as the object source and the
ground-truth identities as labels. That is the upper bound on what any object
source can deliver. If the arms cannot be separated even then, on 17 sequences,
M21 cannot rescue H1 on real video and its justification has to be the
benchmarks in [RESEARCH_LANDSCAPE.md](RESEARCH_LANDSCAPE.md) instead.

Run in this review ([EXPERIMENTS.md](EXPERIMENTS.md), H9). Outcome: the arms do
separate with perfect objects (object minus best spatial arm −0.24 frames of
staleness [−0.45, −0.08], 17 sequences), so H1 is decidable there and M21 can in
principle rescue it. But the effect is a quarter of a frame at best, while the
object source itself moves staleness by 4 frames. M21's justification is the
second number. The oracle also showed that, given perfect objects, every
behaviour is on average no better than a random choice among them.

## The ten weakest couplings, ranked

| # | Coupling | Smallest redesign | Done here? |
|---|---|---|---|
| 1 | H2: controller uncosted, no temporal baseline, inert random control, straw motion baseline, one video | Strided full-frame, true random arms, background-subtraction arm, per-track recall on ground truth, total wall-clock | yes |
| 2 | H7: identity = colour, K = N, strawman baseline, development seeds | Colour-keyed and decaying-location arms, same-colour scenes, K < N, fresh seeds | yes |
| 3 | H1: latency without novel objects, regimes tuned against the spatial arm | Late arrivals, radius sweep best-against-best, round-robin oracle | yes |
| 4 | H4 (ii): ordering benefit tested on stills | Delete, or test on video gaze with event statistics | no |
| 5 | H5 on COCO: control is not a centre prior, n too small | Centre Gaussian arm, 600 trials, a layout-broken test set | no (dataset not on this machine) |
| 6 | H8: underpowered, own rule softened, comparator unrecorded | State a smallest effect and a margin; 400 trials; a withheld-category arm | no |
| 7 | H6: pilot size, one budget, saliency's contribution not isolated | Full V\*Bench × budget sweep × "VLM box centre, no saliency" arm | no |
| 8 | H5 synthetic: tautology | Conjunction targets, a noisy channel | no |
| 9 | H9: an untested causal assumption | Ground-truth-mask oracle first | yes |
| 10 | No end-to-end test of the core idea | A recogniser budget varied against identities known | pilot, see OPPORTUNITIES.md |

## Rewordings with decision rules

Each replaces a claim that cannot fail as worded.

- **H1.** In scenes of 8 to 12 objects with late arrivals, over speeds of 2 to
  40 px per frame, object-based inhibition and the *best-radius* spatial arm
  differ in onset-to-first-fixation latency by at least 0.5 frames at speeds
  where the tag radius is smaller than the per-frame displacement, and not
  below. Refuted by a tie across all speeds with a tuned radius.
- **H2.** At equal total wall-clock, controller included, per-track recall of
  gated detection exceeds both a strided full-frame scan and a
  background-subtraction scan by at least 10 points on at least three of four
  fixed-camera sequences.
- **H3.** In scenes of six objects, three approaching from 8 m to 2 m and three
  receding, the stereo chain with the 3D field attends an approaching object
  nearer than 4 m a median of at least three frames sooner than the same chain
  with the stereo feature disabled, over 30 scenes paired by scene.
- **H6.** On V\*Bench (n = 191) at 20% of the full-resolution tokens,
  question-conditioned crops (grounding cost included) reach at least 95% of
  full-resolution accuracy and exceed the best of uniform, random-K and grid-K
  by at least 5 points, paired by item.
- **H7.** With N same-coloured moving objects and a budget of K = N crops,
  identity-keyed object files deliver at least 10 points more legible codes
  than the best of colour-keyed, tuned location memory, frame-difference and
  random crops, over 30 fresh scenes paired by scene, at N = 6 and at N = 12,
  and the advantage falls monotonically with the measured rate of identity
  switches. Refuted if the best baseline is within 3 points.
  The budget must equal the object count: with K < N every arm is capped at
  K/N and any sensible deduplication reaches the cap, which the experiment of
  this review showed. Measured there: at N = 6 the margin over the best
  baseline is +0.14, which passes; at N = 12, post hoc, it is +0.06, which does
  not, because the tracker loses 0.16 against a perfect one. So the reworded H7
  currently holds at 6 objects and fails at 12.
- **H8.** Refuted on COCO-Search18 as worded. The live form: on categories
  withheld from all training, weights learned from at most three examples beat
  bottom-up by at least 0.5 fixations at n = 400.
- **H9.** With ground-truth masks as the object source, object-based minus
  motion-compensated spatial staleness differs from zero with a paired interval
  over the DAVIS sequences. If not, H1 is not decidable on DAVIS with any
  source.
- **H10.** A scale-specific proposal stage reaches at least 30% top-3 target
  coverage on V\*Bench (2×2 tiling: 18%) with controller wall-clock at most half
  that of the tiled run, and controller time plus VLM prefill at the chosen
  budget is at most the full-resolution prefill.

## Two hypotheses the project implies and has never stated

These are the core idea. Neither is in `docs/STATUS.md`.

- **H11, budgeted allocation.** Under a budget of B recogniser calls per frame,
  allocation ordered by expected value (relevance × uncertainty × staleness,
  per unit cost) yields higher time-averaged correct-identity coverage than
  round-robin, recency-ordered or salience-ordered allocation. Refuted if
  round-robin is within the stated margin at every budget.
- **H12, binding saves calls.** An object file that holds a confident label is
  not recognised again until its evidence goes stale, and this reduces
  recogniser calls by at least 5× at no more than 2 points of identity accuracy
  lost against recognising every object every frame, with fewer than one label
  switch per track. Refuted if a plain tracker with cached labels does the same.

A first pilot of both is in [OPPORTUNITIES.md](OPPORTUNITIES.md).

## What can be claimed today

What the evidence supports after this review, and what it does not. "Here"
means an experiment of this review ([EXPERIMENTS.md](EXPERIMENTS.md),
[OPPORTUNITIES.md](OPPORTUNITIES.md)); those are exploratory, on seed blocks that
are now spent.

| | `docs/STATUS.md` says | Can be claimed | Cannot be claimed |
|---|---|---|---|
| **H1**, synthetic | supported | Inhibition that travels with the object beats a location tag, tuned as well as it can be, on staleness from 12 px per frame (+0.3 to +0.6 frames) and on onset latency for late arrivals in 10-object scenes (+3.6 frames). With persistent identity it also wins the first sweep at 40 px per frame (here) | The published sizes (+4.4 frames). That the label is a better key than a tag moved with the object's velocity: the two tie on the first sweep. Anything outside flat-coloured disks |
| **H1**, real video | inconclusive | With ground-truth masks as the object source, object-based inhibition is ahead of the best spatial arm by 0.24 frames of staleness [−0.45, −0.08] on 17 DAVIS sequences (here). With saliency blobs the contrast is uninformative, as published | Anything with a real object source. That the behaviours are good policies on real objects: given perfect objects they are on average no better than a random choice among them, and far from stalest-first |
| **H2** | supported | Restricting a HOG detector to attended regions scores above random windows of equal size on the study's own clip (0.57 against 0.28) and about level with them on six MOT15 clips (0.34 against 0.32) (here) | "Near-full-frame accuracy at a fraction of the compute". Running the detector on every 8th frame does better at the same detector pixels (0.58), and the controller costs more than the detector. Nothing is known for an expensive recogniser |
| **H3** | parked | Nothing | Anything; no experiment exists |
| **H4** (i) | not above centre | The thesis map predicts human fixations above chance once centre bias is controlled (shuffled AUC 0.60 against 0.50, n = 1003) and improves a centre prior (NSS +0.12). On measures that reward centre bias it is below a centre prior (here) | That scanpaths approach the human ceiling. ScanMatch at this grid cannot tell: a path that never leaves the centre scores at or above human agreement |
| **H4** (ii) | no ordering benefit | Nothing | Either direction: the test ran the second stage on stills |
| **H5** | supported on synthetic; weakened on COCO | A spatial prior learned from training targets improves search on COCO-Search18. The slot works | That the gain is category-specific rather than layout (the increment is within noise at n = 150), or that it exceeds a plain centre prior (no such arm). The synthetic result is a tautology |
| **H6** | partly, pilot | Crops on the right region (an oracle) beat full resolution at a third of the tokens. Question-conditioned crops contain the target on 65% of V\*Bench items, bottom-up crops on 10% | That attention-chosen crops preserve accuracy: in the pilot bottom-up crops lost to a uniform downsample at the same budget. That the saliency pipeline contributes inside the question-conditioned arm (not isolated). Any scaling with resolution (one budget point) |
| **H7** | supported on synthetic | One native-resolution crop per identity key beats frames and location memory when the budget allows. When objects share a colour, object files deliver 0.88 of the codes against 0.74 for the best tracker-free baseline, at six objects (here) | That object files are needed when appearance identifies the object: a colour hash does as well. That the gap grows with object count: it does not. Anything with a real model on fresh scenes, or on real video |
| **H8** | closed, not supported | Refuted as worded on COCO-Search18: weights are worse than the category prior by 0.87 fixations | That channel weights cannot guide search. The case the milestone was for (targets with no training data) was never tested, and the profile of the confirmatory run is unrecorded |
| **H9**, **H10** | not started | H9's premise holds under an oracle: the object source, not the tracker, is what made H1 undecidable on DAVIS. Changing the source moves staleness by 4 frames; changing the inhibition key by 0.25 (here) | Both as worded: neither has a direction or a threshold |
| **H11** (new) | — | In a replay with a simulated recogniser, scheduling by value of information beats round-robin by 0.04 to 0.10 knowledge from half a call per frame upward, and beats "recognise all every k-th frame" at every budget (here) | Any gain at very small budgets (it ties round-robin). Anything with a real recogniser, or on real video, where the tracker caps every policy |
| **H12** (new) | — | Remembering results on object files is worth about ten times the knowledge per call at a quarter of a call per frame, and a posterior that forgets beats the current vote counter by 0.08 to 0.14 at every budget (here) | The stated form (within 2 points of recognising everything at a fifth of the calls): at four calls per frame against 6.4 the knowledge is equal, which is a saving of three eighths, not of five times, because the tracker fragments objects |

Read down the last column. Most entries end at the same two places: the scenes
are synthetic disks, and the object source and tracker limit what any policy
can show. Those are the two things to change first
([ROADMAP.md](ROADMAP.md)).
