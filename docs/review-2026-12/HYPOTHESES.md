# Hypotheses and their experiments: what is still open

For each hypothesis in [`docs/STATUS.md`](../STATUS.md): where the claim and
its experiment still come apart, and the smallest change that would close the
gap. The full chain-by-chain notes are in
[appendix/05_hypothesis_coupling.md](appendix/05_hypothesis_coupling.md).

The review ran the missing controls for H1, H2, H4 and H7, and an oracle for
H9. Those are not repeated here. Their write-ups are
[`H1_ROBUSTNESS.md`](../H1_ROBUSTNESS.md),
[`H2_CONTROLS_REDONE.md`](../H2_CONTROLS_REDONE.md),
[`H4_CENTRE_BIAS.md`](../H4_CENTRE_BIAS.md),
[`H7_BASELINES.md`](../H7_BASELINES.md) and
[`H9_ORACLE.md`](../H9_ORACLE.md), and the rows of `docs/STATUS.md` carry their
results, marked exploratory.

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
   charges the attention pipeline nothing. H6 and H7 count VLM tokens only. The
   redone H2 controls (`eval/gated_recognition.py --controls`) are the first
   to put the controller on the bill.
4. **Instruments are adapted after a null.** Three instances: H1 negative →
   symmetry port repaired → positive. H7 positive on synthetic → null on DAVIS →
   "needs another task". H8 null → channels split → positive on development
   data → null on confirmation. Each step is disclosed, and each is reasonable
   alone. Together they are a pattern a reviewer will name.
5. **Dependencies between hypotheses are not stated.** H7 presupposes H1's
   identity machinery and H6's crops. H8 presupposed that H5's prior was a
   category signal, and half of it turned out to be layout. H9 presupposes that
   off-object fixations are why H1 is undecidable on real video; the oracle run
   now supports that.
6. **No experiment in the repository tests the core idea.** The table shows it.
   The one pilot that does is
   [`RECOGNITION_SCHEDULER_PILOT.md`](../RECOGNITION_SCHEDULER_PILOT.md).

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

### H1: object-based inhibition beats space-based inhibition in dynamic scenes

The objections (latency measured without new objects, tag radii set by hand
against the spatial arm, no optimum shown) were tested. What that leaves:

- **The result that survives is "inhibition has to follow the object", not
  "the label is the right key".** A spatial tag moved with the object file's
  velocity ties the object arm on the first sweep in every four-object cell.
  It is inhibition that travels with the object under another key.
- **The "spatial" arm is not pixel-space inhibition.** It selects among object
  files and differs only in the key of the inhibition. That is a clean
  ablation, but the claim it supports is "inhibition keyed by tracker label
  beats inhibition keyed by tag position, given the tracker".
- Spatial inhibition sums without bound while object inhibition is capped at
  1.0.
- No arm reaches the round-robin oracle; about a third of the distance from the
  random floor remains for the best arms.
- Not probed: the thesis field chain, where H1 is known to fail outside the
  field's range, and real video with a real object source.
- The control is exploratory. The sizes in the H1 row need a confirmatory run
  on a fresh block.

### H2: gated recognition reaches near-full-frame accuracy at a fraction of the compute

The controls were redone and H2 as worded is not supported for a cheap
detector. Still open:

- **The premise has never been tested:** that gating pays once the recogniser
  costs far more than the controller. That needs a recogniser of tens of
  milliseconds per region or more, total wall-clock on the cost axis, and
  "strided full-frame plus a tracker that carries the labels" as the baseline.
- The redone controls ran on six development clips of up to 200 frames, with
  one detector and no intervals.
- The "sharper H2" (gating wins where the scene is cluttered) was never tested
  by varying clutter, and the six DAVIS sequences, where gating was worse than
  full-frame everywhere, are not folded into the verdict.

### H3: depth priority

*Parked.* No experiment. As worded it has no comparator ("than in the 2D
model") and no effect size.

### H4: scanpaths approach the human ceiling; the second stage's ordering helps

- **Clause (ii) is a category error.** The harness feeds a still to the second
  stage as a stream of identical frames. Object files, dwell and inhibition
  exist to follow things across frames; on a still they can only re-order the
  same blobs. "No ordering benefit" was guaranteed by the design. The clause
  should be removed or moved to video with human gaze, scored on the event
  statistics the neighbouring literature uses
  ([RESEARCH_LANDSCAPE.md](RESEARCH_LANDSCAPE.md)).
- **ScanMatch at this grid cannot carry clause (i).** A path that never leaves
  the centre scores at the human ceiling, and above it once the pre-trial
  fixation is removed. The centre-controlled map measure the review added is
  post hoc; the scanpath-level test with a centre prior in the model is owed.
- The face follow-up scores the face arm against its own detector
  ([BUGS.md](BUGS.md), section 1).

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

### H7: object files as a token cache for video

The baselines were run: on the published scenes the effect is an identity-key
effect that a colour hash reproduces, and object files earn their place only
where objects share a colour. Still open:

- **No real model has seen the scenes the claim now rests on.** The
  confirmatory run needs same-coloured objects, a budget equal to the object
  count, fresh seeds and a real model.
- There is no real-video instance: DAVIS was a tie.
- In the published study the positive result is carried by the colour
  flood-fill proto-objects (0.45 → 0.87), not by object-based inhibition (0.48
  against 0.45).
- The study script's budget and statistics ([BUGS.md](BUGS.md), section 1).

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
- "A weight vector is worth as much as the independence of its channels" is a
  post hoc hypothesis, not a finding: channel correlation was not measured.
- A likely contributor nobody has ruled out: each split channel is min-max
  normalised per frame, so an absent feature still spans the full range
  ([BUGS.md](BUGS.md), section 2).

### H9 and H10 (not started)

Both are underspecified as worded. "Decidable" and "separates" have no direction
or threshold. A class-agnostic segmenter also proposes crowds, trees and tents,
so the off-object share may not fall unless proposals are filtered to the
annotated set, which reintroduces the circularity. "Pays for the controller" in
H10 is a statement about a net cost that neither half measures.

The oracle run settled the question to ask before building M21. With perfect
objects the arms do separate, so H1 is decidable there. But the effect is a
quarter of a frame at best, while the object source itself moves staleness by
four frames. M21's justification is the second number.

## The weakest couplings still open

| Coupling | Smallest redesign |
|---|---|
| H4 (ii): ordering benefit tested on stills | Delete, or test on video gaze with event statistics |
| H5 on COCO: control is not a centre prior, n too small | Centre Gaussian arm, 600 trials, a layout-broken test set |
| H8: underpowered, own rule softened | State a smallest effect and a margin; 400 trials; a withheld-category arm |
| H6: pilot size, one budget, saliency's contribution not isolated | Full V\*Bench × budget sweep × "VLM box centre, no saliency" arm |
| H5 synthetic: tautology | Conjunction targets, a noisy channel |
| No end-to-end test of the core idea | A recogniser budget varied against identities known, in the system and with a real recogniser. A replay pilot exists |

## Rewordings with decision rules

Each replaces a claim that cannot fail as worded. None has been adopted.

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
  K/N and any sensible deduplication reaches the cap. Measured in the baseline
  run: at N = 6 the margin over the best baseline is +0.14, which passes; at
  N = 12, post hoc, it is +0.06, which does not, because the tracker loses 0.16
  against a perfect one. So the reworded H7 currently holds at 6 objects and
  fails at 12.
- **H8.** Refuted on COCO-Search18 as worded. The live form: on categories
  withheld from all training, weights learned from at most three examples beat
  bottom-up by at least 0.5 fixations at n = 400.
- **H9.** With ground-truth masks as the object source, object-based minus
  motion-compensated spatial staleness differs from zero with a paired interval
  over the DAVIS sequences. If not, H1 is not decidable on DAVIS with any
  source. (The exploratory oracle run meets it: −0.24 [−0.45, −0.08] over 17
  sequences.)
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

A first pilot of both is in
[`RECOGNITION_SCHEDULER_PILOT.md`](../RECOGNITION_SCHEDULER_PILOT.md),
summarised in [OPPORTUNITIES.md](OPPORTUNITIES.md).

## What can be claimed today

For H1, H2, H4 clause (i) and H7 the rows of `docs/STATUS.md` now say what can
and cannot be claimed. For the others:

| | `docs/STATUS.md` says | Can be claimed | Cannot be claimed |
|---|---|---|---|
| **H3** | parked | Nothing | Anything; no experiment exists |
| **H4** (ii) | untested | Nothing | Either direction: the test ran the second stage on stills |
| **H5** | supported on synthetic; weakened on COCO | A spatial prior learned from training targets improves search on COCO-Search18. The slot works | That the gain is category-specific rather than layout (the increment is within noise at n = 150), or that it exceeds a plain centre prior (no such arm). The synthetic result is a tautology |
| **H6** | partly, pilot | Crops on the right region (an oracle) beat full resolution at a third of the tokens. Question-conditioned crops contain the target on 65% of V\*Bench items, bottom-up crops on 10% | That attention-chosen crops preserve accuracy: in the pilot bottom-up crops lost to a uniform downsample at the same budget. That the saliency pipeline contributes inside the question-conditioned arm (not isolated). Any scaling with resolution (one budget point) |
| **H8** | closed, not supported | Refuted as worded on COCO-Search18: weights are worse than the category prior by 0.87 fixations | That channel weights cannot guide search. The case the milestone was for (targets with no training data) was never tested |
| **H9**, **H10** | not started | H9's premise holds under an oracle: the object source, not the tracker, is what made H1 undecidable on DAVIS. Changing the source moves staleness by 4 frames; changing the inhibition key by 0.25 | Both as worded: neither has a direction or a threshold |
| **H11** (new) | — | In a replay with a simulated recogniser, scheduling by value of information beats round-robin by 0.04 to 0.10 knowledge from half a call per frame upward, and beats "recognise all every k-th frame" at every budget | Any gain at very small budgets (it ties round-robin). Anything with a real recogniser, or on real video, where the tracker caps every policy |
| **H12** (new) | — | Remembering results on object files is worth about ten times the knowledge per call at a quarter of a call per frame, and a posterior that forgets beats the current vote counter by 0.08 to 0.14 at every budget | The stated form (within 2 points of recognising everything at a fifth of the calls): at four calls per frame against 6.4 the knowledge is equal, which is a saving of three eighths, not of five times, because the tracker fragments objects |

Read down the last column, and the same column in `docs/STATUS.md`. Most
entries end at the same two places: the scenes are synthetic disks, and the
object source and tracker limit what any policy can show. Those are the two
things to change first ([ROADMAP.md](ROADMAP.md)).
