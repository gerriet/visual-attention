# Doing more with the core ideas

The core ideas, in the owner's words: assign resources efficiently; use
saliency and top-down influences to focus on the most relevant objects; use
high-effort recognition to learn about them; attach their identity to their
tracked saliency clusters and feature composition.

This document states that as one control problem, lists what the current system
lacks to solve it, and proposes what to build, in an order where each step
produces a measurable result. Positioning against published work is in
[RESEARCH_LANDSCAPE.md](RESEARCH_LANDSCAPE.md); the code structure it needs is
in [ARCHITECTURE.md](ARCHITECTURE.md).

## The idea as a control problem

Each tracked object file *i* carries:

- a belief about what the object is, p_i(y), a distribution over labels;
- a hazard h_i, the probability per frame that this belief has become wrong
  (the tracker swapped identities, two files merged, the object was occluded
  and something else came out, its appearance drifted);
- a relevance r_i for the current task;
- a cost c_i(p) of asking recogniser *p* about it now (region size, recogniser
  tier, tokens).

The system has a budget B per frame or per second. At each step it chooses
which objects to recognise with which recogniser. The objective is
relevance-weighted knowledge over time: how many of the things that matter are
correctly known, averaged over the stream, per unit of compute spent.

A myopic rule that is easy to implement and to test:

```
score(i, p) = r_i × expected reduction of uncertainty about i from asking p / c_i(p)
```

Between observations the belief decays toward ignorance at rate h_i, so the
score of an object recognised long ago, or involved in a tracking event, rises
again by itself. That one mechanism gives three behaviours the system has as
separate hand-written rules today: novelty preference (an unlabelled object has
maximal uncertainty), inhibition of return (a just-recognised object has little
to gain), and curiosity (the `identification` behaviour).

The formal version is a restless bandit: each object file is an arm whose
uncertainty grows when it is not observed and collapses when it is. The Whittle
index policy is the standard answer where the problem is indexable. That
framing has precedents in radar scheduling and one in robot re-perception
([RESEARCH_LANDSCAPE.md](RESEARCH_LANDSCAPE.md)); none with an expensive visual
recogniser and identities.

This framing also says where the biological inspiration earns its place.
Saliency is the prior on relevance for objects nothing is known about yet.
Onset is the hazard signal for "something changed here". Object files are the
arms. Inhibition of return is what a value-of-information rule does on its own.

## What the current system lacks for this

| Need | Today | Reference |
|---|---|---|
| A belief with uncertainty | Vote counts; the highest count wins; nothing decays; negatives are not evidence | BUGS.md, section 4 |
| A hazard signal | Tracking events (merge, revival, re-identification, occlusion) are not recorded on the file | BUGS.md, section 4 |
| A cost model | Post hoc pixel count, wrong for fixed-input networks | BUGS.md, section 4 |
| A choice | One focus per frame, all processors, fixed cadence | ARCHITECTURE.md |
| Identity beyond colour | Three-float mean colour | ARCHITECTURE.md |
| Objects that are objects | Thresholded saliency blobs; 43–61% of fixations off the annotated objects on DAVIS, against 1–2% with true masks | `docs/H9_ORACLE.md` |
| A measure of success | No experiment scores identities known per call | HYPOTHESES.md, H11 and H12 |

## A first measurement: the scheduler pilot

Full write-up, with the design, every table and the limits:
[`docs/RECOGNITION_SCHEDULER_PILOT.md`](../RECOGNITION_SCHEDULER_PILOT.md). It
is the first experiment in this repository that varies a recognition budget
against what the system knows. The real second stage tracks object files on
synthetic scenes; recognition policies are replayed offline on those traces
under a budget of B recogniser calls per frame; the recogniser is simulated.
The measure is **knowledge**: the time-averaged share of visible objects for
which some object file holds the correct identity. 120 fresh scenes,
predictions written first, exploratory.

1. **Binding is the large effect.** Remembering results on object files is worth
   a factor of about ten at a quarter of a call per frame (0.37 against 0.03,
   +0.34 [+0.30, +0.37]). With value-of-information scheduling, 4 calls per
   frame reach the knowledge of recognising everything every frame at 6.4.
2. **The belief model matters more than the schedule.** Replacing the vote
   counter with a posterior that forgets adds 0.08 to 0.14 knowledge at every
   budget and keeps the wrong-belief rate from growing with budget (0.15 against
   0.32 at B = 2). Resetting on tracking breaks halves wrong beliefs again at
   moderate budgets, but the resets inferred in the pilot also cost 0.02 to
   0.10 knowledge. Real events from the object-file store should do better than
   inferred ones; that is untested.
3. **Scheduling by value of information helps once objects can be revisited.**
   It ties round-robin up to B = 0.25, where every policy is still making first
   visits, and is ahead by 0.05 to 0.10 from B = 0.5 to 2. It beats
   "recognise all every k-th frame" at every budget (+0.04 to +0.13).
4. **Two rules in the repository are the worst arms.** Salience order
   perseverates on the same object. `identification` plateaus at 0.25: it
   declares a file settled, stops calling it, and never notices that the tracker
   has moved the file to another object.
5. **The tracker caps everything.** Even the best tracker configuration splits
   one object into 2 to 8 object files over 120 frames. On two MOT15 clips the
   saliency-blob object files cover 23 to 41% of the people and fragment each
   7 to 20 times; there, recognising everything every frame reaches only 0.09 to
   0.24 knowledge and the policies cannot be ranked.

The simulated recogniser is kinder than a real one: errors are independent
between calls, the confidence is calibrated, and the set of identities is
closed and known. No Whittle index was built.

**Consequence for the order of work.** Identity memory first, then the object
source and tracker, then the scheduler. That is the order below, with step 3
moved up in priority by this result and by the H2 and H7 controls, which point
at the same bottleneck from two other sides.

## What to build, in order

Each item names its measurable outcome and the baseline it has to beat. Sizes:
S is days, M is one to two weeks, L is more.

### 1. Make the identity core sound (S–M)

Prerequisite for everything else; no new research.

- **A label posterior in place of the vote counter.** Per label, a
  confidence-weighted evidence sum with exponential forgetting; an empty-handed
  inspection is evidence against the current label; an explicit "unknown" when
  the margin is small. `best_label()` and the vote counts stay available as
  views. Per-recogniser reliability (a confusion prior) lets a weak detector and
  a strong one vote into the same belief with different weight.
- **Evidence follows tracking events.** Merge the posteriors when files merge
  (done for votes since the December fixes). Raise the hazard on merge, revival,
  re-identification and after occlusion, so that the belief is re-opened exactly
  when the tracker is least sure.
- **A version on the object file**, incremented on those events, stamped on
  every recognition request and result. It makes late or asynchronous answers
  safe and makes identity switches auditable in the trace.
- **An embedding slot** in the object file's signature, empty by default.

Measure: on the synthetic scenes with crossing objects, label switches per
track and wrong-label frames, before and after. Baseline: today's vote counter.

### 2. A scheduler with a budget (M)

The `Scheduler` and `Budget` of [ARCHITECTURE.md](ARCHITECTURE.md), with the
myopic score above. Start with one recogniser and a per-frame call budget.
Record every call in a ledger with the terms of its score, so each decision can
be explained afterwards.

Measure (H11 and H12 of [HYPOTHESES.md](HYPOTHESES.md)): correct-identity
coverage against calls, as a curve over budgets. Baselines, all of which must
be implemented because the nearest precedent found only small gains over them:
recognise everything every frame; detect every k-th frame and carry labels on
tracks; round-robin over tracks; recency; salience order (today's
`exploration`); today's `identification`; random.

### 3. An object source (M–L): M21, in the cheapest order

1. **The oracle first** (S): ground-truth masks as the object source on DAVIS.
   It bounds what any source can deliver. **Done**
   (`docs/H9_ORACLE.md`): worth building; a quarter of a frame
   for the inhibition question, several frames for everything else.
2. **`ExternalMaskSource`** (S–M): read proposals from a directory. Any
   segmenter can then be tried offline with no change to the loop. A first
   version exists in the branch `exp/h9-oracle` (`cluster_source: external`).
   For fixed cameras, background-subtraction blobs are the cheapest real
   source: in the H2 controls they gave a detector usable person regions where
   saliency segments did not.
3. **Attention-selected prompts** (M): the saliency clusters, or a top-down
   concept, become the prompts for a promptable segmenter, called only on
   attended regions and at a low rate, as one more scheduled recogniser.
   Measure: mask recall per prompt against the segmenter's own automatic
   every-frame mode. This attacks the parts-not-objects problem directly and
   keeps the expensive model behind the budget.

Saliency then scores proposals instead of generating them, which is the
inversion [ARCHITECTURE.md](ARCHITECTURE.md) asks for.

### 4. Top-down from a learned, cheap signal (M)

H8 closed the hand-built route. The slot it used is still right.

- **Text-to-patch similarity** from a small vision-language encoder as the dense
  top-down map, as a runtime input instead of a file read at construction. It
  must beat "centre prior plus category prior" (found@10 0.49 on
  COCO-Search18), not bottom-up.
- **The same encoder pass yields crop embeddings** for the object file's
  signature: re-identification after occlusion, and "is this still the same
  object?" as a hazard signal, for one call per attended region.
- **Learning from what was recognised.** Once an object file holds a confident
  label, its own feature composition is a positive example. The VOCUS rule
  already in the code can run online on it: "find more like this one" without
  a training set. This is the withheld-category form of H8, which is the one
  that was never tested.

### 5. Recognition feeding back into priority (S–M)

Today a recognised, uninteresting object keeps being re-segmented and
re-selected by saliency until a behaviour ranks it down. A per-object gain on
the priority map, driven by relevance and uncertainty, closes the loop: known
and irrelevant regions are damped before clustering, uncertain and relevant
ones are raised. Default weight zero. Measure: fraction of recogniser calls
that changed a belief.

### 6. Tiered recognisers (M)

Cost differences between recognisers are where scheduling pays most. A cascade
of a cheap detector, an embedding model and a VLM, with the scheduler choosing
the tier per object: cheap first, expensive only where the cheap one leaves the
belief uncertain and the object is relevant. Measure: identities known per
second of recogniser time, against always using the expensive tier on a stride.
The project's own argument for H2 ("gating pays more as the recogniser gets
more expensive") has never been tested and this tests it.

### 7. Spend less on the first stage by using the second (M–L)

The loop can also allocate the system's own compute. Details and measurements
are in `docs/PERFORMANCE_2026-12.md`, "Step-3 estimates".

- **Foveated features.** Cheap channels on a coarse map everywhere; expensive
  or high-resolution channels only around object files and the strongest coarse
  peaks. The face detector is the obvious first case: it runs on the whole frame
  every frame as a stage-1 feature, which is the opposite of gating. It belongs
  behind the scheduler as a recogniser.
- **Channels at different rates.** Onset and colour every frame; symmetry,
  eccentricity, faces and stereo a few times a second, held in place by the
  object-file tracks.
- **Temporal coherence.** Recompute only where the onset channel says something
  changed. A static scene then costs little more than the onset channel.

The last two need fusion on fixed scales, which is one more reason to fix the
per-frame normalisation ([BUGS.md](BUGS.md), section 2).

### 8. Identity-keyed evidence for a video language model (L)

H7 rebuilt on the pieces above. For each tracked object, a crop is sent once,
and again only when its hazard says it changed. A text timeline of the tracks
(appeared, left, re-entered, merged) goes with it. The cache is bounded and
evicts by relevance and age. This goes on the benchmarks where uniform frames
fail (TOC-Bench counting and ordering, SVCBench unique-identity counting),
against uniform frames, four recent frames, and a segmenter-based tracker, with
controller time, time to first token and peak memory reported.

### 9. Science on the side

- **Confidence-gated object inhibition.** Inhibition keyed by object with a
  strength proportional to tracking confidence, falling back to location when
  the tracker is unsure. This matches the human literature better than either
  pure form, and predicts more return fixations after tracking failures, which
  the ScanDy and Mengers statistics can test.
- **Capacity as a resource.** The human tracking limit falls with speed and
  load. A budget that depends on object speed and crowding, with the hazard
  rate as the mechanism, is a model of that, and falls out of the scheduler for
  free.

## Three options for the next quarter

Decided on 2026-12-28: A first, B later.

| Option | Steps | Result if it works | Main risk |
|---|---|---|---|
| **A. The allocation result** (chosen) | 1, then 3 as far as a usable object source for fixed cameras, then 2 and 6 with a cheap and an expensive recogniser on tracking video with ground truth | The first measurement of the core idea in the real system: identities known per unit of total compute, against every trivial schedule. CPU only | The pilot says the gain from scheduling over round-robin is moderate (0.05 to 0.10) and the gain from binding is large; the result may be "binding and a good belief, with a simple schedule", which is still a result |
| **B. The video-language result** | 1, 3, 8 | A place on two 2026 benchmarks where the best models are 40 to 60 points below people | Needs a GPU and a working object source, and has two close competitors. The H7 controls show the advantage exists only where appearance does not identify objects, and that the tracker loses part of it |
| **C. The science result** | 1, 9, the ScanDy statistics | A model of object-based inhibition that survives identity failure, with a testable human prediction | Dataset access; a small audience. The oracle run says the inhibition key is worth a quarter of a frame on real video |

A feeds B: the posterior, the object source, the scheduler and the ledger are
what B's cache needs. C shares step 1.

Inside A the object source comes before the scheduler, although the scheduler
is the more interesting piece. Four experiments of this review point at the
object source and the tracker as the limit on everything else
([ROADMAP.md](ROADMAP.md)).
