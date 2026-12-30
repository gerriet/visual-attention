# Position against current research (December 2026)

Where the system stands against work from 2022 to 2026, where it cannot win,
where it could, and what must be shown for each.

## How far to trust this document

Three literature passes were run by subagents with web search. The third pass
re-opened the primary page of every claim that a recommendation rests on. Tags:

- **[V]** the number was read from the primary page (arXiv abstract or HTML,
  journal page, repository README) in this session. The reading tool returns a
  summary of the page, so a [V] number was seen on the page but not checked
  against the PDF.
- **[S]** from a search snippet or a secondary page. Treat as unverified.

Nothing was reproduced. Leaderboard numbers are mostly reported by the model's
own authors. Every statement of the form "no prior work does X" rests on not
finding it, which is weak evidence. The complete notes, with all references and
a list of what was not searched, are in the appendix:
[07](appendix/07_lit_vlm_efficiency.md), [08](appendix/08_lit_attention_objects.md),
[09 (verification and corrections)](appendix/09_lit_verification_and_gaps.md).
Where 09 corrects 07 or 08, this document follows 09.

**Second check, 2026-12-28.** Three days after the survey, 68 claims from 25 of the
sources below were opened again on their primary pages, with the same kind of
tool and the same limit: a summary of the page was read, not the PDF. Most
stood. The text was changed in these places:

- *Corrected.* SVCBench's best score on unique-identity counting is 37.8, not
  36.5. ScanDy found that space-based inhibition makes inspections rise too
  fast, not that it makes them too short. The caveat of Memory for Attention
  was misstated. DeepGaze3.5-VL's +46% is against a DeepGaze III with a matched
  backbone. ZoomEye's figures are in its abstract and could not be matched to
  its table.
- *Tightened*, where the page supports less than the sentence said:
  SimpleStream's 13 baselines, what ObjectStream caches, re-identification on
  TOC-Bench, the videos and the best case of Perceive What Matters, the radar
  paper, the authorship of the AdaptiveNN follow-up, why ScanDy left videos
  out, and the second pair of latency figures in the SpiNNaker paper.
- *Upgraded.* The DeepEyes figures, tagged [S], were found on the primary page.

None of these changes a conclusion of this document. The [S] claims other than
DeepEyes and DHF1K were not opened again.

## The short version

1. **Hand-built low-level channels cannot be the claim.** The literature and the
   project's own results agree. Semantics drive gaze and search in natural
   scenes. Learned channel weights were not supported (H8). Bottom-up crops find
   a V\*Bench target about one time in ten. A VLM-based scanpath model now
   reaches 2.18 bits of information gain on MIT1003 [V].
2. **The defensible contribution is the stateful controller**: tracking, object
   files, object-based inhibition, onset capture, and budgeted scheduling of
   expensive recognition, wrapped around components that are learned but cheap.
   Deep models are mostly stateless per frame. The stateful ones (video
   segmenters with a memory bank) are not budgeted and store no verdicts.
3. **The place to compete is identity over time under a cost budget.** Two public
   benchmarks from 2026 measure exactly what uniform frame sampling cannot do,
   and the best models are far below people on them.
4. **Do not compete** on V\*Bench accuracy, raw saliency or scanpath likelihood,
   raw tracking accuracy, or streaming detection accuracy.

## What this review's own experiments add

The survey above was written before the review's experiments had run (their
write-ups are listed in [README.md](README.md)). They sharpen three of its points.

- **Point 2 holds for binding, not for placement.** Remembering recognition
  results on object files was worth about ten times the knowledge per call in
  the scheduler pilot. Placing a cheap detector by bottom-up saliency was worth
  about as much as placing it at random on six MOT15 clips, and less than
  running it on every 8th frame. The claim to defend is the memory and the
  schedule, not the spotlight.
- **Point 3 needs scenes where appearance does not identify the object.** On
  distinct-coloured objects a colour hash did as well as object files. Identity
  benchmarks built on look-alike objects (unique counting, ordering) are the
  right place, and synthetic disks with one colour each are not.
- **The object source is the first thing a comparison with any published system
  will expose.** With saliency blobs, 43 to 61% of fixations on DAVIS miss every
  annotated object; with true masks 1 to 2%. Every system in the tables below
  starts from a learned segmenter or detector.

## Where it cannot win

| Arena | State of the art | Why not |
|---|---|---|
| Fixation prediction on stills (MIT1003, MIT300) | DeepGaze3.5-VL: 2.18 bits information gain on MIT1003, +46% over a DeepGaze III with a matched backbone; a per-fixation likelihood conditioned on the scanpath so far [V] | Semantics come from a pretrained VLM. The thesis map carries far less. See the centre-controlled measurement in [`docs/H4_CENTRE_BIAS.md`](../H4_CENTRE_BIAS.md) |
| Video saliency (DHF1K) | AUC-J about 0.92 [S; 0.922 at the top of the benchmark's leaderboard on 2026-12-28]; moves 1–2% a year | Saturated; learned |
| V\*Bench accuracy | 96.9% (two models tied), 14 models listed, 11 self-reported, 191 questions [V] | Saturated; the top is within noise |
| Target guidance from hand-built channels | Project's own H8 and H5 results; attention-based croppers | Learned guidance must supply the target prior |
| Trained zoom agents (DeepEyes class) on accuracy | HR-Bench 4K/8K 75.1 / 72.6 [S; found in the paper's table in the second check, arXiv 2505.14362] | Trained end to end |
| Multi-object tracking accuracy (DanceTrack HOTA 71–76 [S]) | Learned re-identification | The field tracker has no learned appearance model and no tracking score |
| Token pruning at moderate ratios on general VQA | Random selection is a strong baseline; deep-layer pruners are no better than random [V for 2512.07580] | Nothing to gain. Note the correction: the claim "uniform downsampling beats attention pruners" was **not** found in the cited papers; what they show is that random selection is hard to beat |

## Nearest prior work, and what it leaves open

### Object-keyed memory for video language models

**ObjectStream** (arXiv 2607.28312, July 2026) [V] is the closest published
relative of H7. It is training-free. Objects are regions of salient tokens in
the frozen model's own features, linked across frames by cosine similarity into
tracks, with a bounded memory (64 objects × 8 tokens online) and a store for
transient changes. Reported on Qwen2.5-VL-7B: OVO-Bench real-time perception
63.3 → 73.3, time to first token 13.4 → 6.7 s, peak memory 40.5 → 19.9 GB, and
82.5% of visual tokens discarded offline. Code is released.

What it leaves open: it caches visual tokens per track and stores no verdicts. It has
no explicit re-send policy with a cost model. It does not compare against the
four-frame baseline below. It reports no identity-specific benchmark.

One result in it is a warning. A variant that takes objects from an external
segmenter and feature model scored 73.8 against 73.3, at about three times the
time to first token. A better identity source did not help on that benchmark. A
classical tracker as the identity source is therefore not a contribution in
itself. The contribution would have to be cost and change-triggered re-sending.

**SimpleStream** (arXiv 2604.02317) [V]: the last four frames given to an
off-the-shelf model score 67.7 on OVO-Bench (average) and 80.59 on
StreamingBench, in a comparison with 13 offline and online video-language
baselines that, by the authors' account, it matches or beats. The authors'
conclusion is that a memory module counts as progress only if it beats this
under the same protocol. Any H7 claim on a public streaming benchmark has to
clear this baseline. (The 67.7 is an average over subsets; it is not comparable
with ObjectStream's 73.3, which is one subset under another protocol.)

**Track, Then Bind** (arXiv 2610.31471) [V, abstract]: a promptable video
tracker numbers the candidates, a frozen VLM binds the question's target to a
track, and the answer is given from a text description of the tracks. On
TOC-Bench, tracker-derived visibility timelines add 8.8 to 17.9 points for open
models. This already shows that external tracking helps identity questions. A
contribution has to be about cost, bounded memory and scheduling, not about
"identity helps".

### Question-conditioned zooming on high-resolution stills

The H6 pilot result (the right crop beats full resolution at a third of the
tokens; bottom-up saliency finds the target about 10% of the time;
question-conditioned grounding about 65%) matches the field. The guidance signal
that works is the VLM's own question-to-image attention.

| Work | What it shows |
|---|---|
| ViCrop (arXiv 2502.17422, ICLR 2025) [V] | Models attend to the right region even when they answer wrong; training-free crops from attention or gradient maps improve two models on seven benchmarks |
| Look Again, Then Trust (arXiv 2612.05322) [V] | Answer at low resolution, then append the attended region's full-resolution tokens to the same cache: 0.45× the full-image time. It stays **below** full-image accuracy on HR-Bench (7B model: 66.4 against 71.0 on 4K) and **ties** a ViCrop-style crop at matched time, with about half the visual tokens |
| HiVES (arXiv 2612.09681) [V] | Training-free recursive search guided by the model's own attention; the abstract gives no numbers |
| ZoomEye (arXiv 2411.16044) [V, abstract] | Tree search over zoomed regions. The abstract gives +15.7% and +17.7% on HR-Bench for an 8B model. The second check could not match these to the paper's table (there +9.1 on 4K and +16.3 on 8K overall), so the size is uncertain |

This slot is crowded and the realistic outcome is a tie. The part the controller
could add is sequencing several foveae with inhibition of return and a stopping
rule. In this regime the learned signal does the work and the controller adds
order. H6 should be reworded accordingly or deprioritised.

### Foveated and glimpse models

AdaptiveNN (arXiv 2509.15333) [V] learns coarse-to-fine fixations with
reinforcement learning and reports up to 28× lower inference cost at equal
accuracy (a best case over 17 benchmarks). A follow-up by other authors (arXiv
2610.19624) [V] reaches 81.9% ImageNet top-1 with 2.45 of 4 fixations using a
learned stopping rule. These are trained, single-image and single-object. They
are the standard to copy for reporting: an accuracy-versus-compute curve.

### Object-based attention models of human gaze

**ScanDy** (Roth et al., PLOS Computational Biology 2023) [V] compared five
models on free viewing of video. The object-based model with object-based
inhibition, using saliency to rank objects, matched human scanpath statistics
best. With space-based inhibition, inspections rose faster and further than in
people. Objects were given by segmentation and tracking, on 23 of 50 videos;
about half the clips, with many objects and heavy occlusion, were left out.

**Mengers et al.** (Journal of Vision 2025, arXiv 2408.01322) [V, abstract]
segment the scene recursively with a Bayesian filter, and the uncertainty about
object boundaries drives gaze. The delay before return saccades emerges without
an explicit temporal inhibition of return.

These are the direct scientific neighbours of H1, and they point at a better
test than H4. Both evaluate on the balance of four kinds of gaze event
(background, detection, inspection, return) in dynamic scenes, which is where an
object-file readout should matter. Both also take objects as given, so neither
tests inhibition that must survive identity failure. That is the regime this
project is in and where it has something to add.

The human literature adds a caution [S for most of it]: object-based inhibition
on moving objects is weaker than location-based inhibition, oculomotor
inhibition is mostly location-based, and tracking capacity is a flexible
resource that falls with speed and load, not a fixed four items. A model that
scales object-based inhibition by tracking confidence and lets location-based
inhibition carry the rest fits that literature better than "object-based beats
space-based".

### Scheduling recognition by expected information gain

| Work | What it does | What is missing relative to the project's idea |
|---|---|---|
| Perceive What Matters (arXiv 2603.13176, ICRA 2026) [V] | Schedules a detector and a pose module per frame by information gain minus cost over tracked entities; up to 27.5% lower latency, which is the best of three videos (about 9% and 20% on the other two) | Schedules modules, not objects; no identity metric |
| Memory for Attention (arXiv 2607.23797) [V] | Each map entry is a restless arm with a Whittle-type index for re-observation under a perception budget, in a household simulator | No recogniser, no identities. Its own caveat matters: the gain over relevance-weighted recency is small (+2.9% over 26 queries), needs objects that differ strongly in change rate, and reverses when they do not. At a tight budget (3%) even the gain over a category prior is near zero |
| Radar beam scheduling with Whittle indices (arXiv 2612.05786; Niño-Mora and Villar 2010 [S]) | Dwell scheduling over tracked targets as a restless bandit | Another sensor; no recognition |

No work was found that schedules an expensive recogniser per tracked object by
value of information and reports correct identities per call on real video. The
formal framing is well supported. The warning from the nearest precedent is that
the scheduler must beat round-robin and recency schedules, not just random, and
the margin may be small. The pilot in [OPPORTUNITIES.md](OPPORTUNITIES.md) was
designed around that warning.

### Object sources that could feed object files

| System | Relevant fact |
|---|---|
| SAM 3 (arXiv 2511.16719) [V] | Concept-prompted detection and tracking with identities; 848M parameters; requires a CUDA GPU. No CPU numbers. (A speed figure quoted in the first pass could not be found on the primary pages.) |
| EdgeTAM (arXiv 2501.07256) [V] | SAM 2-class video tracking at 16 frames per second on a phone |
| Unsupervised slot models, cut-based proposals | Need training or are slow [S] |

Nothing verified runs at full quality in real time on a CPU. The practical
design is the one the project already aims at: the cheap tracker runs always,
and a segmenter or embedding model is called only on attended regions, at a low
rate, as one more scheduled processor.

### Neuromorphic and dynamic-field work

The one quantified figure found is an event-camera proto-object saliency system
on SpiNNaker for the iCub: 16 ms latency against 170 ms on a GPU, on six boards,
with no power figure [V]. (The paper's conclusion gives 17.5 ms against 120 ms.) No recent dynamic-field tracking work with numbers was
found. This is an architecture comparison, not a benchmark to enter.

## Where it could win

Ranked after verification.

### 1. Identity-dependent video questions, with cost accounting

Two benchmarks measure what the object file is for.

| Benchmark | What it asks | Best model | Human |
|---|---|---|---|
| **TOC-Bench** (arXiv 2605.09904; 2,323 questions, 1,951 videos) [V] | Count, order, state and continuity of objects over time | 47.1 overall (random 30.4). Count 18.3, order 24.8 | 89.3. Count 84.0, order 80.0 |
| **SVCBench** (arXiv 2603.12703, ECCV 2026; 406 videos, 1,000 streaming questions) [V] | Counting as state maintenance, including cumulative unique identities | 37.8 on unique-identity counting | 94.5 |

Most models there sample 32 frames uniformly, and uniform sampling plainly
fails. The re-identification dimension of TOC-Bench is at ceiling (several
models reach 100) and should be excluded.

What must be shown, with one frozen VLM:

1. Identity-keyed evidence (track ids, a visibility timeline, one crop per
   object, re-sent on change) beats uniform frames and the four-recent-frames
   baseline at equal visual tokens.
2. It matches a segmenter-based tracker pipeline (Track, Then Bind) at lower
   tokens, lower time to first token and CPU-only front-end cost.
3. Controller time is reported on the same axis as model time.

Risks: these videos are built from occlusion-heavy segmentation datasets, and
the saliency-blob object source is the weakest part of the system (on DAVIS, 42
to 61% of fixations land off the annotated objects). This direction needs M21
(an object source) first. Whether more uniform frames close part of the gap is
unknown.

### 2. A streaming frontier against ObjectStream and SimpleStream

Same backbone, same hardware, accuracy against visual tokens, time to first
token and peak memory, on the OVO-Bench real-time and backward-tracing subsets
plus SVCBench. ObjectStream's code is public, so it can be rerun locally. The
win would have to come from change-triggered re-sending, since ObjectStream's own
ablation says a better identity source did not help.

### 3. "Calls to know": correct identities per recogniser call

Coverage and correct-identity fraction against the number of recogniser calls,
on multi-object video, for a scheduler over object files. Baselines:
detect-every-k plus tracking, round-robin over tracks, recency, random regions.
No published number exists for the metric, which is both the opening and the
risk: there is no accepted benchmark, and a strong detect-every-k baseline may
tie in easy scenes. This is the direction that most directly expresses the
project's core idea, and it needs no VLM and no GPU. A first pilot is in
[OPPORTUNITIES.md](OPPORTUNITIES.md).

### 4. Human-likeness of gaze in dynamic scenes (as science, not as a system claim)

Score the object-file readout on the event statistics ScanDy and Mengers use
(detection, inspection, return, and return delay), and test one prediction they
cannot make because their objects are given: with inhibition gated by tracking
confidence, returns should increase after tracking failures.

### 5. Things worth reporting that no benchmark rewards

- **Time to first recognition of an object that appears.** Onset is the one
  classical channel that learned models do not supply. It needs a purpose-built
  test; the synthetic generator already has late arrivals.
- **An auditable compute ledger.** Every recogniser call tagged with the reason
  it was made. No other system in this survey can say why it looked.

## Reporting standard to adopt

There is no accepted leaderboard for accuracy per token, joule or millisecond.
The defensible practice in the papers above:

- accuracy against visual tokens **and** measured time to first token and peak
  memory on named hardware (ObjectStream, Look Again);
- speed-up at a fixed fraction of preserved accuracy (the PAA-Bench method,
  arXiv 2610.24740 [V], which also shows token count is a poor proxy for cost);
- controller overhead declared in the same unit;
- every result as lift over a random arm and a uniform arm at equal budget.

The project currently reports token counts only, and charges the controller
nothing (see [HYPOTHESES.md](HYPOTHESES.md)).

## What this implies for the roadmap

| Hypothesis | Implication |
|---|---|
| H6 (token budget on stills) | Crowded; reword as "question-conditioned attention plus coverage", compare at matched time against a ViCrop-style crop on HR-Bench, or deprioritise |
| H7 (object files as a video cache) | The live direction. Move from DAVIS (a segmentation set, where a tie is uninformative) to TOC-Bench count and order questions and SVCBench unique counting; add the four-frame and ObjectStream baselines |
| H8 (learned channel weights) | Closed. Replace the top-down term with a learned cheap signal: text-to-patch similarity from a small vision-language encoder, or the VLM's own attention. Any new signal must beat "centre plus category prior", not bottom-up |
| H9 (object source) | Prerequisite for directions 1 and 2. The oracle test was run in this review and supports building it (`docs/H9_ORACLE.md`) |
| H2 (gated recognition) | Not supported for a cheap detector once real controls are run (`docs/H2_CONTROLS_REDONE.md`). Becomes the scheduling question with an expensive recogniser: direction 3 |
| H1, H4 | Science track: the ScanDy and Mengers statistics are the right external target |
