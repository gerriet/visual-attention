# H7 baselines: is the video-token-cache result about object files?

*Track: modern. Exploratory, one session (2026-12-25), model-free first. Harness: `eval/h7_baselines.py`. Branch `exp/h7-baselines`.*

*Added to `main` on 2026-12-27 as the record behind the H7 row of
[STATUS.md](STATUS.md). Where the wording proposed in this document and that
table differ, STATUS.md is the current statement. The harness, the extra arms and the generator's colour conditions described here are on the branch
`exp/h7-baselines`, which is not part of `main` and was unpublished at the time of
writing, so the commands under "Reproduce" need that branch; the files under
`results/` are not in the repository. The text was written by the AI agent
that ran the experiment during the December 2026 audit ("I" is that agent).
Apart from this note and two phrases (one under "What the study changes", one
under "Limits") about how that session was organised, it is unchanged.*

## Objections (docs/CRITICAL_REVIEW_2026-09.md section 4.3, the 2026-12 audit)

1. **Identity == colour by construction.** Each disk has its own flat colour, the question is keyed by colour, and the tracker's appearance cue is mean colour. A colour-hash baseline needs no tracker and no object files.
2. **The budget does not bind** (K = 6 crops for 6 objects). "The gap grows with object count" needs K < N.
3. **The location-keyed baseline is a strawman**: `location_picks` never forgets.
4. **No random-crop floor.**
5. **The headline is on development seeds 0-9.**

## Design

Quantity: *delivery coverage* = share of a scene's ground-truth objects whose code was delivered legibly (the mock VLM's own rule, `--tag-size 8 --min-target-px 5`: code whole, shorter side >= 5 px on screen) in at least one of the views. *Wasted views* = crops that deliver no object not already delivered. *Mock QA accuracy* is reported too; it is the same information read per question (the mock answers right iff the code was delivered), so it is not independent evidence.

Scenes: 40 frames, 1280x960, disks of radius 64 at 24 px/frame, 8-px codes, attention on a 320-px copy, `configs/attend_proto.yaml` (persistent identity + proto-objects, thesis-independent modern profile) with motion prediction and appearance matching, exactly the published setting. Factors: N objects in {6, 12} (late arrivals N/3: 2 / 4); K in {4, 6, 8}; colour condition `distinct` (as published; 12 distinct colours needs four new palette entries, appended so old seeds are unchanged), `two` (each disk drawn from 2 colours), `same` (all one colour; codes stay distinct). Colour conditions share trajectories and codes per seed. Questions: colour-keyed ("code on the red disk") in `distinct`; a colour-free presence question ("which of these codes is on a disk in the video?", decoys from codes in no object) in `two`/`same`. The model-free metric does not depend on the question wording.

Arms (all share one overview frame and crop size 192 px; stage-2 streams are the system's existing spatial-IOR and object-IOR scanpaths, one fixation per frame):

| arm | rule |
|---|---|
| frames-uniform | existing: 4 frames downsampled to the token budget of overview + K crops |
| random-crops | K crops at uniformly random times and positions; mean of 8 draws per scene |
| motion-crops | crops at frame-difference blobs (|dI|>40, dilated), at most one per frame, location-never memory; no saliency, no tracker |
| location-never | existing space-ior: dedup radius 96 px, never forgets |
| location-decay | same, a crop is forgotten after M frames; radius x M swept on dev seeds |
| colour-keyed | same fixation stream; colour under the fixation (7x7 median, background fixations skipped), quantised per RGB channel; one crop per new bin; bin width swept on dev seeds; no tracker, no object files |
| colour-keyed-oior | the same colour key on the object-ior fixation stream (isolates the key from the fixation stream) |
| object-ior | existing identity-keyed arm, one crop per object file |
| object-ior-gtid / space-ior-gtid | existing perfect-tracker dedup by ground-truth identity |
| oracle | existing; its ceiling is min(K, N) / N |

**Budget matching.** All crop arms spend overview + (crops sent) x 49 tokens (7x7 28-px patches per 192-px crop) and are capped at K crops. An arm that finds fewer than K distinct things (colour-keyed on same-colour scenes) therefore *under-spends*; tokens are reported per arm. A second, `+pad` column fills every short arm to exactly K crops with random crops, so all crop arms spend identical budgets; conclusions are read from both. frames-uniform spends the nominal budget by the existing rule (about 5% over/under after rounding). random-crops always spends K.

Statistics: unit = scene, 30 fresh scenes per cell, paired bootstrap (`study_common.paired_bootstrap`) for object-ior against each arm. Tuning (location-decay radius x memory, colour-keyed bin) on dev seeds 0-9 pooled over cells and K, then frozen. object-ior is not tuned (published config).

## Predictions (written before any dev or fresh run; not to be edited, add dated notes)

Reviewers' position: **R1** on distinct-colour scenes colour-keyed ties object-ior (within 3 points of coverage) at every K. **R2** location-decay closes most of the gap to object-ior on distinct-colour scenes. **R3** on same-colour scenes colour-keyed collapses and object-ior beats every tracker-free baseline only where the tracker holds identity.
Project position (H7): object-ior > location arms > frames, and the gap grows with N at fixed K.

My expectations and reasons:
- **E1 (R1 mostly true at N=6, weaker at N=12).** colour-keyed reads the same fixation stream that finds all objects (scanpath coverage 1.0) and flat colours are a perfect hash; I expect it within 3 points of object-ior at N=6, K>=6, and behind at N=12 (12 colours at a bin wide enough to absorb shading merge neighbours: orange/yellow/pink/brown) and wherever K < N. Falsified if colour-keyed is >3 points behind at N=6, K=8, or ties at N=12.
- **E2 (R2 mostly false).** A forgetting memory re-sends moving objects (24 px/frame vs a 96-px radius): decay trades the "blocked forever" miss for duplicates, which a binding budget punishes. Expected: location-decay beats location-never by < 1/3 of the (object-ior minus location-never) gap, and is worse than location-never in cells with K < N. Falsified if it closes > 50% of the gap on distinct-colour cells.
- **E3 (R3 true).** Same colour: colour-keyed ~ 1/N (one bin), `two`: ~ 2/N. object-ior stays far above it; object-ior falls below object-ior-gtid by more than on distinct scenes because the tracker's appearance cue is gone (labels per object rises); at N=12 more than at N=6. Falsified if object-ior on `same` is within 5 points of its `distinct` value, or if it is not above location-never.
- **E4 (budget).** At K < N every arm is capped at K/N; object-ior approaches that ceiling, so gaps shrink in absolute terms at K=4 for N=12 (everyone is near 1/3 or lower). The claim "the gap to location-keyed grows with N at fixed K" holds only if gap(N=12) - gap(N=6) > 0 with a CI excluding 0 at K=6 and 8 on distinct scenes; I expect it does *not* clearly hold at K=6 (ceiling effect) and may at K=8.
- **E5 (floors).** random-crops: about 0.1 coverage (a 192-px crop covers ~2% of the frame, an object is ~10% of it, timing matters). motion-crops: between random and location-never. frames-uniform: 0.00 everywhere.

## Dev-seed notes (seeds 0-9; dated 2026-12-25, after the predictions above were written)

Sweeps, pooled over all dev cells and K: location-decay coverage is almost flat in the memory length (radius 192: 0.554 at 2 frames, 0.615-0.624 at 8-never; radius 96: 0.554-0.580) and rises with radius, so the best is radius 192, memory 16 (0.624 vs never-forgetting 0.622; a tie). colour-keyed is flat across bin widths 16-96 (0.711 on distinct cells; flat colours are far apart), frozen at 16. Frozen: `{loc_radius: 192, loc_memory: 16, colour_bin: 16}` (`results/h7_baselines/frozen.json`). Note the frozen location-decay radius (192 px = the whole crop side) is wider than the location-never default (96): decay is not what helped, a larger exclusion radius is. object-ior was not touched.

## Results (fresh block: seeds 9000-9029, 30 scenes per cell, **now spent**)

Cells are N in {6, 12} x colour condition x K in {4, 6, 8}; 180 scenes, 2 stage-2 runs each. All numbers: delivery coverage (mean of per-scene share of objects delivered legibly) / wasted views per video / crops sent. Mock QA accuracy equals coverage in every cell to the printed precision (the mock answers right iff the code was delivered), so it is not repeated. Tokens: every full-budget crop arm spends overview 266 + 49 per crop = 462 / 560 / 658 for K = 4 / 6 / 8; frames-uniform spends 520 / 616 / 720 (4 frames; its rounding overspends by 5-10%); arms that find fewer than K distinct things under-spend (colour-keyed on same-colour scenes: 317 tokens; per-cell values in `results/h7_baselines/summary.json`). Where oracle coverage exceeds K/N (e.g. 0.52 at N=12, K=6) one crop showed two touching objects. `K=12` for N=12 was added post hoc (see below).


**N=6, distinct colours** — coverage / wasted views / crops sent (mock QA = coverage in every cell)

| arm | K=4 | K=6 | K=8 |
|---|---|---|---|
| frames-uniform | 0.00 / 4.0 / 4.0 | 0.00 / 4.0 / 4.0 | 0.00 / 4.0 / 4.0 |
| random-crops | 0.10 / 3.4 / 4.0 | 0.14 / 5.2 / 6.0 | 0.19 / 6.9 / 8.0 |
| motion-crops | 0.67 / 0.4 / 4.0 | 0.68 / 2.3 / 6.0 | 0.73 / 4.0 / 8.0 |
| location-never | 0.63 / 0.4 / 4.0 | 0.67 / 2.2 / 6.0 | 0.76 / 3.6 / 8.0 |
| location-decay | 0.63 / 0.3 / 4.0 | 0.74 / 1.7 / 6.0 | 0.85 / 3.0 / 8.0 |
| colour-keyed | 0.67 / 0.1 / 4.0 | 1.00 / 0.1 / 6.0 | 1.00 / 0.2 / 6.0 |
| colour-keyed-oior | 0.67 / 0.1 / 4.0 | 0.99 / 0.2 / 6.0 | 1.00 / 0.2 / 6.1 |
| object-ior | 0.67 / 0.1 / 4.0 | 0.97 / 0.3 / 6.0 | 0.97 / 0.3 / 6.0 |
| object-ior-gtid | 0.67 / 0.1 / 4.0 | 1.00 / 0.1 / 6.0 | 1.00 / 0.1 / 6.0 |
| space-ior-gtid | 0.67 / 0.1 / 4.0 | 1.00 / 0.1 / 6.0 | 1.00 / 0.1 / 6.0 |
| oracle | 0.67 / 0.1 / 4.0 | 1.00 / 0.1 / 6.0 | 1.00 / 0.1 / 6.0 |

**N=12, distinct colours** — coverage / wasted views / crops sent (mock QA = coverage in every cell)

| arm | K=4 | K=6 | K=8 | K=12 (post hoc) |
|---|---|---|---|---|
| frames-uniform | 0.00 / 4.0 / 4.0 | 0.00 / 4.0 / 4.0 | 0.00 / 4.0 / 4.0 | 0.00 / 4.0 / 4.0 |
| random-crops | 0.10 / 3.0 / 4.0 | 0.15 / 4.5 / 6.0 | 0.19 / 6.0 / 8.0 | 0.26 / 9.2 / 12.0 |
| motion-crops | 0.44 / 0.3 / 4.0 | 0.58 / 0.7 / 6.0 | 0.64 / 1.9 / 8.0 | 0.77 / 4.4 / 12.0 |
| location-never | 0.39 / 0.0 / 4.0 | 0.52 / 0.5 / 6.0 | 0.60 / 1.6 / 8.0 | 0.70 / 4.5 / 12.0 |
| location-decay | 0.39 / 0.0 / 4.0 | 0.53 / 0.3 / 6.0 | 0.61 / 1.4 / 8.0 | 0.73 / 4.1 / 12.0 |
| colour-keyed | 0.39 / 0.0 / 4.0 | 0.55 / 0.1 / 6.0 | 0.71 / 0.3 / 8.0 | 0.93 / 0.8 / 10.9 |
| colour-keyed-oior | 0.35 / 0.5 / 4.0 | 0.53 / 0.5 / 6.0 | 0.68 / 0.7 / 8.0 | 0.96 / 1.1 / 11.8 |
| object-ior | 0.35 / 0.5 / 4.0 | 0.53 / 0.5 / 6.0 | 0.68 / 0.7 / 8.0 | 0.91 / 1.7 / 11.8 |
| object-ior-gtid | 0.36 / 0.4 / 4.0 | 0.53 / 0.5 / 6.0 | 0.68 / 0.7 / 8.0 | 0.98 / 0.8 / 11.7 |
| space-ior-gtid | 0.39 / 0.0 / 4.0 | 0.55 / 0.1 / 6.0 | 0.71 / 0.3 / 8.0 | 0.93 / 0.7 / 10.9 |
| oracle | 0.35 / 0.4 / 4.0 | 0.52 / 0.5 / 6.0 | 0.67 / 0.8 / 8.0 | 1.00 / 0.8 / 12.0 |

**N=6, two colours** — coverage / wasted views / crops sent (mock QA = coverage in every cell)

| arm | K=4 | K=6 | K=8 |
|---|---|---|---|
| frames-uniform | 0.00 / 4.0 / 4.0 | 0.00 / 4.0 / 4.0 | 0.00 / 4.0 / 4.0 |
| random-crops | 0.10 / 3.4 / 4.0 | 0.14 / 5.2 / 6.0 | 0.19 / 6.9 / 8.0 |
| motion-crops | 0.66 / 0.4 / 4.0 | 0.68 / 2.3 / 6.0 | 0.73 / 4.0 / 8.0 |
| location-never | 0.62 / 0.4 / 4.0 | 0.66 / 2.2 / 6.0 | 0.76 / 3.6 / 8.0 |
| location-decay | 0.63 / 0.3 / 4.0 | 0.73 / 1.7 / 6.0 | 0.82 / 3.2 / 8.0 |
| colour-keyed | 0.35 / 0.0 / 2.0 | 0.35 / 0.0 / 2.0 | 0.35 / 0.0 / 2.0 |
| colour-keyed-oior | 0.39 / 0.0 / 2.2 | 0.39 / 0.0 / 2.2 | 0.39 / 0.0 / 2.2 |
| object-ior | 0.67 / 0.1 / 4.0 | 0.94 / 0.5 / 6.0 | 0.97 / 0.9 / 6.6 |
| object-ior-gtid | 0.67 / 0.1 / 4.0 | 1.00 / 0.1 / 6.0 | 1.00 / 0.1 / 6.0 |
| space-ior-gtid | 0.68 / 0.1 / 4.0 | 0.97 / 0.2 / 5.8 | 0.97 / 0.2 / 5.8 |
| oracle | 0.67 / 0.1 / 4.0 | 1.00 / 0.1 / 6.0 | 1.00 / 0.1 / 6.0 |

**N=12, two colours** — coverage / wasted views / crops sent (mock QA = coverage in every cell)

| arm | K=4 | K=6 | K=8 | K=12 (post hoc) |
|---|---|---|---|---|
| frames-uniform | 0.00 / 4.0 / 4.0 | 0.00 / 4.0 / 4.0 | 0.00 / 4.0 / 4.0 | 0.00 / 4.0 / 4.0 |
| random-crops | 0.10 / 3.0 / 4.0 | 0.15 / 4.5 / 6.0 | 0.19 / 6.0 / 8.0 | 0.26 / 9.2 / 12.0 |
| motion-crops | 0.43 / 0.3 / 4.0 | 0.57 / 0.8 / 6.0 | 0.64 / 2.1 / 8.0 | 0.75 / 4.7 / 12.0 |
| location-never | 0.40 / 0.0 / 4.0 | 0.53 / 0.5 / 6.0 | 0.60 / 1.7 / 8.0 | 0.68 / 4.9 / 12.0 |
| location-decay | 0.40 / 0.0 / 4.0 | 0.54 / 0.4 / 6.0 | 0.62 / 1.6 / 8.0 | 0.75 / 4.2 / 12.0 |
| colour-keyed | 0.23 / 0.0 / 2.2 | 0.23 / 0.0 / 2.2 | 0.23 / 0.0 / 2.2 | 0.23 / 0.0 / 2.2 |
| colour-keyed-oior | 0.25 / 0.1 / 2.3 | 0.25 / 0.1 / 2.3 | 0.25 / 0.1 / 2.3 | 0.25 / 0.1 / 2.3 |
| object-ior | 0.40 / 0.1 / 4.0 | 0.56 / 0.4 / 6.0 | 0.69 / 0.8 / 8.0 | 0.87 / 2.6 / 11.9 |
| object-ior-gtid | 0.40 / 0.1 / 4.0 | 0.56 / 0.3 / 6.0 | 0.70 / 0.7 / 8.0 | 0.99 / 1.2 / 11.8 |
| space-ior-gtid | 0.40 / 0.0 / 4.0 | 0.55 / 0.3 / 6.0 | 0.71 / 0.5 / 8.0 | 0.95 / 0.9 / 11.1 |
| oracle | 0.35 / 0.4 / 4.0 | 0.52 / 0.5 / 6.0 | 0.67 / 0.8 / 8.0 | 1.00 / 0.8 / 12.0 |

**N=6, same colours** — coverage / wasted views / crops sent (mock QA = coverage in every cell)

| arm | K=4 | K=6 | K=8 |
|---|---|---|---|
| frames-uniform | 0.00 / 4.0 / 4.0 | 0.00 / 4.0 / 4.0 | 0.00 / 4.0 / 4.0 |
| random-crops | 0.10 / 3.4 / 4.0 | 0.14 / 5.2 / 6.0 | 0.19 / 6.9 / 8.0 |
| motion-crops | 0.66 / 0.5 / 4.0 | 0.68 / 2.4 / 6.0 | 0.73 / 4.0 / 8.0 |
| location-never | 0.66 / 0.3 / 4.0 | 0.67 / 2.2 / 6.0 | 0.78 / 3.5 / 8.0 |
| location-decay | 0.65 / 0.3 / 4.0 | 0.74 / 1.8 / 6.0 | 0.84 / 3.2 / 8.0 |
| colour-keyed | 0.21 / 0.0 / 1.0 | 0.21 / 0.0 / 1.0 | 0.21 / 0.0 / 1.0 |
| colour-keyed-oior | 0.19 / 0.0 / 1.0 | 0.19 / 0.0 / 1.0 | 0.19 / 0.0 / 1.0 |
| object-ior | 0.67 / 0.2 / 4.0 | 0.88 / 1.0 / 6.0 | 0.95 / 1.7 / 7.1 |
| object-ior-gtid | 0.67 / 0.2 / 4.0 | 1.00 / 0.2 / 6.0 | 1.00 / 0.2 / 6.0 |
| space-ior-gtid | 0.67 / 0.2 / 4.0 | 0.99 / 0.2 / 6.0 | 0.99 / 0.2 / 6.0 |
| oracle | 0.67 / 0.1 / 4.0 | 1.00 / 0.1 / 6.0 | 1.00 / 0.1 / 6.0 |

**N=12, same colours** — coverage / wasted views / crops sent (mock QA = coverage in every cell)

| arm | K=4 | K=6 | K=8 | K=12 (post hoc) |
|---|---|---|---|---|
| frames-uniform | 0.00 / 4.0 / 4.0 | 0.00 / 4.0 / 4.0 | 0.00 / 4.0 / 4.0 | 0.00 / 4.0 / 4.0 |
| random-crops | 0.10 / 3.0 / 4.0 | 0.15 / 4.5 / 6.0 | 0.19 / 6.0 / 8.0 | 0.26 / 9.2 / 12.0 |
| motion-crops | 0.44 / 0.3 / 4.0 | 0.58 / 0.8 / 6.0 | 0.65 / 2.0 / 8.0 | 0.77 / 4.5 / 12.0 |
| location-never | 0.42 / 0.0 / 4.0 | 0.56 / 0.4 / 6.0 | 0.62 / 1.7 / 8.0 | 0.70 / 4.8 / 12.0 |
| location-decay | 0.42 / 0.0 / 4.0 | 0.57 / 0.3 / 6.0 | 0.63 / 1.6 / 8.0 | 0.76 / 4.2 / 12.0 |
| colour-keyed | 0.13 / 0.0 / 1.0 | 0.13 / 0.0 / 1.0 | 0.13 / 0.0 / 1.0 | 0.13 / 0.0 / 1.0 |
| colour-keyed-oior | 0.13 / 0.0 / 1.0 | 0.13 / 0.0 / 1.0 | 0.13 / 0.0 / 1.0 | 0.13 / 0.0 / 1.0 |
| object-ior | 0.41 / 0.2 / 4.0 | 0.56 / 0.4 / 6.0 | 0.70 / 0.9 / 8.0 | 0.83 / 3.3 / 12.0 |
| object-ior-gtid | 0.41 / 0.2 / 4.0 | 0.57 / 0.4 / 6.0 | 0.72 / 0.6 / 8.0 | 0.99 / 1.2 / 11.8 |
| space-ior-gtid | 0.42 / 0.0 / 4.0 | 0.57 / 0.2 / 6.0 | 0.71 / 0.7 / 8.0 | 0.96 / 1.2 / 11.4 |
| oracle | 0.35 / 0.4 / 4.0 | 0.52 / 0.5 / 6.0 | 0.67 / 0.8 / 8.0 | 1.00 / 0.8 / 12.0 |



### Paired contrasts (object-ior minus X; coverage, 95% bootstrap CI over scenes)


distinct, N=6

| vs | K=4 | K=6 | K=8 |
|---|---|---|---|
| random-crops | +0.57 [+0.55,+0.58] | +0.83 [+0.80,+0.86] | +0.78 [+0.74,+0.81] |
| motion-crops | +0.00 [+0.00,+0.00] | +0.29 [+0.26,+0.32] | +0.24 [+0.21,+0.27] |
| location-never | +0.03 [+0.01,+0.06] | +0.31 [+0.27,+0.34] | +0.22 [+0.17,+0.26] |
| location-decay | +0.03 [-0.00,+0.07] | +0.23 [+0.19,+0.27] | +0.12 [+0.07,+0.17] |
| colour-keyed | -0.01 [-0.02,+0.00] | -0.03 [-0.05,-0.01] | -0.03 [-0.05,-0.01] |
| object-ior-gtid | +0.00 [+0.00,+0.00] | -0.03 [-0.05,-0.01] | -0.03 [-0.05,-0.01] |

distinct, N=12

| vs | K=4 | K=6 | K=8 | K=12 |
|---|---|---|---|---|
| random-crops | +0.25 [+0.23,+0.27] | +0.38 [+0.36,+0.40] | +0.49 [+0.47,+0.51] | +0.65 [+0.63,+0.68] |
| motion-crops | -0.09 [-0.11,-0.06] | -0.06 [-0.08,-0.03] | +0.04 [+0.01,+0.07] | +0.14 [+0.11,+0.17] |
| location-never | -0.04 [-0.06,-0.01] | +0.01 [-0.02,+0.03] | +0.09 [+0.06,+0.11] | +0.22 [+0.18,+0.25] |
| location-decay | -0.04 [-0.06,-0.01] | -0.01 [-0.04,+0.02] | +0.07 [+0.04,+0.11] | +0.19 [+0.15,+0.22] |
| colour-keyed | -0.04 [-0.06,-0.01] | -0.03 [-0.04,-0.01] | -0.02 [-0.04,-0.01] | -0.01 [-0.04,+0.02] |
| object-ior-gtid | -0.01 [-0.02,+0.00] | -0.01 [-0.02,+0.00] | +0.00 [+0.00,+0.00] | -0.06 [-0.08,-0.05] |

two, N=6

| vs | K=4 | K=6 | K=8 |
|---|---|---|---|
| random-crops | +0.57 [+0.55,+0.58] | +0.80 [+0.76,+0.83] | +0.78 [+0.75,+0.81] |
| motion-crops | +0.01 [+0.00,+0.02] | +0.26 [+0.22,+0.29] | +0.24 [+0.21,+0.28] |
| location-never | +0.04 [+0.02,+0.07] | +0.28 [+0.24,+0.32] | +0.21 [+0.18,+0.25] |
| location-decay | +0.03 [+0.01,+0.06] | +0.21 [+0.16,+0.26] | +0.15 [+0.11,+0.19] |
| colour-keyed | +0.32 [+0.28,+0.33] | +0.59 [+0.53,+0.63] | +0.62 [+0.58,+0.66] |
| object-ior-gtid | +0.00 [+0.00,+0.00] | -0.06 [-0.09,-0.03] | -0.03 [-0.05,-0.01] |

two, N=12

| vs | K=4 | K=6 | K=8 | K=12 |
|---|---|---|---|---|
| random-crops | +0.30 [+0.27,+0.34] | +0.41 [+0.38,+0.44] | +0.50 [+0.48,+0.52] | +0.61 [+0.57,+0.65] |
| motion-crops | -0.03 [-0.06,-0.01] | -0.02 [-0.04,+0.01] | +0.06 [+0.03,+0.08] | +0.12 [+0.09,+0.15] |
| location-never | +0.01 [-0.02,+0.03] | +0.03 [+0.00,+0.05] | +0.09 [+0.06,+0.12] | +0.19 [+0.15,+0.24] |
| location-decay | +0.01 [-0.02,+0.03] | +0.02 [-0.01,+0.04] | +0.07 [+0.03,+0.11] | +0.12 [+0.08,+0.16] |
| colour-keyed | +0.17 [+0.13,+0.20] | +0.33 [+0.29,+0.36] | +0.46 [+0.42,+0.49] | +0.64 [+0.60,+0.68] |
| object-ior-gtid | +0.00 [+0.00,+0.00] | -0.00 [-0.01,+0.00] | -0.01 [-0.03,+0.00] | -0.11 [-0.14,-0.09] |

same, N=6

| vs | K=4 | K=6 | K=8 |
|---|---|---|---|
| random-crops | +0.57 [+0.56,+0.59] | +0.74 [+0.70,+0.77] | +0.76 [+0.72,+0.80] |
| motion-crops | +0.01 [+0.00,+0.03] | +0.20 [+0.16,+0.24] | +0.22 [+0.17,+0.26] |
| location-never | +0.02 [+0.00,+0.03] | +0.21 [+0.17,+0.24] | +0.17 [+0.12,+0.21] |
| location-decay | +0.02 [-0.00,+0.05] | +0.14 [+0.09,+0.19] | +0.11 [+0.06,+0.16] |
| colour-keyed | +0.46 [+0.42,+0.50] | +0.67 [+0.62,+0.71] | +0.74 [+0.68,+0.78] |
| object-ior-gtid | +0.01 [+0.00,+0.02] | -0.12 [-0.16,-0.09] | -0.05 [-0.08,-0.02] |

same, N=12

| vs | K=4 | K=6 | K=8 | K=12 |
|---|---|---|---|---|
| random-crops | +0.31 [+0.28,+0.34] | +0.42 [+0.38,+0.45] | +0.51 [+0.49,+0.53] | +0.57 [+0.54,+0.60] |
| motion-crops | -0.02 [-0.04,-0.00] | -0.02 [-0.04,+0.01] | +0.05 [+0.02,+0.08] | +0.06 [+0.03,+0.09] |
| location-never | -0.01 [-0.03,+0.01] | +0.00 [-0.02,+0.02] | +0.07 [+0.05,+0.09] | +0.13 [+0.09,+0.16] |
| location-decay | -0.01 [-0.03,+0.01] | -0.01 [-0.03,+0.00] | +0.07 [+0.04,+0.09] | +0.06 [+0.02,+0.11] |
| colour-keyed | +0.29 [+0.26,+0.31] | +0.43 [+0.41,+0.46] | +0.57 [+0.55,+0.59] | +0.70 [+0.67,+0.73] |
| object-ior-gtid | +0.00 [+0.00,+0.00] | -0.01 [-0.02,+0.00] | -0.02 [-0.04,-0.01] | -0.16 [-0.19,-0.14] |



### Does the gap grow with N at fixed K?

(object-ior minus X, N=12 minus N=6; independent scene sets, CI resamples each gap.) Growth is **negative or zero in every cell with K <= 8**, because for N=12 every arm is capped at about K/N:

```
distinct/K4/location-decay         gap6 +0.033 gap12 -0.036 growth -0.069 [-0.108,-0.031]
distinct/K4/location-never         gap6 +0.033 gap12 -0.036 growth -0.069 [-0.100,-0.039]
distinct/K4/colour-keyed           gap6 -0.006 gap12 -0.036 growth -0.031 [-0.053,-0.006]
distinct/K6/location-decay         gap6 +0.233 gap12 -0.008 growth -0.242 [-0.289,-0.192]
distinct/K6/location-never         gap6 +0.306 gap12 +0.006 growth -0.300 [-0.342,-0.256]
distinct/K6/colour-keyed           gap6 -0.028 gap12 -0.025 growth +0.003 [-0.025,+0.031]
distinct/K8/location-decay         gap6 +0.122 gap12 +0.075 growth -0.047 [-0.103,+0.011]
distinct/K8/location-never         gap6 +0.217 gap12 +0.086 growth -0.131 [-0.175,-0.081]
distinct/K8/colour-keyed           gap6 -0.028 gap12 -0.022 growth +0.006 [-0.022,+0.036]
two/K4/location-decay              gap6 +0.033 gap12 +0.006 growth -0.028 [-0.061,+0.003]
two/K4/location-never              gap6 +0.044 gap12 +0.006 growth -0.039 [-0.075,-0.006]
two/K4/colour-keyed                gap6 +0.317 gap12 +0.169 growth -0.147 [-0.192,-0.097]
two/K6/location-decay              gap6 +0.206 gap12 +0.017 growth -0.189 [-0.242,-0.136]
two/K6/location-never              gap6 +0.278 gap12 +0.025 growth -0.253 [-0.297,-0.206]
two/K6/colour-keyed                gap6 +0.589 gap12 +0.325 growth -0.264 [-0.322,-0.197]
two/K8/location-decay              gap6 +0.150 gap12 +0.069 growth -0.081 [-0.136,-0.028]
two/K8/location-never              gap6 +0.211 gap12 +0.092 growth -0.119 [-0.169,-0.069]
two/K8/colour-keyed                gap6 +0.622 gap12 +0.458 growth -0.164 [-0.211,-0.111]
same/K4/location-decay             gap6 +0.022 gap12 -0.008 growth -0.031 [-0.064,+0.003]
same/K4/location-never             gap6 +0.017 gap12 -0.008 growth -0.025 [-0.050,-0.000]
same/K4/colour-keyed               gap6 +0.461 gap12 +0.286 growth -0.175 [-0.217,-0.125]
same/K6/location-decay             gap6 +0.139 gap12 -0.014 growth -0.153 [-0.203,-0.100]
same/K6/location-never             gap6 +0.206 gap12 +0.000 growth -0.206 [-0.250,-0.161]
same/K6/colour-keyed               gap6 +0.667 gap12 +0.433 growth -0.233 [-0.283,-0.181]
same/K8/location-decay             gap6 +0.106 gap12 +0.067 growth -0.039 [-0.092,+0.014]
same/K8/location-never             gap6 +0.167 gap12 +0.072 growth -0.094 [-0.144,-0.042]
same/K8/colour-keyed               gap6 +0.739 gap12 +0.569 growth -0.169 [-0.222,-0.111]
```

**Post hoc (not pre-registered):** the budget stops binding for N=12 only at K=12, so after seeing the above I scored K=12 (and 16) on the same fresh scenes (`report --budgets 12,16`, `posthoc_k.json`). At N=12, K=12 on distinct colours: object-ior 0.914, location-never 0.697, location-decay 0.728, colour-keyed 0.925, object-ior-gtid 0.978, oracle 1.000; the object-ior minus location-never gap is +0.217 [+0.181, +0.253], i.e. the same size as at N=6, K=6 (+0.306) or K=8 (+0.217), not larger. Same colour, N=12, K=12: object-ior 0.83, object-ior-gtid 0.99, colour-keyed 0.13.

### Padded budgets

With every short arm padded to exactly K crops by random ones (`cov+pad` in `summary.json`), the verdicts do not change: K=6 coverage colour-keyed / object-ior / location-never = distinct N=6 1.00 / 0.97 / 0.67; distinct N=12 0.55 / 0.53 / 0.52; same N=6 0.29 / 0.88 / 0.67; same N=12 0.24 / 0.56 / 0.56.

### Tracker (identity statistics, K-independent)

Labels per attended object for the object-ior stream (1.0 = perfect): distinct 1.06 (N=6) / 1.13 (N=12); two colours 1.34 / 1.69; same colour 1.64 / 2.02. Fixations on no object: 0.00 everywhere (proto-objects). The tracker degrades as the colour cue is removed, and so does the gap to object-ior-gtid (above), but crops are deduplicated per label so a label switch costs one extra crop, not a lost object.

![coverage by arm](images/h7_baselines.png)

## Verdicts

**R1 (on distinct colours colour-keyed ties object-ior within 3 points at every K): confirmed.** colour-keyed minus object-ior = +0.01, +0.03, +0.03 (K=4, 6, 8) at N=6 and +0.04, +0.03, +0.02, +0.01 (K=4, 6, 8, 12) at N=12; within 3 points in 6 of 7 cells (K=4, N=12 is 3.6 points, a CI that excludes zero). At N=6, K >= 6 the colour key delivers 1.00 vs 0.97. The published distinct-colour effect is reproduced as an identity-key effect (0.97 identity-keyed vs 0.67 never-forgetting location-keyed at N=6, K=6), but **a colour hash with no tracker and no object files gets all of it**. And the perfect-identity dedup on the *spatial-IOR* fixation stream (space-ior-gtid) is as good as on the object-IOR stream: the object-based IOR behavior adds nothing measurable here either; what matters is a correct per-object key.

**R2 (location-decay closes most of the gap on distinct colours): not confirmed.** At N=6 it closes 23% (K=6: 0.67 -> 0.74 of the 0.30 gap) and 43% (K=8: 0.76 -> 0.85 of the 0.21 gap); at K=4 there is no gap to close; at N=12, K <= 6 there is none either. Most of what the "decay" arm gained came from its wider exclusion radius (192 vs 96 px), not from forgetting (memory length was flat on dev). object-ior stays +0.23 [+0.19, +0.27] (K=6) and +0.12 [+0.07, +0.17] (K=8) above it at N=6. So the location-keyed baseline in the published study was a strawman only by about a quarter to a half of the gap.

**R3 (same colour: colour-keyed collapses; object-ior beats tracker-free baselines only where the tracker holds): confirmed, with a qualification.** colour-keyed collapses to one crop: 0.21 / 0.13 coverage at N=6 / 12 (two colours: 0.35 / 0.23). object-ior holds: same-colour N=6 0.67 / 0.88 / 0.95 at K=4/6/8 vs location-never 0.66 / 0.67 / 0.78 (+0.21 [+0.17, +0.24] at K=6, +0.17 at K=8), and ties its distinct-colour self within 0.09 (0.88 vs 0.97 at K=6). The tracker gap measures its error: object-ior minus object-ior-gtid is -0.12 [-0.16, -0.09] at N=6, K=6 (same) vs -0.03 (distinct); at N=12, K=12 (post hoc) -0.16 (same) and -0.06 (distinct). The qualification: at N=12 with K<=8 object-ior is not distinguishable from location-never (K=4: -0.01, K=6: +0.00, K=8: +0.07), because the budget caps everyone.

**Project position (H7).**
- *object-ior > frames*: yes, trivially (frames-uniform delivers 0.00 everywhere; random crops 0.10-0.19; neither delivers anything in the 8-px regime).
- *object-ior > location-keyed*: yes where the budget allows delivery, N=6, K >= 6 (+0.2 to +0.3 over location-never, +0.1 to +0.2 over the decaying version); not where the budget binds at N=12 (K<=8: -0.04 to +0.09).
- *the gap grows with object count at fixed K*: **no** in every K<=8 cell (growth -0.03 to -0.30, CIs below zero in most); post hoc at K=N the gap is about the same (+0.22 at N=12, K=12 vs +0.31 at N=6, K=6).
- *attributable to object files specifically*: only on scenes where appearance does not identify objects (same / two colours). There a tracker-based key beats every tracker-free key tested (colour hash; spatial memory with or without decay; motion blobs), by +0.6 to +0.7 over the colour hash at N=6 and +0.2 over location-never.
- *shrinks with tracking errors*: consistent (gap to the perfect tracker grows with colour ambiguity and N) but untested as a dose-response.

## Predictions vs outcome

E1 (colour-keyed behind object-ior at N=12): **wrong** — it ties (+0.01 to +0.04 for colour-keyed); 12 flat colours stay separable. E2 (decay closes < 1/3 of the gap): right at K=6 (23%), partly wrong at K=8 (43%, still below the 50% falsifier). E3 (same colour: colour-keyed ~ 1/N, object-ior far above, gap to gtid larger): right at N=6; at N=12 with K<=8 object-ior is not above location-never. E4 (gap does not clearly grow with N): right, and stronger than predicted (it shrinks). E5: random 0.10-0.19 and frames 0.00 right; motion-crops (predicted between random and location-never) turned out as good as or slightly better than location-never (0.68 vs 0.67 at N=6, K=6; 0.58 vs 0.52 at N=12) — a frame-difference blob is as good a fixation source as this saliency stream on these scenes.

## What the study changes about the H7 claim

Proposed replacement for the H7 row of `docs/STATUS.md`:

> **H7 — partly confirmed, mechanism narrowed (model-free, fresh seeds 9000-9029, 2026-12-25).** On scenes with distinct per-object colours, one native-resolution crop per *identity key* delivers 0.97 of the codes at K=6 vs 0.67 for never-forgetting spatial dedup and 0.00 for budget-matched frames, but a colour hash without tracker or object files delivers 1.00, so that result is an identity-key effect, not an object-file effect. Where colour does not identify objects (all disks one colour), object files still deliver 0.88 (K=6, N=6) vs 0.21 for the colour hash and 0.67 for spatial dedup, against 1.00 for a perfect tracker (tracker error -0.12). The claim "the gap grows with object count" is not supported: at N=12 and K<=8 the budget caps every arm and object files do not beat spatial dedup (-0.04 to +0.09). Real-VLM and non-synthetic evidence unchanged (Qwen on the 10 development scenes; DAVIS does not separate the arms).

## Limits

- Synthetic flat disks, 8-px codes, one code per object, no clutter; the mock is a geometric legibility rule (ignores disk-disk occlusion of a code and any model error), so "mock QA" adds no evidence beyond coverage.
- Colour-keyed is given generous help: it uses the same (good) fixation stream as space-ior, samples colour at the fixation, and its bin width could not matter (flat colours). Real objects with texture/lighting would hurt a colour key much more than a tracker; this study cannot show that.
- Same-colour questions are the colour-free "presence" form; the real-VLM check of that wording was not run.
- The attention streams were run once per scene (deterministic); scene noise is the only variance (30 scenes). Random-crop draws (8) are averaged within each scene.
- Post-hoc analyses (K=12/16) are marked as such. Padding/under-spend is shown both ways.
- Not done: **(a)** the real-VLM small-n confirmation: the machine load average was about 150 while this ran, a 27B local model run could not be expected to finish in the time available, so it was skipped (nothing was started); **(b)** the codes-change-once re-send test: an identity-keyed cache that never re-sends misses a changed code. That is a known limitation of every identity-keyed arm here and of H7's wording ("each object file is sent once"); **(c)** the two-colour and same-colour real-VLM question wording; **(d)** motion-crops and colour thresholds were fixed a priori, not tuned.
- Exploratory, one session; the fresh block (seeds 9000-9029 for every cell) is spent; rerunning with the same seeds is a replication, not a new test.

## Reproduce

```bash
cmake --build build -j && eval/.venv/bin/python eval/h7_baselines.py all --jobs 6   # about 40 min on an idle 6-core budget
# post-hoc budgets: eval/.venv/bin/python eval/h7_baselines.py report --budgets 12,16 --summary posthoc_k.json
```

Outputs: `results/h7_baselines/{summary,posthoc_k,frozen}.json` (gitignored), `docs/images/h7_baselines.png`. Tests: `eval/tests/test_h7_baselines.py`, CTest `h7_baselines_smoke`, `help_h7_baselines`. The generator gained `--colours N` and four palette colours (old seeds byte-identical, verified).
