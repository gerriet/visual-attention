# Status — one row per hypothesis

*Last updated 2026-12-27. This is the single place that says where each
hypothesis stands. The README links here instead of restating numbers, so a
result cannot drift between the two.*

*The H1, H2, H4 and H7 rows carry controls from the December 2026 audit, marked
"Audit 2026-12". Those are exploratory: one session, analysis choices made
along the way, and seed blocks that are now spent. By the bar below they are
first passes. They qualify the earlier verdicts and do not replace a
confirmatory run. Their write-ups are linked in the Detail column; the code
that produced them is on experiment branches that are not part of `main`.*

The project's own bar, from `docs/HYPOTHESIS_CLOSURE_PLAN.md`: a verdict counts
as **confirmatory** only if it comes from a frozen config, fresh seeds never
touched before, a prediction written down in advance, paired statistics over the
independent unit, and n ≥ 20. Anything else is a **first pass** or a **pilot** —
useful, directional, and not quotable as a result. The distinction is the point
of this table.

## Replication track

*Closed and frozen at the tag `replication-v2` (2026-09-22). Runs on
`configs/thesis/`; see [ADR-0005](adr/0005-two-tracks-replication-and-modern.md).*

| | Hypothesis | Verdict | Basis | n | Date | Detail |
|---|---|---|---|---|---|---|
| **H1** | Object-based IOR beats space-based in dynamic scenes | **Supported in direction; the size is smaller than first reported.** The confirmatory runs stand as run. *Audit 2026-12, exploratory:* against a spatial tag at its best radius (tuned on development seeds), object-based IOR is better on staleness from about 12 px/frame (+0.3 to +0.6 frames against the plain tag, +0.1 to +0.3 against a motion-compensated tag) and on onset latency for late arrivals in 10-object scenes at 6 and 20 px/frame (+1.2 and +3.6 frames against the plain tag; against a motion-compensated tag +1.1 at 20 px/frame and no difference at 6 and 40). With persistent identity it is also better on first-sweep latency at 40 px/frame (+0.9 to +1.7 frames); without it, a tuned motion-compensated tag is as fast on the first sweep in 4-object scenes (differences of 0.2 frames or less). The earlier +4.4-frame headline came mostly from the hand-set tag radii (20/18 px) | confirmatory (2026-09) for the comparison as run; first pass (exploratory best-vs-best control, 2026-12) for the sizes | 30 scenes × 3 regimes, on four independent blocks (seeds 1000/2000/3000/4000); control: 30 scenes per cell, 16 cells (seeds 7000–7029, now spent) | 2026-09-21 / 2026-12-25 | [DYNAMIC_IOR_STUDY.md](DYNAMIC_IOR_STUDY.md); control: [H1_ROBUSTNESS.md](H1_ROBUSTNESS.md) |
| **H1** | …the same question on real video | **Inconclusive with saliency blobs as objects, for a stated reason; decidable with true objects, in H1's favour but small.** *Audit 2026-12, exploratory oracle:* with the ground-truth masks as the object source the off-object share of fixations falls from 0.43–0.61 to 0.01–0.02, and object-based IOR has a quarter of a frame less staleness than the best spatial arm (−0.24 [−0.45, −0.08], about 11%; −0.33 [−0.77, −0.05] on 32 further training sequences run afterwards). The object source moves staleness by about 4 frames, the inhibition key by that quarter of a frame. With true objects every behaviour is on average no better than a random choice among them (staleness 1.87 against 1.69; stalest-first 0.86) | confirmatory design, uninformative outcome (2026-09); first pass (exploratory oracle, predictions and decision rule written first, 2026-12) | 17 DAVIS-2017 validation sequences (the same 17 in both runs); 32 training sequences as a secondary check of the oracle | 2026-09-22 / 2026-12-25 | [DYNAMIC_IOR_STUDY.md](DYNAMIC_IOR_STUDY.md); oracle: [H9_ORACLE.md](H9_ORACLE.md) |
| **H4** | Scanpaths land above random/centre toward the human ceiling | **Split: above random weakly; _not_ above centre on measures that reward centre bias; the stage-2 ordering clause is untested.** Its own proposed explanation ("no face channel") is **refuted** (2026-10-03): adding one moves fixations onto faces by +0.216 [+0.188, +0.247], past the human rate, and the scanpath metrics score it very slightly *worse* — the gap is about centrality, not content. *Audit 2026-12, exploratory and post hoc:* with centre bias controlled, the thesis map predicts fixations above chance (shuffled AUC 0.603 [0.595, 0.610] against 0.504 for a centre prior) and adds to a centre prior (NSS +0.119 [+0.089, +0.149]). The human scanpaths still include the pre-trial fixation on the centre cross (97% of 898 sampled scanpaths begin at the centre); without it the matched-length gap to a constant-centre path shrinks from −0.101 to −0.083 ScanMatch and the verdict stands, but the constant path then scores above human-to-human agreement, so ScanMatch at this grid cannot show an approach to the ceiling. "No stage-2 ordering benefit" was measured on stills, where the second stage has nothing to order | confirmatory (2026-09, 2026-10); first pass (exploratory, 2026-12) for the centre-controlled measures | 1003 stimuli; 173 with faces for the follow-up | 2026-09-21 / 2026-10-03 / 2026-12-25 | [SCANPATH_VS_HUMAN.md](SCANPATH_VS_HUMAN.md); audit: [H4_CENTRE_BIAS.md](H4_CENTRE_BIAS.md) |
| **M10** | The thesis's findings, figure by figure | **22 of 25 replicate, 3 partially** | dossier | 25 findings | 2026-09-22 | [REPLICATION_DOSSIER.md](replication/REPLICATION_DOSSIER.md) |

**The conditions on H1 matter and are not footnotes.** With the
reimplementation's segment-based first stage it holds at every speed tested.
With the thesis's *own* first stage — the neural field — it holds **inside the
field's tracking range** (a few field pixels per frame, occlusion included) and
**fails outside it**, where object-based inhibition is not merely no better but
worse than the location tag it replaces. The field's capacity is a second
condition. On real video the test could not decide: 42–61% of fixations land on
salient things the ground truth does not annotate, so no inhibition-domain
comparison survives. That is a limitation of the test, not evidence either way —
and it is what [M21](V3_ROADMAP.md) exists to fix.

**Two more conditions from the December 2026 audit (exploratory).** The spatial
baseline must be run at its best radius and against a motion-compensated tag:
with the study's hand-set radii (20/18 px) the object-IOR advantage in
first-sweep latency on the audit's scenes was +2.9 frames at 40 px/frame and
+1.9 in the occlusion regime; at the best radius it is +1.1 and +0.65.
"Novel-object latency" in the original regimes is the speed of the first sweep
(floor 1.5 frames at 4 objects); the claim about *new* objects rests on the
late-arrival scenes of the robustness probe. On real video the stated reason
holds up under an oracle: given the ground-truth masks as objects, the
comparison becomes decidable. That is an upper bound on what M21 can deliver,
and it is small.

## Modern track

*Open-ended, judged by usefulness. Runs on whatever works best; the thesis
profile is one arm, not the subject.*

| | Hypothesis | Verdict | Basis | n | Date | Detail |
|---|---|---|---|---|---|---|
| **H2** | Gated recognition reaches near-full-frame accuracy at a fraction of the compute | **Not supported as stated, for a cheap detector.** The 2026-10 figures stand as measured (0.61 of full-frame person detections at 7.5% of detector pixels on vtest) but not their reading: the "random-ROI floor" was not random (`selection: random` has no effect under `--attend`, which now refuses it). *Audit 2026-12, exploratory, controls redone:* attended ROIs recover 0.34 of ground-truth tracks on six MOT15 clips, against 0.32 for random windows of the same size at the same frames and 0.58 for the same detector on every 8th full frame at the same detector pixels. On vtest, by the study's own measure, 0.57 against 0.28 for random windows and 0.76 for every 16th full frame at fewer detector pixels. A background-subtraction gate beats it on recall per total time on all five fixed-camera clips; with 8 regions its recall is equal or higher on all five, at 0.50 of the detector pixels against 0.13. In wall-clock time the controller now takes about what the detector takes on the whole frame (8 ms per frame on all cores against 9 to 13 ms on vtest), but it uses 86 ms of CPU time to do so (31 ms on one thread; 85 ms of wall-clock before the December speed-up). Untested for an expensive recogniser, which is the case the argument is about | first pass on development clips (predictions written before the comparison; no intervals) | six MOT15 clips of up to 200 frames, and vtest; five seeds for the random arms | 2026-10-03 / 2026-12-25 (timings 2026-12-27) | [GATED_RECOGNITION.md](GATED_RECOGNITION.md); controls: [H2_CONTROLS_REDONE.md](H2_CONTROLS_REDONE.md) |
| **H5** | A priority map beats salience-only for task-driven search | **Supported on synthetic** (target-colour channel decisive, 33.4 → 0.1 frames). **On COCO, weakened by its control**: a spatial prior helps (−1.25 [−1.84, −0.65]) but a *category-agnostic* one already buys −0.67 [−1.21, −0.12], and the category-specific remainder is −0.58 [−1.21, **+0.07**] — not established | first pass + control | 150 validation trials (random sample) | 2026-10-03 | [PRIORITY_MAP.md](PRIORITY_MAP.md) |
| **H6** | Attention as a VLM token budget | **Partly** — right-region crops beat full resolution at a third of the tokens, but bottom-up crops find the target on 10% of V\*Bench items (65% question-conditioned) and still lose to a same-budget uniform downsample | **pilot** (20 items per V\*Bench category, 10 per HR-Bench category) | pilot scale | 2026-09 | [VLM_FRONT_END.md](VLM_FRONT_END.md) |
| **H7** | Object files as a video token cache | **Supported on synthetic as an identity-key effect; object files are needed only where appearance does not identify the object. Ties on DAVIS** at 480p and full resolution. First pass with a real model: 0.95 identity-keyed vs 0.80 location-keyed vs 0.27 frames, chance 0.25. *Audit 2026-12, exploratory, model-free:* with distinct colours, one native-resolution crop per identity key delivers 0.97 of the codes (6 objects, 6 crops) against 0.67 for the never-forgetting location memory and 0.00 for budget-matched frames, but a colour hash with no tracker delivers 1.00. With all objects one colour, object files deliver 0.88 against 0.74 for the best tracker-free baseline (a tuned location memory) and 0.21 for the colour hash; a perfect tracker would deliver 1.00. "The gap grows with object count" is not supported: at 12 objects and up to 8 crops the budget caps every arm (−0.04 to +0.09 against location memory) | first pass with a real model on the development seeds (0–9); first pass (exploratory, model-free baselines on fresh seeds, predictions written first, 2026-12) | 10 synthetic scenes × 6 questions = 60; 30 DAVIS val sequences; baselines: 30 scenes per cell (seeds 9000–9029, now spent) | 2026-09-18 / 2026-12-25 | [VLM_VIDEO.md](VLM_VIDEO.md); baselines: [H7_BASELINES.md](H7_BASELINES.md) |
| **H8** | Learned top-down weights beat hand-built channels | **Not supported** — the effect is real in direction across two splits and three controls, but ~0.4 fixations out of 9 and the confirmatory interval includes zero; M17's hand-built category prior is reliably better (+0.87 [+0.27, +1.43]) | **confirmatory** | 150 validation trials, 18 categories | 2026-10-03 | [TOP_DOWN_WEIGHTS.md](TOP_DOWN_WEIGHTS.md) |
| **H9** | A real object source makes the object/space question decidable | not started (M21) | — | — | — | [V3_ROADMAP.md](V3_ROADMAP.md) |
| **H10** | Scale-specific objectness pays for the controller | not started (M22, later) | — | — | — | [V3_ROADMAP.md](V3_ROADMAP.md) |

## Parked

| | Hypothesis | Why |
|---|---|---|
| **H3** | Depth priority: near/approaching objects attended earlier with the stereo channel and 3D field | Parked 2026-09-20 in favour of closing the open hypotheses rather than opening another. The machinery exists and is exercised — stereo features, a 3D field that now integrates over time, stereo streams in `--attend` — so this is a question waiting for a run, not for code. |

## What is honestly still owed

Ranked by how much a reviewer would care:

1. **Does weights + prior beat the prior alone?** M20's best arm by every
   measure (found@10 0.49, −1.67 fixations vs bottom-up), but −0.36 [−0.74,
   +0.02] against the prior on its own — the one result there that needs a
   bigger n, and the cheapest open question in the project.
2. **H7's confirmatory run.** The headline is on the development seeds. It needs
   fresh seeds, a frozen config, paired intervals, and the baselines the study
   already names (colour-keyed dedup, decaying location memory, random crops).
   This is the biggest gap between what is claimed and what is established.
   *2026-12:* the named baselines were run model-free (row above): the
   colour-keyed one matches object files when colours are distinct. The claim
   now rests on objects that share a colour, so the confirmatory run needs
   those scenes, a real model, and a budget equal to the object count.
3. **H6 at full scale.** Everything is pilot-scale: the full V\*Bench run, three
   budgets, `fovea-random` as the floor, HR-Bench at full size. No credentials
   needed — the backend is a local Ollama model.
4. **Separate H5's category-specific prior from centre bias.** The control
   showed half the COCO gain is category-agnostic and left the remainder at
   −0.58 [−1.21, +0.07]. More trials would settle it; it is the same shape of
   open question as M20's, and cheap.
5. **The H2 control, reopened 2026-12.** The entry of 2026-10-03 called it
   done, with H2 clearing both floors. The random floor of that run was not
   random (H2 row above). Redone with a true chance floor, a strided
   full-frame arm and the controller's cost counted, H2 does not clear them
   for a cheap detector. Owed: the same comparison with an expensive
   recogniser at equal total wall-clock, on clips not used for development.
   The H5 pooled-prior control has run; its result is in the H5 row.
6. **The centre-prior half of H4's proposal.** The face half was run and
   refuted (above); the centre prior is untested and is now the more promising
   of the two, since the gap H4 reports is about centrality. Also worth one run:
   calibrating the face channel's weight so its face coverage *matches* the
   human 0.320 instead of overshooting to 0.449 — a one-parameter fit against a
   measured target. *2026-12, a first look, post hoc:* multiplying the thesis
   map by the repository's centre prior beats the prior alone on NSS (+0.119
   [+0.089, +0.149], n = 1003). The scanpath-level test with a centre prior in
   the model is still owed, and so is clause (ii) on video, where the second
   stage has something to order.

Nothing here needs an API key or a dataset that is not already on disk.
