# Hypothesis <-> experiment coupling audit

Audited tree: `review/2026-12-audit` (HEAD c44a261, = origin/module/bug-fixes), read via `git show HEAD:` after the coordinator's correction. Everything I read before the switch (STATUS.md, GATED_RECOGNITION, PRIORITY_MAP, V3_ROADMAP, SCANPATH) was re-read at HEAD. Scripts under `eval/` and `tools/` that I read were unchanged by the 17 new commits except `coco_search.py` (read at HEAD).

Verification key: **[code]** I read the script/config. **[doc]** I only read the write-up. No result directories or datasets exist here, so no number was recomputed.

Status of the 2026-09 CRITICAL_REVIEW, one line each, is in section 1. Chains are in section 2. Rankings, rewordings, missing hypotheses and the verdict table are in sections 3-6.

---

## 0. Cross-cutting findings (apply to most chains)

1. **The "confirmatory" bar is procedural, not inferential.** HYPOTHESIS_CLOSURE_PLAN.md rules 1-7 (frozen config, fresh seeds, prediction first, paired stats, n>=20, an external/trivial baseline, one command) are good. What they do not require: (a) a stated **effect-size of interest / non-inferiority margin**, (b) a **power calculation**, (c) a rule for **what a negative or null verdict does to the claim**, (d) **independence of stimulus generator and model**. Every verdict below that is weak is weak on one of these four.
2. **Same author builds the generator, the model and the metric.** In H1, H5-synthetic, H7 the scene generator (`tools/make_dynamic_scene.py`) is flat saturated disks on a 25-grey background `[code: render(), img = np.full(...,25)]`. The saliency features are all tuned (and, per the dossier, *fixed after a result disagreed*) on exactly this stimulus family.
3. **The prediction blocks are partly stale by construction.** H1's re-run: "same predictions as written above" were written for the model *before* the symmetry port, were developed on dev seeds on the defective feature (DYNAMIC_IOR_STUDY.md l.~140-175), and 3/4 were refuted "all in the same direction: they were shaped by development runs on the defective feature". That is honest, but it means the re-run is "fresh seeds, model changed after seeing the first result", i.e. a second exploratory look with fresh seeds, not a pre-registered test. The doc's own gloss ("decided by a replication test that does not involve IOR") is a defence, not an exclusion of a forking path.
4. **Unit of analysis is mostly right now** (paired bootstrap over scenes/images, `study_common.paired_bootstrap` `[code]`). Residual issues: H1/COCO bootstraps resample with a single fixed seed (0) and 2000-4000 iterations (fine); H7's headline interval is over questions (acknowledged); COCO-Search18 "unique (image, task) trials" are not independent across tasks sharing an image/observer, and the human CI treats 1375 observer-trials as independent (acknowledged in 2026-09 review, never fixed).
5. **Cost is never on the same axis as value, anywhere.** Only H2 has a cost axis (detector pixels), and it excludes the front-end. H6/H7 report VLM tokens only. No experiment measures end-to-end cost of controller + recogniser vs full-frame (wall-clock or FLOPs) against task value. See section 2/H2 and section 3 #1.
6. **Hypothesis dependence is unacknowledged:** H7 presupposes H1 (object-IOR/identity) *and* H6 (crops are useful); H6-td presupposes H5 (top-down slot); H9 presupposes the "off-object share" is the cause of H1-real's inconclusiveness (not shown); H10 presupposes H9 and H6's cost model. H8 presupposed H5's COCO prior was a semantic/category signal (now partly undermined).

---

## 1. Disposition of the 2026-09 CRITICAL_REVIEW

| 2026-09 criticism | Status now | Evidence |
|---|---|---|
| HR-Bench answer always "A" | **Fixed** (options re-ordered per item, seeded) | VLM_FRONT_END.md "rerun 2026-09-19". Still pilot n=10/cell. [doc] |
| H1 6 seeds, no CIs, no seed loop | **Fixed**: `--seeds/--seed0`, paired bootstrap, 4 blocks x 30 | `dynamic_ior.py` [code] |
| Revisit-waste saturates | **Partly fixed**: `staleness` added. But staleness inherits the "one fixation per frame, 4 objects" cap (see H1 below), and coverage still saturates | [code] |
| No strong spatial baseline | **Partly fixed**: `spatial-ior-mc` added. It is not identity-free: it reads the object file's velocity `best->velocity(3)` `[code: behavior.cpp ~l.215]`, so it depends on the tracker it is meant to be independent of. No optical-flow-based or classic pixel-space IOR arm. | |
| H7 tuned on test seeds | **Stands.** STATUS still lists H7 "reported on the seeds the mechanisms were developed on" as the biggest gap. Nothing was run. | STATUS.md |
| H7 location baseline is a strawman; colour-keyed baseline missing; same-colour scenes | **Stands.** Planned in closure plan, not run. `location_picks` still dedups against all earlier crops forever `[code: vlm_video.py:142]`. | |
| H6 single operating point, n=20, no full V*Bench, no budget sweep | **Stands** | STATUS H6 "pilot" |
| H2 no random/motion control; recall inflated by +-15 window | **Controls run (new)**, window issue and "pixel" accounting stand (see H2) | |
| H5 no pooled prior, first-150 trials | **Control run (new)**, result materially weakens H5-COCO | PRIORITY_MAP.md |
| Controller compute never measured | **Stands.** | |
| `--resume` ignores config hash; raw replies not stored | Not checked in this pass; no evidence of change [not verified] | |
| H1/DAVIS question | **Addressed as "inconclusive"**, honestly. | |
| Docs contradict each other on H1 | **Fixed** by STATUS.md + ADR-0004 banner. Residual: DYNAMIC_IOR_STUDY header is still extremely long and the pre-fix sections remain in the same file. | |
| "Goal drift: search for a task where stage 2 wins" | **Stands** and is now worse: H1 negative -> "reimplementation was defective" -> positive; H7 synthetic positive -> DAVIS null -> "needs a different task"; H8 null -> channel set split post hoc -> positive on dev, null on confirm. Three instances of the same pattern (adapt the instrument after a null). | |

**What the 2026-09 review missed** (all new here):
- H1's latency metric has a floor of 1.5 frames and no object is "novel" (below).
- Regime parameters (`ior_radius` 18-20 px against 40 px/frame) were chosen to make the spatial tag fail (below).
- H2's strongest missing control is **temporal subsampling**, not random/motion ROI (below).
- H4 stage-2 clause is a category error (stage 2 idle on stills), not a result.
- H8's own refutation criterion was met and then not applied (below).
- The pooled "centre" control for H5 is not a centre prior.
- Nothing tests the project's stated core idea end to end (section 6).

---

## 2. Coupling chains

Grades: **T** tight, **L** loose, **B** broken. Links: (a) claim->construct, (b) construct->operationalisation, (c) operationalisation->script, (d) script->reported evidence, (e) evidence->verdict wording.

### H1 - Object-based IOR beats space-based IOR in dynamic scenes (replication track)

**Claim (V3_ROADMAP.md H1):** "object-based IOR ... yields higher object coverage and lower novel-object detection latency than space-based IOR, and degrades gracefully with object speed - while space-based IOR collapses."
**Construct:** inhibition domain (object vs location) as a resource-allocation policy in dynamic scenes.
**Operationalisation:** 4 uniformly coloured disks, r=16, 40 frames, 320x240, speed 6/40/20, optional occlusion of object 0; arms differ in inhibition domain only; latency = mean frame of first fixation within 28 px of centroid; staleness = mean frames since last attended.
**Script:** `eval/dynamic_ior.py`, `tools/make_dynamic_scene.py`, `src/system/behavior.cpp`. [code]
**Evidence:** 30 scenes x 4 blocks; paired deltas, e.g. fast: object-ior+id -4.45 [-5.69,-3.36] frames latency vs spatial-ior. [doc]
**Verdict wording:** STATUS "Supported, under stated conditions"; README "supported".

Grades: (a) **L**, (b) **L**, (c) **T**, (d) **T**, (e) **L-T** (conditions are stated; "supported" for the thesis claim is stronger than the construct allows).

Specific problems [code unless noted]:
1. **"Novel-object latency" is not measured on novel objects.** In the H1 regimes no `--late` flag is used, so every object has onset 0; `first_visible_frame` is 0 for all but, for object 0, still 0. Latency = time until the first fixation sweep has reached each of 4 initially visible objects. With one fixation per frame the **floor is (0+1+2+3)/4 = 1.5 frames**. Reported values: object-ior+id 1.63-2.10, spatial-ior 2.61-6.08. The standard-regime effect (-0.5 frames) is half a fixation. The claim is about new objects appearing; the thing measured is the speed of the first sweep.
2. **Regimes are built to break the comparison arm.** `REGIMES["fast"]` pairs speed 40 px/frame with `ior_radius` 20; `occlusion` pairs speed 20 with radius 18. The code comment says it: "the tight radii are what lets a fast object escape a location tag - the regime object-based IOR was predicted to win" (`dynamic_ior.py` REGIMES comment). Object radius is 16, so the tag is ~1.25 object radii and is outrun in one frame. A spatial-IOR designer would scale the tag to expected displacement or use foveated/retinotopic tags. The "space-based IOR collapses/degrades" finding (2.61 -> 6.08) is therefore partly a function of a parameter fixed by the experimenter *after* the first exploration showed object-IOR losing at default radius. No sweep of radius for the spatial arm is reported; a reviewer will ask for the radius that minimises spatial latency per regime (best-vs-best, which the 2026-09 review demanded and the code still doesn't do).
3. **The "spatial" arm is not a pixel-space IOR.** It selects among *object files* (`for file in active ... score = file.saliency - inhibition`), so it shares segmentation, correspondence and the object-file candidate set; only the inhibition key differs. That is a clean single-variable ablation, but it means the claim "object-based beats space-based IOR" is really "inhibition keyed by tracker label beats inhibition keyed by tag position, given the tracker". Also `spatial-ior-mc` uses the object file's velocity - it needs the tracker. The classic space-based IOR (inhibition map on the saliency map, decaying, in retinal coordinates) is not an arm. In the DAVIS/chain arms the saliency-map IOR is closest, but there it loses.
4. **Spatial inhibition sums unboundedly, object inhibition is capped at 1.0** (`std::min(1.0f, ...)`, noted in 2026-09, still true). Not shown to be second-order.
5. **Ceiling on coverage and latency; confound with decay constants.** Both arms share `ior_decay`/`ior_strength` defaults, none swept; interaction with 40-frame horizon and 1 fixation/frame untested.
6. **Forking path:** second confirmatory block (2000s) came after the model changed (symmetry port) in response to the first block's disappointing staleness result; blocks 3000/4000 reuse the changed model; the `occlusion-slow` regime was created after seeing that `occlusion` fails on the chain (post hoc regime). The doc labels these, but "four independent blocks" overstates independence: the blocks share model, generator and regime parameters; they replicate the seed-level noise, not the design choices.
7. **Ecological validity:** zero. 4 flat disks, no clutter, no texture, no distractors, no scene structure. The only real-video test is "inconclusive" (honest). The attribution of the DAVIS inconclusiveness to "off-object fixations" (42-61%) is a hypothesis, not a finding (H9 tests it).
8. **Falsifiability:** reasonably good - the pre-registered refutation criteria exist. But the claim was reworded post hoc: "collapse" -> "degrades badly", coverage "no difference", and the thesis-chain condition "inside the field's tracking range" was added after the chain failed outside it. The wording "supported under stated conditions" is accurate; README's shorter "supported" is not.
9. **Baselines:** strong internal ones (mc tag), missing external: SORT/ByteTrack-keyed object IOR vs a flow-warped saliency-map IOR; random-order/round-robin policy (an *oracle scheduler* that visits objects in fixed cyclic order is the true optimum for staleness - and would show how far all arms are from the metric's optimum); "ground-truth identity" arm (planned: dose-response figure, never run).

Cheapest controls: (i) add `--late` objects and measure onset latency; (ii) sweep spatial radius and report best; (iii) add round-robin oracle; (iv) report effect in "fixations" with floor; (v) pooled over regimes with a mixed model, not per-regime bootstrap.

### H1-real - same on DAVIS

Claim as above; operationalisation: 17 val sequences with >=2 objects, focus "on" an object if within 12 px of mask. Evidence: off-object 0.42-0.61; nothing excludes zero except chain latency against H1. Verdict "Inconclusive, for a stated reason". Grade (a-d) **T**, (e) **T** - this is the most honestly worded verdict in the repo. Weak point: the preregistered predictions 1-3 were written *after* an 8-sequence dev pass that already showed 50-90% off-object; i.e. predicted what was already seen (fine, labelled). Also camera compensation "worse" is a result about an implementation (phase correlation), reported as if about the thesis's 7.2.2 mechanism.

### H2 - Gated recognition reaches near-full-frame accuracy at a fraction of compute

**Claim (as now worded in STATUS/GATED_RECOGNITION):** "Attention-gated recognition recovers 0.61 of full-frame person detections at 7.5% of the detector pixels; +0.15 over a random-ROI floor that costs twice the pixels, and against a motion-gated baseline that recovers nothing matchable." ("near-full-frame accuracy" dropped from the verdict but still in the hypothesis statement and the H2 table's first column.)
**Construct:** efficient allocation of expensive recognition to relevant regions.
**Operationalisation:** vtest, 300 frames, HOG person detector; reference = full-frame HOG detections (false positives included); recovery = reference box matched (IoU>=0.3) by any gated detection within +-15 frames; cost = pixels the detector scanned (incl. upscaling). DAVIS 6 sequences vs mask GT.
**Script:** `eval/gated_recognition.py`, `configs/control_random_roi.yaml`, `configs/control_motion_roi.yaml`. [code]
**Grades:** (a) **L**, (b) **L-B**, (c) **T**, (d) **T**, (e) **L**.

Construct validity:
- **Pixels are not compute.** HOG cost is not linear in ROI pixels (fixed pyramid/scale overhead, small-ROI upscaling is counted, but per-call overhead is not; the doc reports ms fractions 0.05-0.12 tracking pixels, which is reassuring *for the detector only*). The attention pipeline (saliency + field/segmentation + object files) is charged **zero**. `GATED_RECOGNITION.md` concedes this and says it is "shared infrastructure". For a claim that attention *saves compute*, the controller cost is the numerator of the argument. A full-frame HOG on vtest (768x576) is cheap enough that the saliency pipeline (per PERFORMANCE.md) may cost more than the detection it saves. This single missing number could reverse the claim.
- **The full-frame detector is the wrong ceiling and the wrong competitor.** HOG-person is a 2005 detector. The comparison "gated HOG vs full-frame HOG" says nothing about gated YOLO/DETR-class. The doc itself says the argument scales with recogniser cost - which is untested (no DNN/VLM arm), and where the gating argument actually lives.
- **Temporal subsampling is the missing trivial baseline.** The "dwell" cadence runs the recogniser once per 3 frames; full-frame runs every frame. The recovery metric is *windowed +-15 frames* (31 frames!) against reference detections. A **full-frame detector run every 15th or 16th frame (6-7% of pixels)** would recover close to everything windowed on a static-camera pedestrian scene, because pedestrians persist across the window. This control costs one flag (`--process-cadence` stride) and I expect it to beat 0.61 at 7.5% pixels. If it does, H2's saving is temporal, not spatial/attentional. The random control partially addresses spatial choice but not this.
- **The reference set contains the detector's false positives and is autocorrelated** (a gated detection can match up to 31 reference boxes of the same pedestrian); recovery is per-detection, not per-track. Per-track recall was promised in the closure plan, not done.
- **Random-ROI floor is "worth 0.46" mostly because the reference is dense in space *and* time**; that the headline was "flattering itself" is the correct reading. But the control is **not budget-matched**: random spends 0.155 vs attention 0.075 pixels at the 'frame' cadence. The doc argues dominance on both axes, which is valid only if the random ROIs are not simply larger. Attention ROIs are object-file bounding boxes plus 25% margin; random ROIs are fixed-size windows around random points `[code: config says "same count and spacing"; ROI size derived elsewhere]`. A fair floor is random *at matched pixel budget* (shrink/resize) or a *random object-file/segment* ROI (random choice among segmented blobs), which isolates "which blob" from "blob-shaped ROI". The current control confounds ROI shape with ROI placement.
- **The motion control is a straw baseline.** `control_motion_roi.yaml` is the onset feature alone (rectified edge-energy increase) through the same saliency segmentation. It scored 0.000 because its boxes sit on motion boundaries. The doc turns this into an argument for attention ("frame differencing finds that something moved, not what"). The incumbent engineering baseline is **MOG2/background subtraction + connected components + morphological closing**, which yields person-shaped blobs on a static camera and is a few ms per frame. The control as implemented measures "edge-energy onset through a blob segmenter", not "motion gating". The claim "against a motion-gated baseline that recovers nothing matchable" (in README and STATUS) is not supported as a statement about motion gating.
- **n = 1 video** (vtest, 300 frames), no held-out video; DAVIS arm (n=6 curated person sequences) shows gated *worse* than full-frame everywhere (0.00-0.37 vs 0.25-1.00) and is not folded into the verdict. The doc's "Sharper H2" (wins where cluttered and recogniser competent) is a post hoc moderator of the original claim, "the gap narrows as scene clutter grows", which was **never tested by varying clutter**.
- **Ecological validity:** one surveillance clip with a 2005 detector.
- **Falsifiability:** none stated before running; random/motion controls were pre-specified (closure plan), but no threshold ("attention must beat random by x at matched pixels"). The 2026-10-03 verdict is correct about what it shows ("+0.15 over random"), but "Supported" in STATUS is generous: the evidence supports "a saliency-chosen ROI recovers somewhat more than a random ROI of similar construction, on one video".

Smallest redesign: see section 3 #2.

### H3 - Depth priority (parked)

Claim: near/approaching objects attended earlier with stereo + 3D field. **No experiment.** The demo scene (`DEMO_STEREO_SCENE.md`) is a single authored 15-s take whose ground truth includes depth; the doc itself says it is "not independent evidence". The disparity channel validation (finding 11-15, Middlebury) tests the feature, not priority. Nothing links "approaching" to attention allocation. Grade **B (nothing)**, verdict "Parked" is accurate. Note: H3 as worded has **no comparator** ("than in the 2D model" - which 2D model, same chain with stereo off?). Underspecified (section 4).

### H4 - Scanpath plausibility vs humans (replication track)

**Claim:** (i) above random/centre toward the inter-observer ceiling; (ii) stage-2 ordering benefit separable from the map.
**Operationalisation:** MIT1003, 1003 stimuli, ScanMatch primary, MultiMatch 4 dims; arms thesis-field/objfile/wta; floors random/centre; ceiling LOO inter-observer.
**Script:** `eval/scanpath_vs_human.py` [code partially], docs. 
**Grades:** (a-i) **L**, (a-ii) **B**, (b) **L**, (c) **T**, (d) **T**, (e) **T** (verdict wording is accurate and deliberately split).

- **Clause (ii) is a category error**, not a finding: the harness *feeds a still as a stream of identical frames* to a stage whose raison d'etre is tracking across frames. On a static image, object files, dwell and IOR can only re-order the same blobs. The prediction in the doc (3) says so ("not separable on stills") and then the verdict reports it as "ordering benefit: not supported". The hypothesis should never have claimed an ordering benefit on stills. There is no test of the object-file readout against human data where it should matter (dynamic scenes, DIEM/DHF1K), which the 2026-09 review suggested (section 9.1.4) and nobody did.
- **The metric cannot carry the claim, and the doc proves it**: constant centre = 0.754 vs human ceiling 0.759 ScanMatch; sampled centre 0.688; adding faces to the model (human-direction effect +0.216 on face coverage) *lowers* ScanMatch monotonically. This is H4's best result and it is a result about the metric. Consequence: **the first clause of H4 ("above random... toward the ceiling") has no valid operational measure left in the repo.** Saliency-map metrics (AUC-Judd, sAUC/NSS, which handle centre bias by shuffling) were the standard answer and are not used for the thesis map vs MIT1003 in H4 (the M7 benchmark exists elsewhere; not tied to H4). A shuffled-AUC or information-gain-over-centre-baseline (Kuemmerer) analysis would give a centre-bias-controlled statement.
- **Length confound** acknowledged; the matched-length control was added post hoc ("a control added after seeing this, and labelled as such") - good practice, but it makes the headline "+0.076 above random" a post hoc number; the unmatched number (+0.015, then below random after the field-parameter fix) is the pre-registered one.
- **New face study:** it is a good constructive demonstration (the check `eval/face_coverage.py` measures face coverage using the model's *own* face channel to define faces `[code: detect_faces uses the pipeline's face channel, threshold 0.5]`) - the "faces" are the detector's faces, so "fixations on faces" for humans and models is scored against the detector's detections; human gaze to faces the detector misses is invisible, and the model's face fixations are tautologically high (the channel is the detector). The claim "overshoots the human rate by 2.5x" depends on detector recall. Fair statement: the channel makes the model fixate detector-positive regions at 0.45 vs humans 0.32; not "past the human rate" on faces. n=173 faces-present of 200 sampled.
- Dependence: none on other hypotheses.

### H5 - Priority map beats salience-only for task-driven search

**Claim:** adding top-down/task + selection-history terms improves search efficiency over bottom-up-only; each term contributes (ablation).
**Operationalisation:** (A) synthetic: 6 coloured disks, one red target, time-to-target; arms bottom-up / feature-td / target-td / full-priority. (B) COCO-Search18, target present, 150 val trials, fixations-to-target, category prior / pooled prior.
**Script:** `eval/priority_search.py`, `eval/coco_search.py` [code].
**Grades:** synthetic: (a) **L**, (b) **B**, (c) T, (d) T, (e) **L**. COCO: (a) **L**, (b) **L**, (c) T, (d) T, (e) T after control (STATUS now correctly weakened).

- **Synthetic arm is tautological** (acknowledged in 2026-09, never replaced). The target is the only red object; the top-down channel is "similarity to red", configured with `target_color: red` `[code: PRIORITY_TARGET]`; the generator makes the target `PALETTE[0]` and distractors non-red `[code: object_color]`. 33.4 -> 0.1 frames shows the code path works, not that a priority map helps search. What would be informative: the target defined by a conjunction/value that bottom-up conflates (e.g. a red distractor present), the channel noisy/partially wrong, or target specified in language.
- **"Each term earns its weight"** is claimed in the doc ("honestly fails to"). Object-value/history: 0.10->0.16 hold-fraction with CIs not shown as separate; history shows up in "hold" which is a metric chosen after seeing that acquisition did not move (post hoc outcome). Never ablated on COCO.
- **COCO control (new) - does it close the gap?** *Partly.* It answers the question "is it just a spatial prior?" (yes, about half). It does not answer "is the remainder category knowledge?" because: (i) the pooled prior is a Gaussian-blurred histogram of all training box centres across 18 categories at one sigma; that is a *dataset-specific layout prior* not a centre prior; a literal centre Gaussian (zero-parameter, dataset-agnostic) arm is missing and is the control the *claim* ("centre bias") actually needs; (ii) n=150 trials -> CI half-width ~0.6 fixations; category-specific increment -0.58 [-1.21,+0.07] is within noise; the doc says so. (iii) Prior built from *target box centres* of train images; the same images' content never enters; fine. (iv) The weight (1.5) was chosen once and is shared by prior and pooled; pooled prior might want a different weight. (v) The "random sample seed 11" is a single sample.
- **Design flaw in the decisive arm:** the prior makes the model "search where things usually are"; humans in COCO-Search18 start at the image centre and COCO images are photographer-centred, so centre-weighting helps *any* method. The H5 claim should be tested with a dataset that breaks the layout regularity (e.g. shifted/cropped images, or arbitrarily re-pasted targets) or by regressing out distance-to-centre.
- **Baselines:** no external top-down baseline (IVSN, Gazeformer/HAT-style models, CLIP-patch relevance), no "target-detector oracle". The stated intent ("a lower bound for what a semantic source in the same slot buys") is never tested: the `top_down_map` slot was never filled with a semantic source. That is the claim H5 *needed* (language-sourced top-down; roadmap M17 text: "best sourced from a language prompt").
- **Dependence:** H6-td, H8 and the framing of M20 all rest on H5's slot. H8's "benchmark to beat" (the category prior) is now known to be half centre bias.
- **Verdict wording:** STATUS H5 is accurate after the control; README's synthetic "decisive" sentence remains a statement about a tautological test.

### H6 - Attention as a VLM token budget

**Claim:** fovea ROIs + low-res global preserve task accuracy at a large fraction fewer tokens/FLOPs, saving grows with resolution.
**Operationalisation:** V*Bench (first 20/category), HR-Bench 8K (10/cat), local Qwen 27B Q4; arms full-res/uniform/fovea/fovea-random/oracle/td; accuracy + real token fraction; model-free target coverage@K on 191 items.
**Script:** `eval/vlm_frontend.py` [code], datasets.
**Grades:** (a) **L**, (b) **L**, (c) T, (d) **L** (pilot), (e) **T** (STATUS wording "Partly ... pilot" is accurate and the most careful of the modern track).

- **Claim has two parts the experiments do not separate**: "saves tokens" (a property of K crops + global view; trivially true by construction) and "preserves accuracy" (requires attention to land). The oracle arm shows the former works; the bottom-up and td arms show attention doesn't. So the hypothesis, as an attention-controller claim, is currently *refuted for bottom-up, undecided for td*, and "supported" only for an oracle that is not a front-end.
- **"The saving grows with input resolution"** is never tested (no resolution sweep; HR-Bench 8K only as a separate row at different n).
- **Budget** is a single point (about 0.36 of full-res) - no curve. `fovea-td` isn't budget matched (0.53 incl. grounding call); the doc concedes it and says "a fair comparison gives uniform its budget" - not done.
- **Cost of the controller:** zero. And fovea-td's "controller" is *the VLM itself* (a grounding call): the claim becomes "ask the VLM where, then crop" - which is ZoomEye/ViCrop-class prior art - while the attention pipeline contributes only the point-within-box refinement. The causal contribution of the *saliency/IOR pipeline* inside fovea-td (vs just cropping the VLM's own box) is **not isolated**: needed arm: crops at the VLM-grounded box centre without any saliency (the "ground-then-crop" baseline).
- **Strong baselines missing:** same-budget uniform is present; **multi-crop tiling (grid of K tiles)**, ViCrop-style attention-based crops, SEAL/V* search, ZoomEye; random fixations are present *as a model-free coverage arm* and `fovea-random` as a VLM arm (STATUS says "owed"). The legibility "mock" criterion (24 px) is miscalibrated for Qwen (doc: "Qwen reads small detail ... better than the 24-px floor assumes").
- **Statistics:** n=20/category, 2-way items at chance 0.5, McNemar-level conclusions (3 discordant). Verdicts in prose ("oracle beats full-res 1.00 vs 0.85") are not significant.
- **Model-free coverage result** (thesis profile 13/24/39% vs chance 7/11/22%) is the strongest evidence here and has a paired CI. It is a tight coupling for the narrow claim "bottom-up saliency, thesis profile, is ~2x chance as crop selector on V*Bench".

### H7 - Object files as a video token cache

**Claim:** at matched token budget, object-IOR + persistent object files answers object-centric questions better than budget-matched uniform frames and a spatial-IOR front-end; gap grows with count and speed, shrinks with tracking errors.
**Operationalisation:** 10 synthetic scenes (1280x960, 6 objects, 2 late arrivals, 8-px codes), question "what code is on the <colour> disk?", arms frames-uniform / space-ior (location-keyed crops) / object-ior / oracle. Qwen: 0.27 / 0.80 / 0.95 / 1.00.
**Script:** `eval/vlm_video.py`, `eval/vlm_video_davis.py`, `tools/make_dynamic_scene.py --tags --late`. [code]
**Grades:** (a) **L**, (b) **B-L**, (c) T, (d) T, (e) **L** (wording "Supported on synthetic" is explicit; the README line is fine; the hypothesis text is stronger than the evidence).

- **Identity == colour by construction.** Disks have distinct flat colours; question is keyed by colour; the tracker's appearance cue is mean colour; proto-objects seed by colour contrast `[code: object_color, PALETTE; make_questions uses colour names]`. The experiment shows colour-keyed beats position-keyed dedup, not that *object files* are needed. Cheapest control (already specified in the closure plan, not run): one crop per new colour cluster, no tracker; and same-colour scenes where only continuity carries identity.
- **K ~ object count.** K=6 crops for 6 objects; oracle = one crop per GT object = 1.00. The budget is not binding for an identity-keyed scheme (it only has to avoid duplicates). The H7 claim "gap grows with object count and speed" requires K < N; never swept. With K fixed, object-ior > space-ior mostly measures duplicate crops of the same moving object.
- **The `frames-uniform` arm is blind by construction** (8-px code calibrated until Qwen sits at chance on downsampled frames). "0.27 vs 0.95" is a design parameter; the doc admits it. A strong version of the arm expected to lose: **keyframe/event-based frame selection with crops of motion regions**, TimeChat-Online-style differential token drop, or uniform frames at higher res/fewer frames at the same budget (one frame at 0.6x). Present: one point (4 frames at 0.30).
- **The spatial baseline is a strawman**: `location_picks` never forgets (see section 1). A decaying-memory variant is what H1's own argument says a spatial memory must be, and is what makes the comparison fair.
- **Tuned on test seeds 0-9**, headline reported on the same seeds (STATUS: first pass). The mock agreed with Qwen only because `--min-target-px 5` was set *to agree with Qwen*.
- **Real-video evidence is a null and was pre-registered as refutable (good)**; but the null is attributed to the task ("which can be seen?") - plausible, but this means H7 has **no real-world instance at all**. The "paper A" narrative should state "synthetic only" at the front.
- **Dependence:** H7 presupposes H1's identity machinery (persistent identity + proto-objects, both developed on these scenes) and H6's crops; its positive result is carried by proto-objects (0.45->0.87) i.e. by a hand-built colour segmenter, not by object-based IOR per se (0.48 vs 0.45 with persistent identity). So the finding is "colour-flood-fill proto-objects + dedup", not "object files".

### H8 - Learned top-down weights beat hand-built channels (M20, closed negative)

**Claim (as worded):** VOCUS weights "guide search at least as well as M17's hand-written target-colour channel and category prior, across more targets, with no detector in the loop."
**Operationalisation:** COCO-Search18 val, 150 trials, 18 categories, weights learned from 10 training images/category, t=1.0 fixed on a dev split (100 training trials), arms weights / prior / weights+prior; paired bootstrap; controls matched/blind/mismatched.
**Script:** `eval/top_down_weights.py`, `configs/split_channels.yaml` [code partially: arm construction read; the confirm config assumed to be split_channels per docs].
**Grades:** (a) **L**, (b) **L**, (c) T, (d) T, (e) **L-T**.

Audit questions you asked:

*Was the prediction pre-registered?* Yes, "committed 2026-10-03 before the validation split was scored" with four numbered predictions and a refutation criterion (**"prediction 1 failing ... H8 is refuted outright"**). It is a commit on the same day as the run, and I cannot check git ordering of prediction vs results inside this tree beyond the doc's statement.

*Was "not supported" the right reading?* The doc applied its own criterion inconsistently:
- The doc says: "if [prediction 1] fails, the rule does not work on natural images at this stage-1's channel set and H8 is refuted outright". Prediction 1 **did fail** at confirmation (-0.44 [-0.97,+0.09]); predictions 2 held, 3 partly, 4 refuted. By the pre-stated rule this is *refuted for the stated channel set*; what was done was a **post-hoc channel-set change** (split channels) after the null on the five fused channels, tuned on the dev split, which then "worked" on dev (-0.77 [-1.40,-0.16]) and failed to replicate on confirm. That is the textbook sequence for a forking path, and the doc handles it well in the narrative ("did not replicate on fresh trials"), but then softens "refuted" to "not supported" and "small, not absent" using the same dev-split result that failed to replicate.
- **The test was not able to detect the effect it argues exists.** n=150 trials, paired SD of per-trial difference about 3.7 (implied by CI half-width 0.53 around -0.44), so the minimum detectable effect at 80% power is about 0.75 fixations (~8% of the 8.7 baseline). The doc itself reports the effect as ~0.4 fixations. So "not supported" cannot distinguish "no effect" from "effect smaller than ~0.75". "H8 is small, not absent" is an unfalsifiable-in-this-design statement. Either state a smallest effect of interest (e.g. 0.5 fixations) and power for it (n ~ 330 trials) or call it "inconclusive on effect size, refuted on the 'at least as well as the prior' clause".
- **The claim has a non-inferiority clause ("at least as well as the hand-built channel/prior") that was tested as superiority against bottom-up** and as inferiority against the prior. The prior-vs-weights result (+0.87 [+0.27,+1.43]) is a decisive refutation of non-inferiority on COCO. That is the right basis for the verdict; the "real in direction" paragraph adds nothing to it.
- **Fair-fight issues cutting both ways:** (i) the prior arm uses weight 1.5, untuned, on a map that is bit-different from the weights arm's t=1.0 mix; the weights arm's `t` was tuned on dev, the prior's weight never was. (ii) The weights arm uses the *split-channel profile* while the baseline bottom-up (8.69) and the prior arm - do they use the same profile? The confirm table's bottom-up 8.69 vs the H5 control's 8.74 (default thesis-ish profile, different random sample) suggests the same family; if the prior arm ran on `split_channels`, that is the matched design; if on the old default, the comparison confounds channel set with top-down mechanism. I could not resolve this from the docs; check `--config` in the confirm command (the doc shows `--confirm --factor <t> --with-prior` without `--config`, which would mean the **confirmatory run used the default five-channel profile**, not the split one, contradicting Result 2/3's narrative). This needs checking in the results dir. [not verified]
- **Construct:** the claim in M20 text is "no detector in the loop, generalising to targets without training data"; the test has trained weights for every category (the doc admits the claim "was never measured"). So the experiment tests "VOCUS weights vs category prior on COCO categories with 10 training examples"; the construct (one-shot, open-set top-down guidance) is not tested. Coupling (a)/(b) is loose; the verdict is correctly scoped by the closing section.
- **The design lesson ("weight is worth as much as channel independence")** is a new, *post hoc*, uncontrolled claim: log-SD 0.23 vs 0.25 is noted, but the claim "spatial independence of channels" is not measured (no channel-correlation statistic, no 5->9 channel ablation with matched feature content, e.g. 9 channels that are correlated). It is a hypothesis for a future experiment, not a finding.
- **Dependence:** inherits H5's prior, now known to be half centre bias; the loss "to a featural rule vs a spatial one" reading is right.

### H9 - A real object source makes the object/space question decidable (not started)

Claim: with class-agnostic proposals, "the off-object share of fixations on real video collapses - and only then does object-based IOR separate from space-based IOR on DAVIS."
Problems: (i) "decidable" is not operational; (ii) "separates" has no direction: "separates" in *either* direction counts? (iii) conjunction of two predictions with the second ("only then") a counterfactual that no experiment can test without a within-experiment contrast of two sources; (iv) DAVIS GT includes unannotated salient things; proposals would add *more* non-GT objects (SAM-style segmenters find crowds, tents, trees too) so the off-object share may *not* collapse for a class-agnostic source; it collapses only if proposals are filtered to GT-like ones (i.e. salient AND annotated), which re-introduces the circularity. (v) No power analysis: with 17 sequences (frames 34-99) and CIs of +-4 frames, a "difference excluding zero" needs a large effect.

### H10 - Scale-specific objectness pays for the controller (not started)

Claim: raises small-target coverage on V*Bench *and* costs less than the uniform tiling it replaces. Both halves are measurable but: "costs less" needs a unit (ms on which hardware, FLOPs, proposals/s), "coverage raised" needs a baseline and delta (vs tiling 2x2 top-3 0.13->0.18 n.s.), and "pays for the controller" is a statement about the *net* of VLM savings minus controller cost, which neither half measures. Underspecified as worded.

### M10/Replication dossier (25 findings)

Not an H, but supports H1 and the CLAIMS file. Coupling is **tight**: each finding cites a thesis figure and a scripted experiment; the divergence of symmetry was found and fixed by it. Two concerns relevant to this audit: (1) *fidelity decisions after seeing results* (symmetry port, field parameters) mean "22/25 replicate" is a count after repair, with the original sources unavailable for third-party audit (CLAIMS.md rows 1.18, 2.13 "author to confirm"); (2) the repaired model then produced the H1 "supported" verdict - coupling between the replication fix and the H1 verdict is explicit in the docs and is the cleanest example of a consequential forking path in the repo.

---

## 3. The ten weakest experiment <-> hypothesis couplings (ranked), with the smallest redesign

Rank 1 is weakest.

**1. H2 - "attention saves compute": controller cost not counted, no temporal-subsampling baseline, ROI shape confounded in the random control, straw motion baseline.**
Redesign: arms on vtest *and* 3 other fixed-camera clips (n >= 4 videos, unit = video; report per-clip paired differences): (a) full-frame every frame; (b) **full-frame every k-th frame, k in {3,8,16}**; (c) gated-attention; (d) gated-random **among segmented blobs** and random windows at matched total pixels; (e) **MOG2 + connected components** ROIs; (f) oracle ROIs from GT. Metric: **per-track recall** (a track is recovered if detected in >= 1 frame in each 1-s window) vs **total wall-clock including the attention pipeline** (single cost axis, same machine), and a second detector (a small DNN) to test "gating pays more as the recogniser gets expensive". Pre-registered prediction: gated beats (b) at equal wall-clock on the 2 cluttered clips; falsified if (b) with k=16 or (e) matches gated per-track recall at <= the same wall-clock.

**2. H7 - identity == colour; K ~ N; strawman location baseline; test seeds = dev seeds.**
Redesign: 30 fresh seeds, frozen `attend_proto.yaml`. Scenes: N in {4,8,12} with K=6 (budget binds), distinct-colour and **same-colour** variants (question keyed by arrival order or per-disk glyph), codes that **change mid-video** (re-send test). Arms: colour-keyed dedup (no tracker), decaying-location dedup (radius x decay tuned on dev seeds), random crops, object-ior, object-ior-gtid, oracle, uniform at 1x0.6 and 4x0.3 and keyframe selection. Unit: scene; paired bootstrap. Prediction: object-ior > colour-keyed on same-colour (p<0.05) and >= decaying-location on N=12; **falsified if decaying-location or colour-keyed ties object-ior on same-colour**.

**3. H1 - latency metric measures first sweep with a 1.5-frame floor; regimes built to defeat the spatial tag.**
Redesign: add `--late` onsets (new objects arrive at random times, 8-12 objects, 120 frames), metric = onset-to-first-fixation latency of *arriving* objects and staleness with a **round-robin oracle** as the optimum; sweep spatial-tag radius in {0.5,1,2,4}x object radius and speed in {2..40}, report best spatial arm per speed; add an arm = **saliency-map (not object-file) IOR in image coordinates**; 30 fresh seeds per cell, mixed model over speed. Prediction: object-ior+thesis-correspondence beats the best-radius spatial arm in latency for speed*radius_ratio > 1 and ties below; falsified if best-radius spatial matches it at all speeds.

**4. H4 clause (ii) - stage-2 "ordering benefit" tested on stills.**
Redesign: delete the clause or move it: score object-file readout vs plain WTA against **human gaze on video** (DIEM or DHF1K, n >= 50 clips), metric = **NSS/sAUC per frame with centre-bias-shuffled control**, same saliency map in both readouts. Prediction: object-file readout has higher video sAUC at >= 1 of 3 horizons; falsified if CI includes 0 or below.

**5. H5 (COCO) - control does not identify what it was meant to (no true centre prior; n too small).**
Redesign: arms bottom-up / centre-Gaussian (sigma fitted on *train* by max-likelihood of target centres, 1 parameter) / pooled prior / category prior; 600 random val trials (power for 0.4 fixations); plus a layout-breaking test set (images randomly flipped vertically/translated, target boxes transformed). Unit: (image,task) trial, cluster-bootstrap by image. Prediction: category - centre-Gaussian <= -0.4 fixations on the unaltered set and reduced on the layout-broken set; falsified if the difference to centre-Gaussian CI contains 0 at n=600.

**6. H8 - underpowered; refutation rule not applied; split-channel arm adopted post hoc; comparator unclear.**
Redesign: pre-register a smallest effect of interest (0.5 fixations) and non-inferiority margin vs prior (0.3). n = 400 val trials (about 80% power for 0.5), channel set frozen *before* (either arm only), tuned `t` and prior weight on the same dev budget. Add the *zero-shot* arm (categories withheld from training; weights from 1-3 examples) which is the claim the idea exists for. Decision rule: weights - bottom-up CI upper < 0 AND weights - prior CI upper < +0.3 -> supported; weights - prior lower > +0.3 -> refuted for COCO.

**7. H6 - n=20, single budget, saving "grows with resolution" untested, grounding arm confounds VLM-box with saliency.**
Redesign: full V*Bench (191) x budgets {10,20,35,60}% of full-res tokens x {uniform, random-K, grid-K tiles, VLM-box-centre crops (no saliency), fovea-td, oracle}; HR-Bench 4K/8K at full n=200; unit = item, paired by item, McNemar/bootstrap, cost column = tokens + controller wall-clock + VLM grounding tokens. Prediction: fovea-td > grid-K and VLM-box-crops at budget <= 20% by >= 5 points; falsified if VLM-box-centre crops tie fovea-td (then saliency adds nothing).

**8. H5 (synthetic) - tautological stimulus/channel pair.**
Redesign: scenes with 2 red distractors of different shapes + target defined by a conjunction (red AND tagged shape), channel quality varied (clean/noisy/partially wrong target colour), 30 seeds. Prediction: time-to-target degrades monotonically with channel noise; falsified if full-priority at 50% noisy channel is no better than bottom-up.

**9. H1-real/H9 chain - "off-object share" as the cause of indecision is an untested causal assumption.**
Redesign (precursor to M21): on DAVIS, filter the GT to what a class-agnostic segmenter proposes; compute the *oracle* object-IOR vs spatial-IOR **given perfect proposals** (GT masks as the object source, GT identity) - the upper bound on decidability. Prediction: GT-source object-IOR vs spatial differ by >= x on staleness with 17 sequences; if even *oracle* object files cannot separate arms, M21 cannot rescue H1-real and should be dropped.

**10. H2/H6/H7 shared - no end-to-end test of the core idea** (see section 6). Redesign: one downstream task (e.g. "find and name all people entering a restricted zone" on video, or V*Bench), cost = measured wall-clock + tokens of *the whole system*, value = task F1/accuracy, arms = {full pipeline, uniform, tracked-cache, gated+cache with identity-keyed recognition result reuse}; compare Pareto frontiers. Prediction: object-file *result reuse* (recognise an object once, reuse across frames) reduces recogniser calls by > 5x at <= 2 points F1 loss vs recognising every frame; falsified if a plain tracker (ByteTrack-style) with cached labels does the same.

---

## 4. Hypotheses unfalsifiable or underspecified as worded -> sharp rewrites with decision rules

**H3 (depth priority).** *As worded:* "near/approaching objects are attended earlier than in the 2D model." No comparator, no effect size, "approaching" undefined.
*Rewrite:* "In scenes of N=6 objects, 3 approaching at 1 m/s from 8 m to 2 m and 3 receding, the thesis stereo chain with the 3D field attends an approaching object at distance <= 4 m a median >= 3 frames sooner than the same chain with the stereo feature disabled (same fields, same seeds, 30 scenes, paired by scene). Falsified if the paired 95% CI of the median difference includes 0 or favours the 2D chain."

**H6.** *Rewrite:* "On V*Bench (n=191), at 20% of full-res tokens, question-conditioned crops from the controller (grounding cost included) reach >= 95% of full-res accuracy and exceed the best of {uniform, random-K, grid-K} by >= 5 points (paired by item). Supported if both hold; refuted if either fails at 20%; at 35% or 10% report the curve without verdict."

**H7.** *Rewrite:* "At K=6 crops, N=12 same-coloured moving objects, 120 frames, object-IOR with persistent identity delivers >= 10 points more legible codes than the best of {colour-keyed dedup, decaying-location dedup (radius, decay tuned on dev seeds), random}, 30 fresh scenes, paired by scene; the advantage falls monotonically with measured ID-switch rate across the tracker ladder. Falsified if the best baseline is within 3 points."

**H8.** *Rewrite:* "On COCO-Search18 with category weights learned from <=3 images, weights (t fixed on dev) are non-inferior to the category prior (upper bound of paired CI of weights - prior < +0.3 fixations) at n=400, and on 6 categories withheld from the prior's training the weights beat bottom-up by >= 0.5 fixations. Refuted for COCO already (+0.87 [+0.27,+1.43] at n=150); the withheld-category clause is the live hypothesis."

**H9.** *Rewrite:* "Using proposals from a class-agnostic segmenter, with proposals restricted to the DAVIS annotated-object set via mask overlap >= 0.5 [the oracle filter] AND unrestricted, (i) the off-object share of fixations falls below 0.25 in the restricted case; (ii) in that case, object-IOR minus motion-compensated spatial-IOR staleness differs from 0 with a paired CI over >= 30 sequences. Decision: if (i) holds only with the oracle filter, H9 is 'not available without annotation'; if (ii) is null with GT masks as the object source, H1-real is not decidable on DAVIS regardless of the source."

**H10.** *Rewrite:* "On V*Bench, a scale-specific proposal stage reaches >= 30% top-3 target coverage (vs 2x2 tiling 18%, chance 7-11%) with controller wall-clock <= 0.5x that of the 2x2-tiled saliency run on the same machine; and end-to-end (controller ms + VLM prefill ms at the chosen budget) <= full-res VLM prefill ms. Falsified if coverage gain < 5 points or total latency exceeds the full-res latency."

**H1 (rewrite for the dynamic claim):** "In scenes of 8-12 objects with onsets, over speeds 2-40 px/frame, the best-radius spatial-IOR arm and object-IOR (thesis §7.2.3 correspondence) differ in onset-to-first-fixation latency by >= 0.5 frames at speeds where tag radius < per-frame displacement, and not below; falsified by a tie across all speeds with tuned radius."

**H2 (rewrite):** see section 3 #1; sharpest form: "At equal total wall-clock (controller included), per-track recall of gated detection exceeds both a strided full-frame scan and a MOG2-ROI scan by >= 10 points on >= 3 of 4 fixed-camera clips".

---

## 5. Missing hypotheses: claims the docs imply that nothing tests

1. **"Attention allocates a limited resource efficiently to the most relevant objects" (the project's core idea).** No experiment has a limited-resource budget varied against task value with a *priority-ordered* allocation. H2 varies pixels; H6 tokens; neither lets the controller decide *among objects* under a budget with value weights. Missing hypothesis H11: "under a recogniser budget of B calls/frame, priority-ordered allocation (salience x task relevance x staleness) yields higher time-averaged recognised-object coverage than round-robin or salience-only."
2. **"Binding recognition results to persistent object files saves recognition calls" (object-file label memory, M13).** Label memory exists (vote histogram, "person #3"); the `identification` behaviour implements semantic IOR ("curiosity"). **No experiment** measures recogniser calls saved, label stability, or identity-through-time accuracy; DAVIS shows 13-16 labels/object (so it fails). Hypothesis H12: "an object file that has accumulated a confident label is not re-recognised, reducing calls by >= 5x at <= 2 point accuracy loss vs per-frame recognition, with label switches per track < 1."
3. **"Attention-first reading of the scene is interpretable / queryable" (neuro-symbolic scene graph, RESEARCH_POSITIONING mode 4, V3 M13 Tier 3).** Untested; no user/LLM task uses object-file text memory. (2026-09 review §9.2.5 suggested state-requiring questions: "how many distinct objects appeared?").
4. **"The saving grows with input resolution / clutter"** (H6, H2 clauses): no sweep.
5. **"H7: gap grows with object count and speed"**: no sweep.
6. **"The model, unlike learned models, is where an interpretable controller helps"** (positioning "edge"): no baseline from the learned family (ViCrop, ZoomEye, TrajViT, a learned saliency-driven crop selector like DeepGaze as crop source) is run; "interpretable" is never operationalised.
7. **Thesis-claim "tracking through occlusion with the neural field" (Abb. 6.14)** is replicated; but modern claim "object files persist across occlusion/re-entry" (long videos, objects leaving and re-entering - 2026-09 review §9.1.3) is untested.
8. **Rhythmic/theta sampling, kalman-mot, normalization-selection backends (M10b):** built, "never entered as arms" in any study (still true per V3_ROADMAP M10b status); the A/B payoff experiment does not exist.
9. **"Colour/symmetry/eccentricity features are what drive thesis-profile coverage"** - evidence is by ablation on V*Bench coverage and COCO only; no unified ablation tied to a hypothesis.
10. **Ecological claim implied by README ("Its value is ... a legible engineered model with modern comparison built in")** - no test of legibility/interpretability value.

---

## 6. Which experiments test the core idea, which only a proxy

| Experiment | Tests allocation of limited processing? | Tests binding of recognition results to persistent object files? | Cost axis | Value axis | Verdict |
|---|---|---|---|---|---|
| H1 synthetic | allocation of *attention* among tracked objects (no recogniser) | no | none (1 fixation/frame fixed) | coverage/latency/staleness | proxy (scheduling policy only) |
| H2 | spatial gating of one recogniser | no: reuse of labels is not scored; per-detection recovery | detector pixels only (controller excluded) | recovery of detector's own detections | proxy; closest in spirit, but cost incomplete |
| H5 | no (selection, not budget) | no | none | fixations-to-target | proxy for the *relevance* half |
| H6 | yes, token budget | no (stills; stage 2 idle) | tokens (controller excluded; td charged) | VQA accuracy | closest end-to-end form, but pilot and no curve |
| H7 | yes, token budget over time | **partly**: identity-keyed dedup is the cache key, but no recognition result is bound to an object file; the VLM answers per question from crops | tokens | code-reading accuracy | the only test of "persistent identity avoids re-spending", on synthetic data |
| H8 | no | no | none | fixations-to-target | proxy for top-down sourcing |
| M13 label memory | claimed | claimed | none | not scored | **untested** |

Net: the core idea (priority-ordered allocation of expensive recognition to objects, results bound to persistent files) is tested by **no experiment end-to-end**. H7 comes closest and is the least statistically secure of the four.

---

## 7. What a reviewer would accept today

| Hypothesis | Can be claimed honestly now | Cannot be claimed |
|---|---|---|
| H1 (synthetic) | On 4 flat-disk scenes, a tracker-keyed inhibition reaches the objects of the first sweep ~0.5-4 frames sooner and keeps lower staleness than a tracker-positioned location tag (radius 18-60 px), 4 blocks x 30 scenes, paired CIs; on the field chain, only inside its tracking range | Novel-object detection advantage (no novel objects); advantage over a tuned-radius spatial IOR; generality beyond uniform disks; "space-IOR collapses" |
| H1 (real) | Inconclusive (the doc's wording) | Anything about object vs space IOR on natural video |
| H2 | On one surveillance clip, saliency-chosen ROIs recover ~0.61 of full-frame HOG detections (+-15 frame window) at 7.5% of detector pixels, ahead of a random-window floor | "Near-full-frame accuracy", "saves compute" (controller uncosted), better than motion gating (straw control), better than temporal subsampling (untested), anything about clutter scaling |
| H3 | Nothing (parked; stereo feature validated, no priority test) | Any priority claim |
| H4 | Thesis scanpaths are slightly above random on MIT1003 (matched length, post hoc), below a constant-centre path; the ScanMatch/centre/determinism finding about the metric; fixation-on-face rate rises with a face channel while ScanMatch falls | Any "toward the ceiling" statement; any stage-2 ordering claim (it is untested where meaningful) |
| H5 | Synthetic: the target-colour channel finds a red target immediately (code-path check). COCO: a spatial prior reduces fixations-to-target by about 1.25, about half of which a category-agnostic prior also gives | That the priority map helps search by category/task knowledge; that history/value terms matter; any language-sourced top-down result |
| H6 | Model-free: thesis-profile bottom-up fixations cover V*Bench targets ~2x chance. Pilot: oracle crops >= full-res at ~1/3 tokens; bottom-up crops lose to uniform | The token-budget claim for any real controller; saving grows with resolution; anything at n=20 |
| H7 | On synthetic coloured disks with VLM-calibrated codes, identity-keyed crops beat never-forgetting location-keyed crops and blind uniform frames at matched tokens, on 10 development seeds | Evidence for object files over colour hashing; any real-video effect; the sweep claims |
| H8 | Not supported on COCO-Search18: weights lose to the category prior (+0.87 [+0.27,+1.43]), and beat bottom-up by an amount (-0.44 [-0.97,+0.09]) the test could not resolve | "Small but real"; any claim about generalisation to unseen targets |
| H9 | Nothing (unstarted); a testable plan exists | That proposals will make H1-real decidable |
| H10 | Nothing | Any cost claim |
| Replication (M10) | 22/25 findings replicate, with the repair history disclosed | Third-party verifiability (sources not public) |

---

## 8. Things I could not check

- Results directories and datasets are absent: no numbers recomputed; in particular, I could not confirm whether the H8 confirmatory run used `--config configs/split_channels.yaml` (the doc's reproduce command omits it), nor whether the H2 random control's ROIs are matched in size to attention ROIs.
- `--resume`/config-hash behaviour and raw-reply storage (2026-09 items) not re-audited.
- ROI-size derivation in the C++ gated path (`src/system/attention_system.cpp`) not read beyond grep; the claim that random ROIs differ in shape from attended ROIs is from the config comments, to be verified.
- Git ordering of prediction commits vs result commits (not inspected beyond the docs' statements).
- Another reviewer is auditing Python line by line; I did not inspect `vlm_backends.py`, `vlm_video_davis.py` internals, or the datasets adapters beyond greps.
