# 04 — Python evaluation layer and study scripts (audit of tree review/2026-12-audit @ c44a261)

Method: read all of eval/attention_eval, the study scripts, the dataset adapters I could, tools/make_dynamic_scene.py;
ran metric/scanpath/parser probes in an isolated venv (scripts in the session's temporary directory, not kept);
ran the eval tests (`PYTHONPATH=eval pytest eval/tests` -> 103 passed, 2 skipped; without PYTHONPATH two modules fail to collect, ctest sets it).
Repo untouched (git status clean). Line numbers are the CURRENT tree.

Not audited in depth (say so honestly): eval/replication.py (966 lines; only the +7-line diff read), visualize_demo.py, plot_*.py,
coverage_table.py, compare_scanpath*.py, check_scanpath.py, datasets/davis*.py, middlebury.py, tools/make_stereo_scene.py,
make_synthetic_*.py, fetch_models.py. Real datasets and the C++ binary are absent, so everything that depends on actual data
layouts (MIT1003 .mat contents, V*Bench label distribution, feature-map resolution) is marked SUSPECT/LIKELY.

---------------------------------------------------------------------------------------------------

## Findings (ordered by consequence)

### EVAL-1 (critical to H4; SUSPECT, one-line check) MIT1003 human scanpaths probably start with the enforced centre fixation, and nothing strips it
- eval/datasets/mit1003.py:75-125 (`idt_fixations`), :158-185 (`iter_scanpaths`): I-DT is run over the *entire* raw `eyeData` stream; no "drop first fixation" step.
- MIT1003 trials begin with a central fixation cross (Judd et al.'s own scripts discard the first fixation; MIT300 maps do). COCO-Search18's adapter does strip it
  (cocosearch18.py `skip_initial`), MIT1003's does not. If the cross is in `eyeData`, every observer sequence begins at (w/2,h/2).
- Effect: inflates every position/ScanMatch score of `center`/`center-sampled`, shrinks the inter-observer ceiling's spread, and
  creates exactly the finding the docs report ("scanpaths are not above centre", "centre is a determinism artefact", "the metric cannot see faces").
  It would make the H4 split verdict ("not above centre") partly an adapter artefact, and the H4 face-channel "refutation" (STATUS: "the gap is about centrality")
  is built on the same stream.
- Prove/disprove: for 20 stimuli print `humans[k][0]` for all observers; if they cluster within ~10% of image centre, confirmed. Fix: drop the first fixation (or
  first 200-300 ms of samples) per observer and rerun H4. Confidence: SUSPECT (I recall the cross is in the archive; cannot verify without DATA.zip).

### EVAL-2 (critical to H4-face claim; CONFIRMED-BY-READING) face_coverage.py's "faces" are the model's own detector output, so the arm with the face channel is graded by its own channel
- eval/face_coverage.py:49-93 `detect_faces` reads the boxes "via the pipeline's own face channel ... read back from the map", :158-162 scores `thesis` and `face` arms against them.
- `+0.216 [+0.188,+0.247], past the human rate` is close to tautological: a channel that paints Gaussians on detections attracts fixations to detections. It shows the
  channel is wired, not that it matches *human* faces. Also: (i) images are selected on "detector fired" (:148) so false-positive images are in; (ii) boxes are the
  >=0.5 level set of a Gaussian blob (smaller than the true face rectangle), merged if faces touch; (iii) **no random/centre floor** — faces are central, so
  "fraction of 10 fixations in a box" must be compared with a uniform-random and a centre-Gaussian draw with the same boxes; (iv) the human number comes from the
  binarised pooled `*_fixPts.jpg` (JPEG threshold >127, :150 -> mit1003.py:`load_fixation_points`), which drops multiplicity and can lose isolated pixels, and includes every fixation in a 3 s trial against 10 model fixations.
  (v) `detect_faces` assumes the feature PNG is at *source-image resolution*; `ResultWriter::write_features` writes `feature.data` as-is — if the working size differs from the image size (e.g. eccentricity working size 256 px commits at HEAD), boxes and fixation coordinates are in different frames. LIKELY wrong for large images; check `Image.open(feature_face.png).size == image.size`.
- Direction: overstates "the face channel works". The "metric cannot see it" half is not contradicted, but the headline "past the human rate" is uninformative.
- Fix: independent face boxes (human-annotated or a different detector than the channel), add random + centre baselines, assert map size == image size.

### EVAL-3 (major; CONFIRMED-BY-RUNNING) AUC-Judd mishandles ties: a constant map scores 0.167, not 0.5
- eval/attention_eval/metrics.py:48-67. Probe: `auc_judd(np.ones((20,30)), [(1,1),(2,2),(3,3)])` -> `0.1666…`. Cause: `fp = clip((n_above - k)/(N-n_fix))` with n_above = N for every threshold gives fp=1 immediately, area = 1/(2 n_fix).
  Duplicate fixation pixels also change the result (`auc dup 0.849 vs unique 0.858`) because `n_fix` counts list entries, not distinct pixels (denominator `n_pixels - n_fix`).
- Saliency maps from the C++ side are 16-bit PNGs with large plateaus (zeros / saturation) so ties are common; maps with more ties are penalised. Python-side `auc_judd` is only used in
  benchmark.py (cross-model and vs-GT mode); the study scripts do not use it, so no hypothesis verdict is affected today, but any "saliency models vs MIT1003" table is biased against tied maps and the existing test (`test_auc_judd_chance_for_flat_map_multiple_fixations`) uses a *strictly increasing* ramp so it cannot see this.
- Fix: average-rank (Mann-Whitney) AUC against non-fixated pixels, or add the usual tiny jitter; unique-ify fixations; add a constant-map == 0.5 test.
- Also: no shuffled-AUC, Borji-AUC, or IG at all (metrics.py has NSS/AUC-Judd/CC/SIM/KL only), no centre-bias-corrected score; `center-bias` model has sigma 0.35 (very wide) — it is not the MIT benchmark's "infinite humans/centre" baseline.
- Checked OK: NSS (population std, mean z at fixations, ddof 0 — matches common implementations), CC, SIM, KL(target||pred) with eps — match MIT definitions on identity / disjoint inputs. Fixations within [W-0.5,W) are dropped by `int(round(x))` (nit).

### EVAL-4 (major; CONFIRMED-BY-READING) scanpath_vs_human.py: the length-matched control (`@k` arms) exists only on the `--refresh-field` code path; a clean run omits it
- eval/scanpath_vs_human.py:224-250 computes `inter-observer@k`, `thesis-field@k`, `*-wta@k`, `center@k`, `random@k`; the fresh-stimulus branch :252-283 never does.
  PAIRS (:306-309) lists six `@k` comparisons. A from-scratch confirmatory run therefore produces no `@k` rows; a run built by "resume + refresh" is a mixture (stimuli added after the refresh have no @k), and the n differs per row (printed, but easy to miss).
  The doc itself says the model's field path is ~4 fixations vs 10 for other arms and both metrics are length-sensitive (scanpath.py:195-201), so the unmatched rows are the confounded ones. The verdict "above random weakly, not above centre" must be read from `@k` rows, which are a post-hoc patch (comment :232-236 says "post hoc").
- Fix: compute @k in the main branch; make it the primary table; record in summary the config/binary hash.

### EVAL-5 (major; CONFIRMED-BY-READING) `thesis-stoch-best` is selected on the test metric
- scanpath_vs_human.py:267-270: best of N draws chosen by `max(... key=scanmatch)` *against the same human paths that then score it*. It is an oracle-selected arm compared in tables with deterministic arms and the leave-one-out ceiling (it can exceed the ceiling by construction). Named "best", but ARM_ORDER prints it as a peer. Also only ScanMatch drives the selection while the MultiMatch columns report the same selected path.
- Fix: report the *mean* over draws (and best-of-N only as a clearly marked upper bound, or select on held-out observers).

### EVAL-6 (major; CONFIRMED-BY-RUNNING / reading) The HR-Bench "always A" bug is fixed, but the answer parser still turns abstentions into option A, and V*Bench is not shuffled
- Fixed: hrbench.py:88-93,95-114 `shuffled_choices` seeded by question id; vlm_frontend.py:431 records `letter`+`answer_letter`; resume drops pre-fix rows (:666-675). Tested (test_vlm_arms.py:72-89).
- Still wrong: vlm_backends.py:55-62 `_parse_letter` upper-cases the reply and takes the first isolated valid letter. Probe: `"I cannot see a label, so I can't tell." -> A`, `"There is no a clear target. Best guess: D" -> A`, `"None of the options (B, C) fits, answer: C" -> B`.
  Docstring says "or None — an abstention, which the harness scores wrong"; in practice an English article scores as an answer. With `max_tokens=16` and a "single letter only" prompt most replies are one letter, so the effect is small, but the blind-arm replies (the ones that matter: uniform at 8 px) are exactly the "I can't see it" replies, and they get a free A. After shuffling it is chance-neutral for HR-Bench; it is not neutral on V*Bench because
- vstar.py:62-85 does not shuffle: `answer_letter = record["label"]`. If V*Bench's stored label is A for (nearly) all items — I believe it is, same cycle-0 layout as HR-Bench — then "A" scores 100% and the article bug above favours *blind* arms. SUSPECT; check: `python -c "import json,collections;print(collections.Counter(json.loads(l)['label'] for l in open('data/vstar_bench/test_questions.jsonl')))"`. If skewed, H6's whole pilot (V*Bench rows, "uniform loses to oracle by X") has the same defect the review found for HR-Bench; relative-position 2-way items (chance 0.5) additionally need per-category chance (summary does now report mixed chance, vlm_frontend.py:514-517).
- Fix: parse only a standalone capital letter at start / "answer: X" / "(X)", do NOT upper-case the reply; shuffle V*Bench with the same per-question seed; persist raw reply text (currently only the parsed `letter`, vlm_frontend.py:431).

### EVAL-7 (major; CONFIRMED-BY-READING) H7: identity==colour and the missing trivial baselines are unchanged; confirmatory run not done
- tools/make_dynamic_scene.py:21-26,34-41: eight distinct flat colours, one object per colour; vlm_video.py:337 asks "what code is written on the <colour> disk" and the objects are discs on a uniform dark background with no clutter/noise. ARMS (vlm_video.py:64) has no colour-keyed-dedup arm, no random-crop arm, no frame-difference arm, and `location_picks` (:142-153, `radius=crop_side/2`) is the never-decaying, never-swept memory the review complained about. Still true; STATUS honestly lists these as "owed".
- Seeds: `--seed0` defaults to 0 (vlm_video.py:432), same as the development seeds; no guard that confirmatory runs use fresh seeds (dynamic_ior.py:408 at least documents "1000+").
- Budget not truly matched per arm: `frames-uniform` budget is computed from the *nominal* K (vlm_video.py:257-259) but space-ior/object-ior arms get <=K crops (they stop when the scanpath has no new pick; no padding), so arms have different token counts (reported as `mean_tokens`, but the headline accuracy compares unequal budgets, in the direction that disadvantages the arm that finds fewer picks — i.e. mostly the *baseline*, flattering "ours"... or the reverse if object-ior finds fewer; check `crops_per_video` per arm in summary.json).
- Statistic: vlm_video.py:366-368 bootstraps **questions** (6 per scene, clustered within scene) unpaired per arm -> CIs too narrow, arms not paired; no `paired_bootstrap` anywhere in vlm_video*.py/vlm_frontend.py (grep: only dynamic_ior, coco_search, top_down_weights, scanpath_vs_human, face_coverage, replication, coverage_table use it). The review's "paired reanalysis" was done by hand and is not in the code.
- Prompt confound persists: `describe()` (vlm_video.py:264-274) differs by arm (frames vs crops wording).
- DAVIS arm (vlm_video_davis.py:311-322): "which of these can be seen" with distractor categories drawn from the *vocabulary of other sequences* (3 random absent) — a scene-gist overview frame suffices for many questions; `frames-full` is the only arm with a ceiling and the objects are named by hand-curated categories. Fine as a design, but "tie on DAVIS" is mostly a statement about the question being easy from the overview, not about object files. 0-9 default for DAVIS does not apply (fixed val split).

### EVAL-8 (major for H5/H8 claims; CONFIRMED-BY-READING) top_down_weights.py: tune/confirm separation is real for the weights, but the prior arm leaks in `--tune`, the learning-example default is filename order, the validation trial list is "first N sorted", and mismatched is a single rotation
- Good: learning examples are train-only (top_down_weights.py:308-331), `--tune` excludes the learned keys (:334), `--confirm` uses the validation split once, paired bootstrap over trials, a category-blind and a mismatched control, a docstring prediction written before the run. Controls are exactly what the earlier review asked for.
- Leak: `--tune --with-prior` builds the category prior from the **whole train split** (:347 `build_priors(train, ...)`) and scores on **train** trials (:335): each scored trial's own target box is inside the prior it is scored with. Inflates the `prior` and `weights+prior` arms during tuning; t is chosen on `weights t=...` arms so the stated t-choice is not affected, but any tune-phase "weights+prior vs prior" number is contaminated.
- `--example-seed` defaults to None (:267-268) so the default learning set is "first 10 by sorted (name,task)" — the very thing the commit "sample the learning examples instead of taking them in filename order" is about; the flag exists but isn't the default, and docs/TOP_DOWN_WEIGHTS.md:98-99,362-363 commands do not pass it.
  Likewise validation trials are `pool[:limit]` of the *sorted* trial dict (:340-342); coco_search.py has `--sample-seed`, top_down_weights.py has none, so the confirm sample is the first 150 by COCO image id, not a random sample, and is not the same sample as coco_search.py's.
- `mismatched_weights` (:140-149) is one fixed alphabetical rotation: one draw of the null, noisy, and alphabetically adjacent categories are not independent of semantics (bottle->bowl...). Use the mean over many random derangements.
- `blind_weights` (:118-137) includes the scored category's own vector in the geometric mean (1/18 contamination, nit).
- Multiplicity: the default sweeps four t's x (matched, blind, mismatched, prior, weights+prior) with 95% CIs and no correction; the confirm run fixes `--factor`, so the headline is one comparison, fine; but "refuted prediction 4 (interior t)" is read from the tune sweep alone.
- Unit: per (image,task) trial, correct; trials within a category are correlated (cluster by category not handled; n=150/18 ~ 8 per category).
- `base % {"cap": cap}` on a user profile (:207, :212) — works only because base_yaml escapes `%`; fine.

### EVAL-9 (major; CONFIRMED-BY-READING) COCO pipeline: human baseline CI treats subject x trial as independent; hold-fraction conflates; pooled control is not a centre prior
- coco_search.py:224-229, 253: `human` list has one entry per (correct record = subject x image); `row("human", human)` bootstraps those as iid -> CI too narrow (review item 4.5, **not fixed**). Resample images, average subjects within image.
- `pooled=True` prior (:87-129) is the pooled *target-position* density (blurred, max-normalised) — a good control for category-agnostic layout, but the "centre bias" story needs an explicit isotropic Gaussian centre prior as a third arm; the docs now say "centre bias" for what is "pooled target-position prior".
- `first_hit` (:157-162) counts first fixation inside the *box* in image coordinates; `fixations_to_target` strips the start fixation for humans but the model's rank-1 fixation is its first peak — humans' fixation 1 is a saccade from centre, model's is not constrained to start at centre. Documented, fine.
- gaussian_blur fix (floating point, :71-84) confirmed correct (the earlier uint8 blur lost mass) — fixed since main.

### EVAL-10 (major; CONFIRMED-BY-READING) H1 regimes: the spatial-IOR radius is hand-set per regime in the regime where object-IOR is "predicted to win"
- dynamic_ior.py:70-80 `fast`: speed 40, `ior_radius: 20`; `occlusion`: radius 18 (default 60 elsewhere). Disk radius is 16; match radius 28. The comparison is therefore spatial-IOR with a tag smaller than the disk it is meant to inhibit, vs object files. The README/STATUS condition "holds at every speed" with the segment-based first stage inherits this. No sweep over radius for the reference arm (`spatial-ior-mc`, the motion-compensated spatial baseline the review requested, now exists as an arm :93 — good, fixed since the review).
- Scenes (make_dynamic_scene.py) have zero clutter/noise, saturated distinct colours, equal radii, objects pass through each other with no occlusion order, and can spawn overlapping (no rejection sampling, :51). Segmentation and appearance-matching are trivial here; "persistent identity works" is demonstrated in the easiest possible world (DAVIS exposed the limit: 42-61% of fixations land on un-annotated things).
- Fixed since the review: `--seeds/--seed0` loop, `summarize_regime` with bootstrap CIs and paired differences vs reference (:354-366), "development 0-9, confirmatory 1000+" convention in the help text.
- Metrics: `revisit_waste` is conditional on unseen visible objects (dynamic_ior.py:195-198) and ignores off-object fixations (:187-190); `mean_latency` uses a flat `n_frames` penalty for never attended objects (:212), which is not scene-relative for late arrivals — equal across arms, so mostly a scale issue. `--resume` (:224-231) reuses scanpaths by file name with no config/binary hash: after any C++ change a resumed confirmatory run silently mixes versions.

### EVAL-11 (major; CONFIRMED-BY-READING) H2: "compute" excludes the attention system itself
- gated_recognition.py:73-76 `compute_cost` sums only `processing.processors[*].pixels/ms`. The gated arm's saliency + object-file stage (the "attention overhead") is not in `ms_fraction` or `pixels_fraction`, so "7.5% of detector pixels" is honest, but H2's wording ("a fraction of the compute") is not tested. For HOG on small frames the stage-1/2 cost can exceed the detector cost saved. Report total wall-clock of the gated run vs the full-frame run.
- The vtest reference = full-frame detections incl. false positives (:63-70, score_recovery :83-97); windowed score lets one gated detection match all references in +-15 frames (:91-94). The new random/motion-ROI controls bound this, but the code has no per-track recovery; the controls are configs (configs/control_*.yaml) with no change to this script (diff shows none), so their reporting lives in docs only — I could not check how the numbers were produced from the repo.

### EVAL-12 (moderate; CONFIRMED-BY-READING) Resume/caching keyed too coarsely, across scripts
- vlm_frontend.py:662-677: `--resume` keys rows by `question_id` only and takes whichever `results.json` exists in `--out` (default `results/vlm_frontend`, the same for 4k, 8k and V*Bench). A second run with a different split/arm set/k/model/backend resumes into the first run's rows. HR-Bench `index` is per-split; both splits use ids from the same range (likely overlap) -> silent skipping. The harness checks only "answer_letter in row and fovea-random in row".
- vlm_video.py:477-479, scanpath_vs_human.py:205-208, dynamic_ior.py:224-231: same pattern. Review item 4.6 (config hash) **not fixed** in any of the four.
- Mitigation exists in vlm_frontend.py:700-702 (`summary.json` records args) but nothing compares it on resume.
- Raw reply text is still not stored (only the parsed letter) — post-hoc audit of EVAL-6 impossible.

### EVAL-13 (moderate; CONFIRMED-BY-READING) vlm_frontend: item selection and budget details
- `--limit` takes the first N items of the file (vlm_frontend.py:678-680; vstar.iter_items file order), which is category-blocked; "20 per V*Bench category" requires `--category` runs, so a `--limit 50` run is almost entirely one category. No random-sample option (unlike scanpath_vs_human/coco).
- Uniform budget: `r = 28*sqrt(budget)/sqrt(w*h)` (:362) hits the *estimated* (28-px) budget; real tokens (Qwen 32-px merge) differ per image count, and the fovea arm pays per-image overhead for 4 images vs 1. `real_tokens` is recorded only with `--count-tokens`; `token_fraction` (the headline) is the estimate. Also the same-budget claim for `fovea-td` adds grounding tokens (good, :425-428), but `fovea-oracle` crops that exceed `fovea_side` are resized back (:329-333) while the *delivered* test for the mock uses their scale — consistent.
- `ground()` passes `target_boxes` in `payload["oracle"]` (:385-387) to every backend; only mock/`locate` reads it, so the fovea-td arm on mock is an oracle — flagged by the doc ("exercises plumbing"), but a summary from `--backend mock --top-down` is indistinguishable from a real one except the `backend` field.
- `target_visible`/`crop_hit` use overlap 0.6; arms where the fovea windows are clipped at image borders (`fovea_views` :305-306) can be smaller than `fovea_side`, so a "crop" costs fewer tokens than counted by the budget-matched uniform arm (tiny).
- Mean of ratios (`mean_token_fraction`, :487-499) rather than ratio of means; minor.

### EVAL-14 (moderate) Scanpath metrics are home-made variants, not the published ones
- scanpath.py:132-176 MultiMatch: shape/direction/length are the right formulas (checked: identical paths -> 1.0), but (i) no simplification step (Dewhurst clusters by amplitude/direction first), (ii) position is aligned by its own DTW over fixations (:165-166) rather than evaluated on the saccade-alignment path, (iii) zero-length saccades silently dropped from direction (:159), (iv) duration omitted (stated). Values are not comparable with published MultiMatch numbers; fine for internal arm comparison.
- scanmatch (:181-231): not Cristino's substitution matrix (uses linear-in-cell-distance signed score, 8x8 grid, gap 0.2 vs published gap 0, no time binning); the normalisation `(per_element+1)/2` is arbitrary — a perfect 2-fixation path vs a perfect 10 gets 0.52 (probe) — the length confound is documented, and the centre-vs-ceiling finding in the docs is a symptom of it.
- `grid_string` (:53-61) maps fixations left/above the image into wrong cells when |x| > one cell (probe `(-30,50)` -> cell 5); inputs are in-image so latent.
- Random baseline (`random_path`) is iid uniform with no saccade-length or IOR structure; the stochastic/readout peers have IOR -> random is a very weak floor, "above random" is cheap. Centre baselines are good (deterministic and sampled).
- Inter-observer ceiling is genuinely leave-one-out (:80-93) — no leakage — but the model is scored against all N observers and the ceiling against N-1 (nit), and human paths of ~7-10 fixations vs model 10 vs field ~4 (see EVAL-4).

### EVAL-15 (moderate) benchmark.py silently drops / mixes image subsets
- benchmark.py:108-118 `aggregate_vs_gt`: shape-mismatched maps are skipped for CC/SIM/KL (`gmap.shape == res.saliency.shape`), pts-based metrics are not; per-model means are over different image sets with no count column. `datasets/__init__.py:19-21` `--limit` = first N sorted file names (not a sample). No CIs, no per-image output, no paired comparison anywhere in the benchmark module.
- `models/base.py:run_model` writes `int(x)` NMS peaks with a 0.2 threshold and 30 px suppression — the scanpath of the Python models in cross-model mode is NMS-by-value, not a WTA+IOR order.

### EVAL-16 (minor) Priority-map synthetic study is near-tautological and has no seed offset
- priority_search.py:53-57,71-72: `target_color: red` handed to the arm; target is object 0 = the only red object (make_dynamic_scene.py:34-41). Seeds fixed 0..N-1 (:124) with no `--seed0`; stated in docs as "A (synthetic)". Already acknowledged by the review; unchanged.

### EVAL-17 (minor) Determinism and plumbing
- `study_common.bootstrap_ci` uses one fixed seed (0) for every call: all CIs in a table share the same resample indices (paired-looking correlation across arms); percentile method, 2000/4000 resamples — acceptable; pure-Python loop is O(iterations*n) (slow for n>1000).
- vlm_frontend.py `random_fixations` seeds via a string -> `random.Random(str)` is deterministic across Python 3 (uses sha512), ok. `random_coverage` 200 draws per item with string seeds: deterministic but slow (200 x target_fixation_rank per item).
- Absolute paths: none in code; datasets default to `<repo>/data/...` (gitignored, not shipped) — all real results depend on files not in the repo; `results/` is not committed either, so every number in the docs is unrepeatable from the repo without the data and a model download (qwen3.8:27b via ollama; model name `claude-opus-5` default in ClaudeVLM).
- `scanpath_vs_human.py:441-445` writes the gap into a module-level list (`SCANMATCH_GAP[0]`): global mutable config; resume across different gaps mixes rows.
- Wall-clock: none used in metrics. `tempfile.NamedTemporaryFile(delete=False)` configs in dynamic_ior are unlinked in `finally`, but when `camera=True` the `temp` list contains paths from `variants.values()` which can include the chain config copy only; fine.
- face_coverage.py:113 `data.get("fixations") or data.get("peaks")`: tolerant of a schema that does not exist; harmless.

---------------------------------------------------------------------------------------------------

## Status of the issues listed in docs/CRITICAL_REVIEW_2026-09.md (code level)

| Review item | Status | Evidence |
|---|---|---|
| 4.1 HR-Bench correct answer always A | **Fixed** (data side) | hrbench.py:88-114 seeded shuffle, `answer_letter` recomputed; vlm_frontend records `letter`/`answer_letter` (:431,:443); stale rows dropped on resume (:666-675); unit tests test_vlm_arms.py:72-89. **But** the parser still maps abstentions to "A" (EVAL-6) and V*Bench still unshuffled (EVAL-6, SUSPECT). |
| 4.1 per-category chance (relative-position 2-way) | **Fixed** | vlm_frontend.py:445,514-517 `n_choices`, `summary["chance"]` (item-mix chance; still one pooled number, not per category). |
| 4.1 persist raw reply | **Not fixed** (parsed letter only) | vlm_frontend.py:431. |
| 4.2 H1 no seed loop / CIs / paired | **Fixed** | dynamic_ior.py:288-309 seed loop, :354-366 bootstrap + paired vs reference; 1000+ convention in help (:408). |
| 4.2 missing motion-compensated spatial IOR | **Fixed** (arm exists) | STUDY_ARMS `spatial-ior-mc` (:93,:100). But the spatial radius is still hand-set per regime (EVAL-10). |
| 4.2 revisit-waste saturation | Not fixed (metric unchanged, :195-198) | |
| 4.3 H7 tuned on test seeds | **Not fixed** | vlm_video.py `--seed0` default 0; STATUS says H7 still on dev seeds; no fresh-seed guard. |
| 4.3 colour-keyed / random-crop / decaying-location baselines | **Not fixed** | vlm_video.py:64 ARMS; `location_picks` unchanged. |
| 4.3 frames arm one point; prompt preamble differs by arm | Not fixed (:264-274) | |
| 4.4 random-fixation baseline for crops | **Fixed** | `fovea-random` arm + `random_coverage` (vlm_frontend.py:215-259, :369). |
| 4.4 budget sweep / full V*Bench | Not done (pilot) | no sweep option exists in vlm_frontend.py. |
| 4.5 H2 random-ROI / motion-ROI controls | **Fixed in docs/configs**, not in the script | gated_recognition.py unchanged; controls live in configs/control_*.yaml (not reviewed by me). |
| 4.5 H5 pooled control, random sample of trials | **Fixed** | coco_search.py `--pooled-control`, `--sample-seed` (:177-206). |
| 4.5 human CI treats subject x trial as independent | **Not fixed** | coco_search.py:224-229,253. |
| 4.5 `hold-fraction` conflates holding/finding | Not fixed (priority_search.py:101-119) | |
| 4.6 unpaired bootstrap only | **Partly** | paired_bootstrap now used in coco_search, top_down_weights, scanpath_vs_human, face_coverage, dynamic_ior, coverage_table, replication; **not** in any VLM study (vlm_frontend, vlm_video, vlm_video_davis). |
| 4.6 `--resume` without config hash | **Not fixed** (4 scripts, EVAL-12) | |
| 4.6 controller compute not measured | Not fixed for VLM studies; H2 compute excludes attention (EVAL-11). |
| Fixed since main (this tree): `gaussian_blur` in float for the COCO priors (coco_search.py:71-84, test_coco_priors.py); M20 `--example-seed` flag; face-channel arm config. |

---------------------------------------------------------------------------------------------------

## Tests: gaps and tests that cannot fail

Ran: 103 passed, 2 skipped (needs `PYTHONPATH=eval`; plain `pytest eval/tests` errors at collection for test_benchmark.py and test_coco_priors.py — fine under ctest, a trap for contributors).
- test_metrics.py: asserts only qualitative bounds (`>3.0`, `>0.95`, `delta=0.1` around chance). **Cannot detect EVAL-3**: the "chance" AUC test uses a strictly increasing ramp (no ties) with `delta=0.1`; no hand-computed value is asserted anywhere (no NSS/CC/KL numeric known-value check, no tie case, no duplicate-fixation case, no x/y vs row/col transposition test with a non-square map — `blob_map` is 100x100 square and the center (30,40) is asymmetric but the shape is square, so a swapped row/col would still index in-bounds; add a non-square test).
- test_scanpath.py: not exhaustively read; multimatch/scanmatch known-value tests exist but nothing pins ScanMatch's length dependence or the 0.52 case; the demo `--check` in scanpath_vs_human only asserts ceiling/WTA > floors on 3 blobs (cannot fail by construction: humans are generated around the same blobs).
- test_vlm_frontend.py / test_vlm_arms.py: good coverage of delivered/crop-hit/rank/random baseline and the HR-Bench shuffle; **no test for `_parse_letter`** on article/"can't tell" replies (EVAL-6) beyond what test_vlm_backends covers; no test that arms have matched token budgets (e.g. fovea vs uniform within a few %) or that `fovea-random` yields the same crop count as `fovea`.
- vlm_video `--check` (:496-503) asserts oracle==1.0 and frames-uniform<oracle on the mock — the mock answers by the same legibility rule the check encodes: it validates plumbing only; it cannot fail unless the code is broken and says nothing about H7.
- vlm_frontend `--demo --check`: the mock is a legibility oracle with the `min_target_px` the demo was designed around; same remark.
- No test for top_down_weights.py splits (that learned examples are excluded from `--tune`, that `--confirm` never touches train trials, or the derangement property). test_coco_priors.py covers the blur/prior only.
- No test for face_coverage.py, for `paired_bootstrap` coverage (is the CI coverage correct on simulated data?), for `random_path`/`center_path` baselines, for mit1003 first-fixation handling (EVAL-1), nor for resume/config-hash behaviour.
- Studies themselves are untested end-to-end because the binary is required: every numerical claim in docs/STATUS.md is unreproducible from the repo alone (data/, results/ and the model weights are external).
