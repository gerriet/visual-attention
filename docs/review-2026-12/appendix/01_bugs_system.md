# Second-stage audit (object files, tracking, behaviours, gated processors)

Tree audited: branch review/2026-12-audit (= origin/module/bug-fixes, 2026-12-23). All file:line refer to this tree.
Read-only; nothing was compiled or run. Confidence: CB = confirmed by reading, L = likely (needs runtime check), S = suspect.

## Fixed since main (verified, brief)
- Velocity per frame elapsed across occlusion (object_file.cpp `ObjectFile::velocity`, `extend_trajectory`; behavior.cpp:226-231; reidentify gate now uses `norm(velocity())`). Correct: `trajectory_frames` is only written by `extend_trajectory` (make_file, update_file, resolve_merges), no other writer in src/tests, so the deque lengths cannot diverge. Two regression tests exist (test_system.cpp:190, :524). One residue: `velocity()` indexes `trajectory_frames[last]` unguarded; any future code that fills `trajectory` directly is UB. Minor.
- LiveDemonstrator defaults `run_on_focus_only = true` (gated). But see SYS-6 (cadence still ignored).
- Unknown-key rejection moved to a shared helper; CLI options rejected per mode.

## Findings

### SYS-1 (CRITICAL for H2, CB) The "random ROI" control arm never uses random selection
- Files: configs/control_random_roi.yaml (`selection: random`), src/system/attention_system.cpp:396 (`history_.apply(pipeline_.get_saliency_map().map, ...)`), eval/gated_recognition.py:42 (`binary --attend ... --config <control>`).
- AttentionSystem builds its ROIs by thresholding/segmenting the fused saliency MAP (`segment(priority)`, :398, or the field). `grep peaks src/system` finds nothing; the pipeline's `saliency_.peaks` (where `RandomSelection::select` output lands, attention_pipeline.cpp:462) are never read in `--attend`. attend.yaml itself says "the pipeline's own peak selection is unused". So `selection: random`, `selection: ior`, `peaks.max_count: 10`, `min_distance: 50` in the control configs are all inert under `--attend`.
- Consequence: the "random" arm = the second stage segmenting the saliency map of whatever feature set the control config yields. control_random_roi.yaml has no `features:` block, so it is bottom-up saliency from the DEFAULT feature set vs the attention arm's configs/attend.yaml stack (munsell+eccentricity+symmetry+onset). The documented table (docs/GATED_RECOGNITION.md "The controls": random 0.464 recovery / 0.155 px vs attention 0.609 / 0.075) therefore compares two saliency front-ends, not attention vs chance. The "attention beats random on both axes" conclusion and the sentence "random recovers three quarters of what attention does" are not evidence about chance level. (Random ROIs scattered uniformly would plausibly be worse or better; unknown.)
- Same applies to the motion arm in part: `selection: ior` inert; it is onset-only saliency segmented, which is a legitimate motion arm, but its peak budget settings are ignored.
- Proof: run `--attend` on the same clip with control_random_roi.yaml and with the same file with `selection: nms`; the scanpath/annotations JSON will be identical. Also trace `state.json` objects.
- Fix: implement the control inside the second stage (e.g. `cluster_source: random` that emits K random boxes of the median object size), or feed `peaks` to a cluster source; assert in a test that changing `selection:` changes `--attend` output (or reject `selection` keys that --attend ignores).

### SYS-2 (major, CB) Label votes and inspections are lost on every merge / re-identification path
- object_file.cpp:29-35 `absorb()` merges last_selected_frame, selection_count, value, created_frame but NOT `labels` (LabelMemory). Used by `merge_duplicates()` (:588-625) for both active-active and inactive-into-active folds. The dropped duplicate's votes/inspections disappear. (`kept` is the older label, which is also the one with more votes only by luck.)
- object_file.cpp:396-415 `resolve_merges`: `continued = inactive_[winner]` replaces `file`; `file.labels` (votes cast on the merged file during the 4 resolve frames, while it was selected and processed) are discarded, and `file.value` too. Also the unresolved path (ambiguous, :382-385) leaves a brand-new file with no inheritance from either predecessor: both predecessors' votes are orphaned in `inactive_` and age out (:326-343, only retained while `merged_from` is set, which is cleared at :365).
- Failure scenario: two people cross; each had "person" with 3 votes. Cluster union -> new file (new label, zero votes). Features ambiguous -> neither identity continues; Identification treats the object as unknown again (`is_settled` false, inspections reset) and re-spends processor budget; with object-IOR the inhibition keyed by label is lost.
- Contaminates: H2/H7 per-object identity accounting, M13 label-stability metrics, Identification behaviour dynamics (`max_inspections` budget).
- Fix: `LabelMemory::merge(const LabelMemory&)`; call it in absorb and when `continued` replaces `file`; for an unresolved merge, give the new file the union of both predecessors' votes marked as "ambiguous".

### SYS-3 (major, CB) Label memory is a raw accumulating majority: no recency, no negative evidence, confidence ignored in the argmax
- object_file.cpp:51-80. `add_vote` only counts; `best_label` picks max COUNT (confidence only breaks exact ties): 3 votes at confidence 0.05 beat 2 votes at 0.99. `best_confidence` is the mean of the winner's votes.
- processor.cpp:194-200 and :264-270: hog/haar set `class_label` only when a detection exists. A negative ("no-person") only increments `inspections`. So "person" is a monotone counter: a false positive in dwell 1 is never contradicted by 20 subsequent negatives; `is_settled` (behavior.cpp:88-93) = `best_count>=2 && mean_conf>=0.5` stays true forever (votes are never decayed or rechecked). The object file can be a "person" after the person leaves and the same label tracks a car (track drift) or after SYS-2/identity swaps.
- DNN (processor.cpp:376-381): argmax of ImageNet always emits a class with softmax p; every ROI is "labelled" with 1000-way top-1, however low p (no floor). The vote contributes with weight 1 regardless of p; Identification then settles on garbage once two votes at mean p>=0.5.
- Fix: store per-label confidence-weighted evidence with exponential decay; treat empty-handed inspections as negative evidence; best_label by weighted sum; expose "unknown/conflict" when margin small.

### SYS-4 (major for long runs, CB) Persistent identity never frees inactive files; object-IOR map never pruned
- object_file.cpp:577 `if (!config_.persistent_identity) {... erase aged ...}`: with `persistent_identity` (configs/attend_identity.yaml, the "video token cache" config) `inactive_` grows without bound (every spurious cluster that fails to match becomes a file forever), `reidentify()` is O(|inactive|) per unmatched cluster per frame, `displace()` moves all of them, `TraceWriter` writes them all if `inactive_objects`. Also stale files can be revived by a "look-alike" (colour < reid_colour_gate=25) anywhere in the frame (:679-690 `look_alike` bypasses the distance gate), hours later: a pure colour-match re-identification with no cap on gap, for flat-coloured objects very prone to false revivals. Identity switches are therefore possible by design and silent.
- behavior.cpp:243-248: `object_inhib_[label]` entries are decayed forever (x0.8 per frame) and never erased; after ~400 frames values are denormal (slow float path) and the map grows with every label ever created (labels are never reused: `next_label_` monotone, reset only in `reset()`). Minor perf.
- Fix: cap inactive store (LRU by `last_seen_frame`/value), erase tiny inhibition, require a distance gate (even if large) or a second criterion for look-alike revival.

### SYS-5 (major, CB) Processor compute accounting for the DNN is wrong for the H2 compute axis
- processor.cpp:402 `a.pixels = roi.total()` for any processor that does not set pixels; DnnClassify (:339-383) resizes any ROI to 224x224 (also aspect-squashing, `crop=false`), so a tiny ROI and the whole frame cost the same one forward pass. The pixel counter then reports savings for gating that do not exist for fixed-input networks. HOG sets its own (upscaled) count and scales with area (the case measured so far), so published numbers (H2 uses hog-person) are not affected, but any H2 extension to dnn-classify/VLM would be. Use `ms` or an input-size-aware count.
- Also: FullFrame baseline (attention_system.cpp:493-503) casts no votes (`object_label = -1`, record_annotation:549), so the baseline arm has no per-object identity at all; label accuracy comparisons gated-vs-full-frame cannot be made on the same footing.

### SYS-6 (minor-major, CB) Live path ignores cadence/budget; headless and live vote semantics differ
- live_demonstrator.cpp:63-90: processors run on the focus EVERY frame (and on every active file when `run_on_focus_only=false`), no PerDwell/`process_repeat_frames`, no budget. In `--attend` the default is PerDwell (one vote per ~3 frames, attention_system.cpp ~520-546). So identical scenes accumulate ~3x more votes live, and `Identification::min_votes=2` settles within 2 frames live vs ~4 frames headless. Live results are not a demonstration of the measured H2 operating point.
- `run_on_focus_only=false` has no cap: O(#objects) detectors per frame.

### SYS-7 (major, CB) Proto-object clusters share one cluster's features/saliency
- attention_system.cpp:214 `Cluster object = cluster;` then only size/bbox/centroid/appearance are overwritten (:215-221). `features`, `mean_saliency`, `centroid_exact` remain the parent cluster's. Two touching objects from one cluster get identical feature vectors and saliency: under `Rule::Thesis` the feature criterion is blind between them, and behaviours that rank by `saliency` tie (label order decides). Also per call `colour_distance(image, ground)` (:181) is recomputed over the full frame per cluster, and `labels == label` (:334) is a full-frame mask per component: O(clusters x pixels). Efficiency: compute `distance` once per frame, use `cv::findContours`/bbox-restricted masks.

### SYS-8 (minor, CB) Appearance descriptor drifts to zero when a cluster has no image
- object_file.cpp:124 `file.appearance = 0.5f*cluster.appearance + 0.5f*file.appearance` ignores `leaky_alpha`, and when `segment()` ran without a size-matched image (`have_image` false, attention_system.cpp ~:318) cluster.appearance is (0,0,0): the descriptor halves each frame and appearance matching/merge_duplicates (`norm==0` guard) misjudge. In --attend sizes match, so this is latent (L for other drivers).

### SYS-9 (minor, CB) Time stops for behaviours when no objects exist
- behavior.cpp (IorBehavior::select_focus, early `return nullptr` on empty active set) does not advance/decay the IOR tags or move SpatialMoving tags; a gap of empty frames freezes inhibition (inconsistent with the "per-frame decay" docs/H1 ablation). Exploration/Identification reset the current focus on empty, which is fine.
- `displace()` camera field warp uses `field_activity_.at<float>(0,0)` (attention_system.cpp:468) as resting value: the corner pixel may be active; use the field's resting parameter.

### SYS-10 (minor, CB) trace/scanpath do not serialise identity-relevant second-stage state
- trace_writer.cpp write_object emits class/votes/inspections of the winner but not `merged_from`, `value`, per-label vote table, processor annotations (ms/pixels) or identity events (revive/merge/split). Scanpath writer emits annotations and stats but not events. Identity switches cannot be audited from outputs; a tracking-quality metric must be inferred from labels. Also NaN would print as bare `nan` (invalid JSON; `num()` unguarded) and escape_json handles only `\" \\ \n \t` (a class name with `\r` or control chars breaks JSON; ImageNet names do not).

### Nits
- IorBehavior::displace is declared private (behavior.h:147) but works via the base virtual; confusing.
- DnnClassify `std::stoi(parts[2])` uncaught invalid_argument; relative default model paths depend on cwd; processors are `const` but mutate (`mutable` net/cascade) so not thread-safe, blocks parallel per-object recognition.
- `ProcessorCadence` is not settable from YAML (CLI only), so a config does not fully define a run.
- `annotations_` capped at 100k then oldest half dropped silently (attention_system.cpp:556-560): H2 scoring from `--emit-scanpath` on long FullFrame runs would silently miss early frames; scanpath_ is unbounded.
- field_clusters: `cluster.size` is in saliency px while `min_cluster_size` for the field is in field px when the field is downscaled (neural_field_selection.cpp track).

## Design weaknesses
1. No identity layer on the ObjectFile: only mean BGR `appearance` (3 floats) and per-feature means. There is no embedding slot, no `Descriptor`/`Identity` struct, no evidence provenance (which processor, which frame, which ROI crop). Re-identification by 3-float colour (reidentify) is the only appearance model; a learned embedding (OSNet/DINO/CLIP crop embedding) cannot be attached without touching Cluster, ObjectFile, update_file, the cost function and the trace.
2. Recognition is synchronous and inline: `run_processors()` runs inside `process_second_stage()`, so a slow processor (VLM) blocks the frame loop; no result queue, no "request issued at frame t, answer arrives at t+k" semantics. The verdict binds to a label that may have changed meaning by then (label->object mapping can change across a merge/revive). Annotations carry only `object_label`, not an object "generation"/track-id version.
3. No cost/budget model: cadence is a 3-value enum; no per-frame compute budget, no value-of-information scheduler (uncertain, salient, task-relevant, stale objects first), no cost model per processor (pixels field is the only proxy and is wrong for fixed-input networks, SYS-5).
4. Behaviours consume only symbolic state (OK) but the "settled" notion is boolean and permanent; no uncertainty, no staleness (Identification never re-opens a settled object unless it cycles by Exploration order).
5. Correspondence rules are three overlapping code paths (Position greedy, Thesis, persistent) in one 800-line class with opt-in flags whose interactions are untested (motion_prediction + persistent + appearance + camera displace). Greedy nearest-first, not Hungarian; no split handling at all (one file -> two clusters: the second becomes a new file; no record of kinship); merge handled only in Rule::Thesis.
6. Coordinates: all object state is in saliency-map pixels; recognition crops from `pipeline_.get_frame().image` assume the saliency map equals the frame size (true today in --attend because the pipeline never downsizes; the live path handles scale separately by hand with its own copy of the ROI policy, live_demonstrator.cpp:63-72, duplicated from attention_system.cpp ROI code). Two copies of the ROI/margin policy will diverge.
7. Controls ride on config keys that the entry point silently ignores (SYS-1): the loader rejects unknown keys but not "known but inert in this mode" keys.

## How identity binds to object files (as implemented)
- Creation: each unmatched cluster gets `label = next_label_++` (object_file.cpp make_file), monotone, never reused within a run, reset to 1 on `reset()` (so labels collide across streams if outputs are concatenated).
- Correspondence (per frame, Position rule): all (file,cluster) pairs within 2x radius, cost = distance (of predicted centroid if motion_prediction) + weight*|appearance diff|, greedy cheapest-first. Unmatched file -> inactive. Unmatched cluster -> `nearest_inactive` (within radius, with extrapolation by frames gone) or, with persistent_identity, `reidentify` (colour veto 60, colour look-alike 25 wins anywhere, gate widening with speed x gap), else new label.
- Thesis rule: unique-in-radius pairs; two files claiming one cluster -> new file with `merged_from` (new label!), resolved after 4 frames by feature distance (winner must be < half the other); revival of inactive by feature distance < feature_gate. No split rule.
- Verdict attach: `run_processors` runs on the CURRENT focus file, same frame, ROI = bbox expanded by roi_margin. `record_annotation` -> `record_inspection(label)` and, if `class_label` non-empty, `add_label_vote(label, class, conf)`. Binding is by integer label through `find_active` (silently dropped if the label is not active, e.g. external callers/live).
- Aggregation: LabelMemory map label->(count, sum conf); majority by count; mean confidence of winner; no decay, no negatives, no cross-processor reconciliation (HOG "person" and DNN "n02..." vote into one map by string).
- On loss: file goes inactive with its votes intact; on revival votes continue (good). On a duplicate fold (merge_duplicates) or merge resolution the votes of the dropped/replaced file are lost (SYS-2). On an unresolved merge a new identity with no votes is created. On label switch (greedy mis-assignment) the votes follow the file, not the physical object: wrong-identity votes are mixed with no detection mechanism. On re-entry after the age limit (default Position rule, 30 frames) the object is a new label with zero knowledge.
- Docs vs code: docs describe "stable semantic identity ('person #3')" (object_file.h:34-39). In code the stability exists only for the single label while the tracker keeps it; there is no verification that the recognised content is still the same object (no re-verification when appearance changes, no conflict detection).
- Annotation->identity linkage for FullFrame: none (object_label -1).

## Tests: gaps and tests that cannot fail
Covered well: store correspondence (Position, Thesis incl. merge/revival), motion-prediction occlusion test (added), IOR-mc velocity (added), persistent-identity duplicates, camera compensation, label memory arithmetic, per-dwell cadence, Identification ordering.
Gaps:
- No test that a merge/duplicate-fold preserves LabelMemory (would fail today: SYS-2).
- No test that annotating a stale/inactive label is dropped vs queued; no test of vote decay/negatives (none implemented).
- No test that `selection:` (random/ior/nms) alters `--attend` output - this is exactly why SYS-1 passed unnoticed; the random_selection unit tests (tests/test_selection.cpp) only test the strategy in isolation, not that any pipeline consumer uses its peaks.
- No test of the persistent store's growth bound, nor of false revival by colour look-alike at long gaps.
- No end-to-end test of --attend with a processor producing votes through TraceWriter (identity fields in trace).
- DNN processor path is untested (requires model); `hog-person answers gracefully` (test_recognition.cpp:160) only asserts it does not crash on arbitrary ROIs (cannot fail on wrong results).
- test_processors.cpp LiveDemonstrator test checks `annotations().size() <= processors.size()`: an upper bound that an empty list also satisfies (can pass vacuously if no focus, though it REQUIREs focus != nullptr only inside the loop - if annotations is empty the loop body never runs).
- Coordinate-space tests: live scaling (process_max_side) maps boxes back to native but is not tested for roi correctness with a non-integer scale.

Not checked: runtime behaviour of anything above (no build/run); phase-correlation shift sign in compensate_camera; stereo path; the eval scripts beyond gated_recognition.py's command line; tests/test_recognition.cpp bodies in detail.
