# 06 — Architecture and design review (attention-controller direction)

Tree audited: branch `review/2026-12-audit` (c44a261, = origin/module/bug-fixes, 2026-12-23). M20 (learned top-down weights) is treated as built (H8 negative); M21 (object source) and M22 (scale-specific objectness) as planned. Read-only; nothing built or run. File:line refs are against this tree; a leading `~` means an approximate line from a range read. Builds on docs/CRITICAL_REVIEW_2026-09.md, not repeating it. Items the current tree already fixed are listed in section 11.

## 0. Orientation

```
Frame --> AttentionPipeline::process()  (features[1 thread each] -> fuse -> M20 weights -> M17 dense top-down -> peaks)
      --> AttentionSystem::process_second_stage()
            history_.apply (M17 value/location channels)
            segment() | field_clusters()          -> vector<Cluster>   (the only "object source")
            ObjectFileStore::update(clusters)     -> tracked ObjectFile (position/colour/feature-mean correspondence)
            Behavior::select_focus(store)         -> ONE focus per frame
            run_processors()                      -> synchronous Processor::process(file, roi) on the focus ROI
            record_annotation()                   -> LabelMemory vote (majority) + stats
```
(attention_system.cpp:396-418, 481-545.) The controller loop exists in embryo: priority map -> objects -> focus -> recognition -> label memory -> (Identification behaviour) -> next focus. Missing: cost model, scheduler, async execution, recognition-to-priority feedback beyond rank, an object source other than saliency blobs, identity beyond colour+position.

## 1. Seams and module depth

| Interface | Verdict | Evidence |
|---|---|---|
| `FeatureExtractor` (feature_extractor.h) | Deep enough; best seam. Leaks: `produces_depth()`, `gabor_requirement()` are pipeline-shaped special cases in the base class; `extract(frame, debug)` duplicates the entry point. Cannot express "expensive, run on a region only": the face detector runs `detectMultiScale` on the whole frame inside stage 1 (face_feature.cpp:67) — recognition smuggled in as a feature, the opposite of gating. |
| `FusionStrategy` (fusion_strategy.h:25-45) | Vestigial. One implementation; factory is an `if` chain (fusion.cpp:61-68). M20 and M17 did not plug in here; they are bolted after `fuse()` in `integrate_features()` (top_down_weights_->apply, then top_down_->apply). The real seam — "combine channel maps given a task" — is spread over WeightedSumFusion, TopDownWeights, TopDownChannel with an order defined by a comment. |
| `SelectionStrategy` (selection_strategy.h:40-52) | Medium. `select(...) const` mutates cross-frame state through `RunState&` (const hides a write). Factory is an `if` chain (selection.cpp:247-). The pipeline runs it every frame (attention_pipeline.cpp:159) even when AttentionSystem re-segments and ignores `saliency_.peaks`: wasted work, two notions of "fixation". |
| `Behavior` (behavior.h:27-50) | Reasonably deep (3 virtuals, symbolic input only). But takes `ObjectFileStore&` mutable and mutates as a side effect of choosing (`mark_selected`, behavior.cpp:60,78,160,252); returns a raw pointer valid "until the next update" (behavior.h:41-45); output is one object for this frame, which is too narrow for an allocation (object x processor x time). Cannot see processors, costs, budget. Factory is an `if` chain (behavior.cpp:268-300). |
| `Processor` (processor.h:64-78) | Narrow but wrongly shaped. `Annotation process(const ObjectFile&, const cv::Mat& roi) const` is synchronous; closed result (`class_label` + scalar confidence + boxes); no cost prior (`ms`/`pixels` are post-hoc, processor.h:57-58); no cancellation, embedding, mask or free-text output; one ROI as input (a VLM wants overview + crop + context). Spec `"name:config-string"` is stringly typed. |
| `ObjectFileStore` (object_file.h:100-) | Wide and growing: tracker (Rule::Position/Thesis + 3 opt-ins), cache, and the mutation API for semantics (`record_inspection`, `add_label_vote`, `add_value`, `decay_values`, object_file.h:209-221). Every new per-object datum adds store methods. Config has 17 knobs; `Rule::Thesis` ignores three. |
| `RunState` (run_state.h) | Plain struct, owns only pipeline state (see section 4). |
| `FrameSource` (frame_source.h:20-33) | Deep and good: `bool next(Frame&)` hides stills, lists, stereo, video, camera, limiting. Limits: pull-only/blocking, no capture time, no drop-to-latest. |
| Config schema | Now validated at every level (`reject_unknown_keys`, yaml_reader.h:27; per-feature params in feature_registry.cpp:101-348; `attention_system` attention_system.cpp:27,58). Remaining: behaviour, processors, cadence, roi_margin, IOR params are CLI-only for `--attend` (main.cpp:151-160, 201-213, 821-843), not in YAML. |
| Interchange format | Fine as an evaluation contract. Wrong as a controller contract: a post-hoc dump. The scanpath `objects` array omits bbox, features, trajectory, label posterior (scanpath_writer.cpp); crops, embeddings, per-call cost, budget are not representable; no request/response direction. |

Where adding a variant touches other modules:
- New feature: one registry lambda (+ known-keys list), CMake. Clean.
- New fusion/selection/behaviour: edit the `if`-chain factory and its error text. ADR-0002 says registry; only features and processors are real registries.
- New second-stage knob: Config struct + known-keys list + `read_param` + doc + (for experiments) a Python script that appends YAML text: four places.
- New object source: no seam (2b).
- New per-object datum: ObjectFile, `make_file`/`update_file`, two store methods, ScanpathWriter, TraceWriter, Python reader.

## 2. Where the architecture blocks the goals

### (a) Learned / per-target top-down weights (channels and space)
Built: `PipelineConfig::top_down_weights` (`TopDownWeightConfig{weights,factor}`), applied after fusion on the individual feature maps; `learn_top_down_weights`, `combine_top_down_weights`, `salient_region_in_box` (top_down_weights.h); offline `--learn-weights` writes a YAML snippet (main.cpp ~960-1010). Spatial prior: `top_down_map_path`, `target_color`.
Blocks:
1. The vector is pipeline-global and config-time: `build_components()` constructs `TopDownWeights` once; `set_config` rebuilds every extractor and re-parses YAML. A controller needs per-target/per-object priors switched per frame, several targets at once, and a generic "interest" prior for unlabeled objects.
2. Learning is a separate process that re-runs the pipeline per example image. There is no `learn(ObjectFile)` although `ObjectFile::features/avg_features` already hold per-object feature means. Learning from an attended, recognised object (positive example from a detector/VLM) is therefore a manual batch, not a loop step.
3. The spatial prior is a file path read once in the `TopDownChannel` constructor (`file_map_`, priority_map.h). It cannot change per frame without rebuilding the pipeline. The file slot is the right shape; it needs a live in-memory form.
4. Feature identity is positional in `Cluster::features`/`ObjectFile::features` (order of `pipeline_.get_features()`, `feature_means`), but weights are keyed by name; and `features_` holds only applicable features, so its length can change between frame 0 (onset inapplicable) and frame 1. `feature_distance` then returns 0.0 for a size mismatch (object_file.cpp:164-168): the thesis correspondence's feature criterion silently vanishes. Needs name-keyed or masked signatures before they can serve as stable "feature composition".
Change: `TaskPrior{channel_weights, factor, spatial, embedding}` as a runtime input, `AttentionPipeline::process(ctx, const TaskPrior*)`, default = config values (bit-identical when absent).

### (b) External proposals/masks as the object source (M21)
`Cluster` (object_file.h:14-27) is the only proposal type: bbox, centroid, size, saliency, mean colour, feature means. Producers are `AttentionSystem::segment()`/`proto_objects()`/`field_clusters()` chosen by a 2-valued enum `ClusterSource`, all derived from the fused saliency map. `proto_objects` (attention_system.cpp ~165-230) is already a mini-segmenter living inside the system class. Masks are computed (`feature_means(region)`, `mean_colour(image, region)`) then thrown away.
Missing: an `ObjectProposal` (mask, objectness, source, embedding); saliency as a *score on proposals* instead of their generator (currently inverted); async/keyframe operation for slow sources with tracker propagation between keyframes (store.update is synchronous per frame); mask-IoU as the primary correspondence cost.
Change: `ObjectSource::propose(FrameContext, priority) -> vector<ObjectProposal>` with `SaliencyBlobSource` (existing `segment`), `FieldSource`, `ExternalMaskSource` (reads masks from a directory, the file seam). Code motion for the default path.

### (c) Embedding + identity + re-id after occlusion
Appearance is 3-float mean BGR, leaky-integrated 0.5/0.5 (`update_file`), plus the positional feature-mean vector. M19 re-id = colour L2 gates (`reid_colour_gate=25`, `veto=60`) and a speed-widened position gate. Inactive files never age out under M19 (unbounded list, each unmatched cluster scans it). Cost is open-coded in `update`, `update_thesis`, `reidentify`, `merge_duplicates`; no distance abstraction. Two same-coloured objects can merge (`merge_duplicates` uses box overlap + colour).
Change: `Signature{colour, named feature_means, embedding, conf}` and a pluggable `AffinityModel::cost(track, signature, proposal, dt)`; the three existing rules become three models (thesis rule untouched). Greedy nearest-first assignment is not globally optimal; Hungarian only as a modern-track option.

### (d) Processors with cost/latency; scheduler
`run_processors()` is called inline at the end of `process_second_stage()` (attention_system.cpp:418, 481-545): a processor call blocks the loop; processor set fixed at construction; all processors fire on each firing (no choice); firing is a fixed cadence (PerDwell/EveryFrame/FullFrame + `process_repeat_frames`), not value-driven; only the focus object (one per frame) is analysed. `record_annotation` -> `record_inspection`/`add_label_vote` use `find_active(label)` (object_file.cpp ~720-735): a result for a file that went inactive or merged is silently dropped — fine synchronously, wrong for async.
Duplication: the live demonstrator reimplements the ROI policy (live_demonstrator.cpp ~48-60, comment "Same ROI policy as the --attend recognition path") and owns its own `processors_` while AttentionSystem builds another from `config_.processors`.
Missing: `CostModel` per processor (measured `ms/pixels` already summed in `ProcessorStats`, only summed); `Request/Result` with id, object *version*, deadline; a `Scheduler` that plans by expected value under a budget; an executor + per-frame mailbox; store APIs that address results by label including inactive/merged files.

### (e) Recognition feeding back into priority
Exists: `Identification` (behavior.cpp:88-162; settled objects drop in rank), M17 `object_value` boost and `add_value` reward hook. All act on object rank in stage 2 only. Nothing reaches the dense map: `HistoryChannels::apply` projects value at object positions (priority_map.h); a known, uninteresting object keeps being re-segmented and re-selected by saliency until the behaviour ranks it down.
`LabelMemory` (object_file.h:30-55) is a vote count: no posterior, no cross-processor calibration, no notion of uncertainty beyond count/mean confidence, no task relevance. The expected-value computation a scheduler needs is spread over `Identification::is_settled`, `Exploration::higher_priority`, `object_value`.
Change: `ObjectFile::interest`, `uncertainty`, `staleness`; one value-of-information/cost score; an `object_gain` channel in `HistoryChannels` (multiplicative per-object region gain on the priority map before clustering).

### (f) Python models in the loop under ADR-0003
Python drives C++ through `subprocess.run(..., check=True, stdout=DEVNULL, stderr=DEVNULL)`, once per image/scene/tile (vlm_frontend.py `emit_fixations`; `tiled_fixations` = 1+N^2 cold starts; dynamic_ior.py `run_arm`). C++ never calls Python; Python reads the scanpath after the whole stream. So a Python VLM can act only offline on a finished scanpath (exactly how vlm_video.py works: `object_picks`/`location_picks` over a completed scanpath). It cannot close the loop; its answer cannot raise an object's priority.
ADR-0003 is right for evaluation (reproducible artifacts), wrong for the controller. Add a second, streaming boundary: a long-lived worker (stdio/unix socket, length-prefixed messages: object id, version, ROI bytes/shm, task -> structured result) behind the same C++ `Processor` interface (`RemoteProcessor`). Gives per-call cost/latency for free; cv::dnn is not a route for SAM/DINO/VLMs (opset, dynamic shapes, no GPU on macOS).

### (g) Real time
Every dynamic is per-frame: `leaky_alpha`, `ior_decay` (behavior.h, 0.8/frame), `object_value_decay`, `location_history_decay`, `max_inactive_age`, `dwell_frames`, `process_repeat_frames`, velocity in px/frame. The recent `ObjectFile::velocity()` fix (divides by elapsed frames, `trajectory_frames`) shows the pain. `Frame::timestamp` exists (frame.h:64) but is `system_clock::now()` at construction (frame.h:70,74), not capture time, and nothing in `src/` reads it. No drop policy; with async processors "frame N" becomes ambiguous.
Change: `FrameContext{index, t_s, dt_s}`; rate-based decays (`exp(-dt/tau)`) with the frame constants as the nominal-fps default so thesis dt==1 is bit-identical; `FrameSource` fills capture time.

### (h) Multi-scale / native ROI
`--attend` runs the whole saliency pipeline at native resolution (AttentionSystem::Config docs); the live demonstrator downscales (`process_max_side=480`) and rescales boxes by hand (live_demonstrator.cpp ~38-60): two conventions for one idea. Python invents a third (`downscale()` in vlm_video.py ~83-95, vlm_video_davis.py ~114-125, `emit_fixations`). Tiling exists only in Python (`tile_boxes`/`tiled_fixations`, vlm_frontend.py:131-168) by re-running the whole pipeline per tile and merging by rank, because saliency is normalised per run.
Change: `Frame{analysis, native, scale}`, a `Foveator` used by `run_processors`, live path and exported crop boxes; M22 pyramids/tiles inside C++ with shared normalisation.

## 3. Split-brain C++/Python

The modern-track product claim (token-budgeted VLM front-end; object files as a video token cache) exists only in Python study scripts, with C++ as a black-box fixation generator.

| Mechanism | Where | C++ counterpart |
|---|---|---|
| Crop selection | vlm_video.py `crop_view` (fixed side around x,y); vlm_frontend.py `fovea_views` (291-311); vlm_video_davis.py `box_crop_view` (uses object-file bbox) | none; three crop policies |
| Dedup (location overlap / label / radius) | `fovea_views`; vlm_video.py `object_picks`, `location_picks`; vlm_video_davis.py `first_per_label`, `new_locations` | none. The "object file cache" is `object_picks` = first fixation of each label in a finished scanpath: a post-hoc filter over a log. No staleness, re-send on change, eviction, embedding or store of what the VLM said. It is not the C++ ObjectFile; ObjectFile holds no VLM-relevant state. |
| Token/budget accounting | vlm_backends.py `estimate_visual_tokens`, `count_tokens`; `frames-uniform` budget solving (vlm_video.py `build_arms`) | C++ counts pixels/ms only |
| Question-conditioned top-down | vlm_frontend.py `relevance_map` + YAML text splice (`text + PRIORITY_YAML % ...`, `emit_fixations`); dynamic_ior.py `identity_config` (`sys.exit` if an `attention_system:` block already exists) | slot exists (`top_down_map`), reached via a file plus text-concatenated YAML |
| Tiling / multi-scale merge | vlm_frontend.py `tiled_fixations` | none |
| GT attribution, identity stats | dynamic_ior.py `attended_object`, `score`; vlm_video*.py `identity_stats` | none (legitimately evaluation) |
| Recognition by VLM | vlm_backends.py | none; no VLM result ever reaches an object file or behaviour |
| M20 orchestration | eval/top_down_weights.py (`blind_weights`, `mismatched_weights`, `score_arms`) | rule in C++ via `--learn-weights` (good); orchestration Python |

Consequence: "object-ior beats space-ior at matched tokens" is a property of (C++ tracker) + (Python dedup/budget rules) + (mock/real VLM). The C++ system alone cannot reproduce or deploy it, and policy tweaks (crop side, dedup radius) change results without touching the "system". In vlm_video.py the two crop arms also dedup by different rules (location radius `crop_side/2` vs label), so the arms differ in more than the hypothesis variable.
File boundary: keep for evaluation and replication; not for the controller. Controller policy must live in one place (C++ core, or one Python module owning the loop), with a streaming protocol for in-loop models. The owner must decide which language is the centre of gravity (thesis-faithful C++ stage 2 vs modern controller, possibly Python over a C++ perception service). Today the controller is in neither.

## 4. State and determinism

RunState is not the single owner:
- RunState: frame_index, field_activity, field_volume, inhibition_map, previous_gray, depth_map.
- AttentionSystem privates: `object_store_`, `behavior_` (own dwell/IOR tables), `history_` (location map), `previous_gray_` (a second previous-frame gray for camera compensation), `field_`+`field_activity_` (a second neural field), `scanpath_`, `annotations_`, `processor_stats_`, `last_processed_label_`, `frames_since_processed_`, `frame_index_` (second frame counter).
- Two reset paths (`reset_stage2()`, `pipeline_.reset_state()`); `process_stream` calls one and relies on `pipeline_.process_stream` resetting the other; `process_frame()`+`reset()` is a second protocol.
- Globals: function-local-static registries are fine; `static bool registered = false;` in `register_builtin_features()` (feature_registry.cpp:89) and `register_builtin_processors()` (processor.cpp:458) are non-atomic (suspicion, untested: racy on concurrent first call; `std::call_once`). Registration is implicit and lazy (from `build_components`, `create_processor`, `ConfigLoader::load_features`).
- Determinism: one `std::thread` per feature per frame (attention_pipeline.cpp ~350) writing fixed slots (deterministic output); OpenMP in features (reduction order across thread counts not verified; goldens are tolerance-based). `RandomSelection` is explicitly seeded. `Frame::timestamp` is nondeterministic data, unused.
- Library prints to stdout: `AttentionPipeline::process()` writes timing and progress lines unconditionally (attention_pipeline.cpp:165-182, "Features extracted", "Peaks detected"); timings are integer ms (`duration_cast<milliseconds>`).
For a controller: one `SystemState{pipeline, objects, behaviour, history, clock, queues}` with one reset and one snapshot (what TraceWriter wants anyway).

## 5. Config

Strengths now: unknown keys rejected at all YAML levels; unknown CLI options rejected per mode (`reject_argument`, main.cpp:44-47; ctest `unknown_flag_rejected`); named feature instances.
Remaining:
1. Experiment not fully in the file: behaviour/processors/cadence/roi_margin/IOR/tracking aids are CLI-only (main.cpp:151-213); Python encodes them in argv lists (dynamic_ior.py `run_arm`). A `configs/attend*.yaml` is half an experiment.
2. Defaults scattered: C++ struct initialisers (AttentionSystem::Config, ObjectFileStore::Config, PriorityConfig, `PipelineConfig()` default feature list), `create_default()`, main.cpp mode-specific injection (`add_feature_if_absent(onset)` only when no config file was given, main.cpp ~190), Python argparse defaults. No printed effective configuration.
3. Drift: roughly 25 YAMLs (configs/, ablation/, thesis/, plus root `config.yaml`, `test_ior.yaml`) with large overlapping blocks; recent additions (h4_face.yaml 74 lines, split_channels.yaml 60) are copies; no include/extends mechanism, so shared parameters are edited by hand in N files.
4. Provenance is absent. ADR-0003 promises "a config hash" in the result JSON; grep for hash/sha/seed in src/ and eval/ finds only the RandomSelection seed. `ResultWriter` echoes a `params` subset and `variant` (result_writer.cpp ~101); `ScanpathWriter` writes only `generator.behavior` (scanpath_writer.cpp ~58). No git SHA/dirty flag, build or OpenCV version, argv, effective config dump/hash, input manifest, thread count, seeds. Python study JSONs do not identify the C++ run behind each number. For a hypothesis-test project this is the largest reproducibility gap.
5. Config structs carry YAML text (`params_yaml`, `selection_params_yaml`, `attention_system_yaml`) re-parsed on every `build_components`; the typed config is not the whole config and cannot be diffed or hashed structurally.

## 6. Testability and experiment infrastructure

- Fast second-stage unit tests are easy and exist: hand-built `Cluster`s (`cluster_at`, test_system.cpp:20-30), `Identification` (test_recognition.cpp:90-127), LabelMemory, processors on synthetic ROIs. Cluster -> store -> behaviour is the healthiest seam. Weakness: a behaviour test needs a populated store and its mutation protocol; a pure `choose(vector<ObjectFile>, Context) -> Decision` would be trivially testable and is the scheduler's natural unit.
- One monolithic test binary (`characterization_tests`, 16 files, tests/CMakeLists.txt); no per-module targets.
- Goldens protect stage 1 and the thesis profile (characterization maps, scanpath goldens incl. `thesis_attend`). Nothing protects modern-track interactions (processors + behaviour + feedback).
- No controller simulator. `tools/make_dynamic_scene.py` (tagged moving disks + gt.json) and the stereo scene are nearest. Scoring (dynamic_ior.py `score`) measures scanpath quality (latency, staleness, revisit waste), not task value per cost. There is no environment with hidden classes, processors with cost/accuracy-vs-resolution/latency, an enforced budget, and value-vs-spend metrics. `gated_recognition.py` counts pixels/ms for HOG on DAVIS with a synchronous, value-blind processor. `MockVLM.answer` is correct iff the oracle says the target is visible (vlm_backends.py ~115-150): it validates plumbing, not policy, and cannot expose crops that are visible but unreadable to a real model.
- Statistics infrastructure is good (study_common.py paired bootstrap, per-unit resampling).
- CLI: tests cover `--help` and unknown flags; Python tests cover metrics and arms (eval/tests/test_vlm_*.py).

## 7. Error handling, logging, CLI, build

- main.cpp is 1241 lines: every mode has its own hand-rolled argv loop in `main()`; single `catch` at main.cpp:1236. `process_attend` etc. are not reusable by a service or host.
- Logging: raw `std::cout` in library code; no levels or sink. Error messages are good (known keys listed), but Python discards child stderr, so they are lost in studies and only an exit code survives.
- Build: one static library `attention_core` with everything (features, fusion, selection, system, IO, visualizer with highgui, recognition needing objdetect/dnn); no minimal tracker+store library; hard-coded Homebrew prefixes (`/opt/homebrew/opt/opencv@4`); Catch2 fetched from the network if absent; no install/export targets.
- Dependencies: OpenCV 4 (heavy), yaml-cpp. cv::dnn limits model choice (see 2f).

## 8. Ranked design weaknesses

Format: ID | title | impact on modern track | evidence | proposed change | effort | risk to frozen replication track.

**ARCH-1 | Controller policy lives in Python study scripts; no C++ notion of crop/budget/cache.** Impact: highest; the headline result is not a property of the system and cannot be deployed or iterated as one. Evidence: vlm_video.py `object_picks`, `crop_view`, `build_arms`; vlm_frontend.py `fovea_views`, `tiled_fixations`; nothing comparable in include/attention/**. Change: `Budget`, `CropPolicy`, per-object "last sent to consumer" state, a `Controller` emitting a work order (object, processor, ROI) per frame; Python becomes a consumer of the work order. Effort L. Risk none (new module, off by default).

**ARCH-2 | Processors are synchronous, cost-blind, single-object-per-dwell; results addressable only to active files.** Impact: blocks real VLMs, multi-object budgets, any scheduler. Evidence: processor.h:77; attention_system.cpp:418,481-545; `find_active` in `record_inspection`/`add_label_vote`. Change: `Request/Result` with id + object version + deadline, executor (Inline/ThreadPool/Remote), mailbox drained once per frame, merge/inactive-aware addressing, `Processor::estimate`. Effort M-L. Risk none if Inline stays the default.

**ARCH-3 | No scheduler / value-of-information abstraction; ranking scattered.** Impact: "allocate compute by expected value" has no home. Evidence: behavior.cpp `higher_priority`, `Identification::is_settled/outranks`, M17 `add_value`; behaviours return one focus. Change: `Scheduler::plan(objects, processors, budget, ctx)`; behaviours become rank providers; `PerDwellScheduler` reproduces today's cadence. Effort M. Risk none.

**ARCH-4 | Object source hard-wired to saliency clusters; `Cluster` has no mask or embedding.** Impact: blocks M21/M22. Evidence: attention_system.h `ClusterSource {Saliency, Field}`; `segment()`/`proto_objects()`/`field_clusters()` are members; object_file.h:14-27. Change: `ObjectProposal` + `ObjectSource`, wrap existing code, keep masks, mask-IoU cost when present. Effort M. Risk low (code motion; goldens).

**ARCH-5 | ObjectFile is thesis-shaped: identity = position + mean colour + positional feature vector; semantics = vote counts.** Impact: blocks re-id, embeddings, uncertainty, cost accounting. Evidence: object_file.h:77-100; `reidentify`, `merge_duplicates`; `feature_distance` returns 0.0 on size mismatch (object_file.cpp:164-168), silently disabling the thesis feature criterion when the applicable-feature set changes between frames. Change: `Signature`, `LabelPosterior`, `RecognitionRecord`, `Cost`, `version`; name-keyed composition; explicit "unknown" instead of 0 distance. Effort M. Risk medium for the mismatch fix (could change Thesis-rule output at stream start; treat as a bug fix, verify with goldens).

**ARCH-6 | No streaming boundary for in-loop Python models; file interchange used for control.** Impact: blocks SAM/DINO/VLM in the loop; per-call cold start; errors swallowed. Evidence: vlm_frontend.py `emit_fixations`, `tiled_fixations`; dynamic_ior.py `run_arm`; ADR-0003. Change: `RemoteProcessor`/`RemoteObjectSource` over a persistent worker; keep files for results. Effort M. Risk none.

**ARCH-7 | Frame-indexed dynamics, no clock.** Impact: blocks real time, async, frame drops. Evidence: decays in behavior.h Params and priority_map.h; `ObjectFile::velocity()` patched for gaps; `Frame::timestamp` is construction time and unused (frame.h:64-74). Change: `FrameContext{index,t,dt}`, rate-based decays defaulting to frame constants, capture time from `FrameSource`. Effort M. Risk low (assert dt==1 equivalence with goldens).

**ARCH-8 | Split state ownership and two lifecycle protocols.** Impact: hard to snapshot/replay; duplicated fields (two prev-gray, two fields, two frame counters). Evidence: attention_system.h private members vs run_state.h; `reset_stage2()` + `reset_state()`. Change: one `SystemState` with one `reset()`/`snapshot()`. Effort M. Risk low-medium (field duplication needs care).

**ARCH-9 | No provenance; experiment spec split across YAML, CLI and Python.** Impact: weakens every hypothesis test; ADR-0003's config hash never implemented. Evidence: only RandomSelection has a seed; scanpath_writer.cpp ~58; main.cpp:151-213. Change: additive provenance block (git sha + dirty, build/OpenCV version, argv, effective config + sha256, input manifest, seeds) in all outputs; second-stage selections into YAML; `--print-config`. Effort S-M. Risk none (additive).

**ARCH-10 | Recognition does not influence the dense priority map, only object rank.** Impact: "known objects inhibited, uncertain boosted" limited to ranking among already-segmented blobs. Evidence: priority_map.h `HistoryChannels::apply`; `Identification::is_settled`. Change: `object_gain` channel from interest/uncertainty, applied before clustering; default weight 0. Effort S-M. Risk none.

**ARCH-11 | Two inconsistent uses of recognition: face detector as a stage-1 feature (full frame, every frame) vs gated processors.** Impact: the first defeats gating and muddies H4/H2 comparisons. Evidence: face_feature.cpp:67; processor.cpp. Change: document the feature as a control arm; route detector output through `Processor` + feedback (ARCH-10). Effort S (docs) to M. Risk none.

**ARCH-12 | Closed factories for fusion/selection/behaviour; fusion seam vestigial.** Impact: each variant edits factory + error text; priority composition is an implicit order. Evidence: fusion.cpp:61-68, selection.cpp:247-, behavior.cpp:268-300. Change: shared `Registry<T>`; priority composition as an ordered list of terms. Effort S-M. Risk none.

**ARCH-13 | Three ROI/native-resolution conventions with copied margin code.** Evidence: attention_system.cpp ~531-539 vs live_demonstrator.cpp ~48-60 vs vlm_video.py `downscale`. Change: `Frame{analysis,native,scale}` + `Foveator`. Effort S-M. Risk none.

**ARCH-14 | Library stdout noise, integer-ms timings, per-frame thread spawn, peaks computed though stage 2 re-segments.** Evidence: attention_pipeline.cpp:159,165-182, ~350. Change: logger sink, double-ms timings, thread pool, `skip_peaks` when the system owns selection. Effort S. Risk none if stdout text is not golden-tested (verify).

**ARCH-15 | Monolithic library, main.cpp and test binary.** Evidence: CMakeLists.txt `attention_core`; main.cpp 1241 lines. Change: split into stage1/stage2/recog/app libs, per-mode runners, per-module tests. Effort M. Risk none.

**ARCH-16 | Latent concurrency hazards: non-atomic lazy registration, raw-pointer behaviour returns, annotation log halving silently.** Evidence: feature_registry.cpp:89, processor.cpp:458, behavior.h:41-45, attention_system.cpp ~557-562. Change: `std::call_once`, return labels, ring buffer with a dropped count. Effort S. Risk none.

**ARCH-17 | Evaluation measures scanpath quality, not controller value; mock VLM validates plumbing only.** Evidence: dynamic_ior.py `score`; vlm_backends.py `MockVLM.answer`. Change: `eval/sim` with hidden classes, simulated processors (cost, accuracy vs resolution, latency), budgeted loop, metric = value vs ms/tokens; mock kept for CI. Effort M-L. Risk none.

## 9. Target architecture sketch (preserves the frozen thesis profile)

Principle: the thesis path remains exactly today's code path when no new option is set. Every addition is a module behind an interface whose default is absent or equivalent.

### 9.1 Data flow
```
FrameSource -> FrameContext{index, t_capture, dt, analysis, native, scale}
Stage 1: AttentionPipeline (unchanged; process(ctx, const TaskPrior*))
  priority = ordered terms { fusion, channel weights(TaskPrior), dense prior(TaskPrior), history/object_gain }
ObjectSource (SaliencyBlob | Field | ExternalMask | ...) -> vector<ObjectProposal>
ObjectFileStore (pluggable AffinityModel; ObjectFile v2)   <- ResultMailbox (async results by label+version)
Controller:  Behavior (rank provider; thesis path)  |  Scheduler (plans Requests under Budget; modern path)
Executor -> Processor (inline | thread pool | remote worker) -> Result -> mailbox -> store.apply
Outputs: scanpath/trace + provenance + requests.jsonl (cost, latency, tokens)
```

### 9.2 Interfaces
```cpp
struct FrameContext { int index; double t_s, dt_s; cv::Mat analysis, native; double scale;
                      cv::Rect to_native(const cv::Rect&) const; };

struct TaskPrior { std::string id; std::map<std::string,float> channel_weights; float factor = 0;
                   cv::Mat spatial; std::vector<float> embedding; };
class TaskModel { virtual std::vector<TaskPrior> priors(const SystemView&) = 0; }; // default: config values

struct ObjectProposal { cv::Mat1b mask; cv::Rect bbox; float objectness; std::string source;
                        std::vector<float> embedding; };
class ObjectSource { virtual std::vector<ObjectProposal> propose(const FrameContext&, const cv::Mat& priority) = 0;
                     virtual bool needs_keyframe() const { return false; } };

struct Signature { cv::Vec3f colour; std::map<std::string,float> feature_means;
                   std::vector<float> embedding; float embedding_conf = 0; };
struct LabelPosterior { std::map<std::string,float> p; float entropy() const; };   // LabelMemory becomes a view
struct RecognitionRecord { std::string processor; int request_id; double t_s; Result result;
                           double cost_ms, cost_tokens; int object_version; };
struct ObjectFile {  // existing fields stay
  cv::Rect bbox; cv::Mat1b mask; std::deque<TrackPoint> trajectory /*with t_s*/;
  TrackState state /*Tentative|Active|Occluded|Lost*/; int version;
  float saliency, avg_saliency; Signature signature, avg_signature;
  LabelPosterior labels; std::vector<RecognitionRecord> history;
  float interest, uncertainty;
  double last_attended_t, last_processed_t; int selection_count;
  Cost spent;  float value; };

struct Request { int id, object_label, object_version; std::string processor;
                 cv::Rect roi_native; float prio; double deadline_t_s; };
struct Result  { int request_id; Status status; std::string cls; float conf; std::vector<Detection> det;
                 std::vector<float> embedding; cv::Mat1b mask; std::string text; double ms, tokens; };
class Processor { virtual Cost estimate(const ObjectFile&, cv::Rect roi) const = 0;
                  virtual Result run(const Request&, const FrameContext&) = 0; };
class Executor  { virtual void submit(Request, Processor&) = 0; virtual std::vector<Result> drain() = 0; };

struct Budget { double ms_per_frame; double tokens_per_window; int max_in_flight; };
class Scheduler { virtual std::vector<Request> plan(const ObjectFileStore&, const std::vector<Processor*>&,
                                                    const Budget&, const FrameContext&) = 0; };
// value(o,p) = P(relevant|o) * expected_info_gain(o,p) * staleness(o) / estimate(o,p).ms
```
ObjectFile v2 carries: geometry and mask; track state and version; timestamped kinematics; named feature composition and its leaky average; appearance embedding with confidence; label posterior with per-processor evidence; recognition history (processor, request, time, cost, result); interest and uncertainty; last-attended and last-processed time; cumulative cost. `labels.best_label()` etc. stay as derived views so Identification, writers and the demonstrator keep working.

### 9.3 Sync vs async
`Executor::Inline` is today's behaviour. ThreadPool/RemoteWorker return later; the loop does `for (r : exec.drain()) store.apply(r)` at a fixed point. `apply` resolves by label, follows `merged_from`, reaches inactive files, and uses `object_version` to attach with reduced confidence or drop results for changed objects. The frame loop never waits on a processor; deadlines expire requests.

### 9.4 C++/Python boundary
Evaluation/replication: file interchange unchanged, plus provenance block and `requests.jsonl`. In-loop models: `RemoteProcessor`/`RemoteObjectSource` talk to a persistent Python worker (sam, dino, vlm, mock) over a unix socket (framed JSON + raw bytes). Policy (scheduler, budget, crops, dedup, cache) in C++; Python studies configure via YAML and read the request log. The mock VLM becomes a mock worker so CI exercises the full loop.

### 9.5 Reuse
`segment/proto_objects/field_clusters` -> sources; `ObjectFileStore::update*` -> default affinity models; `LabelMemory` -> posterior view; Exploration/Identification/IorBehavior -> rank providers; `ProcessorStats` -> `Cost`; `HistoryChannels` -> `object_gain`; `TopDownWeights` + `learn_top_down_weights` -> runtime `TaskPrior`; `Frame::timestamp` -> real capture time; `TraceWriter` -> snapshot format; mask-based `feature_means`/`mean_colour` -> signatures.

## 10. Migration path (each step mergeable alone; ctest + goldens stay green)

1. Provenance + effective-config dump (ARCH-9, S). Additive `provenance` block in result/scanpath/trace JSON, `--print-config`; Python studies copy it. Goldens ignore additive fields (INTERCHANGE_FORMAT.md rule).
2. Second-stage selections into YAML (ARCH-9/12, S). `attention_system: {behavior, processors, cadence, roi_margin, ior}`; CLI overrides; unknown keys still rejected; test that CLI-only and YAML-only runs give identical scanpaths; `thesis_attend` golden. Replace factory `if`-chains with one `Registry<T>`.
3. Shared ROI/native utility (ARCH-13, S). One `roi_for(object, margin, frame)` used by `run_processors` and the live demonstrator; export `roi_native` in scanpath JSON. Existing recognition/live tests guard it.
4. Name-keyed feature signature and explicit mismatch (ARCH-5, S-M). Treated as a bug fix; regenerate goldens only with a documented diff.
5. `FrameContext` with clock (ARCH-7, M). Rate-based decays with dt==1 equivalence test.
6. `ObjectProposal`/`ObjectSource` (ARCH-4, M). Wrap existing producers, keep masks; add `ExternalMaskSource` reading a mask directory (first M21 slice), testable with masks from `make_dynamic_scene.py`.
7. ObjectFile v2 fields, additive (ARCH-5, M). Writers emit new fields only when non-empty.
8. Result mailbox with merge/inactive-aware addressing; `Executor::Inline` default (ARCH-2, M). Tests for late and merged-target results.
9. `Processor::estimate`, measured cost per processor, `requests.jsonl` (ARCH-2/3, M). No decisions change yet.
10. Scheduler: `PerDwellScheduler` reproduces the current cadence (golden), then opt-in `ValueScheduler` with a Budget (ARCH-3, M).
11. `object_gain` priority feedback (ARCH-10, S-M), default off.
12. Controller simulator (ARCH-17, M-L), before any claim about the controller.
13. Remote worker boundary and async executor (ARCH-6, M); mock worker first.
14. Runtime `TaskPrior` and online VOCUS learning from a recognised object's signature (M).
15. Housekeeping in parallel (S each): logger sink and double-ms timings, `std::call_once`, `skip_peaks`, library split, per-mode runners.

## 11. Already fixed on this branch (not re-reported)
Unknown config keys and CLI options rejected (d613bb8); `--batch` honours `--config`; `--live` reads `attention_system:`; `--sequence` no longer switches onset on against the config; named feature instances; live demonstrator defaults to recognition on the focus only; velocity per elapsed frame also across occlusion.

## 12. Caveats
- Not built or run; behavioural claims come from reading code. The registration race and OpenMP reduction-order points are suspicions needing a test.
- The frame-0/1 `feature_distance` mismatch is inferred from `extract_features` (only applicable features are kept) and `feature_distance` (0.0 on size mismatch); practical effect depends on onset being configured and on `Rule::Thesis`. Verify with a one-frame trace before calling it a defect.
- The working tree switched from main to `review/2026-12-audit` mid-review; I re-read the changed files, but some `~` line numbers come from the earlier read of unchanged regions.
