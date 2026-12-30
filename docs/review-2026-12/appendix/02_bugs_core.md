# 02 - Bugs and design review: selection, fusion, pipeline core, config, I/O, CLI

Tree audited: branch review/2026-12-audit (= origin/module/bug-fixes, 2026-12-23). Read-only; no builds, no experiments run (everything below is by reading; confidence labels say what would prove each item).
Line numbers refer to the CURRENT tree.

Fixed since main (dropped): silently ignored YAML keys (now `reject_unknown_keys`), silently ignored CLI flags (`reject_argument`), `--batch/--sequence/--live/--stereo` ignoring `--config`, `enable_feature` overriding `enabled:false`, path joins of output dirs, crash on frame 0 of a motion-only profile (`integrate_features` empty case), `neural-field-3d` silently ignoring `kernel_k2/kernel_s2` (now rejected as unknown).

---------------------------------------------------------------------------
## Findings

### CORE-1 (major, CONFIRMED-BY-READING) Per-frame min-max renormalisation in fusion defeats every "absolute" threshold and scale claim
- src/fusion/fusion.cpp:55 `cv::normalize(integrated, integrated, 0.0f, 1.0f, cv::NORM_MINMAX);` and src/fusion/priority_map.cpp:156 / :225 / top_down_weights.cpp:100 renormalise again after each added term.
- Failure: a frame whose fused map is nearly flat (static scene with only a motion/onset feature, an object leaving, a blank frame with sensor noise) is stretched to the full [0,1] range, so peaks above `peaks.threshold` appear out of noise (flat exactly -> zeros, but anything > 1e-16 range is amplified). The scale of saliency also changes frame to frame whenever a single strong object enters/leaves, which changes every other object's value, its NF input level, its Kalman `thr = max(threshold, 0.3*gmax)` and its IOR strength relative to the input.
- Specific falsified claim: src/selection/normalization_selection.cpp:52-60 and its header ("a near-empty frame is rejected, not amplified"; "raw fused saliency"). The "raw" saliency it gates on is already min-max normalised, so that guard cannot reject a near-empty frame. The commit 647a748 ("faint sensor noise is no longer full salience") fixed this for the onset feature only; the root cause (fusion normalisation) is still there for any other feature.
- Contaminates: H1 (dynamic IOR on streams with quiet periods, hallucinated fixations on noise, values incomparable across frames), H4 (scanpath values), H5 (top-down term is added to a map whose scale was just reset, then renormalised again - "weight" w has no fixed meaning, only relative to the per-frame range), H2 (the recognition budget in attend mode is spent on noise peaks).
- Fix: fuse with a fixed, feature-defined scale (features already advertise [0,1]); normalise by a running/robust scale or by the sum of weights*confidence instead of the frame's min and max; keep min-max only as an explicit opt-in "thesis" mode. Add a test: weak flat-noise frame must give zero peaks.

### CORE-2 (major, LIKELY) RandomSelection RNG is not part of RunState and is not reseeded per stream/image
- src/selection/random_selection.cpp:9 `rng_(params.seed)`, header random_selection.h:63 `mutable std::mt19937 rng_`; no reset on `state.frame_index == 0` (compare KalmanMotSelection which resets its tracks there, kalman_mot_selection.cpp:55).
- Failure: in `--batch` (one pipeline, `reset_state()` between stills, main.cpp:520) image k gets the RNG stream left over by images 0..k-1, whose consumption depends on how many attempts each earlier frame needed (`max_attempts` loop, line 29-57). So image k's "random" fixations differ between a one-image run and the same image inside a batch, and between two arms that differ in image order or in failed frames. Two arms are not paired. The header promises determinism "advanced across frames" - true only for a whole-run replay.
- Contaminates: H2 and H6 floor/control arms (the floor is the baseline every claim has to clear; an unpaired baseline widens its variance and makes per-image comparisons unreproducible).
- Test that proves it: select on image A alone vs after image B on the same instance - results differ. Fix: seed from `(seed, frame_index, hash(source))` per call, or keep the generator in RunState and reseed in `RunState::reset()`.

### CORE-3 (major, CONFIRMED-BY-READING) `collect_image_paths` sorts lexicographically: unpadded frame names scramble temporal order
- src/pipeline/frame_source.cpp:174 `std::sort(image_paths.begin(), image_paths.end());`
- Failure: `frame_2.png, frame_10.png` -> order 1,10,11,...,2. Used for every directory stream (`--sequence`, `--attend`, `--live`, stereo pairs). For stereo, left and right lists are sorted independently (main.cpp:~230-240), so a naming difference misaligns pairs, and the only check is equal counts. All state (onset difference, field activity, IOR, Kalman, object files) runs on scrambled time without any error.
- Contaminates: H1, H4, H2 on any dataset not zero-padded (also affects the 3-digit/4-digit mix). The checked-in demo generator is probably padded, so existing results are probably safe; this is a trap for new datasets.
- Fix: natural-order sort (split digit runs), and verify left/right stems match.

### CORE-4 (major, CONFIRMED-BY-READING) `--stereo`/`--attend --right` silently ignore the right image when the stereo feature is not configured
- main.cpp:1050-1053 `if (!have_config) { add_feature_if_absent(config.pipeline, "stereo", 1.5f); }`; process_attend (main.cpp:~190-250) never adds/validates a stereo feature at all.
- Failure: `attention --stereo L R --config configs/modern.yaml` (no stereo feature) loads the pair, runs a purely monocular pipeline and writes a "stereo_output.png". `--attend dir --right dir2` without a stereo feature in the config reads and discards the right frames. No warning. (The Dec-23 "every mode reads its config" fix made this reachable: before, `--config` was ignored in these modes.)
- Contaminates: any depth-based claim (3D field, kalman depth gating, stereo ablations): an arm that is supposed to use depth may not. Fix: error when `stereo_right` is supplied and no applicable feature produces depth; or add the feature unless explicitly `enabled:false`.

### CORE-5 (major, CONFIRMED-BY-READING) New problem from the Dec-23 fix: unknown-key rejection is partial, and one path will now throw spuriously
1. src/selection/selection.cpp:250-258: `nms` and `ior` create strategies with NO `reject_unknown_keys`, so `selection: nms` + `selection_params: {anything}` is accepted. configs/thesis/attend_field*.yaml rely on exactly this (nms + neural-field params, consumed by AttentionSystem), so it cannot be tightened without moving the params.
2. src/system/attention_system.cpp:107-109 builds the second stage's "neural-field" with `p.selection_params_yaml` - the *pipeline selection's* params. With `cluster_source: field` and a pipeline `selection:` that is not nms/ior/neural-field (kalman-mot, normalization, random, neural-field-3d), the neural-field factory now receives foreign keys and throws "unknown key" (before the fix it silently ignored them). No shipped config does this, but the coupling (field params smuggled via the pipeline's selection_params) is the design cause. Needs its own `attention_system.field_params`.
3. Not validated at all: `attention_system` behaviour keys do not exist in YAML. `behavior`, `ior_params` (radius/decay), `processors`, `processor_cadence`, `roi_margin`, identification params are CLI-only (main.cpp AttendOptions) or hard-coded, so the H1/H2 experimental condition is not captured by the config file; a config re-run without the right CLI flags silently runs another condition.
4. Numeric values are never range-checked: `peaks.max_count: 0` (IOR returns none, NMS treats <=0 as unlimited - selection.cpp:141 vs :210), `ior_radius <= 0` (negative Mat size exception deep in the strategy), `top_down_weight > 0` without `top_down_map`/`target_color` (priority_map.h:`top_down_active()` -> silently inactive), `target_color` with weight 0 (inactive), `location_history_radius: 0` (priority_map.cpp:45 divides by 0 -> NaN splat), `selection` and `enable_ior` both set (selection wins silently), `priority.top_down_weights` keys that match no feature instance (top_down_weights.cpp:45 `find` miss -> `any=false` -> returns bottom-up unchanged, silently). NormalizationSelection clamps `exponent`/`sigma` silently in its constructor (normalization_selection.cpp:18-19).
- Contaminates: H5/H8 (a typo'd or non-matching weight key = silent "no effect" that reads as a negative result).

### CORE-6 (major, CONFIRMED-BY-READING) `learn_top_down_weights` only works for 0/255 masks although it documents "non-zero inside"
- src/fusion/top_down_weights.cpp:120-121 `cv::bitwise_not(target_mask, outside_mask);` then line 136 `cv::mean(data, outside_mask)`.
- Failure: mask with value 1 (typical output of a threshold/label comparison, or any caller that follows the header "non-zero inside") -> `~1 = 254`, `~0 = 255`: the outside mask is non-zero EVERYWHERE, i.e. "outside" = the whole frame including the target. Ratio inside/outside is pulled toward 1, weights shrink to neutral, no error. main.cpp and `salient_region_in_box` always produce 255, so the shipped CLI is fine; the Python study (`eval/top_down_weights.py`) or any C++ caller using 0/1 is not. Also `countNonZero(target_mask)` (line 110) would count correctly, hiding the error.
- Contaminates: H8 (closed "not supported"); if any experiment script built masks itself, the null result may be partly this. Fix: `outside_mask = (target_mask == 0)`.

### CORE-7 (major, CONFIRMED-BY-READING) JSON `feature_weights` is keyed by `spec.type`: duplicate keys / lossy for named instances; params not recorded
- src/io/result_writer.cpp:116 `out << "\"" << escape_json(spec.type) << "\": " << format_float(spec.weight);`
- With configs/split_channels.yaml (four `orientation` instances, two `color`) the emitted object has repeated keys `"orientation"`; most JSON parsers keep the last, so the recorded weights are wrong, and the instance names that appear in `features` of the trace never appear here. The "params" block also omits `selection_params`, the priority section (top_down_weight, target colour, M20 weights/factor, history weights), per-feature `params`, fusion name beyond the variant string, and the random seed. The result JSON therefore cannot reproduce or distinguish the H5/H8 arms; two different priority runs produce the same "params".
- Fix: key by instance name (`spec.name.empty()? spec.type : spec.name`), dump the whole effective PipelineConfig (or the YAML text) into the JSON.

### CORE-8 (minor-major, CONFIRMED-BY-READING) State leaks in batch when the callback throws; and process() prints to stdout
- main.cpp:520 `p.reset_state();` is the last statement of the success callback; `process_stream` (attention_pipeline.cpp:242-276) calls `on_error` for exceptions thrown by the callback too (the try spans `on_frame`). An exception after `process()` (disk full, unwritable output, `imwrite` failure inside `create_directories`) skips the reset and the next *independent still* inherits `previous_gray`, field activity, IOR map and `frame_index > 0` (so onset becomes applicable on a still!). Move the reset into `process_stream`'s per-frame hook or into a finally-style guard.
- `AttentionPipeline::process()` (attention_pipeline.cpp:165-182) unconditionally writes timing lines to stdout. Anything that ever pipes stdout (JSON to stdout, wrapper scripts parsing) will be corrupted; should go to a logger/stderr or be gated.

### CORE-9 (minor, CONFIRMED-BY-READING) `--sequence` always adds onset, `--attend` only without config - inconsistent
- main.cpp:77 `add_feature_if_absent(config, "onset", 1.0f);` unconditional in `--sequence` (it respects an explicit onset entry/enabled:false, but a config that deliberately has no onset - e.g. a stills profile - gets one with weight 1.0); main.cpp:191-193 `if (!opt.user_config)` for `--attend`. Same config, same stream, different feature set between modes. Also the add is by `spec.type`, so a named instance of type onset counts, fine. Contaminates H1 comparisons that mix --sequence and --attend outputs.

### CORE-10 (major, CONFIRMED-BY-READING for the math, LIKELY for impact) Kalman-MOT: gating/association ignore the filter's covariance; identity discarded; merged blobs
File src/selection/kalman_mot_selection.cpp.
- :144-157 gate is Euclidean `dist2 < max_assoc_dist^2` (+ weighted depth) around the predicted mean; `P` is never used for gating (no Mahalanobis/chi-square), so the 40 px gate is the same for a fresh track with sigma_v=sqrt(1000) and a settled track; docs/SELECTION_BACKENDS.md:61 and the header call it "gated data association" and cite SORT. Association is greedy in saliency order (:133), not Hungarian: two nearby objects swap IDs when the stronger detection takes the nearer track first.
- :69-73 detection = connected component of the thresholded map: touching objects merge into one blob with a centroid between them; the track then jumps (and `min_blob_size` 9 px area filter drops small objects at full resolution). Splits create births. No blob splitting.
- :219-221 emitted location is the *filtered* state, not the measured peak, and `Peak` carries only (point,value): the track id, velocity, depth and covariance are dropped, so AttentionSystem has to re-track what this backend already tracked (design weakness, see below).
- :15-25 dt = 1 frame hard-coded; correct only for constant frame rate and no skipped frames (corrupt frames skipped by `on_error` in process_stream are invisible to it; `VideoSource` camera frame drops likewise). :43 uses `(I-KH)P`, not the Joseph form (fine at these magnitudes).
- :54-59 state lives in `mutable` members of the strategy, reset when `state.frame_index == 0`. Two RunStates sharing one pipeline/strategy instance, or any caller that processes frame 0 twice, silently shares/clears tracks. Not thread-safe (`const select` mutates).
- :91 `have_depth` needs `depth_map.size() == saliency.size()`; stereo_feature.cpp:344 resizes to full size so it holds today. In stereo_feature.cpp:299-300 unmatched pixels keep depth 0 which `d.depth >= 0` (line 147/166) treats as a valid "far" depth: textureless objects get a depth penalty of up to `depth_assoc_weight`=60 px against a textured track (SUSPECT; prove with a stereo scene with a flat-coloured object).
- Contaminates: H1 (the object-IOR arm is the "dynamic IOR" claim; ID swaps and merged blobs make its refractory tags jump between objects).

### CORE-11 (minor-major, CONFIRMED-BY-READING) Test of the Kalman backend cannot distinguish a Kalman filter from raw centroids
- tests/test_kalman_mot.cpp:84-88 "follows a moving blob" accepts +-12 px on a blob whose radius is 12 and which moves 8 px/frame: the raw detection satisfies it with no filter at all. Nothing tests prediction (a coasting track through an occlusion moving at constant velocity), covariance growth, gating radius, ID persistence when two blobs cross, or births from a depth difference. The "coasts through occlusion" test (:116-134) proves only that a track *exists* (the IOR tag survives), not that it moved.

### CORE-12 (minor, CONFIRMED-BY-READING) Neural-field family: small things
- src/selection/neural_field_selection.cpp:264-265 and 3D :322-323 round the centroid to an int field pixel, then :277 maps back with `cluster.centroid.x / scale + 0.5f` (ignores the pixel-centre offset used correctly in `track()` :173): up to 1/scale/2 = 0.5*(img/128) px error (about 2-4 px on 640-1000 px images); a centroid of a non-convex cluster may lie outside it. Consequence for H4: fixation position noise of a few px - below human-data resolution, so harmless there; matters for the thesis world-model position-error experiment only via `track()`, which is correct.
- 3D :325 computes `mean_depth` per cluster and never uses it; `Peak` has no depth, so depth selection output is a 2D point (the "3D" backend cannot say at which depth it attended). :290 `lround(drow[x]*(Z-1))` on a bilinear/INTER_AREA-resized depth (:252) invents intermediate planes at depth edges, and a NaN would be UB (none produced today).
- 3D :266 border suppression is added to the *input* (only to the plane each pixel was lifted into, :292), the 2D field adds it to the update; with `input_mult != 1` they differ, and the other planes receive none.
- 3D :298-300 `NeuralField3D field(...)` rebuilt per frame (kernel recomputed); fine, but `set_activity` silently fails on a size/depth change (returns false, ignored) -> field restarts from rest with no log.
- NF `select()` (neural_field_selection.cpp:232-236) creates `inhibition_map` only together with `field_activity`; if `field_activity` exists with the right size but `inhibition_map` is empty (any other component writing `field_activity`, e.g. the 3D strategy writes `state.field_activity = collapsed` at 343 but also owns the map, fine today), `input - inhibition_map` would throw. Latent, SUSPECT.
- NMS (selection.cpp:58-62) downsamples by a hard-coded 640 (constants.h `PEAK_DETECTION_DOWNSAMPLE_THRESHOLD` unused) and thresholds the *averaged* map, so peaks narrower than ~2 px vanish; value reported at the mapped-back location (:118), not at the detected maximum. NMS uses `value > threshold` (cv::threshold BINARY), IOR/normalization/Kalman use `>= threshold` (:216, :84). Documented neither way.

### CORE-13 (minor, CONFIRMED-BY-READING) Normalization selection: scale and cost
- normalization_selection.cpp:35 `GaussianBlur(an, pool, Size(0,0), pool_size)` with sigma = 25 px at full image resolution (kernel ~151 px, per frame): scale-dependent despite the "scale-free" claim (a 2x larger image changes the competition), and the dominant cost; run it on a 1/4 downsample. :50 a second per-frame min-max makes `Peak.value` (max 1.0 for the winner always) meaningless across frames. :88 `peaks.emplace_back(max_loc, max_val)` - value is the normalised response, not saliency.
- Peaks reported in output (JSON "value") for this backend are therefore not comparable to nms/ior values.

### CORE-14 (minor, CONFIRMED-BY-READING) Debug-mode and registry details
- attention_pipeline.cpp:344 `debug_contexts_[features_[i].name]` is keyed before the instance rename at :395-400; two instances of one type overwrite each other's debug output (debug mode only).
- attention_pipeline.cpp:238-239 `previous_gray` is replaced from `frame_.image` even when `on_error` skipped a frame earlier: onset differences span the gap with no dt. Frame size changes mid-stream are not checked (onset/diff would throw or misalign).
- result_writer.cpp:184 and trace_writer.cpp:69 write features as fixed [0,1] 16-bit; features outside [0,1] (negative onset? depth outside) saturate silently. `num()` / `format_float` print `nan`/`inf` which is invalid JSON (trace_writer.cpp:46, result_writer.cpp:45); `escape_json` (three copies: result_writer, scanpath_writer, trace_writer) misses `\r` and other control characters; one shared helper would remove the copies.
- trace_writer: per-frame `avg_features` of an object file is a plain vector (trace_writer.cpp:115-122) while the feature set changes between frame 0 (no onset) and later frames (`feature_names_` is collected across frames, :172-180); if object files store `avg_features` positionally, index i means different features before/after frame 1 (LIKELY; check object_file.cpp where `avg_features` is filled).
- The trace has no timestamps/fps; time is frame index only, which is why dt problems (CORE-10) cannot be audited afterwards.

### CORE-15 (minor, CONFIRMED-BY-READING) Priority map semantics
- priority_map.cpp:156 `normalized(bottom_up + w * channel)` and :225: every term is added then min-max renormalised, so w is not "gain on a normalised map" (see CORE-1) and a target-absent frame still renormalises. `location_` accumulates unboundedly (up to 1/(1-decay) = 20 per splat at default 0.95) before :225 rescales; relative to the bottom-up map it can dominate after a few fixations - this positive feedback is the design (facilitation) but `location_history_weight` has no meaningful unit.
- :119 chroma-weighted Lab distance uses OpenCV 8-bit Lab (L in 0..255, a/b offset 128) for both the pixel and the target (consistent), so `target_color_sigma: 25` is in 8-bit units; documented as "Lab-distance" - fine but easy to misconfigure. Requires an 8U BGR `frame_bgr`.
- fusion/priority_map.h includes system/object_file.h: the fusion layer depends on the second-stage layer (layer inversion).
- Hypothesis H5 coupling: the COCO "centre bias" finding (docs/PRIORITY_MAP.md H5 control) fits this: nothing in the priority map separates a learned prior from a spatial prior, because the dense channel is added in the same renormalised space.

### CORE-16 (minor, SUSPECT) Gabor bank stores |single-phase response|
- src/core/frame.cpp:92-100 `cv::getGaborKernel(... psi = pi/2 ...)` and `bank[level][orient] = cv::abs(gabor_response)`: one phase, not quadrature energy, so orientation responses are phase dependent (an edge vs a bar of the same orientation differ). May be the faithful thesis behaviour; check the thesis before changing. Also recomputed on every frame for all >= 9 levels (see efficiency).

### CORE-17 (minor, CONFIRMED) Stereo depth folds disparity sign
- stereo_feature.cpp:300 `out[x] = std::abs(disparity) / disp_span;` Defaults search only min_d=-16..0 so abs is monotone; a configured two-sided range would map +d and -d to the same depth plane (and the 3D docs say "higher = nearer"). Unmatched pixels (best <= 1e-6) keep 0 = "far".

---------------------------------------------------------------------------
## Design weaknesses (slice-wide)

1. `SelectionStrategy::select(map, RunState&) -> vector<Peak(point,float)>` is too thin for the modern track. A peak carries no object id, extent/mask, depth, velocity, uncertainty or provenance. KalmanMot tracks objects and throws the track away; the NF computes clusters (`track()` returns ActivityCluster with mask/bbox/mean_input) but only through a separate non-interface method used by AttentionSystem; `RandomSelection`/normalization emit bare points. External object proposals (detector boxes, SAM masks) or per-object priority/budgets cannot be expressed. Proposal: a `Proposal{id?, mask/bbox, centroid, depth, priority, evidence[]}` list as the stage-1 output, with `select()` being one reader of it.
2. Strategy state is split three ways: RunState (field_activity, inhibition_map, field_volume, depth_map), `mutable` members (Kalman tracks, RNG), and AttentionSystem members. `RunState` is a bag of cv::Mat whose meaning depends on which strategy ran (`field_activity` is a 2D field, or a collapsed 3D volume, at field resolution, read by the trace writer). `reset()` cannot reset the mutable members; Kalman relies on `frame_index == 0` as a side-channel, Random does not (CORE-2).
3. Fusion is a single `weighted-sum` + min-max; no confidence-aware, no robust/fixed-scale fusion, and `FusionStrategy::fuse` returns only the map. The top-down mechanisms (M17 channel, M20 weights, feature-level `weight`) are applied in the pipeline by hand after fusion in a fixed order (attention_pipeline.cpp:446-456), each ending in its own min-max. Top-down weights learned per target (the modern goal) would need per-feature maps *and* per-target state; today the config holds one global weight vector, and the "target" is a config file.
4. Config: strict at section level now (good), but defaults are scattered across three places (PipelineConfig, each strategy's Params, the YAML reader), features' `params` are passed as dumped YAML text (`params_yaml`) and re-parsed per build; selection params smuggled across components (CORE-5.2); behaviour/IOR/processor choice is CLI-only; nothing records the *effective* config in outputs (CORE-7).
5. `main.cpp` (1241 lines) mixes argument parsing, mode logic (batch stats, attend, live, learn-weights incl. YAML emission and image loading), and visualisation. Each mode re-implements its own option loop (7 loops); `--learn-weights` is research logic that belongs in a library function with a test. No exit-code distinction between usage and runtime errors; `std::stof/stoi` failures surface as bare "stof".
6. Threading: one `std::thread` per feature per frame (attention_pipeline.cpp:355) plus OpenMP inside features: thread-creation per frame, oversubscription, and a std::thread count equal to feature count regardless of cores (split_channels.yaml = 9+ threads). A fixed pool or `parallel for` over features would be steadier.
7. The result/trace/scanpath writers each hand-roll JSON with three copies of `escape_json`; the interchange format is documented but not machine-validated against a schema in C++ (Python side does).
8. The 3D selection's depth input is a feature map published through `RunState::depth_map` by "last depth-producing feature wins" (attention_pipeline.cpp:411-418): hidden global channel.

## Efficiency ideas (measured nowhere; project rule says benchmark first)
- NF: DoG kernel is a difference of two Gaussians - separable; 41x41 `filter2D` per cycle (x10-50 cycles, x11 planes in 3D) -> two 1-D passes per Gaussian (about 10-20x fewer MACs). `make_border_suppression` (per-pixel loop) and kernel are recomputed per frame; cache by size. Per-cycle temporaries (`updated`, `lateral`, `sig`) allocate; reuse buffers. Warm-starting from the previous frame already shortens convergence on streams.
- 3D: most planes carry zero input and near-zero sigmoid; skip planes below an activity floor, or use fewer layers on coarser field (`depth_layers` 11 is the thesis value).
- Normalisation: blur at 1/4 resolution (CORE-13). NMS dilation + distanceTransform on the full mask each frame; fine.
- Gabor banks: recomputed per frame at all levels (frame.cpp:85-102) including levels no feature reads; restrict to the used level range; keep kernels cached across frames (kernels depend only on parameters).
- `process()` allocates `features_` clones, `depth_map.clone()`, previous_gray each frame; trivial.

---------------------------------------------------------------------------
## Config keys: parsed vs. used (table)

| Section / key | Parsed in | Default | Consumed? | Note |
|---|---|---|---|---|
| top-level keys | config_loader.cpp:19 | - | yes (rejects unknown) | `attention_system` kept raw |
| input.image | :25-29 | "" | yes | positional image overrides |
| pipeline.fusion | :159-163 | weighted-sum | yes | only one strategy exists |
| pipeline.selection | :165 | "" -> nms/ior via enable_ior | yes | wins over enable_ior silently |
| pipeline.selection_params | :170 | strategy defaults | yes | NOT validated for nms/ior; for field also reused by attention_system (CORE-5) |
| features.<name>.{type,enabled,weight,params} | :200 | enabled true, weight 1 | yes | `params` validated per feature factory (feature_registry.cpp), except `symmetry`? (not checked: registry line 209-250 does validate) |
| peaks.min_distance/threshold/max_count | :257-272 | 30 / 0.3 / 10 | yes (SelectionParams) | no range checks |
| peaks.enable_ior | :275 | false | yes (legacy) | |
| peaks.ior_radius/ior_strength | :280-288 | 50 / 0.8 | yes by ior, normalization, NF (strength as IOR map value) | NF/3D ignore `ior_radius` (use label mask) |
| priority.top_down_weight / top_down_map / target_color / target_color_sigma | :115-130 | 0 / "" / "" / 25 | yes | silently inactive if weight>0 without map/colour or vice versa |
| priority.object_value_weight, location_history_weight/decay/radius, object_value_per_selection, object_value_decay | :131-154 | 0,0,0.95,40,0.2,0.98 | yes in HistoryChannels / AttentionSystem (only in attend/live; ignored by --sequence/batch/single) | radius 0 -> NaN |
| priority.top_down_factor / top_down_weights | :94-104 | 0 / {} | yes (TopDownWeights) | names not validated against features |
| output.save_features/save_saliency/output_dir/display | :293-312 | true/true/results//false | save_features used (visualize individual); `save_saliency` parsed, search shows no consumer in main.cpp (SUSPECT: dead key); `display` used |
| attention_system.* | attention_system.cpp:27-110 | per Config | yes, only by --attend and --live | not by batch/sequence/single (correct, but silent) |
| NF selection_params | selection.cpp:274-296 | header defaults | all keys consumed | doc default `max_cycles: 50` matches header |
| 3D selection_params | selection.cpp:301-326 | 11 layers, field_max 96 | all consumed | no kernel_k2/s2 (rejected) |
| kalman-mot / normalization / random | selection.cpp:262, 328-352 | header defaults | all consumed | |
| NOT configurable via YAML | - | - | - | behavior, ior_params, processors, cadence, roi_margin, identification params, max frames (CLI-only; CORE-5.3); `NormalizationSelection` constants; Kalman gating shape |

(Re-verify `output.save_saliency` with `grep -n save_saliency src`: I did not run a search for its consumer, so treat as SUSPECT.)

## Tests: gaps and tests that cannot fail
- tests/test_kalman_mot.cpp: no assertion distinguishes the filter from raw centroids (CORE-11). No test for ID swap on crossing, Mahalanobis/covariance, dt, two-RunState sharing, reset at frame_index 0 after a run.
- tests/test_characterization.cpp: goldens only for the DEFAULT config (nms + five features) on two small images; thesis, modern, neural-field, priority and kalman profiles have no golden. Tolerances (mean 0.005, max 0.05) are loose: a 5% local change passes. In update mode the test never fails by construction (intended).
- tests/test_selection.cpp random tests: fixed seed makes "no peak on the spot" deterministic, not statistical; no test of per-image reproducibility inside a batch (CORE-2); no test that NF `select()` copes with `inhibition_map` missing.
- tests for `learn_top_down_weights` use 255 masks only (CORE-6); no test for keys in `top_down_weights` that match no feature (silent no-op).
- test_normalization: asserts blob localisation; no test for flat-noise frame -> no peaks (would fail after CORE-1 is real because fusion normalises; the selector test feeds it an unnormalised map directly, so it passes while the pipeline path is wrong).
- No test that the result JSON survives instance names (CORE-7) or contains valid JSON when a value is NaN.
- No CLI test for `--stereo --config` without stereo feature, or `--attend --right` without it (CORE-4). Unknown-flag rejection is tested per mode (good).
- No test on frame-order (CORE-3).

## Could not check
- No build/run: all items by reading. Items that need a run to prove: CORE-2 (select image A alone vs after B), CORE-1 (flat-noise frame through the real pipeline), CORE-10 depth gating of textureless objects.
- Not read: src/features/* internals (other reviewers), src/system/* except attention_system.cpp config part, object_file avg_features fill (CORE-14 item), eval/*.py experiment scripts that call `learn_top_down_weights` through Python bindings (if any).
- `output.save_saliency` consumer not searched.
