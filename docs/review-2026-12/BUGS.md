# Bugs and errors

Audit of the tree at `c44a261` (`origin/module/bug-fixes`, 2026-12-23), which is
17 commits ahead of `main` and already contains the December fixes. Everything
here is still present in that tree.

Each finding says how it was established:

- **run**: reproduced by running the code in this session; the command is given.
- **read**: established by reading the code; the failing scenario is described
  but was not executed.
- **likely / suspect**: reading suggests it; a named check would settle it.

Fifteen of the findings are fixed, each with a regression test, in the local
branch `fix/audit-2026-12` (`.worktrees/fix-audit-2026-12`); they
are marked **fixed** below and listed in
[the last section](#fixes-in-the-local-branch). IDs (SYS, CORE, FEAT, EVAL)
match the raw audit notes in [appendix/](appendix/).

## 1. Bugs that change what a published result means

These are ordered by how much they move a verdict in `docs/STATUS.md`.

### 1.1 The H2 "random-ROI" control never ran random ROIs (SYS-1, run)

`configs/control_random_roi.yaml` sets `selection: random`.
`docs/GATED_RECOGNITION.md` describes the arm as "ROIs at uniformly random
locations, saliency ignored". Under `--attend` this key has no effect. The
second stage builds its regions by segmenting the fused saliency map and never
reads the pipeline's peaks:

```cpp
// src/system/attention_system.cpp, process_second_stage()
const cv::Mat priority = history_.apply(pipeline_.get_saliency_map().map, ...);
clusters = cluster_source == Field ? field_clusters(priority) : segment(priority);
```

Proof by running (80 frames of `data/samples/video/vtest.avi`, `hog-person`):

| Config | Scanpath hash |
|---|---|
| `control_random_roi.yaml`, seed 0 | `45b5e9720af4` |
| same, seed 12345 | `45b5e9720af4` |
| same, `selection: nms` | `45b5e9720af4` |

All three scanpaths are identical. The "random floor" in the published table
(0.464 recovery at 0.155 of the pixels, against attention's 0.609 at 0.075) is
therefore bottom-up saliency from the default feature set compared with the tuned
stack of `configs/attend.yaml`. It says nothing about chance. The sentences
"attention beats random on both axes" and "random recovers three quarters of what
attention does" have no support. The same inertness applies to `selection: ior`
and the peak budget in `control_motion_roi.yaml`.

Why it passed unnoticed: the unit tests exercise `RandomSelection` in isolation,
and no test checks that any `--attend` consumer uses its peaks. The config loader
rejects unknown keys but not keys that are known and inert in the current mode.

In the fix branch `--attend` and `--live` now refuse `selection: random`
(**fixed** as a guard). The controls themselves were rebuilt inside the second
stage and rerun; see [EXPERIMENTS.md](EXPERIMENTS.md), section H2. With a true
chance floor (random windows of the same size on the same frames) the attention
arm is at 0.34 per-track recall against 0.32 on six MOT15 clips, and at 0.57
against 0.28 on the study's own clip. The old control was also not the same
feature stack: it has no `features:` block, so it ran the default features
against the tuned ones of `attend.yaml`.

### 1.2 Sensor noise becomes full salience: per-frame min-max normalisation (CORE-1, run)

`src/fusion/fusion.cpp:55` stretches the fused map to [0, 1] on every frame, and
`priority_map.cpp:156/225` and `top_down_weights.cpp:100` do it again after each
added term. A frame with nothing in it is stretched until its noise is the peak.

Proof by running. A 320×240 mid-grey frame with ±1 grey level of noise, and the
same frame with one saturated disk:

| Profile | Flat frame | Noise-only frame | Noise + one object |
|---|---|---|---|
| default | 0 fixations | **10 fixations, values 1.00, 0.95, 0.94, …** | 9 fixations (object 1.00, noise 0.38–0.46) |
| `configs/normalization.yaml` | 0 | **10 fixations, values 1.00, 0.96, …** | 10 |
| `configs/modern.yaml` | 0 | 3 fixations (0.61, 0.53, 0.46) | 2 |
| `configs/attend.yaml` | 0 | 3 fixations (1.00, 0.93, 0.92) | 2 |

Consequences:

- `peaks.threshold`, the Kalman threshold, IOR strength and the neural-field
  input level are all relative to a scale that resets each frame. One strong
  object entering or leaving changes every other object's value.
- `src/selection/normalization_selection.cpp` documents that "a near-empty frame
  is rejected, not amplified". It gates on a map that is already stretched, so
  the guard cannot work. The table shows it does not.
- A top-down weight `w` has no fixed meaning: it is added to a map whose scale
  was just reset, then the sum is rescaled.
- Under `--attend`, recognition budget is spent on noise blobs in quiet periods.
- Commit `647a748` ("faint sensor noise is no longer full salience") fixed this
  for the onset feature only. The cause is in fusion.

Where the stretch happens, measured on the noise-only frame (maximum and mean
of each feature map, written with `--emit-features`):

| Map | Default profile | Modern profile |
|---|---|---|
| `color` (Itti-Koch) | max 1.00, mean 0.39 | not used |
| `intensity` | max 1.00, mean 0.31 | not used |
| `orientation` | max 1.00, mean 0.40 | not used |
| `color-munsell` | not used | 0.00 |
| `symmetry` | 0.00 | 0.00 |
| `eccentricity` | max 0.48, mean 0.001 | max 0.43, mean 0.001 |
| fused saliency | max 1.00, mean 0.39 | **max 1.00**, mean 0.002 |

So there are two layers, and one stray response:

- **Inside the Itti-Koch features** (FEAT-2, FEAT-3): every centre-surround
  difference in `color` and `intensity`, the `orientation` map, and every split
  channel of M20, is min-max normalised per frame. A channel with nothing in it
  spans [0, 1] and is a third grey on average. That undermines learned channel
  weights (H8): a weight vector cannot separate "feature present" from "feature
  absent" when each channel is rescaled to full range. It is a plausible
  contributor to the H8 null, not shown to be the cause.
- **In fusion**, for every profile. The modern profile's own features are on
  absolute scales and correctly report nothing (`color-munsell` and `symmetry`
  are exactly zero). Fusion then stretches a single weak eccentricity response to
  1.00. For the modern track, a fusion that keeps the features' scale (a weighted
  mean with no rescaling) would be enough to make an empty frame empty.
- `eccentricity` returns a small blob of 0.43 to 0.48 on a frame with no
  structure, identically with and without the object. That looks like a
  segmentation artefact on noise and deserves a look of its own.

Not fixed in the fix branch: a fix changes every saliency value on the modern
track and needs a design decision (fixed feature scales, or a running robust
scale; min-max kept as an explicit thesis mode). Recommended as the first change
after this review, with a test "weak-noise frame gives zero peaks".
**A prototype of the fix exists** in a second branch, `fix/fixed-scale-fusion`
(`.worktrees/fix-fixed-scale-fusion`; write-up in its
`docs/FIXED_SCALE_FUSION.md`). It is opt-in and leaves every existing output
bit-identical.

- `pipeline.fusion: weighted-mean` computes Σ wᵢ·fᵢ / Σ wᵢ with no per-frame
  rescaling. When it is selected, the top-down weight step and the two priority
  terms drop their renormalisation as well: the top-down step becomes a convex
  mix, the priority terms a clamped sum, so each weight is in saliency units.
- Two profiles, `configs/modern_fixed_scale.yaml` and
  `configs/attend_fixed_scale.yaml`. The first needs a field gain
  (`input_mult: 2.0`), because the neural field reads the map as its input and
  an unstretched map is about half as strong; without it 13 of 150 MIT1003
  stills gave no fixation.
- The stray eccentricity response is explained: `equalize: true` stretches the
  three grey levels of the noise frame to full contrast, and about 445 small
  elongated noise segments survive. An opt-in `min_equalize_range` skips
  equalisation on a near-blank frame.

| Check | Min-max (today) | Fixed scale |
|---|---|---|
| Noise-only frame, modern profile (I reran this) | 3 fixations | **0** |
| Noise plus one object, modern profile (I reran this) | 2 | 2 |
| Generated video with 62 empty frames of 160, `--attend` with `hog-person` | 62 foci and 35 recogniser calls on the empty frames | **0 and 0**; the 98 frames with objects identical |
| `vtest.avi`, 150 frames, `--attend` with `hog-person` (my run) | 150 foci, 83 detections | the same focus on 150 of 150 frames, 83 detections |
| H1 standard regime, 10 development seeds | coverage 0.975; object against spatial staleness 1.97 / 3.06 | 0.975; 1.93 / 2.76 |
| 150 MIT1003 stills | NSS 0.873, 9.5 fixations per image | NSS 0.873 (rank correlation of the maps 0.99996), 9.0 per image |

So where things are present nothing measurable changes, and where nothing is
present the system now stays quiet. Not converted: the internal min-max of the
Itti-Koch features (so the default profile cannot use it), the `normalization`
and `kalman-mot` selections, and the relative `segment_fraction` threshold of
the second stage. The quiet-period result is from a generated video with a
clean background; it should be repeated on real footage with empty stretches
before the modern profiles switch. All 65 tests of that branch pass in my
rerun, among them 13 new cases; no golden and no thesis config is changed.

Reproduce: `eval/.venv/bin/python docs/review-2026-12/appendix/scripts/core1_noise_frames.py`.

### 1.3 H4: human scanpaths include the pre-trial centre fixation (EVAL-1, run)

`eval/datasets/mit1003.py` runs the fixation filter over the whole raw gaze
stream. MIT1003 trials start on a central fixation cross, and nothing drops it.
(The COCO-Search18 adapter does drop it.)

Measured on 60 random stimuli, 898 observer scanpaths, distance from the image
centre as a fraction of the half-diagonal:

| Fixation | Median distance | Within 0.10 |
|---|---|---|
| 1st | 0.037 | **97%** |
| 2nd | 0.167 | 25% |
| 3rd–8th | 0.24–0.30 | 11–12% |

So every human sequence starts at the centre, and the constant-centre baseline is
given one matching fixation for free. I rescored all 1003 stimuli with and without
that fixation. The driver reproduces the published table to three decimals
before the change, so the comparison is like for like.

| ScanMatch | With first fixation (published) | First fixation dropped |
|---|---|---|
| inter-observer | 0.759 | 0.747 |
| centre (constant path) | 0.754 | 0.755 |
| thesis-wta | 0.675 | 0.681 |
| random | 0.636 | 0.641 |
| inter-observer@k | 0.866 | 0.841 |
| centre@k | 0.850 | 0.823 |
| thesis-field@k | 0.749 | 0.740 |
| thesis-field@k − centre@k | −0.101 [−0.105, −0.098] | **−0.083 [−0.087, −0.079]** |
| inter-observer − centre | +0.005 [+0.003, +0.008] | **−0.008 [−0.010, −0.005]** |

The defect is real, and it accounts for about a fifth of the gap to the centre
baseline at matched length. It does not overturn the verdict "not above centre".
It makes a different problem plainer: with the artefact removed, a path that
never leaves the centre scores **above** human-to-human agreement on ScanMatch.
The instrument cannot carry H4's first clause in either direction. A
centre-bias-controlled measure is in [EXPERIMENTS.md](EXPERIMENTS.md), section H4.

Scripts: [appendix/scripts/check_first_fixation.py](appendix/scripts/check_first_fixation.py)
and [appendix/scripts/h4_drop_first.py](appendix/scripts/h4_drop_first.py).

### 1.4 H4 face follow-up: the face arm is graded by its own detector (EVAL-2, read)

`eval/face_coverage.py` takes its "faces" from the model's own face channel
(the level set of the Gaussian blobs the channel paints) and then scores the
arm with that channel against them. "+0.216, past the human rate" shows the
channel is wired in, not that the model looks at faces the way people do.
Human looks at faces the detector misses are invisible to the measure. There
is no random or centre floor, although faces are central. The human number uses
all fixations of a 3 s trial against 10 model fixations. Fix: independent face
boxes, plus a random and a centre baseline scored against the same boxes.

### 1.5 H6: the answer parser turns abstentions into "A" (EVAL-6, run; effect small)

`eval/vlm_backends.py:_parse_letter` upper-cases the reply and takes the first
isolated letter. "I cannot see **a** label, so I can't tell." parses as A. The
HR-Bench option shuffle (the September fix) makes this chance-neutral there.
`eval/datasets/vstar.py` does not shuffle, so the audit suspected that V\*Bench
might store "A" for most items, as HR-Bench did. It does not. In the public
question file the labels are A 71, B 70, C 27, D 23 (direct attributes
34/31/27/23; relative position A 37, B 39). The suspicion is refuted. What
remains is small: an abstention on a four-way item is credited 30% of the time
instead of 25%. The H6 pilot numbers are not materially affected.

Raw replies were not stored, so earlier runs cannot be re-audited. The parser is
**fixed** in the branch and `vlm_frontend.py` now stores the raw reply.

### 1.6 H7: unequal budgets, unpaired statistics, development seeds (EVAL-7, read)

- The uniform-frames budget is computed from the nominal K. The crop arms send
  at most K crops and stop early when nothing new is found, with no padding. The
  headline compares unequal token budgets.
- The confidence interval resamples questions (six per scene, clustered),
  unpaired per arm. No VLM study uses `paired_bootstrap`.
- `--seed0` defaults to 0, the development seeds; nothing guards a confirmatory
  run.
- `location_picks` never forgets, so the location-keyed baseline is weaker than
  any spatial memory one would build on purpose.
- Identity equals colour by construction (see [HYPOTHESES.md](HYPOTHESES.md)).

The missing baselines were built and run; see [EXPERIMENTS.md](EXPERIMENTS.md),
section H7. In short: on the published scenes a colour hash with no tracker does
as well as object files; object files win only when the objects share a colour.

### 1.7 H8: tuning leak, non-random samples, and an ambiguous confirmatory config (EVAL-8, read)

- `--tune --with-prior` builds the category prior from the whole training split
  and scores on training trials, so each scored trial's own target box is inside
  its prior. The choice of `t` is unaffected; any tune-phase "weights + prior
  versus prior" number is.
- `--example-seed` defaults to `None`: the learning examples are the first ten by
  file name, which is what commit "sample the learning examples" set out to end.
  The documented commands do not pass the flag.
- Validation trials are the first 150 of the sorted list, not a random sample,
  and not the same sample `coco_search.py` uses.
- The mismatched-weights control is one alphabetical rotation, a single draw
  from the null.
- **Open question for the author.** The documented confirmatory command is
  `eval/top_down_weights.py --confirm --factor <t> --with-prior --limit 150`, with
  no `--config`. Without it the script uses the binary's default profile (five
  fused channels), not `configs/split_channels.yaml`, which is the profile
  Results 2 and 3 argue from. Nothing in the outputs records which profile ran.
  If the confirmatory run used the default profile, the H8 verdict is about the
  five-channel set that Result 1 had already found null.
- `learn_top_down_weights` builds its outside mask with `bitwise_not`
  (CORE-6, read): for a 0/1 mask the "outside" is the whole frame, the
  inside/outside ratio collapses toward 1, and the weights go neutral without an
  error. The CLI always passes 0/255 masks, so shipped results are not affected.
  **Fixed** in the branch.

### 1.8 Smaller errors in how results are produced

| ID | What | Effect | How known |
|---|---|---|---|
| EVAL-4 (**fixed**) | The length-matched `@k` arms of `scanpath_vs_human.py` exist only on the `--resume --refresh-field` path | A clean H4 run produces no `@k` rows, which are the ones the verdict now rests on | read |
| EVAL-5 | `thesis-stoch-best` picks the best of ten samples by the test metric against the same observers | An oracle-selected arm printed as a peer; can exceed the ceiling by construction | read |
| EVAL-11 | H2 "compute" counts detector pixels and milliseconds only | The attention pipeline is charged nothing; see HYPOTHESES.md | read; measured in EXPERIMENTS.md |
| EVAL-9 | The COCO human baseline bootstraps subject × trial as independent | Interval too narrow | read |
| EVAL-12 | `--resume` keys rows by id with no config or binary hash, in four scripts | A resumed run silently mixes versions | read |
| EVAL-3 (**fixed**) | `auc_judd` mishandles ties: a constant map scores 0.167, not 0.5; duplicate fixations shift the score | Biases any saliency table against maps with plateaus; no study verdict uses it today | run |
| CORE-7 (**fixed** for the keys) | The result JSON keys `feature_weights` by feature type | With named instances (`split_channels.yaml`: four `orientation`, two `color`) the JSON has duplicate keys and loses weights; selection parameters, priority section and seed are not recorded | read |
| CORE-2 (**fixed**) | `RandomSelection` keeps its generator in a `mutable` member and does not reseed per image | In `--batch`, image k's "random" fixations depend on the images before it; two arms are not paired | read |

## 2. The identity core: object files and recognition

The project's central idea is that recognition results are bound to tracked
object files. This is the least robust part of the code.

| ID | What | Failure scenario | How known |
|---|---|---|---|
| SYS-2 (**fixed**) | Label votes are lost on every merge path. `absorb()` (`object_file.cpp:29-35`) merges selection history and value, not `labels`. `resolve_merges` (`:396-415`) replaces the merged file with the winning predecessor and discards votes cast during the four resolve frames. An unresolved merge creates a new file with no votes | Two people cross. Each had "person" with three votes. Afterwards the object is unknown again and the recogniser is spent on it again | read |
| SYS-3 | `LabelMemory` is a raw vote counter. `best_label` picks the highest count, so three votes at 0.05 beat two at 0.99. A negative result only increments `inspections`. `is_settled` never reopens | A false positive in the first dwell is never contradicted by twenty later negatives. After a track drifts onto another object, the old label stays | read |
| SYS-3 | `dnn-classify` votes ImageNet top-1 with no confidence floor | Every region gets a label; Identification settles on it after two votes | read |
| SYS-4 | With `persistent_identity` (the "video token cache" profile) inactive files are never freed; a colour look-alike within 25 units revives a file anywhere in the frame at any gap; `object_inhib_` is never pruned | Unbounded growth and O(inactive) work per unmatched cluster; silent identity switches for flat-coloured objects | read |
| SYS-5 | Pixel accounting for `dnn-classify` reports the ROI area, but the network always runs at 224×224 | Gating appears to save compute that a fixed-input network does not save. The published H2 numbers use HOG and are not affected; any extension to a DNN or VLM would be | read |
| SYS-5 | The full-frame baseline casts no votes (`object_label = -1`) | Label accuracy of gated versus full-frame cannot be compared on the same footing | read |
| SYS-6 | The live demonstrator runs processors on the focus every frame and ignores cadence | About three times the votes of `--attend` on the same scene; the demo is not the measured operating point | read |
| SYS-7 | Proto-objects copy the parent cluster's features and saliency | Two touching objects get identical feature vectors; the thesis correspondence cannot tell them apart. Also recomputes a full-frame colour distance per cluster | read |
| ARCH-5 (confirmed by a probe, not fixed) | `feature_distance` returns 0.0 when the two feature vectors differ in length (`object_file.cpp:164-168`). The applicable feature set changes between frame 0 (no onset) and frame 1 | The thesis rule's feature criterion is vacuous at frame 1 (vector lengths 3 and 4 observed) | run |

Design consequences are in [ARCHITECTURE.md](ARCHITECTURE.md): there is no
identity slot beyond a three-float mean colour, verdicts bind to a label by
integer with no version, and nothing detects that a recognised label no longer
describes the tracked object.

## 3. Pipeline, features and CLI

| ID | What | Failure scenario | How known |
|---|---|---|---|
| FEAT-1 (**fixed**) | `FaceFeature::detect` equalises a grayscale frame in place: `gray = image` is a shallow copy, then `equalizeHist(gray, gray)` | On single-channel input the shared frame buffer is rewritten while the other feature threads read it, and recognition later sees the equalised image. Colour input is safe | read |
| CORE-3 (**fixed**) | Directory streams are sorted lexicographically (`frame_source.cpp:174`) | `frame_2.png`, `frame_10.png` are read as 1, 10, 11, …, 2. Field activity, onset, IOR and object files run on scrambled time with no error. Stereo left and right lists are sorted independently | read |
| CORE-4 (**fixed**) | `--stereo --config` and `--attend --right` silently ignore the right image when the config has no stereo feature | A "depth" arm runs monocular. Reachable since the December change that made every mode read its config | read |
| CORE-5 | Unknown-key rejection is partial: `nms` and `ior` accept any `selection_params`; the second stage's field reuses the pipeline's `selection_params`, so `cluster_source: field` with a non-field `selection` now throws; behaviour, IOR parameters, processors and cadence exist only on the command line | A config file does not define an experiment. No value is range-checked (`location_history_radius: 0` divides by zero; weight keys that match no feature are a silent no-op) | read |
| CORE-8 | In `--batch`, `reset_state()` is the last statement of the success callback | An exception after `process()` skips it; the next still inherits the previous image's field activity and IOR | read |
| CORE-9 | `--sequence` always adds onset; `--attend` only when no config is given | Same config, same stream, different feature set in two modes | read |
| CORE-10 | Kalman-MOT gates by Euclidean distance and ignores the covariance; association is greedy; `dt` is fixed at one frame; the track id is discarded on output | Nearby objects swap ids. The backend is described as "gated data association" | read |
| FEAT-4 | The stereo Gabor's even kernel keeps its DC term (symmetry removes it) | A bright flat area yields non-zero "edge" energy | read |
| FEAT-6 (**fixed**) | `only_orientation` is not range-checked | A typo reaches `cv::normalize` on an empty matrix and asserts | read |
| FEAT-15 | The December eccentricity fix applies only when `compute_at_scale < 0`; the C++ struct default is 0 | Direct users and tests still get full resolution; struct and registry defaults disagree | read |
| CORE-14 | Object files store averaged features by position, but the feature list changes after frame 0 | Index i means different features before and after frame 1 in the trace | likely |
| — | `AttentionPipeline::process()` prints timing lines to stdout with `std::endl` every frame; timings are integer milliseconds | I/O in the hot loop; sub-millisecond stages report 0 | read |

Minor items (SYS-8 to SYS-10, CORE-11 to CORE-17, FEAT-5 to FEAT-14, EVAL-13 to
EVAL-17) are in the appendix notes.

## 4. Tests that cannot fail

The suite passes (65 of 65 C++ and CLI tests, 103 Python tests). Several tests
would pass with the feature broken:

- No test checks that `selection:` changes `--attend` output. That is how 1.1
  shipped.
- `test_kalman_mot.cpp` "follows a moving blob" accepts ±12 px on a blob of
  radius 12: the raw detection passes with no filter at all.
- `test_normalization` feeds the selector an unnormalised map directly, so the
  "near-empty frame is rejected" property passes in the test and fails in the
  pipeline (1.2).
- The AUC chance test uses a strictly increasing ramp and cannot see ties.
- `vlm_video.py --check` and `vlm_frontend.py --demo --check` validate the mock
  against the legibility rule the mock itself implements.
- The LiveDemonstrator test asserts `annotations().size() <= processors.size()`,
  which an empty list satisfies.
- Characterization goldens cover only the default profile on two small images.
  Nothing protects the modern-track interaction of processors, behaviour and
  label memory.
- No test for `LabelMemory` across a merge, for `_parse_letter` on abstentions,
  for the first-fixation handling of MIT1003, for the tune/confirm split of
  `top_down_weights.py`, or for frame order.

## 5. Environment

On this machine every binary aborted at launch after a fresh
`brew install opencv@4`: the bottle links `libprotobuf.37.0.0.dylib` and Homebrew
ships protobuf 37.1. This is a packaging mismatch, not a repository bug. It can be
worked around without touching system files:

```bash
mkdir -p ~/.local/dylib-shim
ln -s /opt/homebrew/opt/protobuf/lib/libprotobuf.37.1.0.dylib ~/.local/dylib-shim/libprotobuf.37.0.0.dylib
cmake -S . -B build -DOpenMP_ROOT=/opt/homebrew/opt/libomp \
  "-DCMAKE_EXE_LINKER_FLAGS=-Wl,-dyld_env,DYLD_FALLBACK_LIBRARY_PATH=$HOME/.local/dylib-shim"
```

(`brew reinstall opencv@4` once the bottle is rebuilt, or `brew install
--build-from-source opencv@4`, removes the need.) Without the workaround 42 of 65
tests fail at launch; with it all 65 pass. `CMakeLists.txt` hard-codes Homebrew
prefixes and fetches Catch2 from the network when it is absent.

## Fixes in the local branch

Branch `fix/audit-2026-12`, worktree `.worktrees/fix-audit-2026-12`.
Its own write-up is `docs/review-2026-12/FIXES.md` inside that worktree. Each fix
was written test first. I rebuilt the branch and reran everything: **69 of 69**
C++ and CLI tests pass (the 65 of the baseline plus four new CLI tests) and
**114** Python tests pass. No golden file and no thesis config was touched, and
the thesis scanpath goldens still pass.

| ID | Fix | Guarding test |
|---|---|---|
| SYS-2 | `LabelMemory::merge`; called when duplicates fold, when a resolved merge continues a predecessor, and for unresolved merges (the new file starts from both predecessors' votes) | four cases in `tests/test_system.cpp` |
| SYS-1 (guard) | `--attend` and `--live` refuse `selection: random` with a message, instead of ignoring it | CLI tests `random_selection_refused_attend`, `_live` |
| CORE-2 | `RandomSelection` reseeds at frame 0 of each stream | `tests/test_selection.cpp` |
| CORE-3 | Natural-order sort of directory frames; stereo pairs must carry matching frame numbers | `tests/test_stereo_onset.cpp` |
| CORE-4 (**fixed**) | `--stereo --config` and `--attend --right` fail when no stereo feature is enabled | two CLI tests |
| CORE-6 | `outside = (mask == 0)`; a 0/1 mask gave weight 3.56 where 4.0 is correct | `tests/test_top_down_weights.cpp` |
| CORE-7 | `feature_weights` keyed by instance name | `tests/test_config.cpp` |
| FEAT-1 | Face feature equalises into its own buffer (the test saw a pixel difference of 136 in the shared frame before) | `tests/test_face_feature.cpp` |
| FEAT-6 | Out-of-range `only_orientation` throws at construction | `tests/test_config.cpp` |
| EVAL-3 | AUC-Judd is a Mann-Whitney AUC with ties at 0.5 over distinct fixation pixels | five tests in `eval/tests/test_metrics.py` |
| EVAL-4 | Length-matched `@k` arms on clean runs too | `eval/tests/test_scanpath_vs_human_k.py` |
| EVAL-6 | The parser no longer upper-cases; accepts `answer: X`, `(X)`, or a leading capital label; raw replies stored by `vlm_frontend.py` | `eval/tests/test_vlm_backends.py` |
| SYS-4 (part) | Spent object-inhibition tags are erased | `tests/test_system.cpp` |
| CORE-5 (part) | `location_history_radius <= 0` rejected at config load | `tests/test_config.cpp` |
| — | Non-finite numbers are written as `null` by all three JSON writers | `tests/test_config.cpp` |

Points to decide when reviewing the branch:

- **Unresolved merges.** The new file gets a copy of both predecessors' votes and
  the predecessors keep theirs. If one is revived later, its evidence exists
  twice. The alternative is to move the votes. This becomes moot with a label
  posterior ([OPPORTUNITIES.md](OPPORTUNITIES.md), step 1).
- **The stricter parser** treats a bare lower-case letter (`b`) and "Best guess:
  D" as abstentions. With raw replies now stored, check the abstention rate on
  the first real run and widen the accepted forms if needed.
- **`--attend --right` without `--config`** now fails, because the default
  feature set has no stereo feature. It used to run monocular without saying so.

Confirmed and deliberately not fixed:

- **ARCH-5.** A probe on `motion_seq` with `configs/thesis/attend.yaml` showed
  feature vectors of length 3 at frame 0 and 4 at frame 1, so the thesis rule's
  feature criterion is vacuous for frame 1. A correct fix needs name-keyed
  features and changes frame-1 correspondence in the frozen profile. It is
  yours to decide.
- **CORE-1** (per-frame normalisation). Needs a design decision; see 1.2.
- **SYS-3** (label memory as a counter), **SYS-5 to SYS-7**, the rest of
  **CORE-5**, **CORE-8 to CORE-10**, and the study-script issues in 1.4, 1.6 and
  1.7 are untouched.
- `docs/GATED_RECOGNITION.md` still describes the old random arm as a random
  control. Not edited; see [EXPERIMENTS.md](EXPERIMENTS.md) for the replacement
  numbers.
