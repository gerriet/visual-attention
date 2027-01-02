# Open findings: bugs and errors

The defects found by the December 2026 review that are still in the code. The
review read the tree at `c44a261`; this list was cut down on 2026-12-29 to
what `main` still contains.

What is no longer here:

- Fifteen findings were fixed, each with a regression test:
  [`docs/FIXES_2026-12.md`](../FIXES_2026-12.md).
- The proof that sensor noise becomes full salience, and the opt-in fusion
  that answers it: [`docs/FIXED_SCALE_FUSION.md`](../FIXED_SCALE_FUSION.md).
  Section 2 below lists what that fusion leaves open.
- The H2 "random" control that never ran random regions: `--attend` now refuses
  the key, the controls were redone
  ([`docs/H2_CONTROLS_REDONE.md`](../H2_CONTROLS_REDONE.md)), and
  [`docs/GATED_RECOGNITION.md`](../GATED_RECOGNITION.md) carries a correction.
- The cause behind it, keys that a mode accepts and ignores: since January
  2027 a mode refuses them ([`docs/FIXES_2026-12.md`](../FIXES_2026-12.md),
  under SYS-1). Section 3 has what that rule leaves out.
- Outputs that did not say what produced them (CORE-7) and a `--resume` that
  mixed versions (EVAL-12): every output carries its provenance, and a resumed
  study stops on a changed binary or profile
  ([`docs/INTERCHANGE_FORMAT.md`](../INTERCHANGE_FORMAT.md), "Provenance";
  [`eval/README.md`](../../eval/README.md)). Section 3 has what is left.
- Development seeds as the default of a confirmatory run (part of EVAL-7): a
  run with `--confirmatory` takes only seeds of a committed claim
  ([`eval/README.md`](../../eval/README.md), "Scene seeds").
- Most of the tests that could not fail: repaired
  ([`docs/FIXES_2026-12.md`](../FIXES_2026-12.md), "Since (2027-01)"). Section
  6 has what they still do not cover.

Each finding says how it was established: **run** (reproduced by running the
code), **read** (established by reading; the failing scenario was not
executed), or **likely** (reading suggests it). Twelve of the entries were
looked up again on `main` on 2026-12-29 and are marked ✓; the others stand as
the review left them. IDs (SYS, CORE, FEAT, EVAL, ARCH) match the raw notes in
[appendix/](appendix/).

## 1. Study scripts: what a published number rests on

The verdicts these touch are worded accordingly in
[`docs/STATUS.md`](../STATUS.md) since 2026-12-27. The scripts are unchanged.

### H4: the human scanpaths keep the pre-trial fixation (EVAL-1, run ✓)

`eval/datasets/mit1003.py` runs the fixation filter over the whole raw gaze
stream. MIT1003 trials start on a central fixation cross and nothing drops it
(the COCO-Search18 adapter does drop it). 97% of 898 sampled scanpaths begin at
the centre, so the constant-centre baseline gets one matching fixation for
free. Measured in [`docs/H4_CENTRE_BIAS.md`](../H4_CENTRE_BIAS.md): about a
fifth of the matched-length gap to the centre baseline, and the verdict stands.
Fix: drop the first fixation in the adapter and regenerate the H4 table.

### H4 face follow-up: the face arm is graded by its own detector (EVAL-2, read)

`eval/face_coverage.py` takes its "faces" from the model's own face channel
(the level set of the Gaussian blobs the channel paints) and then scores the
arm with that channel against them. "+0.216, past the human rate" shows the
channel is wired in, not that the model looks at faces the way people do.
Human looks at faces the detector misses are invisible to the measure. There
is no random or centre floor, although faces are central. The human number uses
all fixations of a 3 s trial against 10 model fixations. Fix: independent face
boxes, plus a random and a centre baseline scored against the same boxes.

### H7: unequal budgets and unpaired statistics (EVAL-7, read ✓)

- The uniform-frames budget is computed from the nominal K. The crop arms send
  at most K crops and stop early when nothing new is found, with no padding. The
  headline compares unequal token budgets.
- The confidence interval resamples questions (six per scene, clustered),
  unpaired per arm. No VLM study uses `paired_bootstrap`.
- `location_picks` never forgets, so the location-keyed baseline is weaker than
  any spatial memory one would build on purpose.

The baselines that were missing are in `eval/h7_baselines.py`, and their
result is in [`docs/H7_BASELINES.md`](../H7_BASELINES.md). `eval/vlm_video.py`
itself is as described.

### H8: tuning leak and non-random samples (EVAL-8, read ✓)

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

### Smaller ones

| ID | What | Effect | How known |
|---|---|---|---|
| EVAL-11 | The default modes of `eval/gated_recognition.py` (`--video`, `--davis`) count detector pixels and milliseconds only | There the attention pipeline is charged nothing. The `--controls` mode splits the time into detector and controller | read ✓ |
| EVAL-5 | `thesis-stoch-best` picks the best of ten samples by the test metric against the same observers | An oracle-selected arm printed as a peer; can exceed the ceiling by construction | read ✓ |
| EVAL-9 | The COCO human baseline bootstraps subject × trial as independent | Interval too narrow | read |
| EVAL-6 (rest) | `eval/datasets/vstar.py` does not shuffle the answer options (the HR-Bench adapter does); the `vlm_video*.py` scripts do not store the raw reply | A model's preference for the first option is not averaged out: always answering A scores 37% on V\*Bench (71 of 191 items). Earlier runs cannot be re-audited | read ✓ |
| — | `tools/make_dynamic_scene.py` draws all codes after all disks, so the code of a disk that another disk covers is written on the covering disk. The ground truth calls the covered disk visible and the legibility rule counts its code as delivered | "Delivered" and oracle figures of the tagged-scene studies count codes that are not on their disk: 4 of the oracle's 180 on seeds 0 to 29 at the default geometry. Which published seeds are affected was not checked. `vlm_video.py --check` fails on such a scene and names it | run |

## 2. Normalisation: what the opt-in fusion leaves open (CORE-1, FEAT-2, FEAT-3)

Fusion stretches the fused map to [0, 1] on every frame, so thresholds,
inhibition strength, the field's input level and top-down weights are relative
to a scale that resets each frame. `pipeline.fusion: weighted-mean` removes
that, and no shipped profile except the two `*_fixed_scale.yaml` files uses it.

- **Every modern profile still runs min-max.** `configs/attend.yaml` was left
  as it is after the check on real footage; `configs/modern.yaml` is undecided.
- **The Itti-Koch features normalise internally.** Every centre-surround
  difference in `color` and `intensity`, the `orientation` map, and every split
  channel of M20 is min-max normalised per frame. A channel with nothing in it
  spans [0, 1] and is a third grey on average, so the default profile cannot
  use a fixed scale, and a weight vector cannot separate "feature present" from
  "feature absent". That is a plausible contributor to the H8 null, not shown
  to be the cause.
- **Three places still read a relative scale:** the `normalization` selection
  (its guard "a near-empty frame is rejected, not amplified" sees a map that is
  already stretched; run: a noise-only frame gives ten fixations with
  `configs/normalization.yaml`, as with the default profile), the `kalman-mot`
  selection, and `segment_fraction` in the second stage.
- **On real footage the fixed scale does not bring quiet periods.** The second
  stage put a focus on every empty frame under both fusions, because an empty
  real scene is not blank. Stopping that needs a signal of change, not a
  saliency level.

Details and tables: `docs/FIXED_SCALE_FUSION.md`, sections "Left unconverted",
"Real footage with empty stretches" and "Recommendation".

## 3. Keys that are known and ignored: what the rule leaves out (SYS-1, rest)

A mode now refuses the keys no part of it reads (`docs/FIXES_2026-12.md`, under
SYS-1). The rule works at the level of the mode. Below it, a key can still be
set and ignored:

| What | Failure scenario | How known |
|---|---|---|
| A selection strategy does not read every `peaks` key, and the unread ones are accepted. `peaks.ior_strength` under `neural-field` on a single image is one, and the frozen `configs/thesis/thesis.yaml` sets it | The file suggests an inhibition strength that nothing applies. Refusing it would refuse a frozen profile in its own mode | run |
| `nms`, `ior` and `none` accept any `selection_params` | A parameter meant for another strategy is carried along without effect | read |
| `peaks.enable_ior` is ignored when `pipeline.selection` is set | Two keys say different things and the older one loses without a message | read |
| `output.save_saliency` is parsed and read by nothing | Setting it to `false` changes nothing | read |
| `--process-size` of the live demonstrator is not a profile key | The setting that decides the live frame cost is not in the resolved configuration, only in the recorded command line | read |
| The provenance names the input and does not hash it | Two runs on different files of one name are not told apart | read |
| The Python models' interchange files, the scripts in `eval/exploratory/`, `replication.py` and `tools/bench_*` write no provenance | Their outputs still do not say what produced them | read |
| Three studies reuse cached work without `--resume` (`h7_baselines.py`, `dynamic_ior_robustness.py`, `recognition_scheduler.py`). On a changed binary or profile they print a note and record it, and do not stop | A table can still mix two binaries, now with a record of it (`eval/README.md`) | read |
| The order of detections inside one `hog-person` annotation differs between two runs of one binary (3 of 40 annotations on `vtest.avi`) | A byte comparison of two scanpath files fails although the runs agree | run |

## 4. The identity core: object files and recognition

The project's central idea is that recognition results are bound to tracked
object files. This is the least robust part of the code.

| ID | What | Failure scenario | How known |
|---|---|---|---|
| SYS-3 | `LabelMemory` is a raw vote counter. `best_label` picks the highest count, so three votes at 0.05 beat two at 0.99. A negative result only increments `inspections`. `is_settled` never reopens | A false positive in the first dwell is never contradicted by twenty later negatives. After a track drifts onto another object, the old label stays | read ✓ |
| SYS-3 | `dnn-classify` votes ImageNet top-1 with no confidence floor | Every region gets a label; Identification settles on it after two votes | read |
| SYS-4 (rest) | With `persistent_identity` (the "video token cache" profile) inactive files are never freed, and a colour look-alike within 25 units revives a file anywhere in the frame at any gap | Unbounded growth and O(inactive) work per unmatched cluster; silent identity switches for flat-coloured objects | read |
| SYS-5 | Pixel accounting for `dnn-classify` reports the ROI area, but the network always runs at 224×224 | Gating appears to save compute that a fixed-input network does not save. The published H2 numbers use HOG and are not affected; any extension to a DNN or VLM would be | read |
| SYS-5 | The full-frame baseline casts no votes (`object_label = -1`) | Label accuracy of gated versus full-frame cannot be compared on the same footing | read |
| SYS-6 | The live demonstrator runs processors on the focus every frame and ignores cadence | About three times the votes of `--attend` on the same scene; the demo is not the measured operating point | read |
| SYS-7 | Proto-objects copy the parent cluster's features and saliency | Two touching objects get identical feature vectors; the thesis correspondence cannot tell them apart. Also recomputes a full-frame colour distance per cluster | read |
| ARCH-5 (rest) | `feature_distance` returns 0.0 when two feature vectors differ in length, and the applicable feature set changes between frame 0 and frame 1. `object_files.features_by_name` removes this and is off by default | With the key off, the thesis rule's feature criterion is vacuous at frame 1. Only profiles with `correspondence: thesis` reach it: the two frozen field profiles, which keep the old behaviour on purpose, and `configs/demo_stereo.yaml`, where the key is on | run |
| SYS-2 (rest) | After an unresolved merge the new file gets a copy of both predecessors' votes and the predecessors keep theirs | If one is revived later its evidence exists twice. Moot with a label posterior ([OPPORTUNITIES.md](OPPORTUNITIES.md), step 1) | read |
| — | `hog-person` confidences depend on the number of threads | The same binary gives other confidences with the default thread count than with two (1 of 16 annotations differed in one comparison); at one thread two binaries agreed. Two runs can only be compared at one thread. Cause not looked for | run |
| — | `AttentionSystem::apply_config_yaml` changes the configuration it is given while it reads, and leaves those changes when it then refuses a key | Nothing in the binaries (a refusal ends the run). A caller that catches the error and goes on holds a half-applied configuration; `tests/test_belief.cpp` works around it | read |

Design consequences are in [ARCHITECTURE.md](ARCHITECTURE.md): there is no
identity slot beyond a three-float mean colour, verdicts bind to a label by
integer with no version, and nothing detects that a recognised label no longer
describes the tracked object.

*Since (2027-01):* a label posterior is there as an opt-in
(`attention_system.belief.model: posterior`,
[`docs/IDENTITY_CORE.md`](../IDENTITY_CORE.md)): a result that finds nothing is
evidence, a belief fades, a tracking event reopens the file, and a result
carries the version of the file it was asked for. The rows above describe the
default, which is still the vote counter. Still open after the first
measurements: four changes of a file's object in ten come with no event, and
on real video a saliency segment's box jumps on a quarter to a third of the
file-frames.

## 5. Pipeline, features and CLI

| ID | What | Failure scenario | How known |
|---|---|---|---|
| CORE-5 (rest) | Values are hardly checked: no value other than `location_history_radius` is range-checked, and weight keys that match no feature are a silent no-op (the keys themselves: section 3) | A typing error in a feature name or a weight of the wrong sign runs without a message | read |
| CORE-8 | In `--batch`, `reset_state()` is the last statement of the success callback | An exception after `process()` skips it; the next still inherits the previous image's field activity and IOR | read ✓ |
| CORE-9 | `--sequence` always adds onset; `--attend` only when no config is given | Same config, same stream, different feature set in two modes | read ✓ |
| CORE-10 | Kalman-MOT gates by Euclidean distance and ignores the covariance; association is greedy; `dt` is fixed at one frame; the track id is discarded on output | Nearby objects swap ids. The backend is described as "gated data association" | read |
| CORE-14 | Object files store averaged features by position, but the feature list changes after frame 0 | Index i means different features before and after frame 1 in the trace, unless `object_files.features_by_name` is set | likely |
| FEAT-4 | The stereo Gabor's even kernel keeps its DC term (symmetry removes it) | A bright flat area yields non-zero "edge" energy | read |
| FEAT-6 (rest) | Too few pyramid levels leave the orientation feature's combined map empty | Reaches `cv::normalize` on an empty matrix and asserts | read |
| FEAT-15 | The December eccentricity fix applies only when `compute_at_scale < 0`; the C++ struct default is 0 | Direct users and tests still get full resolution; struct and registry defaults disagree | read ✓ |
| — | The onset map differs by one unit in the last place between two runs with more than one OpenCV thread | No fixation changes in any test, but a hash-based regression check must pin OpenCV to one thread (`docs/PERFORMANCE_2026-12.md`) | run |

Minor items (SYS-8 to SYS-10, CORE-11 to CORE-17, FEAT-5 to FEAT-14, EVAL-13 to
EVAL-17) are in the appendix notes.

## 6. What the repaired tests still do not cover

The tests this section listed were repaired in January 2027
([`docs/FIXES_2026-12.md`](../FIXES_2026-12.md), "Since (2027-01)"). Left:

- **The self-checks of the language-model studies are still partly circular.**
  That the budget-matched frames cannot deliver a code, and that the fovea arm
  beats the uniform one, is the legibility rule compared with itself: nothing
  in the repository can read. The pixel comparison takes its reference from
  the generator's own drawing and refuses resampled views, so it says that a
  code is in the image, not that it is legible.
- **The recognition loop is covered for one path:** one processor, dwell
  cadence, three objects that never merge. Not covered: label memory through
  merges and revivals inside the loop, the other cadences, the give-up rule
  (`max_inspections`), and proto-objects or persistent identity with
  processors. There is no check of the loop through `--attend`, because the
  built-in labelling processors are not stable enough across platforms to
  assert discrete facts.
- **Seen while writing the loop test, not pinned by it:** once every file is
  settled, `identification` switches focus on every frame, and the per-dwell
  cadence then fires a processor call on each switch.
- **Six expected failures mark open defects** (the table in
  `docs/FIXES_2026-12.md`): one in the normalization selection, one for
  EVAL-1, three for EVAL-8, one for the covered disk. Each fails when its
  defect is fixed.
- **Characterization goldens** still cover only the default profile on two
  small images.
