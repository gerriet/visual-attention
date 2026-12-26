# Audit fixes, 2026-12

Branch `fix/audit-2026-12`. Each finding was
treated as a hypothesis: a test was written first, shown to fail on the old
code, then the fix was applied. Full suite after all changes: 69/69 ctest pass
(65 at baseline plus 4 new CLI tests), including the characterization goldens
and the thesis scanpath goldens. No golden was regenerated or touched
(`git status` shows nothing under `tests/golden/`).

## Table

| ID | What was wrong | Files changed | Guarding test | Visible behaviour change | Frozen thesis profile |
|---|---|---|---|---|---|
| SYS-2 | Label votes and inspections were dropped when files merged (duplicate fold, resolved merge, unresolved merge) | `object_file.h/.cpp` | `test_system.cpp`: "label memory: merge...", "duplicate folds keep...", "a resolved merge keeps...", "an unresolved merge starts from..." | Votes survive identity merges; Identification settles earlier after a crossing | None: thesis goldens cast no votes |
| CORE-6 | `learn_top_down_weights` with a 0/1 mask treated the whole frame as background | `fusion/top_down_weights.cpp` | `test_top_down_weights.cpp`: "a 0/1 target mask gives the same weights..." (was 3.56 vs 4.0) | 0/1 masks now give the documented weights; 0/255 unchanged | None |
| FEAT-1 | Face feature equalised the shared frame image in place for 1-channel input | `features/face_feature.cpp` | `test_face_feature.cpp`: "extraction leaves a grayscale frame image untouched" (was max diff 136) | Grayscale frames are no longer corrupted | None (face is opt-in) |
| CORE-7 | Result JSON `feature_weights` keyed by type: duplicate keys with `split_channels.yaml` | `io/result_writer.cpp` | `test_config.cpp`: "result JSON names each feature weight by instance, once" | Keys are instance names; unnamed features keep their type name | None for the default and thesis profiles (no named instances) |
| CORE-2 | `RandomSelection` RNG never reseeded: an image drew different peaks alone and after another one in `--batch` | `selection/random_selection.cpp/.h` | `test_selection.cpp`: "random selection draws the same peaks for an image alone and after another one", plus "keeps drawing fresh peaks over the frames of one stream" | Random control is paired across batch order | None |
| SYS-1 guard | `--attend`/`--live` silently ignore `selection: random` | `main.cpp`, `configs/control_random_roi.yaml`, `tests/CMakeLists.txt` | ctest `random_selection_refused_attend`, `random_selection_refused_live` | Both modes now fail with a clear message for `selection: random` | None: `attend_field*.yaml` use `nms` and still run |
| CORE-3 | Directory frames sorted lexicographically (`frame_10` before `frame_2`); stereo pairs only count-checked | `pipeline/frame_source.cpp/.h` | `test_stereo_onset.cpp`: "directory frames are read in natural order...", "zero-padded names keep their order...", "stereo pairs must carry the same frame number" | Unpadded sequences keep time order; mismatched stereo pairs throw | None: shipped data is zero-padded, order unchanged |
| CORE-4 | `--stereo L R --config X` and `--attend --right` ignored the right image when no stereo feature was enabled | `main.cpp`, `tests/CMakeLists.txt` | ctest `stereo_needs_stereo_feature`, `attend_right_needs_stereo_feature` | Both now error with a message naming the fix | None |
| EVAL-3 | AUC-Judd scored a constant map 0.167 and let duplicate fixations shift the score | `eval/attention_eval/metrics.py` | `eval/tests/test_metrics.py`: five new tests (constant map == 0.5, hand-computed values, duplicates, non-square map, all-fixated) | AUC-Judd is now the Mann-Whitney AUC, ties 0.5; on tie-free maps it sits below the old sweep by up to 1/(2 n_fix) (about 0.005 at 100 fixations, 0.02 at 20) | n/a (Python only) |
| EVAL-6 | `_parse_letter` upper-cased the reply, so "I cannot see a label" became option A | `eval/vlm_backends.py`, `eval/vlm_frontend.py` | `eval/tests/test_vlm_backends.py`: "abstentions are not option A", "explicit forms" | Abstentions score as wrong, not as A; frontend rows carry the raw `reply` | n/a |
| ARCH-5 | Feature vector length differs between frame 0 and frame 1 | none | none (confirmed by a probe, see below) | none | Fix would change it; reported only |
| SYS-4 | Object-IOR tag map grew without bound | `system/behavior.cpp/.h` | `test_system.cpp`: "object-ior drops spent inhibition tags" (was 80, now below 40) | None visible (tags under 1e-3 were inert) | None (goldens pass) |
| CORE-5.4 | `location_history_radius: 0` divided by zero | `config/config_loader.cpp` | `test_config.cpp`: "priority.location_history_radius must be positive" | Config load error instead of NaN map | None |
| FEAT-6 | `only_orientation >= num_orientations` crashed deep in extraction | `features/orientation_feature.cpp` | `test_config.cpp`: "orientation only_orientation outside the channel count is rejected" | Error at construction with a clear message | None |
| NaN JSON | `nan`/`inf` written as invalid JSON by the three writers | new `io/json_number.h`; `result_writer.cpp`, `scanpath_writer.cpp`, `trace_writer.cpp` | `test_config.cpp`: "JSON writers never emit nan or inf" | Non-finite numbers are written as `null` | None |
| EVAL-4 | `@k` length-matched arms only existed on the `--refresh-field` path | `eval/scanpath_vs_human.py` | new `eval/tests/test_scanpath_vs_human_k.py` (four tests, one drives `run_mit1003` with a mocked dataset) | Clean runs now produce `@k` rows and `_field_fixations`; row key order differs | n/a |

## Per fix

**SYS-2.** `LabelMemory::merge` adds vote counts, confidence sums and
inspections. It is called in `absorb()` (both duplicate-fold paths), when
`resolve_merges` lets a predecessor continue (the votes cast on the merged file
during the resolve frames are added to the predecessor's; `value` takes the
max), and in the unresolved case, where the new file starts with the union of
both predecessors' votes. Caveat: in the unresolved case the predecessors keep
their own copies in `inactive_`, so if one is revived later its evidence is
counted twice overall. I chose that over deleting the predecessors' history.
Say if you would rather have it the other way.

**CORE-6.** `outside = (mask == 0)` instead of `bitwise_not`. `main.cpp` and
`salient_region_in_box` produce 255 masks, so the shipped CLI was not affected;
only callers with other non-zero values were. Any H8 result built with custom
0/1 masks should be re-checked.

**FEAT-1.** `equalizeHist` writes into a separate buffer. Test needs the Haar
cascade; it is skipped (as the other face tests are) when none is installed.

**CORE-7.** Name is `spec.name`, falling back to `spec.type`. The `params`
block still omits selection params, priority and per-feature params (the rest
of CORE-7), not addressed.

**CORE-2.** `rng_.seed(seed)` when `state.frame_index == 0`. Later frames of a
stream continue the sequence, as the header always said. Note for H2/H6: any
earlier random-arm numbers produced with `--batch` depended on image order.

**SYS-1 guard.** `require_selection_takes_effect` in `main.cpp` throws for
`effective_selection() == "random"` in `--attend` and `--live`. The comment in
`configs/control_random_roi.yaml` now states that the file does not implement the
control under those modes and is refused there. `docs/GATED_RECOGNITION.md`
(lines ~100-115) still describes the random arm as run through this config
under `--attend`; its numbers should be treated as not a random control until
the separate branch lands. I did not edit that document.

**CORE-3.** Natural-order comparator (digit runs by value, ties fall back to the
plain string compare). `StereoImageSource` now checks that left and right file
stems carry the same numbers (`left_001` / `right_1` pass; `001` / `002` fail).
That check lives in the constructor, so every user of the class gets it.

**CORE-4.** `require_stereo_feature` accepts only an enabled feature of type
`stereo`. `--attend --right` without `--config` also errors now, because the
default feature set has no stereo feature (previously it ran monocular).

**EVAL-3.** Fixations are reduced to distinct pixels; the score is the mean over
fixated pixels of P(above a non-fixated pixel) + 0.5 P(tie). Returns NaN if
every pixel is fixated.

**EVAL-6.** Accepted forms, in order: `answer: X` (any case, must end the
reply or be followed by punctuation), `(X)`, and a capital letter that opens the
reply as a label (`B`, `B.`, `B) ...`). Anything else is None. A bare "A" in
prose is no longer an answer. The old test `" answer: c."` still passes.
Backends keep `last_reply`; `vlm_frontend` stores it as `reply`. The
`vlm_video*.py` scripts call `answer()` too but were not changed to store it.
V*Bench non-shuffling (second half of EVAL-6) is not addressed.

**SYS-4.** Tags below 1e-3 are erased after the decay step (about 31 frames at
decay 0.8). `IorBehavior::object_tags()` was added for the test.

**CORE-5.4.** Rejected in the config loader. The splat itself is unchanged, so
a C++ caller that sets the radius to 0 directly still gets NaN.

**FEAT-6.** The constructor throws `std::invalid_argument` when
`only_orientation >= num_orientations` or `num_orientations < 1`. The
empty-`combined` case from too few pyramid levels (second half of FEAT-6) is
not addressed.

**NaN JSON.** `json_number()` returns `null` for non-finite values. All three
writers delegate to it. The Python readers were not checked for `null`
handling in every field.

**EVAL-4.** The `@k` block moved into `length_matched_arms()`, used by both
paths. Its random arm seeds from `seed + n` as before.

## Not reproduced / skipped

- **ARCH-5 (confirmed, not fixed).** The mismatch is real. A probe on
  `motion_seq` with `configs/thesis/attend.yaml` gave feature vectors of length
  3 at frame 0 (onset inapplicable) and 4 at frame 1. So at frame 1 every
  `feature_distance` returns 0, and the thesis correspondence's feature
  criterion is vacuous for that one frame; afterwards `update_file` resets
  `avg_features` to the new length. No check at store level can repair this:
  onset sits in the middle of the config order, so vectors are not aligned by
  prefix; a correct fix needs name-keyed features (or padding inapplicable
  slots) and would change frame-1 correspondence in the thesis profile, which
  is frozen. I did not apply it and did not write a test that would pin the
  buggy behaviour. Elsewhere the 0.0 return already means "no evidence"
  (`thesis_inactive` guards sizes itself), so the damage is limited to frame 1
  and to streams where an extractor goes inapplicable mid-stream.
- **SYS-3, SYS-5..10, CORE-1, CORE-5.1-5.3, CORE-8..10 and all others not on the
  work list**: untouched.
- No finding on the list failed to reproduce. Where a test could not be shown
  red without a code revert it was reverted and restored once (FEAT-1, EVAL-3,
  EVAL-4, EVAL-6, SYS-4, CORE-3 sort); for the CLI guards (SYS-1, CORE-4) the
  lead's runtime observation and the missing message on the old code stand in
  for a red run, and the stereo-pair stem check in CORE-3 was added together
  with its test, so its red state was not observed separately.

## Build and test

```bash
cd .worktrees/fix-audit-2026-12
cmake -S . -B build -DOpenMP_ROOT=/opt/homebrew/opt/libomp \
  "-DCMAKE_EXE_LINKER_FLAGS=-Wl,-dyld_env,DYLD_FALLBACK_LIBRARY_PATH=<repo>/.worktrees/dylib-shim"
cmake --build build -j 8
ctest --test-dir build -j 6                       # 69/69
./build/tests/characterization_tests "[labels]"   # one group of Catch2 tests
PYTHONPATH=eval eval/.venv/bin/python -m pytest eval/tests -q   # 114 pass, 2 skipped
```

The linker flag only works around the local Homebrew protobuf mismatch.
