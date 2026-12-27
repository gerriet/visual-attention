# Fixed-scale fusion (`weighted-mean`) — exploratory

Status: opt-in prototype on branch `fix/fixed-scale-fusion`. The
default (`weighted-sum`) and every frozen replication profile are unchanged
(bit-identical, see "Verification"). All measurements below are exploratory:
small, one run each, not a study.

## The defect

`src/fusion/fusion.cpp` min-max normalises the fused map to [0, 1] on every
frame; `priority_map.cpp` (twice) and `top_down_weights.cpp` renormalise again
after each added term. A frame with nothing in it is stretched until its noise
is the peak. Consequently `peaks.threshold`, IOR strength, the neural-field
input level and every top-down weight are relative to a scale that resets every
frame, and under `--attend` recognition budget is spent on noise blobs.

Frames: 320x240 mid-grey, flat / +-1 grey level of noise / that plus one
saturated disk. Fixations, values in brackets (before = shipped profile,
after = `*_fixed_scale`):

| profile | flat | faint noise | noise + one object |
|---|---|---|---|
| default (single image) | 0 | **10** [1.00, 0.95, 0.94 ...] | 9 [1.00, 0.46 ...] |
| modern (single image) | 0 | **3** [0.61, 0.53, 0.46] | 2 [0.81, 0.27] |
| modern_fixed_scale (single image) | 0 | **0** | 2 [0.38, 0.13] |
| attend.yaml, `--attend` (stream of 1) | 0 | **1** [0.87] | 1 [0.79] |
| attend_fixed_scale.yaml, `--attend` | 0 | **0** | 1 [0.37] |
| attend.yaml, single-image mode (nms) | 0 | 3 [1.00, 0.93, 0.92] | 2 [1.00, 0.31] |

(The default profile has no fixed-scale variant: its Itti-Koch features
min-max themselves internally, out of scope.) Values are on different scales by
construction (0.38 of a weighted mean is not 0.81 of a stretched map).
Reproduce: `eval/exploratory/fixed_scale_noise_table.py`.

## Design

`pipeline.fusion: weighted-mean`:

    fused = clamp( sum_i w_i * c_i * f_i / sum_i w_i , 0, 1 )

over the features applicable to the frame (w weight, c confidence; confidence
attenuates a feature instead of dropping it from the denominator; w <= 0 takes
no part). No per-frame rescaling. Invariants (tested): an all-zero input gives
an all-zero map; one feature at 1.0 with weight w among total weight W gives
w/W; an object elsewhere in the frame does not change the value at another.
`fusion::keeps_feature_scale(name)` is the single place that says which fusions
keep the scale; the pipeline and the AttentionSystem read it and set
`fixed_scale` on the later terms, so there is no new YAML key and the later
terms can never disagree with the fusion.

Later terms under fixed scale (rule: same formula as before, minus the
renormalisation, so each stays on [0, 1] by construction or by clamp):

| term | min-max (unchanged default) | fixed scale | meaning of the weight now |
|---|---|---|---|
| M20 top-down weights `top_down_weights.cpp` | `S_td = unit_normalize(E - I)`, `S = unit_normalize((1-t) S_bu + t S_td)` | `S_td = clamp((E - I) / sum_{w_i>1} w_i, 0, 1)` (0 if no excitatory channel), `S = (1-t) S_bu + t S_td` (convex, no renormalisation) | `t` = share of the final scale top-down evidence can fill: a pure bottom-up peak reaches at most `1-t`; `w_i` still only the ratio inside/outside the target |
| M17 dense channel `TopDownChannel` | `normalized(bu + w_td * channel)` | `clamp(bu + w_td * channel, 0, 1)`; colour + file channel averaged, not renormalised | `top_down_weight` = saliency added where the relevance is 1 (not a ratio to the bottom-up peak) |
| M17 history/value `HistoryChannels` | `normalized(sal + w_obj*value + w_loc*location)` | `clamp(...)` | each weight = saliency a fully valued / just visited location gains; on an empty frame the boost still shows at remembered places, which is the term's purpose |

Choice of rule: one sentence each, no new knobs. A convex combination was used
for M20 because that is what it already was; M17 was a sum, and a clamped sum
keeps "weight = saliency units". Caveat: with a clamped sum a strong bottom-up
peak plus boost saturates at 1 (ties); the min-max version had the same
saturation at its single maximum, it just always sat on one pixel.
Not converted: nothing in the post-fusion chain (all three renormalisation
sites are covered). The existing M17 `top_down_weight` values > 1 are legal in
fixed scale (clamped sum) but a value > 1 saturates wherever the channel is 1.

## What changed where

- `src/fusion/fusion.cpp`, `include/attention/fusion/fusion_strategy.h`:
  `WeightedMeanFusion`, factory entry, `keeps_feature_scale`; unknown names
  still throw (message now lists both names).
- `src/fusion/top_down_weights.cpp` + header, `src/fusion/priority_map.cpp` +
  header: `fixed_scale` flag (default false), rules above.
- `src/pipeline/attention_pipeline.cpp`, `src/system/attention_system.cpp`: set
  the flag from the fusion name.
- `src/features/eccentricity_feature.cpp` + header, `feature_registry.cpp`:
  `min_equalize_range` (default 0 = unchanged); `evaluate()` no longer
  equalises *in place* into the caller's image (harmless in production, where the
  caller passes a local copy; it bit my own debugging).
- `configs/modern_fixed_scale.yaml`, `configs/attend_fixed_scale.yaml`.
- `tests/test_fixed_scale.cpp` (13 cases, registered in `tests/CMakeLists.txt`).
- `eval/exploratory/*.py`: the three measurement scripts.

Profile parameters (changed as little as possible):

- `modern_fixed_scale`: fusion, plus `selection_params.input_mult: 2.0`. The
  neural field is the selection and reads the map as its input: with gain 1 the
  fused peak (median 0.47 on MIT1003) is only about half the stretched input
  and 13/150 stills produced no fixation at all. `peaks.threshold` is **not**
  read by the neural field (verified: changing it changes nothing) and was left
  alone, as were `ior_strength` (0.8; an absolute subtraction from the input,
  still larger than any input) and the other field parameters. 2 ~ 1/median
  peak; not tuned further.
- `attend_fixed_scale`: fusion, plus `eccentricity.min_equalize_range: 16`
  (cause below). `segment_min` stays 0.1, now an absolute level; without the
  eccentricity guard the noise frame reaches 0.13 and clears it (1 spurious
  focus); with it, 0.

## The eccentricity blob

Cause (dumped with `EccentricityFeature::evaluate` on the noise frame):
`equalize: true` (as the original does) histogram-equalises the frame, which
stretches the three grey levels 127..129 to full 0..255 contrast. The Sobel
growth threshold then jumps to its cap (250 instead of 3), the region growing
yields 3297 initial segments and ~445 survive the size filter (0.05-30 %), many
of them small and elongated (eccentricity up to 0.8); fusion-free the map has
max 0.43-0.48 at 256 px working size / the 320x240 frame after resize. With
`equalize` off the same frame has no surviving segment. It is the same with and
without the object (the object, a disk, has eccentricity ~0 by design). So it
is neither a border nor a background segment: it is equalised sensor noise, and
it is not a bug in the segmentation but in treating a near-blank frame as if it
had a picture.

Fix: opt-in `min_equalize_range` (equalise only if max-min of the 8-bit grey
image >= N levels; default 0 = always, so the thesis goldens and every existing
profile are untouched). Tests: noise frame max saliency > 0.3 by default and 0
with the guard; a picture with real contrast is bit-identical either way. Used
in `attend_fixed_scale` only (not needed for `modern_fixed_scale`, where the
blob/3 stays under the field's noise floor). A better fix would be to decide
equalisation from the histogram's mass rather than its range; not attempted.

## Measurements (exploratory)

**1. Noise frames**: table above.

**2. Quiet periods under `--attend`** (`fixed_scale_quiet_periods.py`): 3
objects arriving late in a 120-frame generated scene, +-1 noise on every frame,
40 noise-only frames appended; 62 of 160 frames have no ground-truth object.
`--processors hog-person`.

| | focus selections, quiet frames | recogniser calls, quiet | focus, busy | calls, busy |
|---|---|---|---|---|
| attend.yaml | 62 (every one) | 35 | 98 | 33 |
| attend_fixed_scale.yaml | 0 | 0 | 98 | 33 |

All quiet-frame spend disappears; the busy frames are identical. (Caveat: the
generated frames have a dark, noise-free background apart from the added noise,
close to the easiest case for a fixed scale.)

**3a. Cost where objects are present** (`eval/dynamic_ior.py --regime standard
--seeds 10 --seed0 0`, 10 development seeds, arms identical except fusion):

| | cover | latency (frames) spatial / object | staleness spatial / object | revisit waste spatial / object |
|---|---|---|---|---|
| attend | 0.975 / 0.975 | 3.50 / 2.73 | 3.06 / 1.97 | 0.18 / 0.12 |
| attend_fixed_scale | 0.975 / 0.975 | 3.48 / 2.67 | 2.76 / 1.93 | 0.18 / 0.11 |

Object-ior minus spatial-ior: latency -0.78 [-2.12, 0.00] vs -0.80 [-2.17,
0.00]; staleness -1.09 [-1.81, -0.52] vs -0.83 [-1.24, -0.45]. No cost; the
spatial-ior staleness is 0.3 frames lower, the contrast slightly smaller
(within the intervals). The scene has a noise-free background, so this is a
no-regression check, not evidence of benefit.

**3b. 150 random MIT1003 stills** (seed 0; `fixed_scale_mit1003.py`),
modern vs modern_fixed_scale:

- Rank correlation of the two saliency maps per image: mean 0.99996, median
  0.999995, min 0.9989 (not exactly 1: 16-bit quantisation and the clamp), so
  the map really is an affine rescale of the min-max map. The claim holds.
- NSS against `*_fixPts.jpg`: 0.8732 vs 0.8732 (paired difference -4e-7);
  identical as expected for an affine rescale.
- Fixations per image: modern 9.53; fixed scale 8.95 with `input_mult: 2.0`
  (min 1, no image empty). At gain 1 it was 5.78 with 13 empty images; that is
  why the gain is in the profile. Fewer fixations is the only measurable change
  on stills: the field now cuts at an absolute level, so weak images give
  fewer.
- Fused peak (fixed scale): median 0.47, min 0.18.

**4. Wall clock**: not measured (told to skip on the loaded machine). Fusion is
one multiply-add per feature and no min-max pass; nothing suggests a change.

## Left unconverted

- The Itti-Koch `color`/`intensity`/`orientation` features' internal min-max
  (default profile): so the default profile cannot use fixed scale meaningfully.
- `normalization` selection (`normalization_selection.cpp:50` min-maxes the
  response; its "near-empty frame is rejected" gate sees a stretched map unless
  fed a fixed-scale one — untested here).
- `kalman_mot_selection.cpp` reads min/max of its input itself.
- `AttentionSystem::segment`: `segment_fraction` (0.35 of the frame's max) is
  still relative to the frame; only `segment_min` gives it an absolute floor.
  On a quiet frame with one faint blob the relative rule is still reached.
- The history-channel and top-down fixed-scale rules are unit-tested but not
  measured on a task (no `priority_search` / top-down benchmark was run).
- Thesis configs: untouched by design.

## Recommendation

Switch the *modern* and *attend* profiles to fixed scale after the quiet-period
effect is confirmed on a real video with a real (non-synthetic) background:
the cost where objects are present was nil in every check here, the gain is
removal of all noise-driven selections and recognition calls, and it makes
`segment_min`, field gain and top-down weights mean something stable. Two
conditions: keep the field gain (`input_mult: 2.0`) with it, and decide whether
`min_equalize_range` becomes a default for the modern track. Not yet checked:
MOT15 streams (the machine was too loaded), V*Bench / COCO-Search18 coverage
(the benchmarks the modern profile was chosen on).

## Verification

Bit-identity of the default: before the change and after it, 3 runs hashed
(result JSON with the `timing_ms` block removed, plus the saliency PNG): a still
(`data/samples/images/fruits.jpg`) with the default profile, the same with
`configs/modern.yaml`, and `--attend data/samples/video/vtest.avi --config
configs/attend.yaml --frames 40`. Identical hashes. `ctest`: all pass; goldens
not regenerated.

## Reproduce

    cmake -S . -B build && cmake --build build -j
    ctest --test-dir build
    eval/.venv/bin/python eval/exploratory/fixed_scale_noise_table.py out/noise
    eval/.venv/bin/python eval/exploratory/fixed_scale_quiet_periods.py out/quiet
    for p in attend attend_fixed_scale; do
      eval/.venv/bin/python eval/dynamic_ior.py --regime standard --seeds 10 --seed0 0 \
        --config configs/$p.yaml --out out/dyn_$p; done
    eval/.venv/bin/python eval/exploratory/fixed_scale_mit1003.py out/mit 150 0   # needs data/MIT1003
