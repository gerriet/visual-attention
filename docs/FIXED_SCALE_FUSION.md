# Fixed-scale fusion (`weighted-mean`) — exploratory

Status: opt-in, on `main` since 2026-12-27 (written on the branch
`fix/fixed-scale-fusion`). The default (`weighted-sum`) and every frozen
replication profile are unchanged (bit-identical, see "Verification"). No
shipped profile other than the two `*_fixed_scale.yaml` files uses it: after
the check on real footage below, `configs/attend.yaml` was left as it is, and
`configs/modern.yaml` is undecided. All measurements below are exploratory:
small, one run each, not a study.

The defect this answers was found in the December 2026 audit
([review-2026-12/](review-2026-12/README.md), finding CORE-1). What the fusion
leaves unconverted is listed under "Left unconverted" and is still open.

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

## Real footage with empty stretches (2026-12-28, exploratory)

The quiet-period result above comes from a generated video with a clean
background. This is the check on real footage that the recommendation asked for.
Binary: `main` at `a433216`. One run per clip and profile; a repeat run on one
clip gave the identical scanpath.

**Clips.** Ten clips in which the scene is empty for part of the time, and two
without any object to annotate. None of the data is in the repository.

| Clip | Source | Scene | Size | Empty / occupied frames | Empty decided by |
|---|---|---|---|---|---|
| `caviar_browse_ww2` | CAVIAR, lobby set | entrance lobby, wide angle | 384×288 | 820 / 1075 | boxes per frame |
| `caviar_walk3` | CAVIAR, lobby set | the same lobby | 384×288 | 362 / 1017 | boxes per frame |
| `caviar_leftbag_pickedup` | CAVIAR, lobby set | the same lobby, a bag is left | 384×288 | 293 / 1062 | boxes per frame |
| `caviar_meet_together1` | CAVIAR, lobby set | the same lobby | 384×288 | 244 / 463 | boxes per frame |
| `caviar_shop_assistant_cor` | CAVIAR, corridor set | shopping-centre corridor | 384×288 | 837 / 838 | boxes per frame |
| `cdnet_office` | CDnet 2012 | office, one person enters and stays | 360×240 | 585 / 1465 | masks; static lead-in |
| `cdnet_pedestrians` | CDnet 2012 | path in daylight | 360×240 | 463 / 636 | masks; static lead-in |
| `cdnet_people_in_shade` | CDnet 2012 | pavement, hard shadows | 380×244 | 533 / 666 | masks; static lead-in |
| `cdnet_bungalows` | CDnet 2012 | street, cars pass | 360×240 | 731 / 670 | masks |
| `terravic_irw01` | Terravic Motion IR | thermal, two people cross a field | 320×240 | 154 / 496 | background difference |
| `terravic_irpl01` | Terravic Motion IR | thermal, dark sky over a horizon | 320×240 | 760 / 0 | nothing to annotate |
| `terravic_irpl01_sky` | the upper 96 rows of the clip above | sky and sensor noise only | 320×96 | 760 / 0 | nothing to annotate |

"Static lead-in": CDnet annotates only after a lead-in; where the first frame is
empty (checked by eye) and a lead-in frame does not differ from it, the frame
counts as empty. The thermal clips have no annotation; `irw01` is split by its
difference to the median background. The CAVIAR corridor annotation leaves out
some distant people, so a few of its "empty" frames are not.

**Second stage** (`--attend`, `attend.yaml` against `attend_fixed_scale.yaml`,
`--processors hog-person`), over the ten clips with both kinds of frame. Each
pair is min-max / fixed scale.

| | Empty frames (5022) | Occupied frames (8388) |
|---|---|---|
| Frames with a focus | 5022 / 5022 | 8388 / 8388 |
| Recogniser calls | 2283 / 2286 | 3939 / 3926 |
| Persons detected | 62 / 63 | 221 / 214 |
| Focus on an annotated object | none to hit | 0.214 / 0.212 of frames |

Per clip:

| Clip | Recogniser calls on empty frames | Focus on annotated object, occupied frames | Places in common, empty / occupied | Same focus on the frame, empty / occupied |
|---|---|---|---|---|
| `caviar_browse_ww2` | 406 / 406 | 0.12 / 0.11 | 1.00 / 1.00 | 1.00 / 0.81 |
| `caviar_walk3` | 163 / 165 | 0.12 / 0.11 | 1.00 / 1.00 | 0.76 / 0.61 |
| `caviar_leftbag_pickedup` | 124 / 123 | 0.16 / 0.16 | 0.99 / 1.00 | 0.49 / 0.45 |
| `caviar_meet_together1` | 114 / 111 | 0.16 / 0.13 | 0.99 / 1.00 | 0.84 / 0.72 |
| `caviar_shop_assistant_cor` | 381 / 380 | 0.25 / 0.26 | 0.99 / 0.99 | 0.45 / 0.50 |
| `cdnet_office` | 274 / 295 | 0.18 / 0.18 | 0.99 / 1.00 | 0.08 / 0.19 |
| `cdnet_pedestrians` | 191 / 185 | 0.36 / 0.36 | 0.98 / 1.00 | 0.39 / 0.80 |
| `cdnet_people_in_shade` | 233 / 229 | 0.38 / 0.38 | 1.00 / 1.00 | 0.89 / 0.85 |
| `cdnet_bungalows` | 319 / 313 | 0.37 / 0.35 | 1.00 / 0.99 | 0.46 / 0.48 |
| `terravic_irw01` | 78 / 79 | 0.21 / 0.25 | 0.97 / 0.99 | 0.44 / 0.26 |

"Places in common" is the share of one variant's foci that have a focus of the
other within 20 px at any time in the clip; "same focus on the frame" compares
frame by frame. The two variants visit the same places, in an order that drifts
apart on some clips.

So on real scenes the second stage does not change: every empty frame still gets
a focus, the recogniser is called as often, and people are found as often. **The
quiet-period saving of the generated video does not appear on any of the ten
clips.** The reason is in the level of the map. On a fixed scale the median
maximum of the fused map on empty frames is 0.32 to 0.46: an empty lobby, street
or field has furniture, edges and texture that the features answer to, far above
`segment_min` (0.1).

**Does the fixed scale at least carry the information?** The probability that
the map's maximum on an occupied frame exceeds that on an empty frame (0.5 is
chance; under min-max the maximum is always 1, so it is 0.5 by construction):

| Clip | Fixed scale |
|---|---|
| `cdnet_office` | 0.99 |
| `cdnet_pedestrians` | 0.85 |
| `cdnet_bungalows` | 0.84 |
| `cdnet_people_in_shade` | 0.63 |
| `caviar_shop_assistant_cor` | 0.53 |
| `terravic_irw01` | 0.53 |
| `caviar_meet_together1` | 0.45 |
| `caviar_walk3` | 0.31 |
| `caviar_leftbag_pickedup` | 0.30 |
| `caviar_browse_ww2` | 0.24 |

Where the object is large in the frame the level rises with it (office: median
0.46 empty, 0.63 occupied). In the wide-angle lobby, where a person is small in
the frame, the level does not follow the people; it is lower, if anything, while
they are present. No single level separates empty from occupied across clips.

**First stage alone** (`--sequence`, `modern.yaml` against
`modern_fixed_scale.yaml`): peaks per frame fall on nine of the ten clips, on
empty and occupied frames alike (empty frames: 7.7 to 9.9 down to 5.2 to 9.1).
The office is the exception: 10.0 on empty frames either way, and 9.1 up to 9.9
on occupied ones. Fewer peaks, not none.

**A nearly blank view.** The sky clip is the closest real footage comes to the
noise frame of the first table.

| | Stage-1 peaks per frame | Frames with a focus (of 760) | Median object files | Recogniser calls |
|---|---|---|---|---|
| `terravic_irpl01_sky`, min-max | 6.5 | 760 | 24 | 323 |
| `terravic_irpl01_sky`, fixed scale | 0.6 | 730 | 4 | 416 |
| `terravic_irpl01`, min-max | 9.2 | 760 | 18 | 368 |
| `terravic_irpl01`, fixed scale | 3.9 | 760 | 14 | 392 |

The first stage goes nearly quiet, as designed. The second stage does not: real
sensor noise gives a fused maximum of 0.20 (5th percentile 0.16), above
`segment_min`, so there is still a focus on 96% of the frames, and the
recogniser is called more often, not less. A floor that stops this has little
room: noise alone reaches 0.20, the whole plane clip with its horizon 0.25, and
the weakest of the ten scenes a median of 0.32.

**Limits.** No night or low-light footage: the CDnet server did not answer and
its night clips are not in the web archive. The sky clip is a crop. HOG finds
few of the small people in the wide-angle clips, so "persons detected" says
little about recognition. Occupancy for `irw01` is a rule, not an annotation.

## Left unconverted

- The Itti-Koch `color`/`intensity`/`orientation` features' internal min-max
  (default profile): so the default profile cannot use fixed scale meaningfully.
- `normalization` selection (`normalization_selection.cpp:50` min-maxes the
  response; its "near-empty frame is rejected" gate sees a stretched map unless
  fed a fixed-scale one). *Since (2027-01), tested in `test_normalization.cpp`:*
  behind the first stage of `modern_fixed_scale.yaml` the gate rejects a
  noise-only frame (map maximum 0.165 against the threshold 0.3) and finds the
  disk. Changing only the fusion of `normalization.yaml` to `weighted-mean`
  does not help (6 fixations on noise), because its Itti-Koch colour feature
  stretches its own map.
- `kalman_mot_selection.cpp` reads min/max of its input itself.
- `AttentionSystem::segment`: `segment_fraction` (0.35 of the frame's max) is
  still relative to the frame; only `segment_min` gives it an absolute floor.
  On a quiet frame with one faint blob the relative rule is still reached.
- The history-channel and top-down fixed-scale rules are unit-tested but not
  measured on a task (no `priority_search` / top-down benchmark was run).
- Thesis configs: untouched by design.

## Recommendation

*Revised 2026-12-28 after the real footage.* The earlier text recommended the
switch once the quiet-period effect was confirmed on real video. It was not
confirmed: on real scenes the second stage behaves the same under both fusions.
**Decided 2026-12-28: `configs/attend.yaml` is not switched for now.**

- **What the switch is good for.** Thresholds, field gain and top-down weights
  get a stable meaning; the fused level carries information that min-max
  removes; the first stage goes quiet on a nearly blank view. No cost was found
  where objects are present, on synthetic scenes, 150 MIT1003 stills or the ten
  real clips. One cost on the two clips without objects: the recogniser was
  called more often (323 to 416 and 368 to 392).
- **What it does not do.** It does not stop foci or recogniser calls in quiet
  periods on real footage. For a nearly blank view that needs an absolute floor
  in the second stage above the level of real noise (`segment_min`, and
  `segment_fraction`, which is still relative to the frame). For an empty scene
  with furniture no saliency level can do it; that needs a signal of change
  (onset, or an object source built on a background model).
- **If the profiles switch**, keep the field gain (`input_mult: 2.0`) with it
  and decide whether `min_equalize_range` becomes a default for the modern
  track. Still not checked: MOT15 streams, V*Bench and COCO-Search18 coverage
  (the benchmarks the modern profile was chosen on), and low-light footage.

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

Real footage. The archives are not in the repository;
`quiet_real_prepare.py` names the files it expects under `data/CAVIAR`,
`data/CDnet` and `data/Terravic`:

    eval/.venv/bin/python eval/exploratory/quiet_real_prepare.py --data data --out data/quiet_real
    eval/.venv/bin/python eval/exploratory/quiet_real_run.py --clips data/quiet_real \
        --out results/fixed-scale-real --stage1
    eval/.venv/bin/python eval/exploratory/quiet_real_report.py --clips data/quiet_real \
        --runs results/fixed-scale-real --out results/fixed-scale-real/report

The report directory holds `index.html` with, per clip, the numbers, a timeline,
the focus positions on empty frames and a video of both variants side by side.

Sources: CAVIAR (EC-funded project IST 2001 37540,
<http://homepages.inf.ed.ac.uk/rbf/CAVIAR/>); CDnet (changedetection.net, Goyette
et al. 2012); Terravic Motion IR Database (OTCBVS benchmark collection,
dataset 05).
