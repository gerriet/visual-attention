# The identity core: a label posterior on object files

Step 2 of `docs/review-2026-12/ROADMAP.md`. An object file can hold what it
believes its object to be as a probability instead of as vote counts. The
choice is a key of the profile and is off by default: without it every output
is what it was.

```yaml
attention_system:
  behavior: identification
  belief:
    model: posterior      # default: votes
    vocabulary: 1         # labels the processors in use can return (default 8)
    null_prior: 0.5       # prior probability that a file is on no object (default 0.1)
    miss_rate: 0.1        # P(nothing found | an object is there)
    hazard: 0.02          # relaxation toward the prior, per frame
    claim: 0.7            # probability a label needs to be claimed
    reliability: 1.0      # a result of confidence c is right with probability reliability * c
    size_jump: 2.0        # a box whose area changes by more than this factor is an event (0: off)
    position_jump: 1.5    # a box whose centre moves by more than this many box sides is one (0: off)
    event_relaxation:     # how much a file forgets at an event, by kind (one number: every kind)
      merge: 1.0
      revival: 0.8
      reidentification: 0.15
      duplicate_fold: 0.2
      size_jump: 0.5
      position_jump: 0.9
```

`configs/attend_belief.yaml` has the first stage of `configs/attend.yaml`, the
`identification` behavior and this block. The
other parameters may only be set together with `model: posterior`, and
`identification.confidence`, `min_votes` and `max_inspections` only without
it: a key that nothing reads is refused when the profile is loaded.

One thing does change without the key. The resolved configuration that
`--print-config` prints and every output records now contains
`belief: {model: votes}`, so the configuration hash of every second-stage run
differs from the one an earlier binary gave the same profile. The outputs
themselves are identical.

## Why

The vote counter (`LabelMemory`) takes the label with the most votes. Three
results at confidence 0.05 beat two at 0.99 (`docs/review-2026-12/BUGS.md`,
SYS-3), an inspection that finds nothing only counts toward giving up, and a
label once settled is never doubted, also after the tracker has moved the file
to another object. `docs/RECOGNITION_SCHEDULER_PILOT.md` measured a posterior
with forgetting against it in a replay; this is that model in the system.

## The model

The states of a file are the labels recognition has returned for it, the
labels of the vocabulary it has not returned (one pool: nothing tells them
apart), and "no object here". The prior puts `null_prior` on "no object" and
shares the rest equally among the `vocabulary` labels. A result updates the
belief by Bayes' rule, with n the vocabulary size and q = `reliability` times
the result's confidence:

| result | the object is that label | another label | no object |
| --- | --- | --- | --- |
| label, confidence c | (1 - miss_rate) q | (1 - miss_rate)(1 - q) / (n - 1) | miss_rate / n |
| nothing found | miss_rate | miss_rate | 1 - miss_rate |

Each frame the belief moves toward the prior by `hazard`. A label is claimed
while its probability is at least `claim`.

This is `Posterior` of `eval/recognition_scheduler.py`; a test pins the C++
numbers to that class to ten decimals, for six labels and for one. It differs
in one place: the pilot knows a scene's identities in advance, here the
vocabulary size is a parameter. A label beyond it enlarges the vocabulary by
one and takes its prior mass from the other states in proportion.

With `vocabulary: 1` there is no other label to be mistaken for, and "no
object" means "nothing of that class". The prior of the one label is then
1 - `null_prior`, and a profile is refused unless the prior claims nothing:
(1 - `null_prior`) / `vocabulary` and `null_prior` both have to be below
`claim`. Forgetting leads back to the prior, so a prior that met the claim
would hold a label that nothing could take away. `configs/attend_belief.yaml`
therefore sets `null_prior: 0.5`, which is a choice and not a measured value: a
detection at confidence 0.8 gives 0.88 for the label, and one inspection
without a detection gives 0.9 for "no object".

## Tracking events

The store reports what happens to a file's identity. Each event raises the
file's `version` by one and relaxes its belief toward the prior by the
`event_relaxation` of its kind.

| event | where it happens |
| --- | --- |
| `revival` | an inactive file is taken up again by position (position rule) or by features (thesis rule) |
| `reidentification` | the same by appearance, under `persistent_identity` |
| `duplicate_fold` | under `persistent_identity`, a look-alike file is folded into this one |
| `merge` | thesis rule: a new file is made of two, or a predecessor continues after a merge |
| `size_jump` | a file stays on a cluster whose box area changed by more than `size_jump` either way: clusters united or split |
| `position_jump` | a file stays on a cluster whose box centre is more than `position_jump` longer sides of its last box away |

The first four are the store's own bookkeeping. The two jumps are read off the
boxes of a file that the store continues without a second thought; they are
the pilot's rule for a reset, and they are reported only with the posterior.
If both hold, the event is the size jump: a cluster that doubles moves its
centre by itself.

The relaxation of a kind is the probability that such an event moved the file
to another object. The belief after the event is then the mixture Bayes asks
for: with that probability the prior, otherwise what it was. The defaults are
the measured shares, rounded ("How much to forget at an event", below); `merge`
was not measured and stays at 1. `event_relaxation: 1` is the pilot's
`posterior+reset`, which forgets everything at every event.

Files taken from external cluster identities (`external_identity`) have no
events: that tracker does not guess.

After a merge that the thesis rule cannot resolve, the vote counter still adds
the votes of both predecessors to the new file (BUGS.md, SYS-2). The belief
takes nothing from them: which of the two objects the file is on is what is
not known.

## The version

A recognition request is made for one version of a file
(`Annotation::object_version`, stamped by `run_processor`). A result that comes
back for an older version is dropped and counted
(`ObjectFileStore::stale_results()`). It is dropped rather than discounted
because a result about the object the file was on before would count as
evidence about the one it is on now, which binds the old object's label to the
new one. For a kind of event that is rarely a change of object this throws
away a result that was probably still right; that is the cautious side. Every
processor runs synchronously today, so no result is stale in practice; the
check is for recognisers that answer later.

## What reads it

`identification` treats a file as settled while its belief claims a label or
claims "no object". Both wear off, and an event removes them at once, so the
behavior comes back to the file. With the vote counter it does not. In the
test "identification re-learns a file the tracker moved to another object",
seven objects are watched and another object takes the place of one. The
posterior gives the old label up on that frame and has the new one within
three frames; the vote counter still reports the old label ten frames later.

The vote counts are kept in both modes. Outputs gain `belief`, `version` and
`events` only with the posterior (`docs/INTERCHANGE_FORMAT.md`, "Belief
extensions").

Keeping the belief costs no measurable time: `vtest.avi`, 300 frames,
`configs/attend_identity.yaml` without a processor, 2.58 s with the key off
and 2.57 s with it on (median of five interleaved runs), with the same
scanpath.

## How much to forget at an event

Counted against ground truth on the pilot's synthetic scenes (development
seeds 0 to 9, four cells, 40 scenes per tracker; `event_counts` in
`eval/recognition_scheduler.py`). A file-frame is one active file on one
frame. A change of object is a file-frame on which the object a file covers is
another than the last one it covered. Shares carry a 95% interval from
resampling scenes. Seeds 10 to 19 were run afterwards, with the defaults
already set.

| tracker | kind of event | events | a change of object | share | share on seeds 10 to 19 | default |
| --- | --- | --- | --- | --- | --- | --- |
| persistent identity | `reidentification` | 1355 | 208 | 0.15 [0.12, 0.18] | 0.17 [0.14, 0.19] | 0.15 |
| persistent identity | `duplicate_fold` | 130 | 26 | 0.20 [0.14, 0.26] | 0.18 [0.10, 0.25] | 0.2 |
| persistent identity | `size_jump` | 2231 | 1019 | 0.46 [0.43, 0.48] | 0.44 [0.41, 0.48] | 0.5 |
| persistent identity | `position_jump` | 26 | 23 | 0.88 [0.74, 1.00] | 0.84 [0.67, 1.00] | 0.9 |
| persistent identity | no event (per file-frame) | 26453 | 954 | 0.04 [0.03, 0.04] | 0.03 [0.03, 0.04] | `hazard` 0.02 |
| position only | `revival` | 811 | 645 | 0.80 [0.74, 0.84] | 0.81 [0.75, 0.86] | 0.8 |
| position only | `size_jump` | 2262 | 1147 | 0.51 [0.48, 0.53] | 0.49 [0.47, 0.50] | 0.5 |
| position only | `position_jump` | 44 | 42 | 0.95 [0.89, 1.00] | 0.96 [0.89, 1.00] | 0.9 |
| position only | no event (per file-frame) | 27036 | 1047 | 0.04 [0.03, 0.05] | 0.04 [0.03, 0.05] | `hazard` 0.02 |

The defaults are these shares, rounded. With them, on these scenes:

- **The store's own four kinds saw little.** They came with 10.5% of all
  changes of object under persistent identity and 22.4% under position only. A
  file mostly moves to another object while the store continues it.
- **The box jumps see most of the rest.** With them the events come with
  56.9% and 63.7% of all changes, which is what the pilot's inferred rule saw
  (56.5% and 63.7%). Nearly all of it is `size_jump`: two objects touch, their
  clusters unite, and the file goes on with the united cluster and later with
  one half of it.
- **Four changes in ten have no signal** (43.1% and 36.3%). Only the hazard
  covers them. They happen on 3.6% to 3.9% of the file-frames without an
  event; the hazard of 0.02 is the pilot's and was not set from this count.
- **The kinds differ by a factor of six.** A re-identification is a change of
  object in one case of six or seven, a revival by position in four of five.

## Against the vote counter (exploratory)

The measurement the roadmap asks for, as a first pass. It is exploratory: the
scenes are development seeds, nothing was predicted beforehand, and no block
was claimed. The recogniser is the pilot's simulated one, and the beliefs are
replayed by `eval/recognition_scheduler.py` over the tracker's real output;
its `Posterior` is the class the C++ belief is pinned to. Checkout and binary:
`a79510f`, clean.

```bash
eval/recognition_scheduler.py --seed0 0 --seeds 10 --out results/dev                                  # reset, inferred: the pilot
eval/recognition_scheduler.py --seed0 0 --seeds 10 --events real --relaxation all=1 --out results/dev  # reset at every store event
eval/recognition_scheduler.py --seed0 0 --seeds 10 --events real --out results/dev                     # store events, by kind
```

**Results at one call per frame**, seeds 0 to 9. `q0` is the recogniser's
accuracy on a fully covered object. Differences are paired over scenes, with a
95% bootstrap interval. "wrong" and "knowledge" are the pilot's measures; the
arms do not claim at equal rates, so a lower wrong-belief rate is in part a
lower claim rate.

Wrong-belief rate:

| tracker | policy | q0 | vote counter | posterior | + reset, inferred | + reset, events | + by kind, events | by kind − vote counter | by kind − reset, events |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| persistent identity | round-robin | 0.6 | 0.285 | 0.106 | 0.031 | 0.030 | 0.051 | -0.234 [-0.262, -0.206] | +0.021 [+0.017, +0.024] |
| persistent identity | round-robin | 0.9 | 0.294 | 0.164 | 0.131 | 0.131 | 0.131 | -0.163 [-0.195, -0.134] | +0.000 [-0.003, +0.003] |
| persistent identity | identification | 0.6 | 0.397 | 0.057 | 0.019 | 0.019 | 0.024 | -0.373 [-0.410, -0.337] | +0.005 [+0.003, +0.007] |
| persistent identity | identification | 0.9 | 0.382 | 0.087 | 0.029 | 0.029 | 0.031 | -0.351 [-0.393, -0.310] | +0.002 [+0.001, +0.003] |
| position only | round-robin | 0.6 | 0.292 | 0.097 | 0.029 | 0.029 | 0.043 | -0.248 [-0.274, -0.223] | +0.015 [+0.010, +0.020] |
| position only | round-robin | 0.9 | 0.320 | 0.189 | 0.131 | 0.131 | 0.132 | -0.188 [-0.217, -0.158] | +0.000 [-0.000, +0.001] |
| position only | identification | 0.6 | 0.418 | 0.083 | 0.023 | 0.023 | 0.028 | -0.390 [-0.430, -0.350] | +0.005 [+0.003, +0.007] |
| position only | identification | 0.9 | 0.466 | 0.171 | 0.055 | 0.055 | 0.056 | -0.410 [-0.437, -0.382] | +0.001 [+0.000, +0.002] |

Knowledge:

| tracker | policy | q0 | vote counter | posterior | + reset, inferred | + reset, events | + by kind, events | by kind − vote counter | by kind − reset, events |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| persistent identity | round-robin | 0.6 | 0.442 | 0.339 | 0.184 | 0.182 | 0.267 | -0.174 [-0.205, -0.144] | +0.085 [+0.074, +0.098] |
| persistent identity | round-robin | 0.9 | 0.521 | 0.605 | 0.557 | 0.555 | 0.575 | +0.054 [+0.031, +0.078] | +0.020 [+0.015, +0.025] |
| persistent identity | identification | 0.6 | 0.451 | 0.124 | 0.076 | 0.075 | 0.087 | -0.363 [-0.418, -0.310] | +0.012 [+0.008, +0.015] |
| persistent identity | identification | 0.9 | 0.539 | 0.258 | 0.176 | 0.176 | 0.188 | -0.350 [-0.402, -0.298] | +0.012 [+0.009, +0.016] |
| position only | round-robin | 0.6 | 0.256 | 0.216 | 0.180 | 0.180 | 0.198 | -0.058 [-0.072, -0.045] | +0.018 [+0.013, +0.023] |
| position only | round-robin | 0.9 | 0.316 | 0.513 | 0.543 | 0.543 | 0.544 | +0.228 [+0.209, +0.246] | +0.001 [+0.001, +0.002] |
| position only | identification | 0.6 | 0.302 | 0.141 | 0.114 | 0.114 | 0.118 | -0.184 [-0.225, -0.144] | +0.004 [+0.002, +0.006] |
| position only | identification | 0.9 | 0.377 | 0.311 | 0.270 | 0.270 | 0.271 | -0.106 [-0.147, -0.066] | +0.001 [+0.000, +0.002] |

What this shows, over 0.5, 1 and 2 calls per frame, two policies, two values
of `q0` and both trackers (24 cells). In brackets: seeds 10 to 19.

1. **Against the vote counter, the posterior with events by kind is wrong less
   often in all 24 cells**, by 0.09 to 0.51 [24 cells, 0.08 to 0.50]. It knows
   more in 6 cells, all of them round-robin at `q0` 0.9, and less in 16 [6 and
   17], by up to 0.38 [0.37]: a claim at probability 0.7 takes more agreeing
   results than two votes, and `identification` stops looking at a file it has
   settled.
2. **The store's events now do what the pilot's inferred rule did.** A reset
   at every store event and a reset at every inferred flag differ by at most
   0.001 in wrong beliefs and 0.002 in knowledge [0.001 and 0.003].
3. **Forgetting by kind keeps more and costs a little.** Against a reset at
   every event, knowledge is higher in 22 cells, by up to 0.10 [21 cells, up to
   0.10], and the wrong-belief rate is higher in 18, by up to 0.025 [17 cells,
   up to 0.027]. It is a trade, not a gain on both.
4. **Against the posterior without events**, by kind is wrong less often in all
   24 cells, by 0.005 to 0.13 [23 cells], and knows less in 21, by up to 0.08
   [21 cells, up to 0.07].

## On real video

Two findings, both without a confidence interval.

**Two tracking clips with ground truth** (MOT15 train, the first 240 frames of
PETS09-S2L1 and the 179 of TUD-Stadtmitte, the pilot's clips; objects are
saliency segments, ground truth are the annotated people):

```bash
eval/recognition_scheduler.py --seed0 0 --seeds 1 --events real --mot data/MOT15/2DMOT2015/train --out results/mot
```

Most files are on no annotated person (the tracker covers a fraction of
0.23 to 0.41 of the person-frames), so the shares below are taken over the events
on a file that covers a person on that frame and covered one before.

| clip | tracker | file-frames | with an event | kind of event | events | on a person before and after | of these a change of person |
| --- | --- | --- | --- | --- | --- | --- | --- |
| PETS09-S2L1 | persistent identity | 4606 | 75% | `reidentification` | 1864 | 39 | 25 (0.64) |
| PETS09-S2L1 | persistent identity | 4606 | 75% | `duplicate_fold` | 300 | 51 | 18 (0.35) |
| PETS09-S2L1 | persistent identity | 4606 | 75% | `size_jump` | 1337 | 115 | 50 (0.43) |
| PETS09-S2L1 | persistent identity | 4606 | 75% | `position_jump` | 192 | 1 | 1 (1.00) |
| PETS09-S2L1 | persistent identity | 4606 | 75% | no event | 1162 | 197 | 17 (0.09) |
| PETS09-S2L1 | position only | 4717 | 69% | `revival` | 1552 | 31 | 17 (0.55) |
| PETS09-S2L1 | position only | 4717 | 69% | `size_jump` | 1536 | 149 | 64 (0.43) |
| PETS09-S2L1 | position only | 4717 | 69% | `position_jump` | 168 | 1 | 0 (0.00) |
| PETS09-S2L1 | position only | 4717 | 69% | no event | 1461 | 244 | 21 (0.09) |
| TUD-Stadtmitte | persistent identity | 1804 | 74% | `reidentification` | 741 | 67 | 37 (0.55) |
| TUD-Stadtmitte | persistent identity | 1804 | 74% | `duplicate_fold` | 163 | 46 | 23 (0.50) |
| TUD-Stadtmitte | persistent identity | 1804 | 74% | `size_jump` | 454 | 21 | 8 (0.38) |
| TUD-Stadtmitte | persistent identity | 1804 | 74% | `position_jump` | 100 | 0 | – |
| TUD-Stadtmitte | persistent identity | 1804 | 74% | no event | 464 | 82 | 23 (0.28) |
| TUD-Stadtmitte | position only | 1912 | 65% | `revival` | 621 | 48 | 12 (0.25) |
| TUD-Stadtmitte | position only | 1912 | 65% | `size_jump` | 512 | 21 | 7 (0.33) |
| TUD-Stadtmitte | position only | 1912 | 65% | `position_jump` | 117 | 0 | – |
| TUD-Stadtmitte | position only | 1912 | 65% | no event | 662 | 192 | 62 (0.32) |

- **Events are the normal case here, not the exception**: 65% to 75% of the
  file-frames have one, against 10% to 12% on the synthetic scenes.
- **`size_jump` carries over** (0.33 to 0.43 against 0.46 to 0.51).
  **`reidentification` does not**: 0.55 and 0.64 against 0.15. Re-identifying
  by mean colour works among coloured disks and not among pedestrians. Revival
  and fold differ too, on counts of 31 to 51.
- **Against the vote counter the picture turns round.** At one call per frame
  and `q0` 0.9, over both trackers, both clips and both policies, the vote
  counter is wrong on 0.00 to 0.06 of the object-frames and knows 0.00 to 0.04; the posterior
  without events 0.04 to 0.31 and 0.04 to 0.09; with events by kind 0.02 to 0.19 and 0.02 to 0.06.
  The files are short-lived, two agreeing votes seldom come together, and the
  vote counter claims next to nothing. The pilot's finding stands: on these
  clips the tracker is the bottleneck.

**A surveillance video with a real recogniser, no ground truth**
(`data/samples/video/vtest.avi`, 120 frames, `configs/attend_belief.yaml`,
`hog-person`, one thread). About 1750 file-frames per run; under position
only 506 have a `size_jump`, 516 a `revival` and 54 a `position_jump`.

| tracker | tracking events | calls | file-frames with a claim | a label | "no object" |
| --- | --- | --- | --- | --- | --- |
| position only | events ignored | 118 | 48.3% | 8.9% | 39.3% |
| position only | store events, reset (first slice) | 118 | 23.4% | 4.3% | 19.1% |
| position only | with jumps, reset | 74 | 7.6% | 3.0% | 4.6% |
| position only | with jumps, by kind (default) | 74 | 7.6% | 3.0% | 4.6% |
| persistent identity | events ignored | 116 | 62.1% | 13.6% | 48.5% |
| persistent identity | store events, reset (first slice) | 105 | 18.0% | 4.8% | 13.2% |
| persistent identity | with jumps, reset | 72 | 7.3% | 2.5% | 4.9% |
| persistent identity | with jumps, by kind (default) | 79 | 12.6% | 3.3% | 9.3% |

With the jumps and the default amounts a file holds a claim on 7.6% and 12.6%
of the file-frames, against 23.4% and 18.0% with the store's own events.
Whether that is caution or loss cannot be told without ground truth. What can
be told, here and on the two clips above, is that the box of a saliency
segment doubles or halves on a quarter to a third of the file-frames: it is
not a stable object, and a belief bound to it has little to hold on to. That
is the case for an object source (`docs/review-2026-12/ROADMAP.md`, step 3).

## Not done

- A confirmatory run. It needs a prediction written first and a claimed block
  of seeds (`eval/README.md`, "Scene seeds").
- The amounts come from coloured disks. On two real clips `size_jump` agrees
  and `reidentification` is four times as often a change of object. No default
  was moved for two clips; a profile for real video should set its own
  amounts, and `event_counts` measures them wherever there is ground truth.
- Four changes of object in ten have no signal, and the hazard was not set
  from the count of them.
- The belief in the system's own loop against ground truth: the replay uses
  the Python class, and `--attend` with a real recogniser was only counted,
  not scored.
- `identification` still ranks the files that are not settled by their
  inspection count.
- The live overlay shows the vote counter's label in both modes.
