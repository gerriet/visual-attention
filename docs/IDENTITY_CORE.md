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

## How often events happen (a first look, not a result)

Counted on one development-seed scene of the pilot (`n6-slow`, seed 0, 120
frames) and on the first frames of `data/samples/video/vtest.avi`, with
`configs/attend.yaml` (position only) and `configs/attend_identity.yaml`. A
file-frame is one active file on one frame. There is no ground truth in these
counts.

| stream | tracker | file-frames | with an event | flagged by the pilot's inferred rule |
| --- | --- | --- | --- | --- |
| n6-slow, seed 0 | position only | 540 | 3 | 13 |
| n6-slow, seed 0 | persistent identity | 540 | 7 | 17 |
| vtest, 60 frames | position only | 906 | 242 | 531 |
| vtest, 60 frames | persistent identity | 894 | 365 | 604 |

Every real event was also flagged by the inferred rule, except 20 of the 365 in
the last row. The rule flags 1.7 to 4.3 times as many file-frames as have an
event, so the pilot's `posterior+reset` forgot more often than the system will.
It may also have caught what the store cannot report: a file that moves to
another object without the tracker noticing is no event, and only the hazard
covers it.

On the video, events are frequent, and forgetting at each of them costs most of
what is held. With `configs/attend_belief.yaml`, `hog-person` and 120 frames,
an active file holds a claim (a label or "no object") on 23% of file-frames
with `event_relaxation: 1` and on 48% with `0`; with persistent identity added,
on 18% and 62%. Which of the two is more often right needs ground truth. The
default of 1 is the pilot's, measured where events are rare.

## Against the vote counter, with real events (exploratory)

The measurement the roadmap asks for, as a first pass. It is exploratory: the
scenes are development seeds 0 to 9 of the pilot's four cells (40 scenes per
tracker), nothing was predicted beforehand, and no block was claimed. The
recogniser is the pilot's simulated one, and the beliefs are replayed by
`eval/recognition_scheduler.py` over the tracker's real output; its
`Posterior` is the class the C++ belief is pinned to. The replay can now reset
a belief on the store's own events instead of inferring them:

```bash
eval/recognition_scheduler.py --seed0 0 --seeds 10 --events inferred --out results/identity_core_dev
eval/recognition_scheduler.py --seed0 0 --seeds 10 --events real --out results/identity_core_dev
```

**How often each signal fires**, per file-frame:

| tracker | store event | inferred rule | inferred only | store only |
| --- | --- | --- | --- | --- |
| persistent identity | 4.4% | 10.8% | 6.7% | 0.3% |
| position only | 2.3% | 9.2% | 6.9% | 0.0% |

**Results at one call per frame.** `q0` is the recogniser's accuracy on a
fully covered object. Differences are paired over scenes, with a 95% bootstrap
interval. "wrong" and "knowledge" are the pilot's measures; the vote counter
and the posterior do not claim at equal rates, so a lower wrong-belief rate is
in part a lower claim rate.

Wrong-belief rate:

| tracker | policy | q0 | vote counter | posterior | + reset, inferred | + reset, real | real − vote counter | real − inferred |
|---|---|---|---|---|---|---|---|---|
| persistent identity | round-robin | 0.6 | 0.285 | 0.106 | 0.031 | 0.075 | -0.210 [-0.239, -0.181] | +0.044 [+0.037, +0.051] |
| persistent identity | round-robin | 0.9 | 0.294 | 0.164 | 0.131 | 0.172 | -0.122 [-0.145, -0.099] | +0.041 [+0.027, +0.057] |
| persistent identity | identification | 0.6 | 0.397 | 0.057 | 0.019 | 0.043 | -0.354 [-0.389, -0.319] | +0.024 [+0.018, +0.031] |
| persistent identity | identification | 0.9 | 0.382 | 0.087 | 0.029 | 0.067 | -0.315 [-0.352, -0.279] | +0.038 [+0.031, +0.046] |
| position only | round-robin | 0.6 | 0.292 | 0.097 | 0.029 | 0.080 | -0.212 [-0.237, -0.189] | +0.051 [+0.043, +0.061] |
| position only | round-robin | 0.9 | 0.320 | 0.189 | 0.131 | 0.201 | -0.119 [-0.168, -0.067] | +0.070 [+0.047, +0.093] |
| position only | identification | 0.6 | 0.418 | 0.083 | 0.023 | 0.073 | -0.346 [-0.385, -0.305] | +0.049 [+0.040, +0.059] |
| position only | identification | 0.9 | 0.466 | 0.171 | 0.055 | 0.147 | -0.319 [-0.352, -0.283] | +0.092 [+0.076, +0.110] |

Knowledge:

| tracker | policy | q0 | vote counter | posterior | + reset, inferred | + reset, real | real − vote counter | real − inferred |
|---|---|---|---|---|---|---|---|---|
| persistent identity | round-robin | 0.6 | 0.442 | 0.339 | 0.184 | 0.242 | -0.200 [-0.232, -0.169] | +0.058 [+0.048, +0.069] |
| persistent identity | round-robin | 0.9 | 0.521 | 0.605 | 0.557 | 0.593 | +0.072 [+0.045, +0.099] | +0.036 [+0.026, +0.047] |
| persistent identity | identification | 0.6 | 0.451 | 0.124 | 0.076 | 0.099 | -0.352 [-0.405, -0.300] | +0.023 [+0.018, +0.029] |
| persistent identity | identification | 0.9 | 0.539 | 0.258 | 0.176 | 0.218 | -0.321 [-0.371, -0.271] | +0.041 [+0.034, +0.050] |
| position only | round-robin | 0.6 | 0.256 | 0.216 | 0.180 | 0.210 | -0.045 [-0.058, -0.033] | +0.030 [+0.022, +0.039] |
| position only | round-robin | 0.9 | 0.316 | 0.513 | 0.543 | 0.544 | +0.228 [+0.208, +0.247] | +0.001 [-0.008, +0.010] |
| position only | identification | 0.6 | 0.302 | 0.141 | 0.114 | 0.136 | -0.166 [-0.207, -0.125] | +0.022 [+0.018, +0.027] |
| position only | identification | 0.9 | 0.377 | 0.311 | 0.270 | 0.307 | -0.071 [-0.112, -0.030] | +0.037 [+0.031, +0.043] |

What this shows, over 0.5, 1 and 2 calls per frame, two policies, two values
of `q0` and both trackers (24 cells):

1. **Against the vote counter, the posterior with resets on store events is
   wrong less often** in 23 cells, by 0.03 to 0.45; in one the difference is
   +0.003 [-0.044, +0.052]. The `identification` policy with the vote counter
   is wrong on 25% to 55% of object-frames, with the posterior on 3% to 15%.
2. **It also knows less in most cells.** Knowledge is clearly higher only
   with round-robin at `q0` 0.9 (+0.07 to +0.08 with persistent identity,
   +0.21 to +0.24 with position only). With `q0` 0.6, and with
   `identification` at either value, the vote counter holds more correct
   claims, by up to 0.36, except in two cells where the two cannot be told
   apart. A claim at probability 0.7 takes more agreeing results than two
   votes, and `identification` stops looking at a file it has settled.
3. **The store's events carry a part of what the inferred rule did.** Against
   the posterior without resets, resets on store events cut the wrong-belief
   rate by 0.003 to 0.032 in 20 cells and raise it by about 0.01 in four
   (round-robin, `q0` 0.9, one and two calls per frame). The inferred rule cut
   it by 0.002 to 0.132. With resets on store events the belief is wrong more
   often than with the inferred rule in all 24 cells (+0.014 to +0.102) and
   knows more in 22 (in one the two are equal, in one it knows less).

**Why the store's events carry so little**, counted on the same tracks
against ground truth. A switch is a file-frame on which the object a file
covers is another than the last one it covered:

| tracker | file-frames | switches | with a store event | with an inferred flag | with neither | store events that are switches | inferred flags that are switches |
| --- | --- | --- | --- | --- | --- | --- | --- |
| persistent identity | 30146 | 2211 (7.3%) | 10.5% | 56.5% | 43.1% | 232 of 1473 (15.8%) | 1249 of 3598 (34.7%) |
| position only | 30153 | 2881 (9.6%) | 22.4% | 63.7% | 36.3% | 645 of 811 (79.5%) | 1834 of 3117 (58.8%) |

The store reports one switch in ten (persistent identity) to one in five
(position only): a file mostly moves to another object without any change in
the store's bookkeeping. And with persistent identity five of six store events
are no switch at all, because a re-identification that works brings the file
back to its object; forgetting at those costs knowledge and removes no error.
The inferred rule sees more than half of the switches and is right in a third
to three fifths of its flags. Four in ten switches have neither signal, and
only the hazard covers them.

The pilot's conclusion that a real event "should help at least as much" as the
inferred one (`docs/RECOGNITION_SCHEDULER_PILOT.md`, conclusion 3) is not
supported on these scenes.

## Not done

- A confirmatory run. It needs a prediction written first and a claimed block
  of seeds (`eval/README.md`, "Scene seeds").
- The belief in the system's own loop against ground truth: the replay uses
  the Python class, and `--attend` with a real recogniser was only counted,
  not scored.
- The store does not report discontinuities (a file unseen for a frame, a
  jump in size or position), which is what the inferred rule reads and where
  more than half of the switches show. Whether they become events or raise
  the hazard is open.
- `event_relaxation: 1` treats every event alike. On the same tracks 15% of
  the re-identifications (208 of 1355) and 20% of the duplicate folds (24 of
  118) are switches, and 80% of the revivals by position (645 of 811), so the
  relaxation should probably depend on the kind of event. Not tried.
- `identification` still ranks the files that are not settled by their
  inspection count.
- The live overlay shows the vote counter's label in both modes.
