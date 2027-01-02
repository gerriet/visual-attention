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
    event_relaxation: 1.0 # 1: a tracking event makes the file forget; 0: events are ignored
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

The store reports what it does to a file's identity. Each event raises the
file's `version` by one and relaxes its belief toward the prior by
`event_relaxation`; the default of 1 is the pilot's `posterior+reset`.

| event | where it happens |
| --- | --- |
| `revival` | an inactive file is taken up again by position (position rule) or by features (thesis rule) |
| `reidentification` | the same by appearance, under `persistent_identity` |
| `duplicate_fold` | under `persistent_identity`, a look-alike file is folded into this one |
| `merge` | thesis rule: a new file is made of two, or a predecessor continues after a merge |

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
because after an event the belief stands at the prior, and a result about the
object the file was on before would be its first evidence, which binds the old
object's label to the new one. Every processor runs synchronously today, so no
result is stale in practice; the check is for recognisers that answer later.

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

## Not done

The measurement the roadmap asks for (wrong-belief rate and knowledge at 0.5
to 2 calls per frame, against the vote counter, with real events) has not been
run. `eval/recognition_scheduler.py` still infers events from gaps and jumps
of a file's box. To use the real ones it needs three changes:

1. Traces written with `belief.model: posterior`, which is what puts `events`
   into `state.json`. The harness picks a tracker as a profile plus flags
   (`TRACKERS`), and no flag sets the key, so either two profiles that add the
   block to `configs/attend.yaml` and `configs/attend_identity.yaml`, or a
   command-line flag. The key does not change which files the tracker makes
   when no processor runs.
2. `read_trace()` keeps each frame's `events`, and the trace cache gets a new
   key so that traces without them are not reused.
3. `prepare()` sets `Cand.event` from the labels in that frame's `events`. The
   inferred rule should stay as a second column, so that the run also reports
   how often the two agree.

Also open: the live overlay shows the vote counter's label in both modes.
