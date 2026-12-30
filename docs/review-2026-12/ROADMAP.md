# What to do next

A proposed order of work after this review, with the decisions that are yours
marked as such. Sizes are rough: S is days, M is one to two weeks, L is more.
Everything refers to documents in this directory.

## What the review changes about the picture

Four things, each from more than one source.

1. **The bottleneck is the object source and the tracker, not the attention
   policy.** Four experiments say so from different sides. In H2, saliency
   segments are worse regions for a person detector than random windows of the
   same size on two of six clips and no better on a third, and a
   background-subtraction blob is a better gate. In H7, object files beat a colour hash only when appearance is
   ambiguous, and there the tracker loses 0.12 of the coverage a perfect one
   would deliver (0.16 with twelve objects, post hoc). In the scheduler pilot, one object becomes 2 to 8 object
   files in 120 frames, and 7 to 20 on real pedestrians. In the H9 oracle,
   replacing saliency blobs by true masks moves staleness on real video by 4
   frames, and switching the inhibition key moves it by 0.25.
2. **Binding recognition results to object files is the effect worth building
   on.** In the pilot it is worth a factor of ten in knowledge per recogniser
   call at tight budgets. How the belief is kept (a posterior that forgets,
   against today's vote counter) matters more than which object is scheduled
   next.
3. **Cost has to include the controller.** Before the performance branch the
   saliency pipeline and second stage cost 84 ms per frame on the study's
   video, ten times a full-frame pass of the detector it gated (9 ms). The
   branch brings it to 30 ms on one thread, and with one further patch to 8 ms
   on all cores, which changes the argument but does not settle it. Gating can only pay for a
   recogniser that costs much more than the controller.
4. **Three "supported" verdicts are narrower than `docs/STATUS.md` says, and
   one "not supported" verdict is too harsh.** H2 is not supported for a cheap
   detector. H7 is an identity-key effect. H1 holds in direction at a fraction
   of the published size. H4's map does predict human fixations once centre bias
   is controlled.

## Step 0: decisions (hours)

| # | Decision | Where to look | My suggestion |
|---|---|---|---|
| 1 | Make `origin/module/bug-fixes` the base of `main`. `main` is 17 commits behind it | `git log main..origin/module/bug-fixes` | Merge it first; everything here builds on it |
| 2 | Take the fix branch | [BUGS.md](BUGS.md), last section; `.worktrees/fix-audit-2026-12` | Take all 15. Decide the semantics of an unresolved merge (copy or move the votes) |
| 3 | ARCH-5: the thesis rule's feature criterion is vacuous at frame 1 | [BUGS.md](BUGS.md) §3 | Fix on the modern track with name-keyed features; for the frozen profile, decide whether the thesis did the same |
| 4 | Which profile did the H8 confirmatory run use? | [BUGS.md](BUGS.md) 1.7 | If it was the default profile, rerun with the documented one before H8 stays closed |
| 5 | Reword the H1, H2, H4 and H7 rows of `docs/STATUS.md` | each experiment's write-up has a proposed row | Reword now, marked exploratory; rerun the two you care most about as confirmatory on fresh seeds |
| 6 | Take the performance branch | [PERFORMANCE.md](PERFORMANCE.md) | Take it, with the patch for the all-core race. One change alters symmetry maps by at most 3.6e-7 and all goldens pass |
| 7 | Switch the modern profiles to fixed-scale fusion | [BUGS.md](BUGS.md) 1.2 | Yes, after one check on real footage with empty stretches |
| 8 | Which of the three directions of [OPPORTUNITIES.md](OPPORTUNITIES.md) to pursue | below | A, with the object source moved ahead of the scheduler |

## Step 1: make the instrument sound (M)

No research; it removes the ways a result can be wrong without anyone noticing.

- Merge the fix, performance and fusion branches. They combine without a
  conflict; the worktree `.worktrees/integration-fix-perf-fusion` holds exactly
  that combination and passes all tests ([README.md](README.md)).
- **Runs that describe themselves.** Every output carries the git revision, a
  hash of the resolved configuration, the seed and the command line. Behaviour,
  processors, cadence and inhibition parameters move from the command line into
  the configuration ([ARCHITECTURE.md](ARCHITECTURE.md), ARCH-8 and 9). The H8
  question above could not have arisen with this in place.
- **Keys that are known but inert in the current mode become errors.** The
  random control ran for months as something else because `selection` is
  silently ignored under `--attend`.
- **A seed registry.** A confirmatory run refuses a seed block that any earlier
  run has used. The blocks spent by this review are listed in
  [README.md](README.md).
- Repair the tests that cannot fail ([BUGS.md](BUGS.md) §4).
- Adopt four rules for every new experiment, because each would have caught one
  of this review's findings:
  1. a chance floor at an identical budget (H2);
  2. the plainest engineering baseline, tuned as carefully as the model's own
     arm (H1, H2, H7);
  3. an oracle, so the distance to the best possible is known (H1);
  4. the controller's cost on the same axis as the saving it buys (H2).
  And one for synthetic scenes: identity must not be readable from appearance
  (H7).

## Step 2: the identity core (M)

[OPPORTUNITIES.md](OPPORTUNITIES.md), step 1. The pilot's largest effect that
is cheap to have.

- A label posterior with forgetting in place of the vote counter; an inspection
  that finds nothing is evidence.
- The object-file store reports its events (merge, revival, re-identification,
  duplicate fold), and each raises the hazard on the files involved.
- `identification` reads the posterior. Today it is among the worst policies,
  because it stops inspecting a file it has settled and never notices that the
  tracker moved the file to another object.
- A version on the object file, stamped on each recognition request and result.

Measure with the replay harness that now exists (`eval/recognition_scheduler.py`
in its branch), with real events in place of inferred ones: wrong-belief rate
and knowledge at 0.5 to 2 calls per frame, against the vote counter.

## Step 3: an object source (M to L)

The oracle run settles whether this is worth doing: with ground-truth masks as
the object source, the share of fixations that miss every annotated object falls
from 0.43–0.61 to 0.01–0.02, and every measure on real video improves by
several frames. It also sets the expectation for H1 itself: a quarter of a
frame at best. The reason to build an object source is everything else. The
plumbing exists in the branch `exp/h9-oracle` (`cluster_source: external`,
label images read from a directory).

Whatever the source, the order is the same:

1. **A source interface** ([ARCHITECTURE.md](ARCHITECTURE.md)): proposals with a
   mask and, where available, an embedding. Saliency then scores proposals
   instead of producing them.
2. **Background-subtraction blobs as the first real source for fixed cameras.**
   It is a few milliseconds per frame, and in the H2 controls it gave person
   regions a detector could use where saliency segments did not (0.62 against
   0.34 per-track recall).
3. **Proposals read from disk**, so that any segmenter or detector can be tried
   offline without touching the loop.
4. **A promptable segmenter prompted by attention**, called at a low rate on
   attended regions as one more scheduled recogniser.

Measure: files per ground-truth object and identity switches per track (the
"tracker facts" of the scheduler pilot), and on DAVIS the share of the oracle's
gain that a real source recovers.

One more thing the oracle showed belongs here. Given perfect objects, the
behaviours are on average no better than a random choice among them on
staleness, and stalest-first is twice as good. They rank by saliency minus a
fading inhibition, so unequal objects are visited unequally. Before more work on
behaviours, decide what they are for: uniform coverage (then stalest-first is
the baseline to beat) or relevance-weighted coverage (then the metric must weight
by relevance). Step 4 makes that choice explicit.

## Step 4: the scheduler, in the system (M)

[OPPORTUNITIES.md](OPPORTUNITIES.md), step 2 and 6. A `Scheduler` with a
`Budget`, a ledger of every call with the terms of its score, and two
recognisers of very different cost. The experiment that the project has never
run and that its argument needs:

- tracking video with ground truth, several clips;
- value: correct identities known over time; cost: total wall-clock, controller
  included;
- against: recognise everything on every k-th frame and carry the labels on
  tracks; round-robin; recency; random.

This is H2 asked properly. It is also the result with the least competition
([RESEARCH_LANDSCAPE.md](RESEARCH_LANDSCAPE.md), direction 3).

## Step 5: one public result (L)

Choose after step 4, with its numbers in hand.

- **Identity questions on video for a language model** (TOC-Bench counting and
  ordering, SVCBench unique-identity counting): the place where current models
  are 40 to 60 points below people and where an object-file cache is the
  natural tool. Needs steps 2 to 4, a GPU, and comparison with two close
  competitors.
- **The science result**: inhibition gated by tracking confidence, scored on
  the event statistics of the object-based gaze literature. Needs step 2 and a
  dataset.

## What to stop

- Hand-built channel weights as a route to top-down guidance (H8 is closed;
  the slot should take a learned, cheap signal).
- Bottom-up crops for high-resolution question answering, and accuracy on
  V\*Bench as a goal.
- New studies on flat-coloured disks where colour identifies the object.
- Reporting compute as detector pixels or tokens alone.
- H3 as worded. It has no comparator and no experiment; reword it or drop it.
- Clause (ii) of H4 on stills. The second stage has nothing to order there.

## What is ready to use from this review

| Need | What exists | Where |
|---|---|---|
| Chance, strided and motion-gate controls for gated recognition, with cost split by controller and detector | `--controller`, `--process-stride`, `--behavior random`, MOT15 loader and scorer | `exp/h2-controls` |
| Several inhibition variants scored in one pass; oracles and a random floor for H1; late-arrival scenes | `--shadow`, `eval/dynamic_ior_robustness.py` | `exp/h1-robustness` |
| Tracker-free baselines for the video cache; scenes where colour does not identify the object | `eval/h7_baselines.py`, `--colours` in the scene generator | `exp/h7-baselines` |
| Replay of recognition policies and belief models over real traces | `eval/recognition_scheduler.py` | `exp/recognition-scheduler` |
| Ground-truth masks and identities as an object source | `cluster_source: external` | `exp/h9-oracle` |
| Per-stage timing, output hashes, before-and-after benchmarking | `build/bench_pipeline`, `tools/bench_all.py` | `perf/first-stage` |
| A fusion that keeps the features' scale | `pipeline.fusion: weighted-mean` and two profiles | `fix/fixed-scale-fusion` |
| A centre-bias-controlled saliency score on MIT1003 | `appendix/scripts/h4_centre_controlled.py` | this directory |
