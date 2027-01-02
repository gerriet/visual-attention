# Review of the modern track, December 2026

An audit of everything in this repository that goes beyond replicating the
2004 thesis: bugs, design, speed, how well the experiments support the
hypotheses, what more the core ideas could do, and where the system stands
against current research. Done on 2026-12-25 by Claude with subagents, in one
session of about four hours, on the tree `c44a261`.

**This directory holds what is still open.** What the review found and has
since been fixed, measured, written up or decided is in the normal
documentation; the first table below says where. The documents here were cut
down to the open part on 2026-12-29. The review as first written, with every
table, is commit `27ce8ab` in the history of this directory.

## The short version

The system is a working demonstrator with an unusually honest experimental
record. Its weak point is not where the roadmap has been looking. Hand-built
features, channel weights and the inhibition key each move results a little.
**What objects the second stage is given, and whether it can keep their
identity, moves results a lot**, and four independent experiments of this review
say so. The one idea that has never been tested, binding recognition results to
object files under a budget, turns out to be the one with the largest measured
effect.

## Done since, and where it is documented

| What | Where |
|---|---|
| Fifteen defects fixed, each with a regression test | [`docs/FIXES_2026-12.md`](../FIXES_2026-12.md) |
| The first stage runs 2 to 3 times faster on one thread, and its all-core time no longer depends on a race | [`docs/PERFORMANCE_2026-12.md`](../PERFORMANCE_2026-12.md); current figures in [`docs/PERFORMANCE.md`](../PERFORMANCE.md) |
| "Sensor noise becomes full salience": a fusion that keeps the features' scale, opt-in, and its check on real footage | [`docs/FIXED_SCALE_FUSION.md`](../FIXED_SCALE_FUSION.md) |
| The controls that were missing for H1, H2, H4 and H7, and an oracle for H9, were run; the verdicts are reworded and marked exploratory | [`docs/STATUS.md`](../STATUS.md), with [`H1_ROBUSTNESS.md`](../H1_ROBUSTNESS.md), [`H2_CONTROLS_REDONE.md`](../H2_CONTROLS_REDONE.md), [`H4_CENTRE_BIAS.md`](../H4_CENTRE_BIAS.md), [`H7_BASELINES.md`](../H7_BASELINES.md), [`H9_ORACLE.md`](../H9_ORACLE.md) |
| The "random" control of the gated-recognition study never ran random regions | Correction in [`docs/GATED_RECOGNITION.md`](../GATED_RECOGNITION.md); `--attend` and `--live` refuse the key |
| A first measurement of recognition under a budget | [`docs/RECOGNITION_SCHEDULER_PILOT.md`](../RECOGNITION_SCHEDULER_PILOT.md) |
| Which profile the H8 confirmatory run used | [`docs/TOP_DOWN_WEIGHTS.md`](../TOP_DOWN_WEIGHTS.md) |
| Object files can compare feature means by name (opt-in) | `docs/FIXES_2026-12.md`, under ARCH-5 |
| The direction: the allocation result first, the video-language result later | [`docs/V3_ROADMAP.md`](../V3_ROADMAP.md) |
| Binaries that abort at launch on macOS with Homebrew's OpenCV | Build section of the top-level README |
| The code of the review's experiments is in the repository | ["Where the experiment code is"](#where-the-experiment-code-is), below |
| A run is described by its outputs: git revision, build, command line, seed and the resolved configuration with its hash in every result, scanpath and trace file and beside the pictures of the other modes; the matching record in the study summaries, and `--resume` stops across a changed binary or profile | [`docs/INTERCHANGE_FORMAT.md`](../INTERCHANGE_FORMAT.md), "Provenance"; [`eval/README.md`](../../eval/README.md) |
| The profile decides: the second stage's choices are profile keys, and a key without effect in the mode is refused | "Profiles" in the top-level README; [`docs/FIXES_2026-12.md`](../FIXES_2026-12.md), under SYS-1 |
| A ledger of scene seeds: a confirmatory experiment claims a block nothing has used, and its run takes only those seeds from a committed checkout. The blocks this review spent are in it | [`eval/README.md`](../../eval/README.md), "Scene seeds"; the ledger is `eval/seed_registry.json` |
| The tests that could not fail are repaired, each seen to fail under a change to the code it guards | [`docs/FIXES_2026-12.md`](../FIXES_2026-12.md), "Since (2027-01): the tests that could not fail" |
| Rules for every new experiment: a chance floor at an identical budget, a tuned engineering baseline, an oracle, the controller's cost on the same axis, and scenes where identity cannot be read from appearance | [`docs/HYPOTHESIS_CLOSURE_PLAN.md`](../HYPOTHESIS_CLOSURE_PLAN.md), "Rules for every new experiment"; `CONTRIBUTING.md` |

All experiments of the review are exploratory: one session, analysis choices
made along the way, seed blocks that are now spent. None has been repeated as a
confirmatory run.

## Still open, by the question asked

### Bugs and errors → [BUGS.md](BUGS.md)

- The study scripts behind H4, H7 and H8 still have the defects the verdicts
  were reworded for: the pre-trial fixation in the human scanpaths, unequal
  budgets and unpaired statistics, a tuning leak and non-random samples.
- Every modern profile still stretches each frame to full range. The opt-in
  fusion does not cover the Itti-Koch features, and on real footage it does not
  bring quiet periods.
- The label memory is a vote counter that never reopens a settled label, and
  nothing detects that a recognised label no longer describes the tracked
  object.
- The repaired tests leave parts of the recognition loop uncovered, and six
  expected failures mark defects that are still open.
- Below the level of the mode a key can still be set and ignored, for example
  a peak parameter the chosen selection strategy does not read.

### Weak design and architecture → [ARCHITECTURE.md](ARCHITECTURE.md)

- The controller the project is about (which crop, which object, what budget)
  lives in Python study scripts; C++ emits a scanpath that Python filters
  afterwards.
- Recognition has no cost and no choice: one focus per frame, every processor,
  fixed cadence.
- An object file cannot hold an identity: three floats of mean colour, vote
  counts, no uncertainty, no record of tracking events.
- Objects come from one place, a threshold on the saliency map.

### Efficiency → [`docs/PERFORMANCE_2026-12.md`](../PERFORMANCE_2026-12.md)

The speed-up is done. Open are its "Next, ranked" list and the measured
ceilings for using the second stage to save first-stage work: move the face
detector behind the scheduler, foveate the channels that scale with pixels, run
slow channels at a lower rate, recompute only what changed
([OPPORTUNITIES.md](OPPORTUNITIES.md), step 7). The controller still does not
undercut a cheap recogniser, so attention can only pay for expensive
recognition.

### Experiments against hypotheses → [HYPOTHESES.md](HYPOTHESES.md)

- What the controls leave open for H1, H2, H4 and H7, and the couplings nobody
  has tested yet for H5, H6 and H8.
- Across hypotheses: no experiment in the repository tests the core idea, and
  the bar for "confirmatory" has no smallest effect of interest.
- Rewordings with decision rules for eight hypotheses, and two hypotheses the
  project implies and has never stated.

### Doing more with the core ideas → [OPPORTUNITIES.md](OPPORTUNITIES.md)

- The idea as one control problem: each object file carries a belief, a hazard,
  a relevance and a cost; the system spends a budget where expected knowledge
  per cost is highest. Novelty preference, inhibition of return and curiosity
  fall out of that one rule.
- What to build, in nine steps with a measure and a baseline each.

### Against current research → [RESEARCH_LANDSCAPE.md](RESEARCH_LANDSCAPE.md)

- Where it cannot win: raw saliency or scanpath prediction, V\*Bench accuracy,
  tracking accuracy, token pruning.
- Where it could: questions about object identity over time, under a cost
  budget. Two 2026 benchmarks (TOC-Bench, SVCBench) measure exactly what uniform
  frame sampling cannot do, and the best models are 40 to 60 points below
  people. The nearest competitor caches visual tokens per track; it does not
  schedule recognition or store verdicts.

### What to do next → [ROADMAP.md](ROADMAP.md)

In one line: replace the vote counter by a belief, give the second stage real
objects, and only then build the scheduler and measure the claim the project
is about, with the controller on the bill.

## Where the experiment code is

In the repository. Each experiment was written on a branch of its own, and the
six branches were merged afterwards, so the "Reproduce" commands of the
write-ups run as given. Everything they add to the binary is opt-in.

| Written on | What it brought | Write-up |
|---|---|---|
| `exp/h1-robustness` | `--shadow` (several inhibition variants scored in one pass), `eval/dynamic_ior_robustness.py`, oracles, late-arrival scenes | `docs/H1_ROBUSTNESS.md` |
| `exp/h2-controls` | `--controller`, `--process-stride`, `--behavior random`, MOT15 loader and scorer, cost split by controller and detector | `docs/H2_CONTROLS_REDONE.md` |
| `exp/h7-baselines` | `eval/h7_baselines.py`, `--colours` in the scene generator | `docs/H7_BASELINES.md` |
| `exp/h9-oracle` | `cluster_source: external`: masks and identities read from disk as an object source | `docs/H9_ORACLE.md` |
| `exp/recognition-scheduler` | `eval/recognition_scheduler.py`: replay of recognition policies and belief models over real traces | `docs/RECOGNITION_SCHEDULER_PILOT.md` |
| `exp/fixed-scale-real` | The three `quiet_real_*.py` scripts of the real-footage check | `docs/FIXED_SCALE_FUSION.md` |

The scripts for the H4 checks and for the noise-frame table are in
[appendix/scripts/](appendix/scripts/).

## Seed blocks and data the review spent

A confirmatory run must not reuse them. They are in the ledger,
`eval/seed_registry.json` (`eval/seed_registry.py` prints it): the seed blocks
6000–6029, 7000–7029 and 9000–9029, which a confirmatory run is now refused
on, and the data sets (the multi-object DAVIS 2017 sequences of both splits,
MIT1003, the MOT15 and real-footage clips), which are listed there and not
checked by a program. None of the datasets is in the repository, and neither
are the result files behind the tables ([appendix/](appendix/)).

## How far to trust it

- **Nothing here is confirmatory.** Every experiment was designed, run and read
  in one session by the party that wrote the critique. Predictions were written
  before the fresh blocks were run, and each write-up says what its author had
  already seen.
- **Subagents wrote the code and the write-ups of the experiments.** The
  reviewer read the reports, reran every test suite, recomputed the headline
  tables from the result files and spot-checked behaviour, but did not review
  every changed line.
- **Findings marked "read" were not reproduced.** The open findings were not
  re-examined after the review, except the twelve marked in
  [BUGS.md](BUGS.md).
- **No real language model was run.** The H7 baselines are model-free, and the
  scheduler's recogniser is simulated. H6 was not rerun. H5 and H8 were audited
  by reading only, because COCO-Search18 was not at hand.
- **The literature survey is a survey.** The claims the conclusions rest on were
  opened on primary pages twice and are tagged as verified; the rest are from
  search snippets and tagged as such. No competing system was run.
- **Not looked at:** the live demonstrator's UI, the stereo chain beyond its
  configuration handling, and the replication track's fidelity to the thesis,
  which was outside the brief.
- **Left unfinished inside the experiments:** H1 robustness did not probe the
  thesis field chain or real video; the H9 oracle did not repeat the
  camera-compensated arm and did not find out why persistent identity does
  worse on clean masks; the scheduler pilot has no Whittle-index policy and no
  real recogniser.

## The documents

| Document | Question it answers |
|---|---|
| [BUGS.md](BUGS.md) | Which defects are still in the code, and how each was established |
| [HYPOTHESES.md](HYPOTHESES.md) | Where hypotheses and experiments still come apart; rewordings with decision rules; two missing hypotheses |
| [ARCHITECTURE.md](ARCHITECTURE.md) | What blocks the system from being an attention controller, target interfaces, and a migration order |
| [OPPORTUNITIES.md](OPPORTUNITIES.md) | The core idea as a control problem, and what to build in which order |
| [RESEARCH_LANDSCAPE.md](RESEARCH_LANDSCAPE.md) | Nearest published work, where this system cannot win, and where it could |
| [ROADMAP.md](ROADMAP.md) | What to do next, in order |
| [appendix/](appendix/) | The subagents' raw notes as written, with a list of corrections, and the scripts for the checks run from this directory |
