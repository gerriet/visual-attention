# Review of the modern track, December 2026

An audit of everything in this repository that goes beyond replicating the
2004 thesis: bugs, design, speed, how well the experiments support the
hypotheses, what more the core ideas could do, and where the system stands
against current research. Done on 2026-12-25 by Claude with subagents, in one
session of about four hours.

Everything is committed locally and nothing is pushed. The documents are one
commit on `review/2026-12-audit`. Code changes and experiments are one commit
each on their own local branches, one worktree each, under `.worktrees/`.

**The tree audited is `c44a261` (`origin/module/bug-fixes`), not `main`.**
`main` was 17 commits behind it and lacks the December fixes. The main checkout
now sits on a new local branch, `review/2026-12-audit`, created from `c44a261`.

## The short version

The system is a working demonstrator with an unusually honest experimental
record. Its weak point is not where the roadmap has been looking. Hand-built
features, channel weights and the inhibition key each move results a little.
**What objects the second stage is given, and whether it can keep their
identity, moves results a lot**, and four independent experiments of this review
say so. The one idea that has never been tested, binding recognition results to
object files under a budget, turns out to be the one with the largest measured
effect.

## Findings, by the question asked

### Major bugs and errors → [BUGS.md](BUGS.md)

- **The "random" control of the gated-recognition study never ran random
  regions.** `selection: random` is ignored under `--attend`; the "random"
  configuration, the same with another seed, and the ordinary one give
  identical scanpaths. Proven by running.
- **Sensor noise becomes full salience.** Fusion stretches every frame to
  [0, 1], so an empty frame yields confident fixations and, under `--attend`,
  recogniser calls. Proven by running; located (fusion for every profile, plus
  the Itti-Koch features internally). An opt-in fix is prototyped: noise-only
  frames go from 3 fixations to 0, with no measurable change where objects are
  present.
- **Human scanpaths in the H4 benchmark start with the pre-trial fixation cross**
  (97% of a sample of 898). The verdict survives removing it, but a path that never leaves
  the centre then scores above human-to-human agreement, which says the measure
  cannot carry the claim.
- **Label votes were lost whenever object files merged.** That and fourteen
  further defects are fixed, each with a regression test, in a local branch.
- One suspicion was checked and **refuted**: the answer parser does not inflate
  V\*Bench accuracy by more than a few points.

### Weak design and architecture → [ARCHITECTURE.md](ARCHITECTURE.md)

- The controller the project is about (which crop, which object, what budget)
  lives in Python study scripts; C++ emits a scanpath that Python filters
  afterwards.
- Recognition has no cost and no choice: one focus per frame, every processor,
  fixed cadence.
- An object file cannot hold an identity: three floats of mean colour, vote
  counts, no uncertainty, no record of tracking events.
- Objects come from one place, a threshold on the saliency map.
- A run is not described by its outputs. One consequence is an open question
  for you: which profile the H8 confirmatory run used cannot be recovered.

### Efficiency → [PERFORMANCE.md](PERFORMANCE.md)

- Measured, not estimated: one feature (symmetry) was the whole critical path
  of every profile, on one core, through an FFT it did not need.
- A local branch makes the first stage **2 to 3 times faster on one thread**
  (for example 67 → 31 ms per frame for the modern profile on video), with
  identical fixations and scanpaths in my comparison. One change alters
  symmetry maps by at most 3.6e-7.
- On all cores the branch reaches 6 to 26 ms, and which it is depends on a race
  for OpenCV's thread pool. A ten-line patch, found late and kept separate from
  the tested branches, makes it **7 to 16 ms in every run** at these sizes,
  with identical output.
- Even so, the controller does not undercut a cheap recogniser: 30 ms on one
  thread and 8 ms on all cores, against 9 ms for a full-frame HOG pass.
  Attention can only pay for expensive recognition.
- Ideas for using the second stage to save first-stage work, with measured
  ceilings: move the face detector behind the scheduler (11 to 57 times cheaper
  per call), foveate the channels that scale with pixels, run slow channels at a
  lower rate, recompute only what changed (up to five sixths of tiles static on
  a fixed camera).

### Experiments against hypotheses → [HYPOTHESES.md](HYPOTHESES.md), [EXPERIMENTS.md](EXPERIMENTS.md)

Controls that were missing were built and run. Each result is exploratory.

- **H2 (gated recognition) is not supported for a cheap detector.** At equal
  detector pixels, running the detector on every 8th whole frame recovers 0.58
  of the tracks, attention 0.34, random windows of the same size 0.32. The
  controller costs more than the detector. Whether gating pays for an expensive
  recogniser is untested, and is the question worth asking.
- **H7 (object files as a video cache) is an identity-key effect.** On the
  published scenes a colour hash with no tracker does as well (1.00 against
  0.97). Object files win only when objects share a colour (0.88 against 0.74
  for the best baseline), and "the gap grows with object count" does not hold.
- **H1 (object-based inhibition) holds in direction at a fraction of the
  published size.** Most of the gap came from a hand-set tag radius. It is
  largest where it was never measured: genuinely new objects in crowded scenes.
- **H1 on real video is decidable once objects are given** (ground-truth masks
  as the object source): a small effect in its favour. The same run shows the
  object source moving results about sixteen times more than the inhibition
  key, and every behaviour doing no better on average than a random choice
  among perfect objects.
- **H4: the thesis map does predict where people look** once centre bias is
  controlled (shuffled AUC 0.60 against 0.50 on all 1003 images), and it
  improves a centre prior. "Not above centre" is too harsh.
- Across hypotheses: no experiment had costed the controller, tuned its
  baseline as carefully as its own arm, or included an oracle; and none tested
  the core idea.

### Doing more with the core ideas → [OPPORTUNITIES.md](OPPORTUNITIES.md)

- The idea as one control problem: each object file carries a belief, a hazard,
  a relevance and a cost; the system spends a budget where expected knowledge
  per cost is highest. Novelty preference, inhibition of return and curiosity
  fall out of that one rule.
- **A first measurement of it** (real tracker, simulated recogniser, 120 fresh
  scenes): remembering results on object files is worth about ten times the
  knowledge per recogniser call at tight budgets; a belief that forgets beats
  the current vote counter at every budget; scheduling by value of information
  adds 0.04 to 0.10 once objects can be revisited. Two rules now in the
  repository, salience order and `identification`, are the worst policies.
- What to build, in nine steps with a measure and a baseline each.

### Against current research → [RESEARCH_LANDSCAPE.md](RESEARCH_LANDSCAPE.md)

- Where it cannot win: raw saliency or scanpath prediction, V\*Bench accuracy,
  tracking accuracy, token pruning. The load-bearing claims were re-opened on
  primary pages; several first-pass claims did not survive and are listed.
- Where it could: questions about object identity over time, under a cost
  budget. Two 2026 benchmarks (TOC-Bench, SVCBench) measure exactly what uniform
  frame sampling cannot do, and the best models are 40 to 60 points below
  people. The nearest competitor caches raw tokens per track; it does not
  schedule recognition or store verdicts.

## What to do next → [ROADMAP.md](ROADMAP.md)

Eight decisions that are yours, then five steps. In one line: merge the fixes,
make runs describe themselves, replace the vote counter by a belief, give the
second stage real objects, and only then build the scheduler and measure the
claim the project is about, with the controller on the bill.

## The documents

| Document | Question it answers |
|---|---|
| [BUGS.md](BUGS.md) | What is wrong, how it was established, what it does to published results, and what the fix branch fixes |
| [HYPOTHESES.md](HYPOTHESES.md) | Where each hypothesis and its experiment come apart; rewordings with decision rules; two missing hypotheses; what can be claimed today |
| [EXPERIMENTS.md](EXPERIMENTS.md) | The experiments run during this review and their results |
| [ARCHITECTURE.md](ARCHITECTURE.md) | What blocks the system from being an attention controller, target interfaces, and a migration order |
| [PERFORMANCE.md](PERFORMANCE.md) | Where the time goes, what was sped up in a branch, and what to do next |
| [OPPORTUNITIES.md](OPPORTUNITIES.md) | The core idea as a control problem, a first measurement of it, and what to build in which order |
| [RESEARCH_LANDSCAPE.md](RESEARCH_LANDSCAPE.md) | Nearest published work, where this system cannot win, and where it could |
| [ROADMAP.md](ROADMAP.md) | What to do next, in order, with the decisions that are yours |
| [appendix/](appendix/) | The subagents' raw notes, with a list of corrections; the scripts for the checks run from this directory; one patch; pointers to the raw result files |

## Local branches

All branch from `c44a261` and carry one commit each;
`integration/fix-perf-fusion` is a merge commit of the first three. Each worktree has its own
`build/` and shares `eval/.venv` through a symlink.

| Branch | Worktree | Contents | Tests in my rerun | Write-up (inside the worktree) |
|---|---|---|---|---|
| `fix/audit-2026-12` | `.worktrees/fix-audit-2026-12` | 15 bug fixes, each with a regression test | 69 of 69, and 114 Python tests | `docs/review-2026-12/FIXES.md` |
| `fix/fixed-scale-fusion` | `.worktrees/fix-fixed-scale-fusion` | Opt-in fusion without per-frame rescaling; two profiles | 65 of 65 | `docs/FIXED_SCALE_FUSION.md` |
| `perf/first-stage` | `.worktrees/perf-first-stage` | Benchmark binary and driver; four optimisations | 66 of 66 | `docs/PERFORMANCE_2026-12.md` |
| `exp/h1-robustness` | `.worktrees/exp-h1-robustness` | `--shadow`; tuned baselines, oracles, late arrivals | 67 of 67 | `docs/H1_ROBUSTNESS.md` |
| `exp/h2-controls` | `.worktrees/exp-h2-controls` | True chance, strided and motion-gate arms; cost split; MOT15 scoring | 66 of 66 | `docs/H2_CONTROLS_REDONE.md` |
| `exp/h7-baselines` | `.worktrees/exp-h7-baselines` | Tracker-free baselines; same-colour scenes | 67 of 67 | `docs/H7_BASELINES.md` |
| `exp/h9-oracle` | `.worktrees/exp-h9-oracle` | `cluster_source: external`; ground-truth masks as objects | 67 of 67 | `docs/H9_ORACLE.md` |
| `exp/recognition-scheduler` | `.worktrees/exp-recognition-scheduler` | Replay of recognition policies and belief models | 67 of 67 | `docs/RECOGNITION_SCHEDULER_PILOT.md` |
| `integration/fix-perf-fusion` | `.worktrees/integration-fix-perf-fusion` | The first three branches combined, nothing else | 70 of 70, and 114 Python tests | none; see below |

### How the branches combine

The branches were written independently from the same base. I applied every
pair on top of each other with a three-way merge to see which collide:

| | Combines cleanly with | Conflicts with (file) |
|---|---|---|
| `fix/audit-2026-12` | fusion, perf, h1, h7, scheduler | h2 (`src/main.cpp`), h9 (`tests/CMakeLists.txt`) |
| `fix/fixed-scale-fusion` | fix, perf, h1, h7, scheduler | h2 (`src/system/attention_system.cpp`, `tests/CMakeLists.txt`), h9 (`src/system/attention_system.cpp`) |
| `perf/first-stage` | fix, fusion, h1, h7, scheduler | h2 (`include/attention/system/attention_system.h`), h9 (`src/system/attention_system.cpp`) |
| `exp/h1-robustness` | fix, fusion, perf, h2, h9, scheduler | h7 (`tests/CMakeLists.txt`) |
| `exp/h2-controls` | h1, h7, scheduler | fix, fusion, perf, h9 |
| `exp/h7-baselines` | everything but h1 | h1 |
| `exp/h9-oracle` | h1, h7, scheduler | fix, fusion, perf, h2 |
| `exp/recognition-scheduler` | everything | none |

So the three branches meant for merging (fix, fusion, performance) go together
without a conflict. **`integration/fix-perf-fusion` is exactly that
combination**: a merge commit whose parents are the three branches, with no
change of its own. It builds, passes 70 of
70 tests and the 114 Python tests, changes no golden, turns a noise-only frame
from 3 fixations into 0 with `configs/modern_fixed_scale.yaml`, and runs that
profile at 32 ms per frame on one thread. If you accept decisions 2, 6 and 7 of
[ROADMAP.md](ROADMAP.md), merging that branch is the shortest way.

The two experiment branches that change the second stage (`exp/h2-controls`,
`exp/h9-oracle`) conflict with those three and with each other in one or two
files each. The conflicts are in argument parsing, the second-stage header and
the test list; I did not resolve them.

Test counts are ctest entries. A branch that adds cases to an existing test
binary keeps its count (the fusion branch adds 13 cases and stays at 65).

To look at one: `git show --stat <branch>` and `git diff c44a261 <branch>`. To
keep one: merge its branch. To drop one: `git worktree remove
.worktrees/<name>` and `git branch -D <branch>`.

## Building on this machine

Every binary aborted at launch after a fresh `brew install opencv@4`, because
the bottle links `libprotobuf.37.0.0.dylib` and Homebrew ships 37.1
([BUGS.md](BUGS.md), section 5). A symlink works around it:

```bash
export DYLD_FALLBACK_LIBRARY_PATH=$PWD/.worktrees/dylib-shim:/usr/local/lib:/usr/lib
ctest --test-dir build -j 6          # main checkout
```

The worktree builds were configured with a linker flag that points at a second
copy of the shim in this session's temporary directory. If that directory has
been cleared (a reboot does it), the same `export` makes them run again; I
tested that by hiding the temporary copy.

## What this session changed on this machine

Inside the repository:

- The main checkout was switched from `main` to the new branch
  `review/2026-12-audit`. Its one commit adds `docs/review-2026-12/` (these
  documents) and modifies no existing file.
- `.worktrees/` with nine worktrees and their branches, and `dylib-shim/`.
- Three lines appended to `.git/info/exclude` (`.worktrees/`, `data/MOT15/`,
  `data/MOT15`). This file is local and not versioned.
- `build/` and `eval/.venv` (Python 3.12, from `eval/requirements.txt`).
- Downloaded data: `data/MOT15` (336 MB, six sequences), `data/MIT1003`
  (380 MB, with the raw gaze data), `data/DAVIS` (818 MB, DAVIS 2017
  train/val, 480p). `results/` in several worktrees, and
  `results/review-2026-12/summaries/` here (7 MB, the raw summary files behind
  the tables; see [appendix/](appendix/)).

Outside the repository:

- `brew install opencv@4 yaml-cpp libomp`. Homebrew installed their
  dependencies with them (about 80 formulae, among them ffmpeg, vtk, qtbase,
  openvino, protobuf, python@3.14) and upgraded some already-installed ones on
  the way (node and a handful of its libraries).
- Two memory notes for future Claude sessions in this project (the build
  workaround, and where this review lives).
- Temporary files in the session's scratch directory.

The review ran without committing. The commits were made afterwards at the
owner's request, one per branch. Nothing was pushed, stashed or deleted.

Seed blocks used by the experiments, and therefore spent:

| Block | Used by |
|---|---|
| seeds 6000–6029 | scheduler pilot (four scene cells each) |
| seeds 7000–7029 | H1 robustness (16 cells) |
| seeds 9000–9029 | H7 baselines (all cells) |
| DAVIS 2017 validation, the 17 sequences with two or more objects | H9 oracle (the same set the published DAVIS study used) |
| DAVIS 2017 train, the 32 sequences with two or more objects that the published study had not touched | H9 oracle, secondary analysis |
| MIT1003, all 1003 stimuli | H4 rescoring (already used by the project) |

Development seeds 0–9 were used for tuning throughout. The H2 controls ran on
six MOT15 training sequences and `vtest.avi`, which this review treats as
development data.

## What was not done

- **Nothing here is confirmatory.** Every experiment was designed, run and read
  in one session by the party that wrote the critique. Predictions were written
  before the fresh blocks were run, and each write-up says what its author had
  already seen.
- **No real language model was run.** The H7 baselines are model-free, and the
  scheduler's recogniser is simulated. H6 was not rerun.
- **COCO-Search18 is not on this machine**, so H5 and H8 were audited by reading
  only.
- **The literature survey is a survey.** The claims the conclusions rest on were
  re-opened on primary pages and are tagged as verified; the rest are from
  search snippets and tagged as such. No competing system was run.
- **Subagents wrote the code in the branches.** I reviewed the reports, reran
  every test suite, recomputed the headline tables from the raw result files and
  spot-checked behaviour. I did not review every changed line. Read the diffs
  before merging.
- The bugs marked "read" in [BUGS.md](BUGS.md) were established by reading and
  not reproduced.
- Not looked at: the live demonstrator's UI, the stereo chain beyond its
  configuration handling, and the replication track's fidelity to the thesis,
  which was outside the brief.

Loose ends inside the work that was done:

- The noise bug (BUGS.md 1.2) and the thesis selection rule's feature
  criterion that compares nothing at frame 1 (ARCH-5) are confirmed but not in
  the fix branch. The first has its own opt-in branch, because the real fix
  changes modern-track output and is a decision.
- H1 robustness did not probe the thesis field chain or real video; the H9
  oracle did not repeat the camera-compensated arm, and did not find out why
  persistent identity does worse on clean masks.
- The scheduler pilot has no Whittle-index policy and no real recogniser.
- The performance branch: the "bit-identical" label of three of its four
  changes is the agent's, from intermediate builds; on the final binary I
  compared fixations and scanpaths, not bits. The patch for the all-core race
  was tested in a throwaway copy and is not applied to any branch.
- The fixed-scale fusion was not checked for quiet periods in real footage,
  only on generated frames and on `vtest.avi`.
