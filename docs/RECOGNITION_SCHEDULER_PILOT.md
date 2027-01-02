# Recognition-budget scheduling over object files: a pilot

**Status: PILOT.** One simulated component (the recogniser, a transparent noisy
oracle), synthetic scenes plus two real MOT15 clips (n = 2, no confidence
intervals). Nothing here has been validated against a real recogniser. Read the
numbers as a test of the *scheduling and binding logic*, not of recognition.

*Added to `main` on 2026-12-29 as the record of the one experiment of the
December 2026 audit that had no write-up here. It has no row in
[STATUS.md](STATUS.md): the two hypotheses it probes (budgeted allocation, and
binding recognition results to object files) are proposed in
[review-2026-12/HYPOTHESES.md](review-2026-12/HYPOTHESES.md) and not adopted.
The replay harness (`eval/recognition_scheduler.py`) and its tests were
written on the branch `exp/recognition-scheduler` and came into the repository
with it afterwards, so the commands under "Reproduce" run as given; the files
under `results/` are not in the repository. The fresh
block, seeds 6000-6029, is spent. The text was written by the AI agent that
ran the experiment ("I" is that agent).*

## 1. The question

The project's core idea: *allocate limited processing to the most relevant
objects, spend high-effort recognition there, and bind what was learned to
persistent object files so it need not be recomputed.* Given a hard budget of B
recogniser calls per frame (B below the number of objects, even B < 1):

1. Which policy for choosing *which object file gets recognised now* yields the
   most correct, current knowledge per call?
2. How much does binding results to object files save compared with not
   remembering?

### Why no existing experiment answers it

- `docs/GATED_RECOGNITION.md` (H2) compares *attention-gated ROI recognition*
  against *full-frame recognition*. The budget there is pixels per run, the
  allocation among objects is whatever the behaviour does, and the comparison is
  against no allocation, not against other allocations.
- `eval/dynamic_ior.py` (H1) scores where the focus goes (coverage, latency,
  staleness) and never lets a recognition result matter.
- `LabelMemory` (object_file.h) has no experiment at all. The audit
  (SYS-2, SYS-3) found it permanent, without negative evidence, and lossy on
  merges, with nothing that would notice.
- Nothing varies a recognition budget against a task value with a
  priority-ordered allocation among objects.

## 2. Design (offline policy evaluation over real tracker output)

### 2.1 Tracks come from the real system

`build/attention --attend <frames> --config <tracker> --behavior object-ior
--emit-trace <dir>` gives, per frame, every active object file (label, bbox,
saliency, created / last-seen frame). A file is a *candidate* on frame t if it
is active and was observed on t (`last_seen == t`).

**Offline replay premise** (policies do not feed back into tracking). Verified
two ways, both reproducible with `eval/recognition_scheduler.py
--verify-independence`:

- by configuration: `priority.object_value_weight` and
  `location_history_weight` default to 0 and neither tracker config sets them
  (`priority_map.cpp:203`), no processors run, and `selection: nms`;
- by experiment: one scene run under `object-ior` and `greedy` produces
  bit-identical `files` lists under both trackers (result: True).

Trackers:

| name | config | meaning |
|---|---|---|
| strong | `configs/attend_identity.yaml` | motion prediction, appearance matching, persistent identity. Chosen on development seeds 0-1 among position-only, motion+appearance, persistent-identity (`--dev-trackers`): fewest files per GT object (4.7 vs 6.1 vs 8.0) and identity switches per track (5.8 vs 6.2 vs 7.9). |
| weak | `configs/attend.yaml` | position-only correspondence |

**Important: even the "strong" tracker does not hold identity on these scenes**
(about 4.6 object files per GT object over 120 frames on the development seeds;
see the tracker facts in the results). "Scenes where the tracker holds identity"
exist only as the slow six-object cell. This bounds everything below.

Synthetic scenes (`tools/make_dynamic_scene.py`, 120 frames, 320x240, one
occlusion of 10 frames, late arrivals): four cells, N objects x speed:
n6-slow (6 objects, 2 late, 6 px/frame), n6-fast (20 px/frame), n12-slow (12
objects, 3 late), n12-fast. Ground-truth identity = the generator's object id.

Real video (MOT15 train, read in place): PETS09-S2L1 and TUD-Stadtmitte, first
240 / 179 frames. Ground-truth identity = GT track id; a file covers a GT
box when its bbox covers >= 50% of it. Two clips, so per-clip numbers only.

### 2.2 The simulated recogniser (the one simulated component)

A call on file f at frame t uses ROI = bbox grown by the system's 25% margin per
side (`roi_margin`). Let c = area(GT ∩ ROI) / area(GT) for the best-covered GT
object g.

- c < 0.2 for every GT object: the call returns "nothing here".
- Otherwise it returns identity g with probability q = q0 x c, else an
  identity drawn uniformly from the other identities of the scene (closed set,
  gallery size N known to the system; MOT: all ids of the clip prefix).
- It reports the calibrated confidence q. q0 in {0.6, 0.9}.
- Cost: 1 per call (a pixels-per-frame cost is also reported).
- Draws are keyed on (scene, q0, frame, file, k-th call that frame): every
  policy making the same call sees the same outcome (common random numbers).

Things this model flatters or ignores: the recogniser never confuses
similar-looking objects more than dissimilar ones, errors are independent
between calls on the same file, the confidence is perfectly calibrated, and the
closed-set gallery is known. A real recogniser (or the repository's HOG / DNN
processors) will be worse on all four counts.

### 2.3 Belief models on an object file

- **majority**: `LabelMemory` as it is (count majority, confidence breaks
  ties only, never forgets). A claim is made once settled
  (>= 2 votes, mean confidence >= 0.5, `Identification::is_settled`).
- **posterior**: Bayes over the N identities plus a "no object" state, with
  the recogniser's confusion model (likelihood from the reported q;
  "nothing" is evidence for "no object"), and a per-frame hazard h that relaxes
  the belief toward the prior. A claim is the argmax identity if its
  posterior >= theta.
- **posterior+reset**: the same, plus a reset to the prior on an *inferred*
  discontinuity: reappearance after a gap, bbox area changing by more than 2x,
  or a centroid jump of more than 1.5 x the previous bbox size. The trace does
  **not** expose tracker events (merge, revival) directly; these are inferred
  from the exposed per-frame state. That is a weaker signal than a real event
  hook from the C++ store.

Fixed hyper-parameters (chosen on development seeds 0-9, a small sweep of
theta in {0.5, 0.7, 0.9} x h in {0.005, 0.02, 0.05, 0.1} on round-robin at
B in {0.5, 1}: criterion knowledge minus wrong-belief; theta = 0.7 / h = 0.02
were at or near the best for q0 = 0.9 and kept): **h = 0.02, theta = 0.7**,
prior mass on "no object" 0.1, P(nothing | on an object) = 0.1, the planning
accuracy q_plan of the VOI index = q0, give up after 6 inspections, settled =
2 votes at mean confidence 0.5. These were not touched after the fresh block
started.

### 2.4 Policies

Each picks one file per call under a token bucket of B calls per frame
(tokens accumulate, a call costs 1, capacity max(2, B)).

| policy | rule |
|---|---|
| `all` | every candidate file every frame; no budget (upper bound) |
| `none-memory` | budget B, round-robin order, every belief forgotten after each frame (the "no object files" strawman: prices the binding) |
| `random` | uniformly among candidates |
| `round-robin` | the file called least recently (never-called first) |
| `salience` | most salient first |
| `exploration` | the thesis behaviour: never-attended first, then longest-unattended, saliency within class |
| `identification` | the repository rule: least-inspected unsettled first, give up after 6 |
| `periodic-all` | recognise *every* file every k-th frame, k set by the budget (detect-every-k engineering baseline) |
| `voi` | myopic value of information per unit cost: expected reduction of the file's posterior entropy from one more call (mutual information between identity and outcome), ties by staleness. Needs a posterior, so not run on `majority`. |
| `voi-sal` | `voi` x saliency (bottom-up relevance weight) |

A `whittle` (restless-bandit) index was not built: under this belief the
hazard-relaxed entropy gain already grows with staleness, and a Whittle index
needs a planning model the pilot does not have. Listed as not done.

### 2.5 Metrics

Per scene, then averaged; the unit is the scene.

- **knowledge**: time-average over frames of the fraction of visible GT
  objects for which some active file covering them holds the correct claim.
- **wrong**: fraction of visible GT objects covered by a file with a
  confident wrong claim and by no file with the right one.
- **time to identify**: frames from onset to the first correct belief for late
  arrivals (censored at the end of their visible span); also fraction
  identified.
- **calls per frame**, pixels per frame, **claim precision** (correct among
  claims).
- **AUC**: knowledge vs budget over B in [0, 2] (0 at B = 0), divided by 2.
- Tracker facts: tracked fraction (GT objects with a covering file: the ceiling
  of knowledge), files per GT object, identity switches per GT track.

Statistics: paired bootstrap across scenes (`study_common.paired_bootstrap`).
Development seeds 0-9 (build and tune); **reported table: fresh seeds 6000-6029,
four cells each = 120 scenes per tracker**.

## 3. Predictions (written before the fresh block; not to be edited)

Written 2026-12-25 after looking at the development seeds (0-9) and before
generating any scene with seed >= 6000. I looked at the development results, so
these are informed guesses, not blind ones.

**P1 -- binding pays.** (a) With memory, knowledge at B = 0.25 is within 5
points of `all` on scenes where the tracker holds identity, (b) while
`none-memory` at the same B is far below the memory arms. Falsified if
`none-memory` is within 5 points of the memory arms, or if the memory arms are
more than 5 points below `all`.
*Expectation: (b) holds with a huge margin (none-memory knowledge near 0.03 vs
0.25-0.4). (a) fails.* At B = 0.25 with six to twelve live files a file is
recognised once every 25-50 frames, so most files have never been recognised;
`all` is unreachable by a factor of 4-10 in calls. P1 will be reported as it is
written (the 5-point clause on the slow six-object cell and, separately, on all
scenes); I expect it to fail, and the interesting number is the knowledge per
call instead.

**P2 -- allocation matters under tight budgets.** `voi` beats `round-robin` and
`periodic-all` in knowledge at B <= 0.5 by more than the paired CI, and the gap
shrinks to nothing at B >= 2. Falsified if `round-robin` or `periodic-all` ties
`voi` at B <= 0.5.
*Expectation: falsified at B = 0.1 and 0.25 (ties, all are in the regime of
first coverage and the files are exchangeable), a small `voi` win at B = 0.5,
and the gap does not shrink at B = 1-2 but is largest around B = 1.* The
development seeds show `round-robin` near-optimal at the lowest budgets; the
claim I expect to survive is the weaker one that entropy-driven allocation
helps once budget is enough to revisit files.

**P3 -- permanent majority memory accumulates confident errors; the
hazard posterior halves them at equal budget.** Falsified if the wrong-belief
rate of `posterior` is not at most half that of `majority` for the same policy
and budget.
*Expectation: falsified for `posterior` alone (hazard 0.02 trims wrong beliefs
by a few points but not by half; its knowledge is much higher, which is a
bigger effect than the error cut); likely confirmed for `posterior+reset`
(P3', same test) at budgets of 0.5 calls or more with `round-robin`.* The
mechanism is the identity switches of the tracker, so the effect should be
larger with the weak tracker and in fast cells.

**P4 -- onset objects.** `voi` / `identification` identify late arrivals sooner
than `round-robin` at B <= 0.5. Falsified if they do not by more than the CI.
*Expectation: `identification` is no sooner than `round-robin` beyond B = 0.5
(it gives up and stops calling), possibly sooner at B = 0.1-0.25; `voi` ties
`round-robin` at B <= 0.25 and is sooner at B = 0.5.* Mostly falsified as
stated.

Also expected, not part of the predictions: `salience` is poor (it
perseverates on the most salient file), `identification` plateaus (its settle /
give-up rule stops it calling files whose belief later goes stale),
`periodic-all` suffers from bursts at tight budgets, and on the weak tracker
all arms lose a similar amount rather than rank-changing.

## 4. Results

Fresh block: seeds 6000-6029 x four cells = 120 scenes per tracker, both
trackers, q0 in {0.6, 0.9}, all arms, budgets {0.1, 0.25, 0.5, 1, 2, 4}
(4 added to the suggested grid). Every number below is a mean over those 120
scenes unless stated. Full tables (every tracker x q0 x belief x metric, all
paired contrasts, AUCs): `results/recognition_scheduler/report_synthetic.md`
(gitignored), raw per-scene values in `raw_seed6000_n30.json`.

![knowledge vs calls](images/recognition_scheduler_knowledge_vs_calls.png)

### 4.1 Tracker facts (these bound everything)

| tracker / cell | tracked fraction | files per GT object | identity switches per GT track | active files / frame |
|---|---|---|---|---|
| strong n6-slow | 0.89 | 2.23 | 1.83 | 4.6 |
| strong n6-fast | 0.89 | 3.74 | 4.78 | 4.6 |
| strong n12-slow | 0.74 | 4.33 | 4.66 | 8.1 |
| strong n12-fast | 0.75 | 8.06 | 11.06 | 8.2 |
| strong, all | 0.82 | 4.59 | 5.58 | 6.4 |
| weak, all | 0.82 | about 8 | about 8 | 6.4 |
| MOT15 PETS09-S2L1 (strong / weak) | 0.39 / 0.41 | 20.4 / 18.1 | 23.5 / 22.8 | 19.2 / 19.7 |
| MOT15 TUD-Stadtmitte (strong / weak) | 0.23 / 0.26 | 12.1 / 6.9 | 13.2 / 9.1 | 10.1 / 10.7 |

Even the strong tracker fragments an object into 2-8 files over 120 frames;
"scenes where the tracker holds identity" are at best the slow six-object cell
(1.8 switches per track). On real pedestrians the saliency-segment object files
cover a quarter to two fifths of the GT people and fragment 7-20 fold.

### 4.2 Knowledge (strong tracker, q0 = 0.9, belief = posterior)

| policy | B=0.1 | B=0.25 | B=0.5 | B=1 | B=2 | B=4 |
|---|---|---|---|---|---|---|
| random | 0.134 | 0.279 | 0.426 | 0.548 | 0.650 | 0.725 |
| round-robin | 0.136 | 0.367 | 0.516 | 0.596 | 0.671 | 0.748 |
| salience | 0.106 | 0.157 | 0.210 | 0.255 | 0.279 | 0.290 |
| exploration | 0.137 | 0.364 | 0.515 | 0.598 | 0.670 | 0.749 |
| identification | 0.135 | 0.240 | 0.270 | 0.258 | 0.245 | 0.237 |
| voi | 0.136 | 0.373 | 0.566 | 0.691 | 0.755 | 0.791 |
| voi-sal | 0.140 | 0.365 | 0.561 | 0.686 | 0.755 | 0.791 |
| periodic-all | 0.098 | 0.304 | 0.458 | 0.560 | 0.649 | 0.734 |
| none-memory | 0.012 | 0.032 | 0.063 | 0.127 | 0.256 | 0.502 |
| all (6.4 calls / frame) | 0.782 | | | | | |

Same, **weak tracker**, q0 = 0.9: round-robin 0.115 / 0.287 / 0.412 / 0.511 /
0.603 / 0.706; voi 0.115 / 0.288 / 0.460 / 0.597 / 0.701 / 0.769; periodic-all
0.079 / 0.239 / 0.357 / 0.457 / 0.575 / 0.680; none-memory 0.012 / 0.032 /
0.064 / 0.128 / 0.256 / 0.502; all 0.758.

**q0 = 0.6, strong tracker**: round-robin 0.003 / 0.072 / 0.182 / 0.334 / 0.495 /
0.614; voi 0.003 / 0.065 / 0.218 / 0.446 / 0.647 / 0.735; none-memory 0.000
throughout (a single 0.6 x coverage call never reaches the 0.7 claim threshold);
all 0.682.

### 4.3 Belief model: knowledge and wrong-belief (strong tracker, q0 = 0.9)

Wrong-belief rate (fraction of visible objects covered by a confidently wrong
file and by no right one), round-robin:

| belief | B=0.1 | B=0.25 | B=0.5 | B=1 | B=2 | B=4 |
|---|---|---|---|---|---|---|
| majority | 0.010 | 0.100 | 0.206 | 0.294 | 0.319 | 0.325 |
| posterior | 0.062 | 0.130 | 0.167 | 0.158 | 0.153 | 0.179 |
| posterior+reset | 0.028 | 0.064 | 0.097 | 0.128 | 0.152 | 0.174 |

`all` (everything every frame): wrong 0.325 (majority), 0.185 (posterior),
0.187 (+reset); knowledge 0.65 / 0.77 / 0.77. Claim precision (correct among
claims) at B = 0.5, round-robin: majority 0.67, posterior 0.83, +reset 0.88
(weak tracker 0.51 / 0.73 / 0.85). `identification` + majority has the highest
wrong-belief rate of all (0.29 at B = 0.5, 0.41 at B = 4): it stops calling a
file the moment it is "settled", so a stale or wrong settling is never
revisited.

Caution on the "wrong" column: it is an absolute fraction, so an arm that
claims more also errs more. Posterior's wrong rate at B = 0.1 is higher than
majority's only because majority claims almost nothing there. In the fast
twelve-object cell the posterior's wrong rate (0.23 at B = 0.5, round-robin)
exceeds majority's (0.16): both are bad, the tracker switches faster than a
hazard of 0.02 forgets.

### 4.4 Time to identify late arrivals (frames; censored at end of visibility)

Strong tracker, q0 = 0.9, posterior:

| policy | B=0.1 | B=0.25 | B=0.5 | B=1 | B=2 | B=4 |
|---|---|---|---|---|---|---|
| round-robin | 34.1 | 13.9 | 6.1 | 4.9 | 2.7 | 1.5 |
| exploration | 26.0 | 13.4 | 6.0 | 5.0 | 2.7 | 1.2 |
| identification | 26.5 | 14.3 | 11.6 | 14.7 | 15.9 | 16.0 |
| voi | 34.1 | 13.2 | 5.8 | 2.9 | 1.0 | 0.4 |
| periodic-all | 32.5 | 14.9 | 10.8 | 7.5 | 3.5 | 1.8 |

(none-memory's low values at B >= 0.5 are an artefact of the metric: it
credits a fleeting correct claim on the frame of the call.) q0 = 0.6: round-robin
74.8 / 63.7 / 46.2 / 26.9 / 12.7 / 6.8; voi 74.8 / 58.6 / 36.7 / 13.8 / 3.6 /
1.3; identification 73.0 / 53.2 / 32.2 / 25.4 / 22.6 / 24.4.

### 4.5 Paired contrasts (strong, q0 = 0.9, posterior; mean [95% CI] over scenes)

| contrast (knowledge) | B=0.1 | B=0.25 | B=0.5 | B=1 | B=2 | B=4 |
|---|---|---|---|---|---|---|
| round-robin - none-memory | +0.124 [+0.113, +0.136] | +0.335 [+0.303, +0.367] | +0.453 [+0.425, +0.481] | +0.468 [+0.450, +0.487] | +0.414 [+0.404, +0.425] | +0.246 [+0.234, +0.260] |
| voi - round-robin | +0.000 [0.000, 0.000] | +0.006 [0.000, +0.011] | +0.050 [+0.040, +0.060] | +0.095 [+0.090, +0.100] | +0.084 [+0.078, +0.091] | +0.043 [+0.039, +0.048] |
| voi - periodic-all | +0.038 [+0.032, +0.044] | +0.069 [+0.058, +0.080] | +0.108 [+0.097, +0.120] | +0.130 [+0.124, +0.137] | +0.106 [+0.097, +0.115] | +0.058 [+0.051, +0.065] |
| voi - exploration | -0.001 [-0.005, +0.003] | +0.009 [0.000, +0.018] | +0.051 [+0.041, +0.061] | +0.092 [+0.087, +0.098] | +0.085 [+0.079, +0.091] | +0.042 [+0.037, +0.047] |
| voi - random | +0.002 [-0.004, +0.007] | +0.094 [+0.079, +0.108] | +0.140 [+0.128, +0.152] | +0.142 [+0.133, +0.152] | +0.105 [+0.097, +0.114] | +0.066 [+0.060, +0.073] |

Knowledge AUC over B in [0, 2] (strong, q0 = 0.9): voi/posterior 0.600,
round-robin/posterior 0.533, exploration 0.534, periodic-all 0.495,
identification/majority 0.457, round-robin/majority 0.436, none-memory 0.128.
Weak tracker: 0.521 / 0.456 / 0.456 / 0.411 / 0.316 / 0.277 / 0.128.

Per-cell (strong, q0 = 0.9): n6-slow: all 0.867; round-robin 0.586 at B = 0.25,
0.704 at 0.5, 0.813 at 2; voi 0.595 / 0.796 / 0.865; none-memory 0.044 at 0.25.
n12-fast: all 0.692; round-robin 0.167 / 0.314 / 0.507; voi 0.166 / 0.313 /
0.626.

### 4.6 Real video (MOT15, first 240 frames of PETS09-S2L1, all 179 of TUD-Stadtmitte; per clip, no CI)

q0 = 0.9, strong tracker, knowledge / wrong at B = 0.25, 0.5, 1, 2, 4:

| clip, policy (posterior) | 0.25 | 0.5 | 1 | 2 | 4 |
|---|---|---|---|---|---|
| PETS round-robin | 0.004/0.014 | 0.025/0.018 | 0.036/0.039 | 0.078/0.061 | 0.094/0.086 |
| PETS voi | 0.004/0.014 | 0.025/0.018 | 0.036/0.039 | 0.081/0.081 | 0.112/0.100 |
| PETS periodic-all | 0.029/0.030 | 0.061/0.060 | 0.074/0.062 | 0.089/0.090 | 0.137/0.085 |
| PETS exploration | 0.088/0.067 | 0.133/0.093 | 0.079/0.090 | 0.076/0.074 | 0.105/0.093 |
| PETS none-memory | 0.002/0.006 | 0.008/0.008 | 0.011/0.015 | 0.028/0.024 | 0.054/0.053 |
| TUD round-robin | 0.010/0.081 | 0.013/0.067 | 0.042/0.125 | 0.037/0.161 | 0.062/0.227 |
| TUD voi | 0.010/0.081 | 0.013/0.067 | 0.031/0.119 | 0.036/0.144 | 0.082/0.302 |
| TUD periodic-all | 0.026/0.148 | 0.043/0.182 | 0.042/0.243 | 0.060/0.241 | 0.062/0.262 |
| TUD none-memory | 0.003/0.029 | 0.007/0.020 | 0.012/0.042 | 0.021/0.087 | 0.060/0.222 |

`all` reaches only 0.24 (PETS) and 0.09 (TUD) knowledge with wrong rates 0.13 and
0.35. With 10-19 active files per frame and a tracker that covers a fraction of
the pedestrians and fragments the rest, every budget up to 4 calls/frame is
starved and the ranking of policies is not stable (exploration leads on PETS at
low B, periodic-all on both clips). On real video the *tracker*, not the
scheduler, is the bottleneck. The weak-tracker numbers are in `raw_mot.json`
(same picture).

## 5. Verdicts

**P1 (binding pays): half confirmed, half falsified.**
- (b) confirmed with a huge margin: at B = 0.25, `none-memory` is at 0.03
  knowledge versus 0.37 for round-robin with a posterior (+0.335 [0.303, 0.367]);
  the binding is worth a factor of about 10 at B = 0.25 and still +0.41 at
  B = 2. Even at B = 4 (0.67 of the files each frame) remembering adds +0.25.
- (a) falsified: at B = 0.25 the memory arms are 0.41 below `all` over all
  scenes (0.37 vs 0.78) and 0.28 below on the slow six-object cell, where the
  tracker is best (0.59 vs 0.87). As expected: at 0.25 calls per frame with 5-8
  live files most files have never been recognised once. `voi` at B = 2 gets
  within 0.00 of `all` on that cell (0.865 vs 0.867), i.e. about 1/3 of the
  calls (2 vs 4.6 per frame) for the same knowledge there; across all scenes
  B = 4 reaches 0.79 vs `all` 0.78 with 0.6 the calls.

**P2 (allocation matters at tight budgets): partly confirmed.**
- `voi` beats `periodic-all` at every B <= 0.5 by far more than the CI
  (+0.04 / +0.07 / +0.11): detect-every-k is a poor use of a small budget.
- `voi` ties `round-robin` and `exploration` at B = 0.1 and 0.25 (CI includes
  or touches 0), which falsifies the prediction as written; it wins at B = 0.5
  (+0.05 [0.04, 0.06]).
- The gap does not vanish as B grows; it peaks at B = 1 (+0.095) and is still
  +0.043 at B = 4. Falsified as written. Entropy-driven allocation pays once
  the budget is enough to revisit files, which is exactly when staleness under
  the hazard starts to matter. `voi-sal` = `voi` (saliency weighting added
  nothing), `salience` alone is the worst policy (perseveration), `random`
  loses 0.09-0.14 to `voi`.
- With the weak tracker the same ordering holds with smaller gaps.
  With q0 = 0.6 and the strong tracker `voi` loses nothing at B <= 0.25 (0.065
  vs 0.072) and wins big at B >= 1 (0.45 vs 0.33).

**P3 (permanent majority accumulates confident errors): confirmed for the
mechanism, not for the posterior alone.**
- Majority wrong-belief grows monotonically with budget (0.10 -> 0.33) and
  exceeds the `all` posterior's 0.19; `identification`+majority is worst
  (0.41). Permanence is a real failure mode.
- Posterior (hazard 0.02) halves it at B >= 2 (0.153 vs 0.319, ratio 0.48) but
  not at B = 0.5-1 (ratios 0.81, 0.54) and is *worse* at B <= 0.25 (more
  claims). Falsified as written for `posterior` alone.
- Posterior+reset (inferred discontinuities) halves it at B = 0.5, 1, 2
  (0.097 vs 0.206, 0.128 vs 0.294, 0.152 vs 0.319; ratios 0.47, 0.44, 0.48),
  not at 0.25 (0.64) or 4 (0.54). Largely confirmed for B in 0.5-2.
- The bigger effect is on *knowledge*: the posterior is +0.08 to +0.14 above
  majority at every budget, and claim precision is 0.83-0.88 vs 0.67.
- Residual: even with `all` calls the best arm still has ~0.19 wrong and 0.18
  missing because the tracker's files cover several objects or switch faster
  than a posterior can notice.

**P4 (onset objects): mostly falsified at q0 = 0.9, partly confirmed at q0 = 0.6.**
- q0 = 0.9, strong tracker: `voi` is sooner than round-robin by 0.6 frames at
  B = 0.25 and not distinguishable at 0.5 (-0.3 [-1.0, +0.5]); it is clearly
  sooner only from B = 1 (-2.0 frames). `identification` is sooner at B = 0.1
  (-7.6) and then *later* from B = 0.5 (+5.5 frames, +14.6 at B = 4): it gives
  up on files after 6 inspections and stops. Falsified at the stated budgets.
- q0 = 0.6 (a harder recogniser): `voi` is -5.1 / -9.4 frames faster at B =
  0.25 / 0.5 and `identification` -10.5 / -14.0, as predicted; `identification`
  reverses beyond B = 1.

## 6. What this implies for the C++ system

Which of the four candidate changes the data support:

1. **Posterior-with-forgetting label memory: supported, the clearest result.**
   Replacing the count-majority with a Bayesian belief that counts negative
   evidence and relaxes toward the prior at a small hazard raises knowledge by
   0.08-0.14 at every budget and cuts wrong beliefs (with resets) by about half
   at 0.5-2 calls/frame. It is cheap (a vector per file) and `Identification`'s
   settled/give-up rule should read the posterior, not the vote count: that
   rule is the worst arm in the whole table once the tracker switches
   identities (SYS-3).
2. **Binding results to object files at all: supported, strongly** (10x at
   B = 0.25). This is the core idea, and it holds only to the extent the file
   tracks one object.
3. **Tracker-event resets: supported with a caveat.** Resets inferred from
   gap / size / jump discontinuities already halve the errors, so a real event
   from `ObjectFileStore` (merge, revival, re-identification, duplicate fold:
   SYS-2) should help at least as much. The C++ store should expose those events
   to the label memory. I did not test events the trace does not expose.
   *Since (2027-01):* the store reports them and the replay can use them
   (`--events real`). On development seeds the store's own bookkeeping events
   cut wrong beliefs by less than the inferred rule did. With the box jumps of
   that rule reported as events too, a reset at every event does what the
   inferred rule did (`docs/IDENTITY_CORE.md`, exploratory).
4. **A scheduler interface (choose which file to recognise under a budget):
   supported only moderately.** An entropy-gain index beats the simple
   recency rule by 0.05-0.10 knowledge at B = 0.5-2 and beats detect-every-k
   by 0.04-0.13 at every budget, but at B <= 0.25 nothing beats round-robin.
   The cheapest winning design is a `Scheduler` that takes the files' beliefs
   and returns a file; the default round-robin/recency rule captures most of the
   value. Saliency as a relevance weight added nothing here (no task value
   differs between objects in the simulation; this is not evidence against
   task-value weighting).
5. **An embedding for re-identification: not tested; the data point toward
   it.** The residual error of the best arm is the tracker: 2-8 files per object
   on synthetic scenes, 7-20 on MOT15. A call that returns an identity can
   itself be used to *merge or split* files, which this pilot does not do.

The single most important implication: **the identity memory is worth more
than the scheduler, and its quality is capped by the tracker.** Fix the
label-memory semantics (posterior with forgetting, reset on tracker events,
merge propagation) first; spend scheduler effort second; the real-video result
says tracker fragmentation is the next bottleneck.

## 7. Limits

- One simulated component. The recogniser is better behaved than any real one
  (independent errors, calibrated confidence, closed known gallery, no
  look-alike confusion). The VOI index uses the recogniser's nominal q0 as its
  plan, so it is advantaged by a perfectly known confusion model.
- Synthetic scenes are flat-coloured discs; the tracker facts there say little
  about real tracking. Two real clips, prefix only, per-clip numbers.
- "Tracker holds identity" never really held: no cell has fewer than 1.8
  switches per GT track, so P1(a) could not be tested on a faithful tracker.
- Tracker "strong" was chosen on two development seeds by identity
  statistics; "weak" is the position-only ablation, not the thesis rule.
- Resets use signals inferred from state, not tracker events.
- `knowledge` and `wrong` use a fixed claim threshold (0.7) for the posterior
  and the LabelMemory's settled rule for the majority; the arms do not claim
  at equal rates, so wrong-belief rates are not comparable without the
  precision numbers.
- Hyper-parameters were swept on 80 development scenes using round-robin only
  and not re-tuned per policy or belief.
- Time-to-identify is first-ever-correct and so flatters low-call arms that
  happen to be right once.
- Cost is one unit per call; the pixels-per-frame values are in the summary
  but not analysed. Calls on large merged blobs cost more pixels than calls
  on a disc.
- The offline premise (no feedback on the tracker) holds only because
  recognition does not alter priorities in these configs. A deployed
  scheduler that feeds object value back into stage 1 breaks the premise.

## 8. Not done

- Whittle / restless-bandit index; a non-myopic value of information.
- A task-value-weighted relevance (all objects were equally relevant).
- Pixel-weighted cost analysis; scheduler experiment with a real processor
  (HOG, DNN) replacing the simulated recogniser.
- Using the recogniser's answers to repair the tracker (merge/split).
- Statistics beyond a scene-paired bootstrap: no multiplicity correction
  across the many contrasts reported.
- MOT15 beyond two clip prefixes.
- Weak-tracker per-cell tables (in the report file only).

## 9. Reproduce

```bash
eval/.venv/bin/python eval/recognition_scheduler.py --binary build/attention \
    --seed0 6000 --seeds 30 --mot data/MOT15/2DMOT2015/train --mot-frames 240 \
    --out results/recognition_scheduler
eval/.venv/bin/python eval/recognition_scheduler.py \
    --report results/recognition_scheduler/raw_seed6000_n30.json \
    --figure docs/images/recognition_scheduler_knowledge_vs_calls.png
```

(Track extraction is about 240 C++ runs, cached under
`results/recognition_scheduler/tracks`; replay takes a few minutes. Smoke:
`recognition_scheduler.py --check`; the offline-replay premise:
`--verify-independence`; tracker choice: `--dev-trackers`.)
