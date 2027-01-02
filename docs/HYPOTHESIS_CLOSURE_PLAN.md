# Hypothesis closure plan (2026-09-19)

*Follows `docs/CRITICAL_REVIEW_2026-09.md`. The review's central finding: seven
hypotheses are open and only one sub-result (H5 synthetic) meets the roadmap's
own bar. This plan opens nothing new. Each hypothesis gets one confirmatory
run and leaves with a verdict — **supported**, **refuted**, **supported under
a named condition**, or **parked** with the reason written down.*

## Which track each hypothesis belongs to

The project has two goals (ADR-0005, proposed): a **replication** of the
dissertation — finite, done when the dossier is written — and a **modern
system** on its core ideas — open-ended, judged by usefulness. Each hypothesis
belongs to one, and that decides which profile it runs and what its verdict
means:

| Track | Question | Hypotheses | Runs on |
|---|---|---|---|
| Replication | "Was the thesis right?" | H1 (the thesis's central claim), H4 (are its scanpaths plausible?), M10 (its findings, figure by figure) | the thesis profile — since 2026-09-20 with the thesis's own colour, eccentricity and exclusivity |
| Modern | "Is this useful today?" | H2, H5, H6, H7 | whatever works best; the thesis profile is one arm |
| Parked | | H3 | — |

Closing the replication track ends it: tag, freeze, stop. Closing a
modern-track hypothesis only ends *that question*; the system keeps moving.

## Rules for every confirmatory run

1. **Frozen config, fresh seeds.** Mechanisms and knobs are tuned on *dev
   seeds* (0–9) only. The confirmatory run uses *test seeds* 1000 … 1000+n−1,
   touched once, with the config committed beforehand.
   *Since January 2027 a program checks this:* the blocks in use are in
   `eval/seed_registry.json`, a confirmatory experiment claims a block that
   nothing has used and commits the claim, and a study run with
   `--confirmatory NAME` accepts only those seeds and only a committed
   checkout (`eval/README.md`, "Scene seeds").
2. **Prediction first.** A short block in the study doc before the run:
   expected ordering, what would refute it, the analysis. Template: the
   full-resolution DAVIS block in `docs/VLM_VIDEO.md`.
3. **Paired statistics over the independent unit.** All arms see the same
   scenes/items, so report the *paired* difference with a bootstrap interval,
   resampling **scenes** (or images), never questions within a scene.
   `eval/study_common.py` gets `paired_bootstrap(a, b)`; with a unit test.
4. **n ≥ 20** units per cell (30 where it is cheap: everything synthetic).
5. **One external or trivial baseline, and one strengthened loser.** Before
   building a mechanism for the arm we like, run the dumbest thing that could
   explain the effect, and give the arm we expect to lose its best version.
6. **One command reproduces the table**; rows carry git SHA + config hash.
7. **The README quotes a number only after its confirmatory run.**

## Rules for every new experiment

Added in January 2027. They hold for exploratory work too, because each would
have caught a finding of the December 2026 review before it was published
(`docs/STATUS.md`, the rows marked "Audit 2026-12"). They sharpen rule 5.

8. **A chance floor at an identical budget.** One arm chooses at random and
   spends exactly what the model's arm spends: as many regions of the same
   size, as many fixations, as many recogniser calls. *What it would have
   caught:* in H2 the saliency segments were worse regions for a person
   detector than random windows of the same size on two of six clips
   (`docs/H2_CONTROLS_REDONE.md`).
9. **The plainest engineering baseline, tuned as carefully as the model's own
   arm.** Whatever a practitioner would try first, with its parameters swept
   on the development seeds like the model's. *What it would have caught:* the
   first H1 headline came mostly from hand-set radii of the spatial tag
   (`docs/H1_ROBUSTNESS.md`), a background-subtraction blob gates a detector
   better than saliency (H2), and a colour hash matches object files wherever
   colour identifies the object (`docs/H7_BASELINES.md`).
10. **An oracle.** One arm uses the ground truth to do the best that can be
    done, so that the distance to it is known. *What it would have caught:*
    where the H1 arms already stand between the random floor and the best
    possible (`docs/H1_ROBUSTNESS.md`), and how little perfect objects add on
    real video (`docs/H9_ORACLE.md`).
11. **The controller's cost on the same axis as the saving it buys.** If the
    claim is a saving (pixels, calls, tokens, milliseconds), the cost of
    deciding is counted in the same unit. *What it would have caught:* at the
    time of the H2 study the attention pipeline cost about ten times the
    detector pass it gated (`docs/H2_CONTROLS_REDONE.md`).
12. **In synthetic scenes, identity is not readable from appearance.** If
    every object has a colour of its own, any memory keyed on colour is an
    identity memory, and the experiment cannot tell tracking from looking.
    Scenes for an identity claim repeat colours
    (`tools/make_dynamic_scene.py --colours`). *What it would have caught:*
    H7 as first reported (`docs/H7_BASELINES.md`).

A claim in the seed registry states, before the run, where the prediction is
written (rule 2) and how the experiment answers rules 8 to 12. The run prints
the claim when it starts and stores it with its results.

## What needs what

| Work | VLM / API key | Dataset download | Compute |
|---|---|---|---|
| H1 confirmatory | no | no (synthetic) | minutes–1 h, CPU |
| H7 model-free part (mock = legibility oracle) | no | no | minutes |
| H7 with Qwen | local Ollama, no key | no | hours, unattended |
| H6 coverage@K experiments (model-free) | no | V\*Bench (on disk) | ~10 min per arm |
| H6 full V\*Bench + budget sweep, HR-Bench rerun | local Ollama, no key | on disk | hours, unattended |
| H4 / M11 human scanpaths | **no** | **MIT1003: 3 zips, ~1 GB** (`ALLSTIMULI`, `ALLFIXATIONMAPS`, `DATA`) | ~1 h CPU; DeepGaze arm optional (torch + weights) |
| M10 replication dossier | **no** | **no** — thesis text (local) + the binary + synthetic stimuli | CPU only |
| H2 controls | no | no (vtest in repo; DAVIS on disk) | minutes |
| H5 control | no | COCO-Search18 (on disk) | ~15 min |

Nothing in this plan needs an API key. Only H6/H7's real-VLM rows need the
local model.

## The runs

### H1 — object-based vs space-based IOR *(replication track; the centerpiece; do first)*

*Precondition (new):* decide the second-stage profile. `configs/attend*.yaml`
still run the Itti-style `color`; a replication-track H1 should run the thesis
features (`color-munsell`, exclusivity). Checked 2026-09-20: the H7 mock result
is unchanged by the eccentricity port, so stage 2 is not sensitive to it — but
the confirmatory run should be on the profile the paper will describe.

- **Instrument fixes:** `eval/dynamic_ior.py --seeds N --seed0 S` with the
  regime presets (standard / fast / occlusion) and paired intervals; a revisit
  metric that does not saturate once coverage is complete (*redundant-revisit
  rate over the whole video*: share of fixations on an object attended within
  the last *T* frames while another has been unattended longer); off-object
  fixations counted, not dropped.
- **Arms:** greedy · spatial-ior · **motion-compensated spatial-ior** (shift
  the inhibition map by the attended cluster's velocity — the strengthened
  loser) · object-ior (thesis) · object-ior + aids · object-ior + persistent
  identity · object-ior with ground-truth identity (ceiling).
- **Prediction to write down:** object-ior + persistent identity beats plain
  spatial-ior on latency in *fast*; ties in *standard*; **does not beat
  motion-compensated spatial-ior anywhere** unless identity is near-perfect.
  Refuted if it beats the compensated baseline at p < 0.05 paired in any
  regime.
- **Second figure (the paper-B figure):** object-IOR advantage vs measured
  ID-switch rate across the tracker ladder (thesis → +motion → +appearance →
  persistent → kalman-mot → ground truth). Turns "only as good as its tracker"
  into a dose–response curve, and finally uses the M10b backends.
- **Verdict forms:** "supported under condition: ID-switches < x per object
  per 100 frames" or "refuted: a spatial baseline with motion compensation
  matches it".

### H7 — object files as a video token cache *(modern track)*

- **Model-free first** (mock, 30 test seeds, frozen `attend_proto.yaml`):
  arms frames-uniform · random crops · **colour-keyed dedup** (one crop per
  new colour cluster; no object files) · space-ior with **decaying** location
  memory (radius × decay tuned on dev seeds) · object-ior · gtid · oracle.
- **The discriminating stimulus:** `--same-colour` scenes (all disks one
  colour, question keyed by code position/order of arrival or by a per-disk
  glyph), where an appearance hash cannot carry identity and spatiotemporal
  continuity must. This is the experiment that makes H7 about *object files*.
- **Then Qwen** on the arms that survive, same 30 seeds.
- **Prediction:** on distinct-colour scenes colour-keyed dedup ≈ object-ior
  (both near oracle); on same-colour scenes object-ior > colour-keyed and
  > decaying-location; the gap shrinks with ID-switch rate. Refuted if
  decaying-location ties object-ior on same-colour scenes.
- **Real video** stays open as a separate question (paper A go/no-go): first a
  *model-free legibility check* on a candidate benchmark (HRVideoBench,
  EgoTextVQA, SoccerNet-GSR) — does uniform downsampling at budget destroy the
  evidence region? — and only then VLM time.

### H6 — attention as a VLM token budget (stills) *(modern track)*

- ~~Rerun the HR-Bench pilot with the option order fixed~~ — done 2026-09-19
  (uniform fell 0.80 → 0.50 on "cross": the bias was real). The full 200-item
  splits remain; the 8K run needs the machine to itself (a 27B model plus 8K
  images was stopped once for low memory — `--resume` picks up).
- **Model-free coverage@K on all 191 V\*Bench items**, per crop source, against
  a **random-fixation baseline** — a permanent arm of `eval/vlm_frontend.py`
  since 2026-09-20 (`fovea-random`, plus the chance level of target coverage in
  every summary). First measurement (2026-09-19): the current pipeline
  equals random (top-3 0.068 vs 0.069), so the bottom-up `fovea` arm has been
  random crops. Second measurement, after the feature port: `default.yaml`
  still at chance, **`thesis.yaml` at about twice chance** (top-10 0.39 vs 0.22,
  +0.17 [+0.11, +0.24]) — so bottom-up is weak, not worthless. Sources to test,
  in order: the one-at-a-time ablation between the two profiles (colour feature
  / exclusivity / selection) → tiled native-resolution saliency with
  the stage-1 defects fixed → open-vocabulary detector → text/face features
  (`docs/FEATURE_ASSESSMENT.md`). This is where new saliency features are
  evaluated, without VLM cost.
- Full V\*Bench with Qwen: full-res · uniform · fovea (best bottom-up source) ·
  fovea-td · oracle, at **three budgets** (the roadmap's curve), paired by item.
- **Verdict forms:** "refuted for bottom-up sources (coverage ≤ random + ε);
  supported for question-conditioned sources at budgets ≤ b" — or plain
  refuted. Either is publishable next to the oracle ceiling.

### H4 — scanpaths vs humans (M11) *(replication track)*

Download MIT1003 → rebase `module/scanpath-human` → run
`eval/scanpath_vs_human.py --mit1003` → table on the floor↔ceiling axis, the
WTA-vs-object-file readout ablation → merge. Add the stage-1 face channel
ablation when the real run happens (standing reminder).

### H2, H5 — one control each, then close

- **H2:** random-ROI and frame-difference-ROI gating at the same pixel budget
  on vtest; per-track recovery instead of per-detection. Verdict wording drops
  "near-full-frame": *"recovers x% of tracks at y% of pixels; z points above a
  motion-gated baseline"* (or not).
- **H5:** pooled, category-agnostic prior as a control; random sample of
  validation trials instead of the first 150. If the pooled prior recovers most
  of the gain, the finding is centre bias.

### H3 — park

No stereo-video work is planned; mark H3 and M15 *deferred* in the roadmap.

## Order (revised 2026-09-20 after the ADR-0005 decisions)

Replication track — finite; close it and freeze it:

1. ~~H1 confirmatory run~~ — **done 2026-09-21. Verdict: supported** —
   latency and sustained coverage, every regime, against the motion-compensated
   baseline too; coverage no difference (`docs/DYNAMIC_IOR_STUDY.md`, "The
   re-run"). The first run (2026-09-20) was taken with a defective symmetry
   feature and is superseded.
   Left for the dossier: the tracker dose–response figure (advantage vs
   ID-switch rate, with `kalman-mot`), the Abb. 6.14 scenario.
2. ~~M11~~ — **done 2026-09-21** (H4, all 1003 MIT1003 stimuli): above random
   weakly, not above centre, no stage-2 ordering benefit on stills; ScanMatch
   shown to be uninformative on this dataset (`docs/SCANPATH_VS_HUMAN.md`).
3. ~~M10 replication dossier~~ — **first version done 2026-09-20**
   (`docs/replication/REPLICATION_DOSSIER.md`): eccentricity, colour contrast
   and exclusivity replicate; **symmetry diverges** (responds around objects,
   not on them).
3a. ~~Port the symmetry combination step from the original~~ — **done
   2026-09-21**; the dossier's symmetry rows now replicate. H1 (fresh seeds
   2000–2029) and M11 re-run with it. ~~Then the stereo experiments~~ — done
   2026-09-21: all five stereo findings (Abb. 5.28–5.32) replicate. ~~The field
   dynamics~~ — done 2026-09-21: Abb. 6.4–6.10 replicate with the dissertation
   system's own field parameters (the port had used the wrong ones; the thesis
   profile now has them). ~~Decide the open parameter questions~~ — decided
   2026-09-21: the thesis text's values are the profile, the system's
   (`esab2.C`) a runnable sibling (`configs/thesis/*_esab2.yaml`); compared on
   every model-free benchmark — no decisive difference, the text slightly ahead,
   **H1 holds under both** on a third seed block. ~~The stereo variance
   threshold~~ — checked on three Middlebury pairs with ground truth: a low
   threshold is best, the default (3.0) stays; 82–85% of disparities correct on
   real imagery. **Nothing is left before the `replication-v1` tag.**
4. Tag `replication-v1`, freeze the thesis goldens.

Modern track — optimise first, then confirm once:

1. **Stage-1 optimisation, measured model-free** against chance
   (`eval/coverage_table.py`) and validated on COCO-Search18. Done so far: the
   ablation and the choice of base (`configs/modern.yaml`), plateau-aware NMS,
   `--tiles`. Next: tiling result → an open-vocabulary detector as the top-down
   source → text / face features (docs/FEATURE_ASSESSMENT.md, Part 3).
2. **H6**: full V\*Bench with the best crop source, three budgets, `fovea-random`
   as the floor; HR-Bench at full size.
3. **H7 confirmatory** — *after* step 1, on the optimised system, so it is
   confirmed once: baselines (colour-keyed dedup, decaying location memory,
   random crops), same-coloured scenes, 30 fresh seeds, then Qwen.
4. H2 / H5 controls.

Both: `docs/STATUS.md` — one table (hypothesis · track · verdict · n · date of
confirmatory run · doc) that the README links instead of restating numbers.
