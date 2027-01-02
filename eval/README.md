# Evaluation layer

Python-side evaluation for the attention framework (roadmap M4). Consumes
only the interchange format (`docs/INTERCHANGE_FORMAT.md`) — a result JSON
plus its sibling 16-bit saliency PNG — so C++ pipelines and Python models are
compared identically.

## Setup

```bash
python3 -m venv eval/.venv
eval/.venv/bin/pip install -r eval/requirements.txt
```

CTest picks up `eval/.venv` automatically for the Python unit tests;
`compare_scanpaths.py` needs no dependencies and runs with any python3.

## Usage

```bash
# Loose behavioral equivalence of two results (used by the golden tests)
python3 eval/compare_scanpaths.py golden.json actual.json

# Behavioural expectations instead of a golden, where the focus is left to chance
python3 eval/check_scanpath.py scanpath.json --frames 3 --object-near 150,100

# Full comparison report: reference result vs. one or more others
eval/.venv/bin/python -m attention_eval.report \
    results/classic/result.json results/modern/result.json \
    --names classic modern
```

The report contains per-result stats, map metrics against the reference
(CC, SIM, KL), NSS/AUC-Judd of each map against the reference fixations, and
scanpath agreement (matched fraction, mean distance, gridded Levenshtein).

## Modern models and benchmarking (M7)

Modern saliency models emit the same interchange format as the C++ pipeline,
so they are drop-in peers of the thesis model:

```bash
# Run a modern model on an image (writes JSON + 16-bit PNG)
eval/.venv/bin/python -m attention_eval.models spectral-residual img.png --emit-json out.json
eval/.venv/bin/python -m attention_eval.models --list

# Benchmark: the C++ thesis model vs modern models, cross-model over an image set
eval/.venv/bin/python -m attention_eval.benchmark \
    --images data/test_images \
    --out results/bench \
    --model cpp:build/attention:configs/thesis/thesis.yaml=thesis \
    --model spectral-residual --model center-bias --reference thesis

# Or against a public fixation dataset (ground truth), once downloaded
eval/.venv/bin/python -m attention_eval.benchmark --dataset mit1003 \
    --out results/bench --model spectral-residual --model center-bias

# Regenerate the "thesis, 20 years later" report + montage in docs/
cd eval && .venv/bin/python report_thesis_vs_modern.py
```

## What a study records about itself

Every study writes a `provenance` object into its summary
(`run_provenance.py`): the checkout's git revision and whether it had local
changes, the command line (home directory as `~`), every seed argument, the
SHA-256 of each profile file passed, and the revision and build the binary
reports with `--version`. The binary's own outputs carry the resolved
configuration and its hash (`docs/INTERCHANGE_FORMAT.md`, "Provenance").

The same record goes into `<out>/provenance.json`, the history of the output
directory: a fresh run starts it, and a run that continues earlier work adds
to it. The summary holds the record of the invocation that wrote the summary;
what computed the results it was built from is in the history.

`--resume` keeps results from an earlier invocation. If the binary or a profile
differs from the ones that wrote them, the study stops and says what changed.
`--allow-mixed-resume` continues anyway and records the mix in the history.
A directory with results but no history (written before January 2027) is
resumed with a note.

Three studies reuse earlier work without a flag: `h7_baselines.py` (its stages
are separate commands), `dynamic_ior_robustness.py` (scores cached per scene,
`report` a command of its own) and `recognition_scheduler.py` (cached tracks).
They do not stop on a changed binary or profile. They print a note and record
the change as `mixed_resume`.

## Scene seeds: what is spent, and how a confirmatory run gets fresh ones

Every synthetic scene comes from `tools/make_dynamic_scene.py`, and a scene is
its seed. The bar for a confirmatory result asks for fresh seeds, touched once
(`docs/HYPOTHESIS_CLOSURE_PLAN.md`). `seed_registry.py` checks that.

The ledger is `seed_registry.json`, a tracked file. `eval/seed_registry.py`
prints it. A block of seeds is in one of three states:

| State | Meaning | An exploratory run | A confirmatory run |
|---|---|---|---|
| `development` | Free for tuning and smoke tests (0 to 999) | runs | refused |
| `spent` | A run has used them and its results were looked at | runs | refused |
| `reserved` | Claimed by a confirmatory experiment that is not closed | refused | runs, if it is that experiment |
| in no block | Nobody has recorded a use | runs, with a note | refused |

A confirmatory experiment takes three steps. The first and the last change the
ledger and are commits:

```bash
# 1. Claim a block nothing has used. Every answer is required; "n/a: <reason>" is an answer.
eval/seed_registry.py claim --experiment h1-rerun --count 30 \
    --purpose "object-based against space-based inhibition, three regimes" \
    --prediction docs/H1_RERUN.md \
    --chance-floor "random object at the same number of fixations" \
    --baseline "spatial tag, radius tuned on development seeds" \
    --oracle "stalest-first on the ground truth" \
    --cost "n/a: no claim about compute" \
    --identity "n/a: the measure does not read identity"
git commit eval/seed_registry.json docs/H1_RERUN.md

# 2. Run. The study accepts only the seeds of that claim.
eval/dynamic_ior.py --regime all --seeds 30 --seed0 10000 --confirmatory h1-rerun --out results/h1_rerun

# 3. Close: the block is spent, the write-up is named.
eval/seed_registry.py close --experiment h1-rerun --doc docs/H1_RERUN.md
git commit eval/seed_registry.json
```

- **What `claim` refuses:** a block that overlaps any block of the ledger; a
  block whose seeds appear in local outputs (every scene's `gt.json` carries
  its seed, and a study's `provenance.json` the blocks it asked for, or its
  seed arguments if it was written before the ledger existed; `claim` reads
  `results/` of every working tree of the repository and any `--results DIR`);
  fewer than 20 seeds; a prediction file that does not exist; a missing
  answer. Without `--first` it takes the next free thousand.
- **What `--confirmatory NAME` refuses:** a seed outside the claim, with the
  reason for each part (development, spent, another experiment's, not
  claimed); a checkout with uncommitted changes to tracked files; a prediction
  file that is not committed; a binary built from a tree with uncommitted
  changes, or from a revision whose C++ sources differ from the checkout's.
  The revision in the outputs then contains the claim, the prediction and the
  code that ran. A refused run writes nothing. A study that tunes and confirms
  in one invocation (`h7_baselines.py --stage all`, `dynamic_ior_robustness.py
  all`) may use development seeds for the tuning part.
- **What a run records:** the `seed_registry` entry of its provenance: the
  blocks it asked for, the experiment, and for a confirmatory run the claim
  with its answers. The claim is also printed when the run starts.
- **The generator applies the same rule to every scene**, for scripts that do
  not go through a study: a reserved seed is generated only with
  `--experiment NAME` (the studies pass it in `$ATTENTION_EXPERIMENT`), and the
  scene's `gt.json` then names the experiment.
- **After an exploratory run on seeds in no block**, record them:
  `eval/seed_registry.py spend --first 8000 --count 10 --used-by "what ran"`.
  `eval/seed_registry.py scan results/` lists the seeds that outputs name and
  exits with status 1 if some are in no block.

The studies with `--confirmatory`: `dynamic_ior.py`,
`dynamic_ior_robustness.py`, `h7_baselines.py`, `recognition_scheduler.py`,
`vlm_video.py`. `priority_search.py` always runs development seeds.

What the registry does not do:

- It covers generated scenes. The data sets that studies have used are listed
  in the same file and are not checked by any program.
- It does not know what was looked at. A second confirmatory run of an open
  experiment is accepted, because an experiment may be several invocations.
  Closing it ends that.
- A claim finds earlier use in the ledger and in outputs it can read. A run
  whose outputs were deleted, or were written outside `results/` and not named
  with `--results`, and which nobody recorded with `spend`, is invisible to it.
- The ledger is a text file. It stops accidents, not intent.

## Modules

- `attention_eval.io` — load interchange results (JSON + 16-bit PNG map)
- `attention_eval.metrics` — AUC-Judd, NSS, CC, SIM, KL
- `attention_eval.scanpath` — fixation matching, gridded Levenshtein
- `attention_eval.report` — single-set comparison report CLI
- `attention_eval.models` — modern saliency models (spectral-residual,
  center-bias; torch-gated DeepGaze IIE adapter) emitting the interchange format
- `attention_eval.benchmark` — run models over an image set, aggregate
  cross-model or against ground-truth fixations
- `attention_eval.plots` — saliency montage + metric bar charts (matplotlib,
  optional)
- `datasets/mit1003.py`, `datasets/middlebury.py`, `datasets/davis2017.py`,
  `datasets/cocosearch18.py`, `datasets/vstar.py`, `datasets/hrbench.py`,
  `datasets/cat2000.py` — dataset adapters (download instructions inside; the
  DAVIS adapter carries the hand-curated person↔object-id map used by the H2
  study; COCO-Search18 feeds the M17 search study; V\*Bench and HR-Bench feed
  the M18 VLM front-end; MIT1003 + CAT2000 feed the M11 human-scanpath study)
- `attention_eval.readout` — generic WTA+IOR scanpath readout + stochastic
  sampler over any interchange saliency map (M11)
- `dynamic_ior.py` — the M12 dynamic-IOR study (H1), one command per scene
- `gated_recognition.py`, `plot_gated_recognition.py` — the M13
  gated-recognition study (H2): gated vs full-frame detection, accuracy vs
  compute (see `docs/GATED_RECOGNITION.md`)
- `priority_search.py`, `coco_search.py` — the M17 priority-map study (H5):
  synthetic search ablation + COCO-Search18 external validity (see
  `docs/PRIORITY_MAP.md`)
- `vlm_backends.py`, `vlm_frontend.py`, `plot_vlm_frontend.py` — the M18 VLM
  front-end study (H6): attention as a VLM token-budget allocator, backend-
  agnostic (local Ollama/Qwen default, Claude pluggable, mock for CI); see
  `docs/VLM_FRONT_END.md`
- `scanpath_vs_human.py` — the M11 human-scanpath study (H4): the thesis model
  on the floor↔ceiling axis via MultiMatch/ScanMatch; see
  `docs/SCANPATH_VS_HUMAN.md`
- `study_common.py` — shared study helpers (bootstrap CIs)
- `run_provenance.py` — what a study records about itself, and the check on
  `--resume`
- `seed_registry.py`, `seed_registry.json` — the ledger of scene seeds and the
  check behind `--confirmatory`

Run the tests: `cd eval && .venv/bin/python -m unittest discover -s tests`
