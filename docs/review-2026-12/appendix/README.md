# Appendix: raw audit notes and scripts

These are the working notes of the subagents that read the code and the
literature on 2026-12-25, kept unedited so that every claim in the main
documents can be traced. They are terse and were written before the claims were
checked. **Where a main document and a note disagree, the main document is
right**; the corrections known at the time of writing are listed below.

| File | Scope | Method |
|---|---|---|
| [01_bugs_system.md](01_bugs_system.md) | Second stage: object files, tracking, behaviours, processors | reading only |
| [02_bugs_core.md](02_bugs_core.md) | Fusion, selection, pipeline, config, I/O, CLI | reading only |
| [03_features_perf.md](03_features_perf.md) | Feature extractors and the per-frame compute path | reading only; **all timings are estimates** |
| [04_eval_python.md](04_eval_python.md) | Python evaluation layer and study scripts | reading, plus small probes of metrics and parsers |
| [05_hypothesis_coupling.md](05_hypothesis_coupling.md) | Hypothesis-to-experiment chains for H1 to H10 | reading of scripts and write-ups; no number recomputed |
| [06_architecture.md](06_architecture.md) | Design and architecture | reading only |
| [07_lit_vlm_efficiency.md](07_lit_vlm_efficiency.md) | Literature: token budgets, zooming, video memory | web search; many numbers from snippets |
| [08_lit_attention_objects.md](08_lit_attention_objects.md) | Literature: saliency, scanpaths, tracking, budgeted perception | web search; many numbers from snippets |
| [09_lit_verification_and_gaps.md](09_lit_verification_and_gaps.md) | Verification of the load-bearing claims of 07 and 08, and gaps | primary pages re-opened |

All line numbers refer to the tree at `c44a261`.

## Corrections to the notes

| Note | Statement | Correction |
|---|---|---|
| 01, SYS-1 | "Proof: run …" (not run by the note's author) | Run. Confirmed: three configurations give identical scanpaths. [BUGS.md](../BUGS.md) 1.1 |
| 02, CORE-1 | Confirmed by reading | Run. Confirmed, and located: the Itti-Koch features stretch noise internally, fusion stretches it for every profile. [BUGS.md](../BUGS.md) 1.2 |
| 03 | Timings throughout | Estimates. The measured figures are in [PERFORMANCE.md](../PERFORMANCE.md) |
| 04, EVAL-1 | Suspect | Confirmed: 97% of first fixations are on the cross. The effect on the H4 verdict is small (−0.101 → −0.083). [BUGS.md](../BUGS.md) 1.3 |
| 04, EVAL-6 | V\*Bench labels suspected to be nearly all "A" | Refuted: A 71, B 70, C 27, D 23 in the public question file. The parser defect is real but its effect is small. [BUGS.md](../BUGS.md) 1.5 |
| 05, H2 | The random control "confounds ROI shape with ROI placement" | Superseded: the random control was never random at all (SYS-1) |
| 05, H8 | The confirmatory run may have omitted `--config` | Still open; nothing in the outputs records it. [BUGS.md](../BUGS.md) 1.7 |
| 06, ARCH-5 | `feature_distance` mismatch inferred | Confirmed by a probe: vector lengths 3 and 4 at frames 0 and 1 of a thesis-profile stream |
| 07 | "Uniform downsampling is as good as any attention pruner" | Not what the cited papers show. They show random selection is a strong baseline and deep-layer pruning is no better than random (09, A4) |
| 07 | Look Again "beats uniformly raising resolution at matched time" | It beats single-pass mid-resolution at matched time, stays below full-image accuracy on HR-Bench, and ties a ViCrop-style crop (09, A3) |
| 07 | ObjectStream's differentiator for this project is "a CPU tracker front-end" | Weakened: ObjectStream's own variant with an external identity source gained 0.5 points at three times the latency (09, A1) |
| 07 | "No source names a benchmark that requires cross-frame identity" | Found: TOC-Bench, SVCBench, EC-Bench (09, B1) |
| 08 | SAM 3 "30 ms per image", "ICLR 2026" | Neither could be found on the primary pages (09, A8) |
| 08 | "81.9% at 2.45 fixations" attributed to AdaptiveNN | It belongs to a follow-up by another group, arXiv 2610.19624 (09, A5) |
| 08 | "No published system combines … call-budgeted recognition scheduling" | Two partial precedents exist: arXiv 2603.13176 and 2607.23797 (09, B4) |

## Scripts

Run from the repository root after building, with `data/MIT1003` (including
`DATA/`) in place for the H4 scripts.

| Script | What it does |
|---|---|
| [scripts/core1_noise_frames.py](scripts/core1_noise_frames.py) | Counts fixations on a flat frame, a noise-only frame and a frame with one object, for four profiles |
| [scripts/check_first_fixation.py](scripts/check_first_fixation.py) | Distance of each human fixation from the image centre, by ordinal |
| [scripts/h4_drop_first.py](scripts/h4_drop_first.py) | Scores the H4 arms with and without the first human fixation |
| [scripts/h4_centre_controlled.py](scripts/h4_centre_controlled.py) | NSS, AUC-Judd and shuffled AUC of the saliency maps against MIT1003 fixations |

## Patch

`patches/symmetry_own_threads.patch` removes the race that makes the
performance branch's all-core speed a matter of luck
([../PERFORMANCE.md](../PERFORMANCE.md), "The all-core figure is a race"). It
applies to `perf/first-stage` and to `integration/fix-perf-fusion`:

```bash
git -C .worktrees/integration-fix-perf-fusion apply docs/review-2026-12/appendix/patches/symmetry_own_threads.patch
```

It was tested in a throwaway copy of the combined tree (70 of 70 tests, 116
Python tests, identical output hashes on ten cases) and is not applied to any
branch.

## Raw result files

The summary files behind every table are in `results/review-2026-12/summaries/`
in the main checkout. `results/` is ignored by git, so they will not be
committed by accident and will not survive a fresh clone.

| File | Behind |
|---|---|
| `12_h2_controls_summary.json` | EXPERIMENTS.md, H2 |
| `13_scheduler_summary.json` | OPPORTUNITIES.md, the pilot |
| `14_perf_summary.json` | the performance branch's own tables (measured under load) |
| `15_h1_robustness_summary.json` | EXPERIMENTS.md, H1 |
| `16_h7_baselines_summary.json` | EXPERIMENTS.md, H7 |
| `17_h4_first_fixation.json`, `18_h4_centre_controlled.json` | EXPERIMENTS.md, H4a and H4b |
| `19_h9_oracle_summary.json` | EXPERIMENTS.md, H9 |
| `20_fixed_scale_fusion_summary.json` | BUGS.md 1.2, the prototype |
| `21_perf_quick_quiet_machine.json` | PERFORMANCE.md, the before-and-after table |
| `22_h2_timing_quiet_machine.json` | EXPERIMENTS.md, H2, the cost column |

The experiment worktrees also keep their own `results/` directories with the
per-run files.
