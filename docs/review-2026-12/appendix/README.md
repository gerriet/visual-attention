# Appendix: raw audit notes and scripts

These are the working notes of the subagents that read the code and the
literature on 2026-12-25, kept unedited so that every claim in the main
documents can be traced. They are terse and were written before the claims were
checked, and they describe the tree at `c44a261`: fifteen of the defects in
notes 01 to 04 have been fixed since
([`docs/FIXES_2026-12.md`](../../FIXES_2026-12.md)). **Where a main document
and a note disagree, the main document is right**; the known corrections are
listed below.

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
| 01, SYS-1 | "Proof: run …" (not run by the note's author) | Run. Confirmed: three configurations give identical scanpaths. `--attend` refuses the key since; `docs/H2_CONTROLS_REDONE.md` |
| 02, CORE-1 | Confirmed by reading | Run. Confirmed, and located: the Itti-Koch features stretch noise internally, fusion stretches it for every profile. `docs/FIXED_SCALE_FUSION.md` |
| 03 | Timings throughout | Estimates. The measured figures are in `docs/PERFORMANCE_2026-12.md`, which also lists where the estimates were wrong |
| 04, EVAL-1 | Suspect | Confirmed: 97% of first fixations are on the cross. The effect on the H4 verdict is small (−0.101 → −0.083). `docs/H4_CENTRE_BIAS.md` |
| 04, EVAL-6 | V\*Bench labels suspected to be nearly all "A" | Refuted: A 71, B 70, C 27, D 23 in the public question file. The parser defect was real, its effect small, and it is fixed |
| 05, H2 | The random control "confounds ROI shape with ROI placement" | Superseded: the random control was never random at all (SYS-1) |
| 05, H8 | The confirmatory run may have omitted `--config` | Answered by the author on 2026-12-28: it used `configs/split_channels.yaml`. `docs/TOP_DOWN_WEIGHTS.md` |
| 06, ARCH-5 | `feature_distance` mismatch inferred | Confirmed by a probe: vector lengths 3 and 4 at frames 0 and 1 of a thesis-profile stream. Only profiles with `correspondence: thesis` reach the comparison; an opt-in fix exists ([../BUGS.md](../BUGS.md), section 4) |
| 07 | "Uniform downsampling is as good as any attention pruner" | Not what the cited papers show. They show random selection is a strong baseline and deep-layer pruning is no better than random (09, A4) |
| 07 | Look Again "beats uniformly raising resolution at matched time" | It beats single-pass mid-resolution at matched time, stays below full-image accuracy on HR-Bench, and ties a ViCrop-style crop (09, A3) |
| 07 | ObjectStream's differentiator for this project is "a CPU tracker front-end" | Weakened: ObjectStream's own variant with an external identity source gained 0.5 points at three times the latency (09, A1) |
| 07 | "No source names a benchmark that requires cross-frame identity" | Found: TOC-Bench, SVCBench, EC-Bench (09, B1) |
| 08 | SAM 3 "30 ms per image", "ICLR 2026" | Neither could be found on the primary pages (09, A8) |
| 08 | "81.9% at 2.45 fixations" attributed to AdaptiveNN | It belongs to a follow-up by other authors, arXiv 2610.19624 (09, A5) |
| 08 | "No published system combines … call-budgeted recognition scheduling" | Two partial precedents exist: arXiv 2603.13176 and 2607.23797 (09, B4) |
| 09, B1 | SVCBench unique-identity counting: best model 36.5 | Second check, 2026-12-28: the best is 37.8; 36.5 is the second-best model |
| 09, B4 | Memory for Attention: gains "vanish at tight budgets" | Second check, 2026-12-28: near zero at a 3% budget against the category prior. Against relevance-weighted recency the gain is +2.9% at full heterogeneity and reverses below it |
| 09, A9 | ZoomEye "+15.7/+17.7" on HR-Bench | Second check, 2026-12-28: the abstract says so; the paper's table could not be matched to it (4K +9.1, 8K +16.3 overall) |

## Scripts

Run from the repository root after building, with `data/MIT1003` (including
`DATA/`) in place for the H4 scripts.

| Script | What it does | Result in |
|---|---|---|
| [scripts/core1_noise_frames.py](scripts/core1_noise_frames.py) | Counts fixations on a flat frame, a noise-only frame and a frame with one object, for four profiles | The same check with the fixed-scale profiles beside it is in `docs/FIXED_SCALE_FUSION.md`, "The defect" |
| [scripts/check_first_fixation.py](scripts/check_first_fixation.py) | Distance of each human fixation from the image centre, by ordinal | `docs/H4_CENTRE_BIAS.md` |
| [scripts/h4_drop_first.py](scripts/h4_drop_first.py) | Scores the H4 arms with and without the first human fixation | `docs/H4_CENTRE_BIAS.md` |
| [scripts/h4_centre_controlled.py](scripts/h4_centre_controlled.py) | NSS, AUC-Judd and shuffled AUC of the saliency maps against MIT1003 fixations | `docs/H4_CENTRE_BIAS.md` |

## Raw result files

The summary files behind the tables were written to
`results/review-2026-12/summaries/` in the reviewer's working copy. `results/`
is ignored by git, so they are not part of the repository.

| File | Behind |
|---|---|
| `12_h2_controls_summary.json` | `docs/H2_CONTROLS_REDONE.md` |
| `13_scheduler_summary.json` | `docs/RECOGNITION_SCHEDULER_PILOT.md` |
| `14_perf_summary.json` | `docs/PERFORMANCE_2026-12.md`, the tables measured under load |
| `15_h1_robustness_summary.json` | `docs/H1_ROBUSTNESS.md` |
| `16_h7_baselines_summary.json` | `docs/H7_BASELINES.md` |
| `17_h4_first_fixation.json`, `18_h4_centre_controlled.json` | `docs/H4_CENTRE_BIAS.md` |
| `19_h9_oracle_summary.json` | `docs/H9_ORACLE.md` |
| `20_fixed_scale_fusion_summary.json` | `docs/FIXED_SCALE_FUSION.md`, the measurements on generated frames |
| `21_perf_quick_quiet_machine.json` | `docs/PERFORMANCE_2026-12.md`, the quiet-machine rerun |
| `22_h2_timing_quiet_machine.json` | `docs/H2_CONTROLS_REDONE.md`, section 10 |

The per-run files of each experiment are in the `results/` directory of that
branch's working copy, and not in the repository either.
