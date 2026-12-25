# Literature positioning: object-file attention controller vs 2022-2026 research
Date of survey: 2026-12-25. Method: ~25 web searches and 6 page fetches. Tags: **[V]** confirmed on a primary or near-primary page this session; **[S]** from a search snippet only; **[M]** from memory, unverified. The PMC full text of Mengers et al. was blocked (captcha), so its tables were not read. Leaderboards (DHF1K, MIT/Tubingen, COCO-Search18, DanceTrack) were not opened.

## 0. Bottom line (updated with the coordinator's later results)
Later repo results, taken as given: learned VOCUS-style channel weights are not supported on COCO-Search18 (about 0.4 of 9 fixations, CI includes zero); a hand-built category spatial prior beats them; best arm is weights + prior (found@10 0.49); half the priority-map gain is category-agnostic centre bias; a Haar face channel put fixations on faces past the human rate while scanpath metrics got slightly worse (gap is centrality, not content); gated recognition reaches 0.61 of full-frame person detections at 7.5% of detector pixels, only +0.15 over a random-ROI floor that costs twice the pixels; a motion-gated baseline recovered nothing matchable.

Consequences for strategy:
1. **Hand-crafted low-level channels should stop being the claim.** The literature agrees: semantics (CLIP/DINO/VLM) drive gaze guidance in natural scenes. Mengers et al. 2025 found semantic object cues "crucial" for forming the perceptual units **[V abstract]**; DeepGaze3.5-VL gets search guidance, including for unseen targets, from a VLM **[S]**. Keep the classical channels as cheap always-on background and for onset/depth, where learned models are absent.
2. **The defensible contribution is the stateful controller** (tracking, object files, object IOR, onset capture, budgeted recognition scheduling) wrapped around learned-but-cheap guidance and object sources. Deep models are mostly stateless per frame or per image; AdaptiveNN-type glimpse models are single-object **[S]**; SAM 2/3 memory is stateful but unbudgeted **[S]**.
3. **The gated-recognition win must be re-based on a stronger floor.** +0.15 over random-ROI at half the pixels is a modest, honest result. A learned objectness source (SAM-family proposals, small detector, DINO patch objectness) in place of low-level saliency is the obvious upgrade; the controller's value then lies in the schedule (what to re-recognise and when), which random ROIs cannot imitate.
4. Do not compete on MIT1003/DHF1K/COCO-Search18 raw metrics. Deep models are far ahead (DeepGaze3.5-VL 2.18 bits IG on MIT1003 **[V]**). Compete where state, identity and cost matter.

## 1. Saliency and scanpath state of the art
### 1.1 Stills
- **DeepGaze3.5-VL** (Agrawal, Bethge, Kummerer; arXiv 2607.02083, 2 Jul 2026) **[V abstract]**: scanpaths as autoregressive token prediction on a pretrained VLM. MIT1003 IG 2.18 bits, claimed +46% over DeepGaze III. **[S]**: search-prompted COCO IG 3.27 bits/fix vs 2.15 free-viewing; extends to unseen targets. Exact comparison with HAT/ScanDiff not seen.
- **ScanDiff** (Cartella et al., ICCV 2025, arXiv 2507.23021) **[V abstract]**: diffusion+ViT on COCO-FreeView, MIT1003, COCO-Search18; claims SOTA free-viewing and task-driven; adds a diversity-penalising metric. Numbers not retrieved. DiffEye (arXiv 2509.16767) **[S]**.
- HAT (CVPR 2024), Gazeformer, TPP-Gaze, IRL, FFM, DeepGaze IIE, UNISAL, TranSalNet, SUM, TempSAL **[M]**; not re-verified.
- **EVA** (arXiv 2603.27340, Mar 2026) **[V abstract]**: hard-attention classifier with fovea-periphery representation, variance control and gating; human-like scanpaths on COCO-Search18 without gaze training.
- **NevaClip** (arXiv 2305.12380, 2023) **[S]**: CLIP-driven gaze-training-free scanpaths for captioning and free viewing; nearest training-free scanpath model found.

### 1.2 Video saliency
A 2026 journal paper reports DHF1K AUC-J 0.922, SIM 0.414, s-AUC 0.745, CC 0.570, NSS 3.284 **[S, single paper]**; TASED-Net AUC-J 0.895, CC 0.470 **[S]**; NTIRE 2026 video saliency challenge exists **[S]**; SalFoM arXiv 2404.03097 **[S]**. TMFI-Net/THTD-Net not verified. Verdict: DHF1K/SALICON-style metrics move 1-2% relative per year, so treat as saturated; MIT/Tubingen is dominated by DeepGaze-class models.

### 1.3 Where mechanistic / object-based models compete
- **Roth, Rolfs, Hellwich, Obermayer, PLOS CB 19(10), Oct 2023, doi 10.1371/journal.pcbi.1011512 (ScanDy)** **[V]**: five models incl. saccade timing and smooth pursuit; the object-based model with object-based inhibition, using saliency to rank objects, matched human scanpath statistics best; location-based models mostly explore background. Needs given object segmentations.
- **Mengers, Roth, Brock, Obermayer, Rolfs, arXiv 2408.01322 / J Vision 2025** **[V abstract]**: Bayesian recursive segmentation with boundary uncertainty driving saccades. Fitted on foveation duration and saccade amplitude; reproduces held-out balance of object detections/inspections/returns and the **return-saccade delay without explicit temporal IOR**. This is the direct validation target for the repo's object IOR.
- Deep models are scored on fixation-density metrics (NSS, CC, IG) that ignore sequence structure; mechanistic models are scored on scanpath statistics. That is where they compete. Data efficiency claim (few parameters vs 10^4-10^5 training sequences) is **[M]**; no head-to-head on dynamic scenes found. No standard dynamic-scene scanpath benchmark with object annotations that deep models also report on was found (UVO-gaze/VidCom not verified).

### 1.4 Human literature
No 2023-24 paper directly on object- vs location-based IOR in naturalistic dynamic scenes surfaced **[S]**. Anchors: Tipper, Jordan & Weaver 1999; Christ, McCrae & Abrams 2002; Huether et al. 2021 (dynamic display: both age groups show location IOR, only young adults object IOR) **[S]**. This fits the repo's finding that object IOR is fragile and depends on identity holding. MOT capacity (about 4, Pylyshyn; Alvarez & Franconeri) **[M]**, 2022-26 work not searched.

## 2. Priority maps and top-down guidance
- Guided Search 6.0 (Wolfe 2021, Psychon Bull Rev 28:1060-1092) **[S]**: features, scene structure, semantics and history guide search.
- COCO-Search18: 10 observers, 18 targets, 6202 images, about 300k fixations **[S]**.
- **Strongest training-free guidance on COCO-Search18: I could not verify any published number.** Candidates: CLIP/DINO patch-similarity maps to a text or exemplar embedding with argmax+IOR (to be built as the baseline); ZeroGaze needs an exemplar and training **[S]**; EVA is task-trained **[V]**. The repo's own findings (category prior > learned channel weights; half of gain is centre bias) imply that any new claim must beat "centre + category prior" first, and that a foundation-feature similarity map is the cheap learned channel to test next.

## 3. Object sources
| System | Role | Numbers | Status |
|---|---|---|---|
| SAM 3 (arXiv 2511.16719, ICLR 2026) | concept-prompted detect+track with identities | 30 ms/image on H200, 100+ objects; claims 2x prior PCS accuracy | [V abstract, speed S]; GPU |
| EfficientSAM3 (arXiv 2511.15833) | distilled students | FPS not seen | [S] |
| EdgeTAM (CVPR 2025, arXiv 2501.07256) | SAM 2-class phone-speed video | about 16 FPS iPhone 15 Pro Max (smallest SAM 2 about 1 FPS); J&F DAVIS17 87.7, MOSE 70.0, SA-V val 72.3 (one version) vs 86.2/64.3/69.8 (other) | [S], versions conflict |
| EdgeSAM (arXiv 2312.06660) | image SAM >30 FPS iPhone 14 | | [S] |
| SAMURAI (arXiv 2411.11922) | zero-shot motion-aware memory | LaSOT AUC 69.28 (T)/74.23 (L) vs 66.70 SAM2.1-T | [S] |
| CoTracker3 (ICCV 2025), TAPNext (arXiv 2504.05579) | point tracks | CoTracker 26.4 FPS TAP-Vid-DAVIS on RTX 3090 (third party) | [S] |
| Slots: VideoSAUR 73.9 FG-ARI MOVi-E; SlotContrast CVPR 2025; SlotMatch 1.9x faster, 3.6x smaller | unsupervised, need training | | [S] |
| CutLER/VideoCutLER/MaskCut, DEVA, SAM2Long | | | [M], not searched |
CPU real-time at full quality: none verified. Practical design: tracker runs cheap on CPU; SAM-family/CLIP called only on attended regions at a low rate. SAM 3's concept prompt is a direct fit for "top-down target = text" with returned identities.

## 4. Multi-object tracking and identity
DanceTrack: SAM2MOT HOTA 75.8/IDF1 83.9 (arXiv 2504.04519); MATR 71.3 with extra data, SportsMOT 72.2 (arXiv 2509.21715); MeMoSORT 67.9 (arXiv 2508.09796); Deep-EIoU SportsMOT 77.2; CAMELTrack (arXiv 2505.01257) all **[S]**, protocols differ. Open vocabulary: MASA (arXiv 2406.04221) TETA base/novel 47.2/41.4 vs OVTrack 35.5/27.8 **[S]**. VLM-aided: QTrack arXiv 2603.13759, RMOT26 **[S]**. No DINOv3 tracker found.
Field tracker adds: soft multi-hypothesis competition, persistence across gaps, one state shared with selection. Lacks: learned appearance re-ID, calibrated association, any MOT score. Score it on DanceTrack-val with given detections before claiming parity; the real claim is HOTA-per-recogniser-call.

## 5. Budgeted perception
- Streaming perception (Li et al. 2020) **[M]**: DAMO-StreamNet 37.8/43.3 sAP, LongShortNet 37.1/42.7, StreamYOLO VsAP (arXiv 2207.10433), Transtreaming arXiv 2409.06584, DyRoNet arXiv 2403.05050 **[S]**; no 2025 SOTA found. Single-detector driving benchmark: poor fit for a recognition scheduler.
- **AdaptiveNN** (arXiv 2509.15333; Nat Mach Intell, doi 10.1038/s42256-025-01130-7) **[S]**: coarse-to-fine fixation policy, up to 28x cost reduction, 17 benchmarks/9 tasks. Follow-up arXiv 2610.19624 (14 Oct 2026, ACCV) **[V]**: ImageNet-1K 81.9% top-1 with 2.45 of 4 fixations by learned stop rule. Single image, single object, trained.
- Edge analytics: RegenHance (NSDI 2025, arXiv 2407.16990) +10-19% accuracy, 2-3x throughput **[S]**; arXiv 2503.24127 **[S]**; AccMPEG, DDS, Glimpse, NoScope, Reducto, Chameleon **[M]**.
- Sensor management: Nino-Mora & Villar 2010 (Whittle/marginal productivity index for Kalman-tracked targets) **[S]**; arXiv 2312.07858; arXiv 2612.05786 **[S, fragment]**. Indexability must be shown per model.
- Human active sensing: Najemnik & Geisler 2005; Butko & Movellan 2010 **[M]**; cost-sensitive Bayesian control PMC4253738 **[S]**.
- ActiView (ACL 2025, arXiv 2410.04659): 1625 instances, human 84.67%, random 33.95% **[S]**. Foveated VLM policies, V*, OpenEQA: gap.

## 6. Active vision, embodied, neuro-inspired
- Monty / Thousand Brains (arXiv 2507.04494, Jul 2025) **[S]**: sensorimotor 3D recognition on YCB; FLOP advantage over ViTs when exploring fully. Numbers not seen.
- IntPhys 2 (arXiv 2506.09849) **[S]**: most models near chance, humans near-perfect; IntPhys-2019 saturated (V-JEPA about 98%, arXiv 2502.11831). arXiv 2610.07355 ("Tracking Is Not Permanence") title only; another 2026 paper places models at 55-68% on IntPhys 2 **[S]**.
- SAM 2 memory bank is object-file-like but unbudgeted and without label memory.
- Not covered: neuromorphic proto-object saliency, DFT robotics 2022-26, global workspace, PTZ, humanoid gaze, TAP-Vid occlusion, Perception Test, OpenEQA/EXPRESS-Bench.

## 7. Positioning table
| Repo capability | Nearest work | Home standing | Lacks | Has that others lack |
|---|---|---|---|---|
| Multi-object field/Kalman tracking of saliency clusters | SAM2MOT, MATR, CAMELTrack, MASA | DanceTrack HOTA 71-76 [S] | learned re-ID; MOT scores; clusters are parts | training-free, one state for selection and tracking |
| Object files + object IOR | ScanDy, Mengers 2025 | best human-likeness among ScanDy variants [V] | object segmentation (undecidable on DAVIS) | persistent identity, label memory, tracker-gated IOR |
| Priority map + top-down | Guided Search 6, DeepGaze3.5-VL, NevaClip | MIT1003 2.18 bits [V]; repo about centre prior; learned weights unsupported | semantics | onset/depth channels, interpretable, cheap |
| Gated recognition + label memory | AdaptiveNN, RegenHance, Monty | AdaptiveNN 28x [S]; repo 0.61 of full-frame at 7.5% pixels, +0.15 vs random-ROI | strong object source; multi-sequence evidence; formal objective | per-object persistence of verdicts |
| Stereo/depth priority | rare | n/a | | unusual feature |
Novelty caveat: no published system found combining object files with label memory, tracker-confidence-dependent IOR and call-budgeted recognition scheduling; this rests on search absence only.

## 8. The hybrid: which learned-cheap parts to wrap
| Slot in the controller | Learned/cheap component | Why | Cost note |
|---|---|---|---|
| Proposal source for object files | SAM-family automatic masks on attended regions; DINO patch-feature clustering/objectness (TokenCut/MaskCut style); small detector (YOLO-class) | turns parts into objects (the DAVIS problem) | SAM 3/EdgeTAM only on attended ROIs |
| Top-down channel | CLIP/DINO patch similarity to text/exemplar, mixed with the hand category prior and centre bias | repo evidence: prior > classical weights | one ViT pass per few frames, shared with appearance descriptors |
| Appearance descriptor for identity | DINO/CLIP crop embedding stored in the object file next to colour/symmetry composition | re-ID after occlusion, label memory keyed on features | per attended crop |
| Recogniser | CLIP/small classifier, SAM 3 concept prompt, VLM for hard cases (tiered cost) | cost tier is a scheduler decision | |
| Kept classical | onset/change, stereo disparity, Kalman/field tracking, IOR, selection history, scheduler | stateful, cheap, interpretable; no learned model supplies them | |

Measures where the hybrid could win: recognition-calls-to-coverage curves; identity persistence per call; latency to onset objects; auditability; scanpath statistics (return delay). Measures where it will not: saliency/scanpath likelihood, raw HOTA, sAP.

## 9. Ranked measurable axes (2026-27)
1. **Identities per recogniser call (or per ROI pixel/joule), multi-object video** (ACCEPT, refined). Metric: label-coverage and correct-identity fraction versus calls; AUC and time-to-first-correct-label. Baselines to implement (no published number exists): every-frame full recognition; detect-every-k + track; random ROI (repo floor: 0.61 at 7.5% pixels, random +0.15 less); round-robin over tracks; AdaptiveNN-style stop rule per object **[S]**. Mechanism: scheduler (section 10) with a learned object source. Experiment: TAO/BURST/DAVIS clips, SAM 3 or CLIP as recogniser, sweep budget. Risk: strong detect-every-k baseline in easy scenes; requires better proposals than saliency blobs.
2. **Identity persistence through occlusion per unit compute** (ACCEPT). IDF1/AssA vs calls on DanceTrack-val / MOT20 with public detections; baselines ByteTrack/OC-SORT (zero calls) and CAMELTrack **[S]**. Mechanism: re-recognise only at high identity entropy (post-occlusion, crossing). Risk: lower raw HOTA; claim only the compute-normalised curve.
3. **Time-to-first-recognition of onset objects** (ACCEPT, narrow). The onset channel is the one classical feature learned models lack. Needs a purpose-built benchmark (synthetic generator exists). No published baseline.
4. **Human-likeness of dynamic-scene scanpaths incl. IOR statistics** (ACCEPT as science). ScanDy/Mengers statistics; baseline ScanDy object model **[V]**; test whether tracker-confidence-gated IOR reproduces return-delay. Risk: dataset access; objects given there.
5. **Search efficiency with few-shot top-down weights, no detector** (DOWNGRADE). Repo evidence: learned classical weights do not help (CI includes zero); prior and centre bias dominate. Refine to: foundation-feature similarity channel + prior, scored on cumulative target-fixation probability against the plain CLIP/DINO baseline; deep models will lead; claim only the training-free class. High risk.
6. **Auditability of compute** (ACCEPT as deliverable: reason-tagged call ledger, counterfactual audit). No benchmark.
7. **sAP streaming** (REJECT). 8. **PTZ/foveated monitoring** (DEFER; simulate on high-res video; sensor-management baselines exist). 9. **Neuromorphic/event** (DEFER; not searched).

## 10. Formal framing
Object file i: track state, identity posterior p_i(y), tracker confidence, relevance r_i, recognition cost c_i (ROI pixels and recogniser tier), per-step budget B.
**A. Myopic value of information per cost.** score_i = r_i * [H(p_i) - E_o H(p_i | o)] * P(change_i) / c_i, i.e. relevance x uncertainty x change-likelihood / cost. Lineage: ideal searcher and expected-information gaze (Najemnik & Geisler 2005; Butko & Movellan 2010) **[M]**; cost-sensitive active sensing **[S]**; stop rules (arXiv 2610.19624) **[V]**. Directly benchmarkable as area under coverage-vs-calls.
**B. Restless bandit / Whittle index.** Each object file is an arm whose identity entropy grows when unobserved (occlusion, crossings, drift) and collapses when recognised; maximise discounted relevance-weighted certainty under an average call budget; serve highest Whittle indices. Lineage: Whittle 1988 **[M]**; Nino-Mora & Villar 2010 **[S]**; arXiv 2312.07858 **[S]**; arXiv 2612.05786 **[S]**. Indexability caveat; fall back to A. Test against an offline oracle allocation and report regret.

## 11. Ideas (novelty check + minimal experiment)
1. **Calls-to-Know benchmark** (coverage vs recogniser calls on TAO/BURST). Nearest: streaming perception, RegenHance, AdaptiveNN. Delta: identities per call across objects and time with label memory.
2. **Whittle scheduler over object files.** Nearest: radar sensor management. Delta: visual identity arms. Experiment: synthetic generator + DAVIS, regret vs oracle.
3. **Tracker-confidence-gated object IOR explains return-delay.** Nearest: Mengers 2025 **[V]**. Delta: confidence-dependent IOR gives a testable prediction (more returns after tracking failure).
4. **Label memory as episodic cache in front of SAM 3/VLM calls**, with drift-triggered re-recognition. Nearest: SAM 2 memory, SAMURAI. Delta: verdict, confidence, feature composition, age.
5. **Attention-selected prompts for SAM-family proposals** (saliency clusters or top-down concept as prompts, budgeted). Nearest: SAM2MOT. Delta: mask-recall per prompt budget on DAVIS/YTVIS; directly attacks the parts-not-objects problem.
6. **Foundation-feature similarity channel + category prior + centre bias** replacing learned classical weights. Nearest: NevaClip, VOCUS2 **[M]**. Experiment: COCO-Search18 found@k vs repo best arm (0.49 at 10) and the plain CLIP baseline.
7. **Compute ledger audit.** Nearest: none found.
8. **Object-level permanence surprise** for IntPhys 2-style tasks. Nearest: V-JEPA surprise **[S]**. Hard; informative either way.

## 12. Unverified / gaps
HAT, Gazeformer, DeepGaze IIE and other classic-model numbers [M]; ScanDiff and DeepGaze3.5-VL search/free-view tables unseen; Mengers dataset and tables unseen; EdgeTAM J&F versions conflict; no CPU/edge numbers for SAM 3; MOT numbers are abstract-level and protocol-dependent; 2022-26 human IOR/MOT, PTZ, neuromorphic, DFT, TAP-Vid, Perception Test, OpenEQA, SAM2Long/DEVA/CutLER, foveated VLM agents not covered; all novelty claims rest on search absence.

## 13. References
- Roth et al. PLOS CB Oct 2023, https://doi.org/10.1371/journal.pcbi.1011512 (PMC10602265)
- Mengers et al., arXiv 2408.01322 (Aug 2024; J Vision 2025)
- DeepGaze3.5-VL arXiv 2607.02083 (2 Jul 2026); ScanDiff arXiv 2507.23021 (ICCV 2025); DiffEye 2509.16767; EVA 2603.27340; NevaClip 2305.12380
- COCO-Search18 PMC8062491; Wolfe, Guided Search 6.0, Psychon Bull Rev 2021
- SAM 3 2511.16719; EfficientSAM3 2511.15833; EdgeTAM 2501.07256; EdgeSAM 2312.06660; SAMURAI 2411.11922; CoTracker3 2410.11831; TAPNext 2504.05579; TAPTRv3 2411.18671
- SlotContrast 2412.14295; VideoSAUR 2306.04829; SlotCurri 2603.22758; SlotMatch 2508.03411
- MASA 2406.04221; SAM2MOT 2504.04519; MATR 2509.21715; MeMoSORT 2508.09796; CAMELTrack 2505.01257; QTrack 2603.13759; 2606.09362
- StreamYOLO 2207.10433; DAMO-StreamNet 2303.17144; LongShortNet 2210.15518; Transtreaming 2409.06584; DyRoNet 2403.05050
- AdaptiveNN 2509.15333 (Nat Mach Intell s42256-025-01130-7); Adaptive Observation Control 2610.19624 (14 Oct 2026)
- RegenHance 2407.16990; 2503.24127
- Nino-Mora & Villar 2010 (UC3M e-archivo ws101506); 2312.07858; 2612.05786
- ActiView 2410.04659; Thousand-Brains Systems 2507.04494; IntPhys 2 2506.09849; 2502.11831; 2610.07355
- Huether et al. 2021 doi 10.3389/fpsyg.2021.706549; Tipper et al. 1999; Christ et al. 2002 (snippets)
