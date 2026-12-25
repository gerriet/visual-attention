# Literature positioning for H6 / H7: attention controllers as VLM token budgets (survey as of 2026-12-25)

## 0. Method and verification status

- Searched with WebSearch and opened arXiv abstract pages with WebFetch. Two full PDFs (ObjectStream 2607.28312, CoPE-VideoLM 2602.13191) did not decode, so their numbers are **abstract-level only**.
- Tags: **[V]** = read on the primary arXiv/abstract page this session. **[S]** = taken from a search snippet or secondary page only. **[M]** = from my memory of the paper (pre-2026), not re-checked. Treat [S] and [M] as unverified.
- Many 2026 papers below are preprints I could only see as abstracts. Nothing was independently reproduced. Leaderboard numbers (V*, OVO-Bench) are mostly vendor- or author-reported.
- Coverage gaps: I did not retrieve per-method V*/HR-Bench tables for ViCrop, ZoomEye, FOCUS, DyFo, Zoom-Refine, DC2, Pixel Reasoner, ViGoRL, Active-O3. No source found for token counts of DeepEyes/Thyme. I found no source naming a benchmark as *requiring* cross-frame object identity (section 4).
- Coordinator update incorporated (late): learned top-down channel weights (H8) were NOT supported on COCO-Search18 (about 0.4 fixations of 9, CI includes zero); a hand-built category spatial prior is better; best arm is weights + prior (found@10 0.49); half of the priority-map gain is category-agnostic centre bias; gated recognition reaches 0.61 of full-frame person detections at 7.5% of detector pixels, only +0.15 over a random-ROI floor. Section 7.4 answers what this implies.

## 1. High-resolution / small-detail VQA with zoom, crop, search

### State of play
- **Trained zoom agents (RL "thinking with images").** DeepEyes (2505.14362): 90.1% V\*, +6.3 / +7.3 points on HR-Bench 4K/8K (reported 75.1 / 72.6), Qwen2.5-VL-7B base, RL without cold start [S]. Thyme, Chain-of-Focus, Pixel Reasoner, ViGoRL, Active-O3 are the same family; numbers not obtained.
- **Training-free zoom / search.**
  - ZoomEye (2411.16044, EMNLP 2025): tree search over zoomed sub-regions; InternVL2.5-8B +15.7 / +17.7 points on HR-Bench; 3-8B models beat GPT-4o on HR-Bench [V abstract].
  - ViCrop "MLLMs Know Where to Look" (2502.17422, ICLR 2025): crops from the MLLM's own attention/gradient maps, training-free, gains on 7 VQA benchmarks; numbers not retrieved [V abstract-level].
  - CVSearch (2605.23655, ICML 2026): training-free, "Assess-then-Search" (expert proposals first, semantic scan fallback). LLaVA-OV-7B reaches 91.6 V\*, said to beat DeepEyes [S for the 91.6; the arXiv page confirms only a SOTA claim].
  - HiVES (2612.09681, Dec 2026): training-free; guidance maps from the LVLM's own causal attention in one forward pass, recursive search, an efficient variant avoids child-crop forward passes; claims to beat training-free baselines on V\*/HR-Bench. No numbers on the abstract page [V abstract-level].
  - "Look Again, Then Trust" (2612.05322, Dec 2026): answer from a low-res pass, take question-to-image attention, append that region's full-res tokens **to the same KV cache**. On V\* and HR-Bench 4K/8K it beats uniformly raising resolution at matched time (Qwen2.5-VL-3B/7B); about 0.45x full-image time; about half the visual prefill tokens of a ViCrop-style crop at matched time; "second-look stability" predicts correctness better than confidence [V].
- **Analysis of trained agents.** "Demystifying Thinking With Images" (2612.12272, Dec 2026): across Thyme-SFT / DeepEyes / Chain-of-Focus and 13 benchmarks, on high-res images *grounding alone* keeps most of the gain regardless of what the focus step shows; benefit grows with the gap between input resolution and max focus resolution; models ground even when unneeded; TWI is "a learned resolution gap-filling strategy" [V abstract].
- **Native-resolution encoders** (Qwen2/2.5/3-VL dynamic resolution, NaViT) [M]: the "full resolution" arm of H6; crops must beat "just give more pixels" on tokens or time.

### Is V\*Bench saturated?
Effectively yes. A BenchLM snapshot (2026-11-13) lists top V\* at 96.9% (Kimi K2.6, Qwen3.6 Plus), top-10 within about 10 points; vendor-reported, none verified [S]. V\* has only 191 questions, so the ceiling is within noise. HR-Bench and MME-RealWorld remain more discriminative but I found no 2026 tables and no named harder successor. **Implication:** V\* alone cannot demonstrate a contribution; report HR-Bench 4K/8K with tokens and latency, plus a harder multi-object or video benchmark.

### What this means for H6
The pilot (right crop beats full resolution at 1/3 tokens; bottom-up finds the target ~10%; question-conditioned 65%; loses to uniform downsample) matches the literature: **bottom-up saliency is not the right prior for question-driven small-object QA**; the VLM's own question-conditioned attention is (ViCrop, HiVES, Look Again). The coordinator's COCO-Search18 result says the same for natural images generally. The question-conditioned arm is not novel by itself.

## 2. Visual token reduction for image VLMs: honest state

- "Token Pruning in MLLMs: Are We Solving the Right Problem?" (2502.11501, ACL Findings 2025): random selection and average pooling beat FastV and SparseVLM on most benchmarks; attention scores poorly track relevance [V abstract + S].
- "When Token Pruning is Worse than Random" (2512.07580): in deeper LLM layers (16-20) on LLaVA-1.5-7B no tested pruner beats random [S].
- UniPruneBench (2511.02650): random pruning is a strong baseline; no method dominates [S].
- Nuwa (2602.02951, Feb 2026): pruning keeps VQA (94-95% of unpruned) but degrades on grounding; average pooling best on grounding [V abstract, S for pooling].
- "Are We Evaluating VLM Token Pruning Right?" (2610.24740, Oct 2026): accuracy and token count are unreliable proxies; many items stay solvable under random pruning; same token budget gives different end-to-end cost; PAA-Bench and Preservation-Constrained Speedup [V].
- What survives is **coverage** (uniform sampling plus later-layer pruning, "Feather the Throttle" [S]) or merging.

**Verdict.** At moderate compression (50-75%) on general VQA, uniform downsampling/pooling is as good as any saliency or attention pruner; the system losing to uniform downsampling at matched budget is the expected result. Saliency wins only when (a) evidence is tiny relative to the image (V\*, HR-Bench, text), (b) guidance is question-conditioned, and (c) a low-res global view keeps coverage. H6's global-plus-foveae design is the hybrid the critiques recommend; the open issue is selector quality.

## 3. Gaze / foveation-inspired front-ends

| Work | What it does | Reported | Needs gaze/training |
|---|---|---|---|
| GazeVLM (2509.16476, v2 Nov 2026) | human gaze -> ROI crop + optional two-scale global | on GazeVLM-VQA, up to 84.2% fewer visual tokens, 92.8% fewer prefill FLOPs, 11.6x prefill speedup, +8.6 pts answer match [V] | training-free; **needs human gaze** |
| Ocula (2612.02359) | gaze-predicting sparse encoder, 64 of 256 patches | 75.5% fewer visual FLOPs vs pruners; beats Uniform at equal budget on 6/8 benchmarks [S] | trained |
| AdaptiveNN (2509.15333; Nature MI s42256-025-01130-7) | coarse-to-fine sequential fixations, RL-trained | up to 28x inference-cost cut at no accuracy loss, 17 benchmarks / 9 tasks; adapts to compute budget [V abstract via search] | trained; **reports compute-accuracy curves** |
| GazeLens 2610.28502, EgoWAVE 2612.10018 | gaze-driven reduction / encoding trigger, egocentric video | not retrieved [S] | gaze signal |
| Glance2Gaze (NeurIPS 2025), Gaze Attention 2605.13080 | query-guided compression | not retrieved [S] | trained |
| FoveaTer, PerViT, RAM lineage | foveated/glimpse nets | [M] ImageNet scale | trained |

Takeaway: compute-vs-accuracy curves exist mainly for **trained** encoders or **given gaze**. A training-free, gaze-free foveation controller over a frozen VLM is an open slot, with attention-driven zoomers (section 1) as its nearest neighbours.

## 4. Video-LLM budgets, memory, streaming, object-centric tokens

- **Frame selection.** Uniform sampling is strong on global questions; selectors help on local/needle questions (AdaQ: selection -6.2 points vs uniform on LVBench-Global, Qwen3-VL-8B, but gains on needle/single-detail) [S]. Gains shrink with newer backbones and more frames: HypoKFS on Qwen3-VL LongVideoBench 56.3->60.4, MLVU 64.1->70.0, Video-MME 69.1->72.9 [S]; Bayesian-GRPO selection +8.9 Video-MME / +10.0 MLVU at K=8 on Qwen2.5-VL-7B [S]. KFS-Bench (2512.14017) evaluates selection quality directly [S].
- **Differential token drop.** TimeChat-Online (2504.17343, ACM MM 2025): drops about 82.8% of video tokens, StreamingBench 56.6 at 82.6% reduction, OVO-Bench 45.6 at 84.8% [S]. Nearest analogue of "re-send on change" at patch level.
- **Codec-in-the-loop.** CoPE-VideoLM (2602.13191, NeurIPS 2026): I-frames through the ViT, P-frames as motion-vector/residual tokens; about 80% fewer tokens on PerceptionTest with +2.4% accuracy, 14 benchmarks [S]. AdaCodec: 84.7% fewer visual tokens, TTFT 9.26 -> 1.62 s [S]. HIMMEL 2605.08158, training-free codec compression 2610.12959 [S]. Closest mechanism analogues ("full on reference, deltas otherwise"), but trained and patch-level.
- **Streaming with memory.** StreamForest (2509.24871): OVO-Bench 55.6, StreamingBench 77.3 [S]. VST-7B: 79.5 / 59.3 [S]. **SimpleStream (2604.02317, Apr 2026): a sliding window of 4 recent frames to an off-the-shelf VLM scores 67.7 on OVO-Bench and 80.59 on StreamingBench, matching or beating 13 published models; more history helps recall but hurts real-time perception [V].** The key sanity check: current streaming benchmarks mostly test the recent scene.
- **Object-centric / persistent-object tokens.**
  - VideoOrion (2411.16156, ICCV 2025): detect-segment-track object tokens plus video tokens; trained; relative gains +8.7% / +5.1% on Video-MME over VideoLLaMA2/2.1, also MVBench, EgoSchema, PerceptionTest [S].
  - **ObjectStream (2607.28312, 30 Jul 2026): training-free; latent objects from the frozen Video-LLM's own features, linked into persistent anchors in a bounded memory; keeps persistent histories, transient changes, recent context. +10.0 on OVO-Bench Real-Time Perception (Qwen2.5-VL-7B), about 50% lower peak GPU memory and TTFT, beats the full-token baseline offline while discarding 82.5% of visual tokens [V abstract].** Closest published relative of H7 and the main novelty threat.
  - SlotNarrative (2608.04866): slot-attention object units serialized as identity + appearance + state tokens, 144 tokens independent of frame count; MSVD-QA 75.6, MSRVTT-QA 69.8, ActivityNet-QA 55.2; linking memory training-free, interface trained [V via alphaxiv].
  - Visual-State Graph Memory (2611.32369): fixed input budget split memory text -> object crops -> frames [S]. StreamingTOM 2510.18269, KeyMem 2611.25649, StreamEMS 2608.27881 [S].
- **Which benchmarks need persistent identity / fine detail?** I found no source stating that a benchmark requires cross-frame identity. Evidence supports only:
  - OVO-Bench / StreamingBench reward recent-scene perception (SimpleStream); ObjectStream's gain is on OVO Real-Time Perception.
  - HRVideoBench (VISTA, 2412.00927; 200 questions, small objects/actions in high-res POV/CCTV) targets fine detail; failures come from sampling/retrieval [S].
  - LSDBench (2503.12496): dense short actions need dense sampling [S].
  - Local/needle subsets (LVBench, MLVU needle and single-detail, LongVideoBench) are where selection beats uniform [S].
  - Candidates to verify by inspection: OVO-Bench backward tracing, EgoSchema / Perception-Test object-permanence and tracking subsets, VSI-Bench counting and spatial memory [M], Video-MME long split. H7 should report per-question-type and **construct an identity-dependent subset** (distinct-object counting, "did X reappear/change", before/after attribute). Probably no public benchmark isolates this - an opportunity and a reviewer risk.

## 5. Change/redundancy-driven sending
Patch level: TimeChat-Online DTD. Codec level: CoPE-VideoLM, AdaCodec, HIMMEL, Video-LaVIT [M]. Object level: ObjectStream (latent objects, transient-change store), SlotNarrative, VSG-Memory. I found nothing combining **identity-keyed, re-send-on-change, classical tracker as identity source, crops as the sent unit** with a frozen VLM on CPU. ObjectStream uses the VLM's own latent features (GPU, needs internals); a CPU tracker front-end is the differentiator.

## 6. Energy / latency / edge
- FastVLM (2412.13303): 3.2x TTFT improvement in the LLaVA-1.5 setup; 85x faster TTFT vs LLaVA-OneVision at highest resolution with a 0.5B LLM, 3.4x smaller encoder; M1 MacBook Pro; TTFT = encoder + prefill [S].
- SmolVLM-256M on i.MX95: about 3.2 s NPU encoder + 1.3 s prefill = about 4.5 s TTFT at 512x512 [S].
- Other latency claims: ObjectStream about 50% lower TTFT/memory; Look Again 0.45x time; GazeVLM up to 11.6x prefill (given gaze); AdaCodec TTFT 9.26 -> 1.62 s.
- Token count is a poor cost proxy (2610.24740): report wall-clock, TTFT, peak memory and the controller's own overhead.
- No public leaderboard found that normalises accuracy by tokens/FLOPs/TTFT/joules (PAA-Bench is a method). Publishing accuracy-vs-token and accuracy-vs-TTFT frontiers is itself a positioning opportunity.

## 7. Synthesis

### 7.1 Table

| Thread | Closest analogue(s) | What they report | Training-free | To count as a contribution |
|---|---|---|---|---|
| H6 stills, hi-res | ViCrop, ZoomEye, HiVES, Look Again, CVSearch | HR-Bench +15 pts (ZoomEye); V\* 91.6 (CVSearch, S); 0.45x time (Look Again) | yes | better accuracy-vs-tokens/latency frontier on HR-Bench 4K/8K than ViCrop/Look Again, or equal with no VLM pass for selection |
| H6 vs pruning | uniform pooling, FastV, VisionZip | pooling/random >= pruners | yes | beat uniform at matched tokens on tiny-evidence tasks; drop claims of general efficiency |
| H6 foveation | AdaptiveNN, Ocula, GazeVLM | 28x cost cut (trained); 11.6x prefill (given gaze) | mixed | training-free, gaze-free frozen-VLM curve with a compute axis |
| H7 object cache | ObjectStream, SlotNarrative, VideoOrion, VSG-Memory | +10 OVO RTP, 82.5% tokens dropped, 50% TTFT | ObjectStream yes | win on identity-dependent subset vs ObjectStream-like and SimpleStream baselines at same budget; CPU tracker front-end |
| H7 change-driven | TimeChat-Online DTD, CoPE-VideoLM, AdaCodec | about 80-85% fewer tokens; TTFT 9.3->1.6 s | DTD/codec: trained or partly | object-level deltas beat patch-level DTD at equal sent tokens |
| Streaming/memory | SimpleStream, StreamForest | 67.7 OVO / 80.6 StreamingBench with 4 frames | yes | beat SimpleStream on memory subsets without losing real-time perception |
| Edge | FastVLM, SmolVLM | 85x TTFT (0.5B LLM) | n/a | end-to-end latency including controller on the same device |

### 7.2 Where a bio-inspired training-free controller can realistically win or tie (ranked)

1. **Stateful budget allocation for streaming/multi-object cases (the part the controller uniquely owns).** Axis: accuracy at fixed visual-token/KV budget, peak memory, TTFT. Benchmark: OVO-Bench Real-Time and Backward-tracing subsets plus a self-built identity subset. Baselines: SimpleStream (67.7 OVO / 80.59 StreamingBench), ObjectStream (+10.0 RTP, 82.5% tokens dropped). Mechanism: tracker + object files, send-once/re-send-on-change, object-based IOR, onset/depth change triggers. Risk: SimpleStream shows public streaming sets barely reward memory; ObjectStream occupies the idea. Ranked first because this is where classical machinery (state, identity, change) is not replaced by learned guidance and is cheap.
2. **Accuracy per token and TTFT on high-res stills with a question-conditioned guidance signal plus multi-fovea scheduling.** Axis: accuracy at 1/4-1/3 tokens. Benchmark: HR-Bench 4K/8K (not V\*). Baselines: Look Again (0.45x time), uniform raised-resolution at matched time, trained ceiling DeepEyes 75.1/72.6 [S]. Mechanism: learned cheap top-down map (7.4) + IOR to take non-overlapping foveae + global low-res view. Risk: crowded (ViCrop, HiVES, Look Again); realistic outcome is a tie, with the delta being multi-fovea sequencing and a no-extra-VLM-pass option.
3. **Controller latency/energy.** The selector costs milliseconds on CPU vs extra VLM passes in ZoomEye/HiVES recursion. Baseline: Look Again's attention reuse (needs a low-res VLM pass), HiVES efficient variant. Risk: only wins if candidate quality is good without a VLM pass; the coordinator's numbers (gated recognition 0.61 of full-frame detections, +0.15 over random ROI) suggest hand-crafted guidance alone is modest.
4. **Interpretability/auditability** (fixation traces, object files): qualitative differentiator; no benchmark rewards it.
5. **Change-triggered proactive responding / robustness** (onset, depth). Benchmarks: OVO-Bench forward-active, StreamingBench proactive. Risk: hard to attribute.

**Where it cannot win:**
- General VQA at moderate token-pruning ratios: uniform downsampling/pooling is at least as good.
- Absolute V\*Bench accuracy: saturated near 97%.
- Target-specific guidance from hand-crafted low-level channels: H8 not supported, half the priority-map gain is centre bias, bottom-up crop hit rate about 10%. Learned guidance must supply the target prior.
- Trained zoom agents (DeepEyes-class) on accuracy, complex reasoning-with-images; gaze-supervised models when human gaze exists; long-video absolute accuracy vs large-frame-budget 7B+ models.

### 7.3 Ideas for something new

1. **Object-file-keyed token/KV cache with change-triggered re-encoding.** Each tracked object owns a crop-token block (or KV segment) keyed by track id; re-encode only when appearance changes (onset, size, depth, descriptor drift); evict via object-based salience/IOR. Nearest prior: ObjectStream, TimeChat-Online DTD, VSG-Memory. **Delta:** classical CPU tracker as identity source, no VLM internals, explicit change criterion, TTFT/KV reporting. Minimal experiment: Qwen2.5-VL-7B on 100 OVO-Bench clips plus a synthetic identity subset; arms = uniform N frames, SimpleStream-4, object cache; same visual-token budget; per-category accuracy and peak memory.
2. **Closed-loop question-conditioned priority.** Low-res global VLM pass -> question-to-image attention -> top-down channel of the priority map -> field selects multiple clusters -> IOR sequences foveae -> stop on answer stability (Look Again). Nearest prior: ViCrop, HiVES, Look Again. **Delta:** multi-cluster selection with IOR, stability stopping rule, fusion with centre/spatial prior and bottom-up. Experiment: HR-Bench 4K/8K, Qwen2.5-VL-3B/7B; arms = ViCrop single crop, bottom-up only, top-down only, fused+IOR k=1..4; plot accuracy vs visual tokens and wall-clock.
3. **Cheap proposals + learned re-ranking.** 10-30 candidate regions from saliency/tracker, ranked by a CLIP/SigLIP text-region score or one low-res VLM pass. Nearest prior: CVSearch (expert proposals, scan fallback). **Delta:** structured saliency/tracker proposals and budget-aware scheduling. Experiment: recall@k of the answer-bearing region on HR-Bench vs CVSearch-style proposals.
4. **Saliency prior to cut zoom-agent steps.** Order ZoomEye tree children by the priority map; seed DeepEyes with the first crop. Nearest prior: ZoomEye (no ordering prior), TWI analysis (train to ground only where needed). **Delta:** external training-free prior. Experiment: average search steps and time at fixed accuracy on HR-Bench 8K.
5. **Object-level change trigger with codec motion vectors** (free on compressed streams) instead of patch-delta DTD. Experiment: DTD vs object-delta vs codec-MV trigger at matched sent tokens on OVO-Bench RTP / forward-active.
6. **Benchmark contribution:** a small identity-dependent video QA set with accuracy-vs-token/TTFT reporting (first verify no existing set covers it; my search was inconclusive).

### 7.4 Replacing the top-down term: learned-but-cheap guidance, and what the hybrid must beat

Given H8 (learned channel weights not supported) the right split is: **learned cheap signals supply "where is the target / what is relevant"; the classical system supplies state (tracking, object files, IOR, change detection, budget allocation).** Candidate signals, ranked by cost and evidence:

| Signal | Cost | Evidence | Notes |
|---|---|---|---|
| VLM question-to-image cross-attention from the low-res pass (ViCrop; Look Again; HiVES) | one low-res VLM prefill already needed for the answer; reusable | best-supported: ViCrop +gains on 7 VQA sets, Look Again beats uniform at matched time on V\*/HR-Bench, HiVES SOTA claim | needs attention access (not flash-attention friendly; FOCUS notes ViCrop needs full attention weights [S]); layer/head selection matters (HiVES) |
| CLIP/SigLIP text-to-patch similarity (MaskCLIP-style dense features) [M] | one small-encoder pass, no LLM | plausible; I did not retrieve numbers for dense-CLIP saliency on V\*/HR-Bench | text-conditioned, model-independent; good for the video case where the question is known up front |
| DINOv2/v3 feature similarity to an exemplar or an object file's prototype [M] | small encoder pass; matches the object-file idea | not verified here | gives identity re-association and "same object changed?" signal for free |
| Class-agnostic spatial prior (centre bias, category layout) | free | coordinator: category prior beats learned weights; half of the gain is centre bias | keep it - it is the cheapest strong baseline |

What the hybrid must beat, concretely:
1. **The prior-only floor:** centre/category spatial prior (COCO-Search18 found@10 about 0.49 for weights + prior). Any learned signal must show gain *over* the prior, not over bottom-up.
2. **The random-ROI floor** at equal pixels (+0.15 for the current gated recognition): report every result as lift over a random and a uniform arm at equal pixels/tokens.
3. **The VLM-attention-only arm** (ViCrop/Look Again) with no tracker/IOR: the controller's contribution is the *difference* from this arm, so run "attention-only single crop" vs "attention + IOR multi-fovea" vs "+ object-file cache" as an ablation ladder.
4. **SimpleStream** for streaming: memory/identity must beat 4 recent frames at the same token count.
5. Honest framing: in the stills regime the learned signal does the work and the controller adds sequencing; in the streaming regime the controller does the work. Put the main claim in the streaming/identity regime.

## 8. Recommended H6/H7 adjustments
- Reframe H6 from "attention beats uniform" to "question-conditioned attention + coverage" and compare against Look Again / ViCrop / uniform at matched time on HR-Bench.
- H7: add SimpleStream and an ObjectStream-style baseline; a DAVIS tie is uninformative (segmentation, not QA). Move to OVO-Bench / EgoSchema / Perception-Test subsets plus an identity subset.
- Report controller latency and TTFT, not only token counts (2610.24740), and random/uniform/prior floors for every arm.

## 9. References (arXiv unless noted; dates as shown on abstract page where [V])
- ZoomEye, 2411.16044 (EMNLP 2025) - https://arxiv.org/abs/2411.16044
- MLLMs Know Where to Look (ViCrop), 2502.17422 (ICLR 2025) - https://arxiv.org/abs/2502.17422
- DeepEyes, 2505.14362 (May 2025) - https://arxiv.org/abs/2505.14362
- CVSearch, 2605.23655 (22 May 2026, ICML 2026) - https://arxiv.org/abs/2605.23655
- HiVES, 2612.09681 (6 Dec 2026) - https://arxiv.org/abs/2612.09681
- Look Again, Then Trust, 2612.05322 (3 Dec 2026) - https://arxiv.org/abs/2612.05322
- Demystifying Thinking With Images, 2612.12272 (8 Dec 2026) - https://arxiv.org/abs/2612.12272
- V\* leaderboards (vendor-reported) - https://benchlm.ai/benchmarks/vStar ; https://llm-stats.com/benchmarks/v-star
- Token Pruning in MLLMs: Are We Solving the Right Problem?, 2502.11501 (Feb 2025) - https://arxiv.org/abs/2502.11501
- When Token Pruning is Worse than Random, 2512.07580 - https://arxiv.org/abs/2512.07580
- UniPruneBench, 2511.02650 - https://arxiv.org/abs/2511.02650
- Nuwa, 2602.02951 (3 Feb 2026) - https://arxiv.org/abs/2602.02951
- Are We Evaluating VLM Token Pruning Right?, 2610.24740 (17 Oct 2026) - https://arxiv.org/abs/2610.24740
- GazeVLM, 2509.16476 (20 Sep 2025; v2 Nov 2026) - https://arxiv.org/abs/2509.16476
- AdaptiveNN, 2509.15333; Nature MI s42256-025-01130-7 - https://arxiv.org/abs/2509.15333
- Ocula 2612.02359; GazeLens 2610.28502; EgoWAVE 2612.10018; Gaze Attention 2605.13080 [S]
- ObjectStream, 2607.28312 (30 Jul 2026) - https://arxiv.org/abs/2607.28312
- SlotNarrative, 2608.04866 - https://www.alphaxiv.org/abs/2608.04866
- VideoOrion, 2411.16156 (ICCV 2025) - https://arxiv.org/abs/2411.16156
- Visual-State Graph Memory 2611.32369; StreamingTOM 2510.18269; KeyMem 2611.25649; StreamEMS 2608.27881 [S]
- SimpleStream, 2604.02317 (2 Apr 2026) - https://arxiv.org/abs/2604.02317
- StreamForest 2509.24871; OVO-Bench 2501.05510 [S]
- TimeChat-Online, 2504.17343 (ACM MM 2025) - https://arxiv.org/abs/2504.17343 [S numbers]
- CoPE-VideoLM, 2602.13191 (NeurIPS 2026) - https://arxiv.org/abs/2602.13191 [S numbers]; HIMMEL 2605.08158; 2610.12959 [S]
- VISTA/HRVideoBench 2412.00927; LSDBench 2503.12496; KFS-Bench 2512.14017; Q-Frame 2506.22139 [S]
- Keyframe selection: 2610.25418, 2611.10609, 2606.24187, 2510.27280 [S]
- FastVLM, 2412.13303 - https://arxiv.org/abs/2412.13303 [S numbers]; SmolVLM i.MX95 numbers from a search snippet [S]

Not looked up or not verified: SEAL/V\* original, Visual CoT, FOCUS, DyFo, Zoom-Refine, DC2, HiRes-LLaVA, LLaVA-UHD, ViGoRL, Pixel Reasoner, Thyme numbers, Active-O3, FastV/SparseVLM/VisionZip/PyramidDrop/CDPruner/HoloV numbers, Matryoshka/MQT, Video-XL, LongVU, VideoChat-Flash, Flash-VStream, Dispider, ReKV, TrajViT, MOT-QA, Gemma 3n, Moondream, MobileVLM; dense-CLIP/DINO saliency numbers in 7.4. The HiVES abstract's comparison to named proprietary models is as quoted by the fetch tool and not cross-checked.
