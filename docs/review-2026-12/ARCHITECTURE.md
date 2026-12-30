# Design and architecture

This document covers the weak points of the design for the modern track, a
target shape, and a migration order in which every step keeps the frozen thesis
profile bit-identical. It builds on `docs/CRITICAL_REVIEW_2026-09.md` and does
not repeat it. All file references are to the tree at `c44a261`. The full
reading notes, with line references, are in
[appendix/06_architecture.md](appendix/06_architecture.md). None of the target
shape has been built; where a first piece exists, the migration table says so.

## Summary

The system already contains, in embryo, the loop the project is about:

```
priority map → objects → focus → recognition → label memory → next focus
```

Five things are missing for that loop to be the product instead of a
demonstration:

1. **The controller is not in the system.** Crop choice, deduplication, the
   token budget and the "object-file cache" live in Python study scripts
   (`eval/vlm_video.py`, `eval/vlm_frontend.py`). C++ produces a scanpath and
   Python filters it afterwards.
2. **Recognition has no cost.** Processors run synchronously on one focus per
   frame at a fixed cadence. Nothing estimates what a call costs or what it would
   buy, so nothing can allocate.
3. **The object file cannot hold an identity.** Appearance is a three-float mean
   colour. Semantics are vote counts. There is no embedding, no posterior, no
   record of which recogniser said what, and no version that tells a late answer
   whether the object it describes still exists.
4. **Objects come from one place.** The only proposal source is a threshold on the
   fused saliency map. `Cluster` has no mask and no embedding, so a segmenter, a
   detector or a tracker cannot supply objects.
5. **A run is not described by its outputs.** Behaviour, processors, cadence and
   IOR parameters are command-line only; outputs carry no config hash, git
   revision or seed.

## What works and should be kept

| Seam | Verdict |
|---|---|
| `FeatureExtractor` and the feature registry | The best seam. A new feature is one registry entry. |
| `FrameSource` | Deep and good: one `next(Frame&)` hides stills, lists, stereo, video and camera. |
| Cluster → `ObjectFileStore` → `Behavior` | The healthiest part of stage 2 to test: hand-built clusters in, focus out. |
| Interchange format (ADR-0003) | Right as an evaluation contract. |
| Config validation | Unknown keys are rejected at every YAML level since December. |
| `study_common.paired_bootstrap` | Sound statistics infrastructure, used by most studies. |

## Where the design blocks the goals

### The controller lives in Python (ARCH-1)

| Mechanism | Where it is implemented | C++ counterpart |
|---|---|---|
| Crop selection | three policies: `vlm_video.py:crop_view`, `vlm_frontend.py:fovea_views`, `vlm_video_davis.py:box_crop_view` | none |
| Deduplication ("the cache") | `object_picks` = first fixation per label in a finished scanpath; `location_picks` | none |
| Token budget | `vlm_backends.py:estimate_visual_tokens`, `build_arms` | pixels and milliseconds only |
| Question-conditioned top-down | `relevance_map` plus YAML text spliced into a temporary config | a file path read once at construction |
| Tiling and multi-scale merge | `tiled_fixations`: one cold process start per tile | none |
| Recognition by a VLM | `vlm_backends.py` | no VLM result ever reaches an object file |

So "object-IOR beats space-IOR at matched tokens" is a property of the C++
tracker plus Python rules plus a VLM. The C++ system alone cannot reproduce or
deploy it. The "object-file cache" is a filter over a log: it has no staleness,
no re-send on change, no eviction, and no memory of what the model answered.
Changing a crop side or a dedup radius changes results without touching "the
system". In `vlm_video.py` the two crop arms also deduplicate by different rules,
so they differ in more than the hypothesis variable.

The owner has to decide where the controller lives: in the C++ core, or in one
Python module that owns the loop and uses C++ as a perception service. Today it
is in neither.

### Recognition is synchronous and blind to cost (ARCH-2, ARCH-3)

`run_processors()` is called inline at the end of `process_second_stage()`
(`attention_system.cpp:418, 481-545`). A slow processor blocks the frame loop.
The processor set is fixed at construction and every processor fires together.
Firing is a three-valued cadence enum, not a decision. Only the focus is
analysed, one object per frame. `Processor::process(file, roi)` returns a class
label and a scalar confidence; it cannot return an embedding, a mask or text, and
its cost fields are filled in afterwards. Results are bound through
`find_active(label)`, so an answer for a file that merged or went inactive is
dropped: harmless while calls are synchronous, wrong as soon as they are not.

The ranking a scheduler needs is spread over three places:
`Exploration::higher_priority`, `Identification::is_settled`, and the M17 object
value. A `Behavior` returns one focus for this frame, which is too narrow for an
allocation over objects, processors and time.

### The object file is thesis-shaped (ARCH-5)

Identity is position plus mean colour plus a positional vector of feature means.
Re-identification (M19) is two colour gates and a speed-widened position gate.
Matching is greedy nearest-first, open-coded in four functions with no distance
abstraction. There is no split handling: when one file becomes two clusters the
second is simply new. Per-object features are stored by position while weights
are keyed by name, and the set of applicable features changes after frame 0.
An opt-in key, `object_files.features_by_name`, now stores and compares them
by name; it is off by default and set in one profile.

### One object source (ARCH-4)

`segment()`, `proto_objects()` and `field_clusters()` are members of
`AttentionSystem`, selected by a two-valued enum. Masks are computed to take
feature means and then thrown away. For M21 and M22 this is inverted from what is
needed: saliency should be a score on proposals, and the proposals should come
from whichever source finds objects.

### No streaming boundary, no clock (ARCH-6, ARCH-7)

Python drives C++ through one subprocess per image, scene or tile, with stderr
discarded. C++ never calls Python. A Python model can therefore act only on a
finished scanpath and cannot raise an object's priority. ADR-0003 is right for
evaluation and wrong for a controller.

Every dynamic is per frame: `leaky_alpha`, `ior_decay`, value decay, inactive
age, dwell, velocity. `Frame::timestamp` is the construction time and nothing
reads it. The December velocity fix (divide by elapsed frames) is a symptom.
Asynchronous recognition and dropped frames need real time.

### State and provenance (ARCH-8, ARCH-9)

`RunState` owns pipeline state only. `AttentionSystem` keeps a second previous
frame, a second neural field and a second frame counter in private members, with
two reset paths. Strategy state is split three ways (RunState, `mutable` members,
system members), which is how the random selection's generator escaped the
reset until it was fixed in December.

ADR-0003 promises a config hash in the result JSON. It was never implemented.
Outputs record no git revision, build, command line, effective configuration,
input manifest or seed. Which profile the H8 confirmatory run used could not
be answered from any artefact; the author had to supply it. For a project
whose product is hypothesis verdicts, this is the largest reproducibility gap
and the cheapest to close.

### Smaller structural points

- Recognition is used in two contradictory ways: the face detector runs on the
  whole frame every frame inside stage 1, as a feature, while H2 is about gating
  recognisers (ARCH-11).
- Fusion, selection and behaviour factories are `if` chains; only features and
  processors are registries, although ADR-0002 says registry (ARCH-12). M20 and
  M17 are bolted on after `fuse()` in an order defined by a comment.
- Three conventions for native-resolution regions, with the ROI margin code
  copied between `attention_system.cpp` and `live_demonstrator.cpp`, and a third
  in Python (ARCH-13).
- The pipeline runs peak selection every frame even when the second stage
  re-segments and ignores the peaks (ARCH-14). This is the mechanism behind the
  inert `selection: random` control.
- One static library, a 1241-line `main.cpp` with seven hand-rolled option
  loops, and one monolithic test binary (ARCH-15).
- Evaluation measures scanpath quality, not controller value. The mock VLM
  answers correctly whenever an oracle says the target is visible, so it tests
  plumbing and cannot show that a crop is visible but unreadable (ARCH-17).

## Target shape

The principle: with no new option set, the thesis path is exactly today's code
path. Each addition sits behind an interface whose default is absent or
equivalent.

```
FrameSource → FrameContext{index, t_capture, dt, analysis, native, scale}
Stage 1: AttentionPipeline::process(ctx, const TaskPrior*)          (unchanged by default)
  priority = ordered terms {fusion, channel weights, dense prior, history, object gain}
ObjectSource (SaliencyBlob | Field | ExternalMask | …) → vector<ObjectProposal>
ObjectFileStore (pluggable AffinityModel; ObjectFile v2)  ←  ResultMailbox
Controller:  Behavior (rank provider, thesis path)  |  Scheduler (plans Requests under a Budget)
Executor → Processor (inline | thread pool | remote worker) → Result → mailbox → store.apply
Outputs: scanpath/trace + provenance + requests.jsonl (cost, latency, tokens per call)
```

```cpp
struct TaskPrior { std::string id; std::map<std::string,float> channel_weights; float factor = 0;
                   cv::Mat spatial; std::vector<float> embedding; };

struct ObjectProposal { cv::Mat1b mask; cv::Rect bbox; float objectness; std::string source;
                        std::vector<float> embedding; };
class ObjectSource { virtual std::vector<ObjectProposal> propose(const FrameContext&, const cv::Mat& priority) = 0; };

struct Signature { cv::Vec3f colour; std::map<std::string,float> feature_means;
                   std::vector<float> embedding; float embedding_conf = 0; };
struct LabelPosterior { std::map<std::string,float> p; float entropy() const; };
struct RecognitionRecord { std::string processor; int request_id; double t_s; Result result;
                           double cost_ms, cost_tokens; int object_version; };

struct Request { int id, object_label, object_version; std::string processor;
                 cv::Rect roi_native; float priority; double deadline_t_s; };
struct Result  { int request_id; Status status; std::string cls; float conf;
                 std::vector<float> embedding; cv::Mat1b mask; std::string text; double ms, tokens; };

class Processor { virtual Cost estimate(const ObjectFile&, cv::Rect roi) const = 0;
                  virtual Result run(const Request&, const FrameContext&) = 0; };
class Executor  { virtual void submit(Request, Processor&) = 0; virtual std::vector<Result> drain() = 0; };

struct Budget { double ms_per_frame; double tokens_per_window; int max_in_flight; };
class Scheduler { virtual std::vector<Request> plan(const ObjectFileStore&, const std::vector<Processor*>&,
                                                    const Budget&, const FrameContext&) = 0; };
// value(o, p) = P(relevant | o) × expected information gain(o, p) × staleness(o) / estimate(o, p).ms
```

`ObjectFile` gains, additively: mask, track state and a version counter,
timestamped trajectory, a `Signature` and its leaky average, a `LabelPosterior`
with per-processor evidence, a recognition history, interest and uncertainty,
last-attended and last-processed time, and cumulative cost. The existing
`best_label()` and vote views stay as derived views, so Identification, the
writers and the demonstrator keep working.

`Executor::Inline` reproduces today's behaviour. With a thread pool or a remote
worker the loop drains a mailbox once per frame; `store.apply(result)` resolves
by label, follows merges, reaches inactive files, and uses the version to
down-weight or drop an answer about an object that has changed.

For models that must run in the loop (a segmenter, an embedding network, a VLM)
add a second boundary next to the file interchange: a long-lived Python worker
behind the same C++ `Processor` interface. Files stay the evaluation contract.

Existing code that carries over: `segment`, `proto_objects`, `field_clusters`
become sources. The three correspondence rules become affinity models, with the
thesis rule untouched. `LabelMemory` becomes a view on the posterior. The three
behaviours become rank providers. `ProcessorStats` becomes `Cost`.
`TopDownWeights` and `learn_top_down_weights` become a runtime `TaskPrior`, which
also allows learning weights online from an attended, recognised object.

## Migration order

Each step can be merged alone with the test suite and goldens green.

| # | Step | Size | Risk to the frozen track |
|---|---|---|---|
| 1 | Provenance block in every output (git revision and dirty flag, build and OpenCV version, command line, effective config and its hash, input manifest, seeds); `--print-config`; Python studies copy it and refuse to `--resume` across a hash change | S | none (additive) |
| 2 | Second-stage choices into YAML (`attention_system: {behavior, processors, cadence, roi_margin, ior}`), command line as override; replace the factory `if` chains with one `Registry<T>` | S | none; add a test that CLI-only and YAML-only runs give the same scanpath |
| 3 | One shared `roi_for(object, margin, frame)` used by `--attend`, the live path and exported crop boxes | S | none |
| 4 | Name-keyed feature signatures and an explicit "unknown" instead of distance 0 on mismatch. An opt-in key for the first half exists (`object_files.features_by_name`) | S–M | medium: treat as a bug fix, verify the thesis goldens |
| 5 | `FrameContext` with a clock; rate-based decays that equal today's constants at dt = 1 | M | low; assert equivalence |
| 6 | `ObjectProposal` and `ObjectSource`; wrap the existing producers, keep masks; add an `ExternalMaskSource` that reads a mask directory (the first slice of M21, testable with the synthetic generator's ground truth; a first version, `cluster_source: external`, is on the branch `exp/h9-oracle`) | M | low (code motion) |
| 7 | Additive `ObjectFile` v2 fields; writers emit them only when non-empty | M | none |
| 8 | Result mailbox with merge-aware and inactive-aware addressing; inline executor as default | M | none |
| 9 | `Processor::estimate`, measured cost per processor, `requests.jsonl` | M | none; no decision changes yet |
| 10 | Scheduler: first a `PerDwellScheduler` that reproduces today's cadence against a golden, then an opt-in value scheduler with a budget | M | none |
| 11 | Recognition feeding the dense map: a per-object gain channel, default weight 0 | S–M | none |
| 12 | A controller simulator (hidden classes, recognisers with cost and accuracy versus resolution, an enforced budget, value versus spend). Build this before making any claim about the controller. A first version, an offline replay over real traces, is on the branch `exp/recognition-scheduler` (`docs/RECOGNITION_SCHEDULER_PILOT.md`) | M–L | none |
| 13 | Remote worker boundary and asynchronous executor, with a mock worker first so CI exercises the full loop | M | none |
| 14 | Runtime `TaskPrior`; online weight learning from a recognised object's signature | M | none |
| 15 | Housekeeping in parallel: a logger sink instead of `std::cout`, double-precision timings, `std::call_once` for registration, skip peak selection when the second stage owns it, split the library and `main.cpp` | S each | none |

Steps 1 to 3 are a few days and remove the causes of three errors this review
found: the inert control (a mode would reject keys it ignores), the H8 question
no artefact could answer, and the drift between the live and headless ROI
policy.
