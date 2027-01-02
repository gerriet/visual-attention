# Result Interchange Format (`attention-result/v1`)

Every model in this project — the C++ classic pipeline, future C++ variants,
and Python-side learned models — emits its results in this one format, and the
Python evaluation layer only ever consumes this format. Adding a new model
never requires touching the harness.

A result is two files side by side:

1. **`<name>.json`** — run metadata and the ordered fixation sequence
2. **`<name>_saliency.png`** — the saliency map as 16-bit grayscale PNG,
   values linearly mapped from [0, 1] to [0, 65535], same resolution as the
   source image

## Producing results

- C++: `attention <image> --no-display --emit-json out/result.json`
  (also works in `--config` mode), or `attention::io::ResultWriter::write()`
  from code.
- Python models: write the same JSON/PNG pair directly.

## Consuming results

- `eval/compare_scanpaths.py golden.json actual.json` — loose behavioral
  equivalence check (position tolerance, order tolerance); used by the
  behavioral CTest suite against `tests/golden/<image>/result.json`.
- Future: metric computation and report generation in `eval/` (roadmap M4).

## JSON schema

```json
{
  "schema": "attention-result/v1",
  "source": {
    "image": "input filename, e.g. inputc.png (informational only)",
    "width": 256,
    "height": 256
  },
  "generator": {
    "name": "attention-framework",
    "variant": "classic-weighted-sum"
  },
  "provenance": { "see": "Provenance, below" },
  "params": { "free-form, generator-specific": "echo of the configuration" },
  "saliency_map": "result_saliency.png",
  "fixations": [
    { "n": 0, "x": 42, "y": 57, "value": 1.0 }
  ],
  "timing_ms": { "free-form, generator-specific": 0 }
}
```

Field notes:

- **`fixations`** is the scanpath: ordered by attention sequence (`n`
  ascending). `x`/`y` are pixel coordinates in the source image. `value` is
  the generator's salience measure for that fixation — the map value at the
  peak for nms/ior, the cluster mean for neural-field. Comparators must rank
  by it, not interpret its absolute scale. This is the field consumers rely
  on.
- **`saliency_map`** is a path relative to the JSON file.
- **`source.image`** is informational; comparators must not interpret it
  (golden files may contain paths from another machine).
- **`params`** and **`timing_ms`** are generator-specific and not part of the
  comparison contract. Neither is **`provenance`**: it says what produced the
  file, and two results that agree differ in it.
- *Breaking* schema changes bump the version (`attention-result/v2`);
  consumers check the prefix. Additive optional fields are non-breaking and do
  **not** bump the version — consumers must ignore fields they don't know.

## Provenance

Every file the binary writes in one of the formats on this page (a result, a
scanpath, a shadow scanpath, the index of a trace) carries a `provenance`
object, so that the file itself answers what produced it:

```json
"provenance": {
  "git": { "revision": "d5ce1937b68c4c19a708cde0bed2c1327487bbba", "dirty": false },
  "build": { "type": "Release", "compiler": "gcc 13.3.0", "opencv": "4.6.0" },
  "command_line": ["build/attention", "--attend", "clip.avi", "--config", "configs/attend.yaml", "--seed", "3"],
  "seed": 3,
  "config": {
    "sha256": "d0e0dbf81279f249ba940ed49437969cfcdc7885ccc9beabb99c07e900919695",
    "resolved": "pipeline:\n  fusion: weighted-sum\n  selection: nms\nfeatures:\n  ..."
  }
}
```

- **`git`** is the commit the binary was built from, looked up at build time.
  `dirty` means tracked files differed from that commit when it was built.
  Outside a checkout the revision is `"unknown"`. `attention --version` prints
  `git` and `build` on their own.
- **`command_line`** is the call as given, with one change: an argument that
  starts with the home directory has `~` in its place, so that a file can be
  shared without the account name.
- **`config.resolved`** is the configuration the run resolved to, as canonical
  YAML: the profile, the defaults it left alone, and the command-line options
  that override it, with every key written out. Only the keys the mode reads
  are in it. It is the text `attention <the same arguments> --print-config`
  prints, and it loads as a profile for the same mode.
- **`config.sha256`** is the SHA-256 of exactly that text: the config hash.
  Two runs with the same hash ran the same configuration, whichever way it was
  given. The text is canonical so that this holds across machines: numbers are
  in their shortest exact form, and free-form parameter sections have their
  keys sorted. The hash says nothing about the code; that is what `git` is for.
  A strategy's own defaults, where a profile leaves them unset, are code.
- **`seed`** is the run's seed where the mode has one (`--attend`), else
  `null`. It is recorded beside the configuration and is not part of the hash,
  so the repetitions of one arm share a hash and differ in the seed. A shadow
  scanpath reports its own behavior and inhibition parameters in `resolved`.

A mode that writes pictures into a directory (`--batch`, `--sequence`,
`--live` without a display, `--attend` with its per-frame pictures, a single
image or stereo pair) cannot put this into the pictures. It writes
`attention_run.json` into that directory instead:

```json
{ "schema": "attention-run/v1", "provenance": { "...": "as above" } }
```

It describes the run that last wrote there. `--learn-weights`, which prints a
profile fragment, and `--emit-features` on its own leave no record.

Not recorded: the content of the input. The command line names it.

The Python studies write the matching record into their summaries and, with
every invocation, into `<out>/provenance.json` (`eval/run_provenance.py`): the
checkout's revision, the command line, every seed argument, the hash of each
profile file passed, and what the binary's `--version` reports. With
`--resume`, a study stops if the binary or a profile differs from the ones
that wrote the results already there; `--allow-mixed-resume` continues and
records the mix.

A study on generated scenes also records, under `seed_registry`, which scene
seeds the run used, what the ledger of seeds says about them, and, for a
confirmatory run, the experiment and its claim as committed (`eval/README.md`,
"Scene seeds"). A scene generated for a confirmatory experiment names it in
its `gt.json` (`"experiment"`); other scenes have no such field.

## Scanpath format (`attention-scanpath/v1`)

The AttentionSystem (M6) runs the second selection stage and a behavior over a
*stream* and emits a scanpath — a sibling schema to the single-frame result
above, written by `--attend --emit-scanpath`:

```json
{
  "schema": "attention-scanpath/v1",
  "generator": { "name": "attention-framework", "behavior": "exploration" },
  "provenance": { "see": "Provenance, above" },
  "frames": 3,
  "scanpath": [
    { "frame": 0, "label": 1, "x": 29, "y": 142, "saliency": 0.62,
      "bbox": [x, y, w, h] }
  ],
  "objects": [
    { "label": 1, "x": 29, "y": 142, "size": 640, "saliency": 0.62,
      "avg_saliency": 0.60, "created_frame": 0, "last_selected_frame": 2 }
  ]
}
```

- **`scanpath`** is the ordered sequence of foci, one per frame that produced
  one. `label` is the object file focused; `x`/`y` its centroid. Comparators
  should match by frame + position within a tolerance — object-file `label`s
  are creation-order dependent and not stable across algorithm changes.
- **`objects`** is the final active world model (object files at stream end).
- Compared by `eval/compare_scanpath_json.py` (focus position per frame).
  Where a sequence leaves the focus to chance (a first frame of pure noise),
  `eval/check_scanpath.py` checks stated expectations instead of a golden.

## `attention-trace/v1` — what the model computed on every frame

`attention-scanpath/v1` records where attention went; a trace records what the
system saw and knew at each moment, which is what a visualization or a figure
needs. Written by `--attend --emit-trace <dir>` (`io::TraceWriter`).

```
<dir>/trace.json            index: frames, size, feature names, map scales, provenance
<dir>/frame_0000/state.json focus + every object file, active and inactive
<dir>/frame_0000/saliency.png          16-bit, fixed [0, 1]
<dir>/frame_0000/field.png             16-bit, fixed [-2, 2]
<dir>/frame_0000/feature_<name>.png    16-bit, fixed [0, 1]
```

- Frame directories are numbered contiguously from zero **by the writer**; the
  system's own frame index is the `frame` field inside `state.json`.
- Every map is on a **fixed** scale, never per-frame normalized, so a change in
  brightness between two frames means the response changed. `trace.json`'s
  `map_scales` gives the decoding (`value/65535 * (hi - lo) + lo`), and each
  frame records the field's true `field_range` so a reader can see whether the
  fixed encoding clipped.
- A feature that is not applicable on a frame (onset, on the first one) simply
  has no file; `state.json` lists the features present on that frame and
  `trace.json` the union over the stream.
- `objects` carries every object file — active *and* inactive, since "the model
  still knows about it" is part of the state — with position, box, size,
  saliency, creation/last-seen/last-selected frames, selection count, mean
  colour, per-feature means, a trajectory tail, and any recognition label.

### Recognition extensions (M13, additive — only present when processors ran)

When `--attend` runs recognition processors (`--processors hog-person,...`),
three optional additions appear; consumers that don't know them ignore them:

```json
  "objects": [
    { "label": 3, ..., "labels": {"best": "person", "confidence": 0.71,
                                  "votes": 3, "inspections": 4} }
  ],
  "annotations": [
    { "frame": 12, "object": 3, "processor": "hog-person", "class": "person",
      "confidence": 0.71, "pixels": 48200, "ms": 2.9,
      "detections": [ {"box": [x, y, w, h], "confidence": 0.71, "label": "person"} ] }
  ],
  "processing": { "processors": [
    { "name": "hog-person", "calls": 29, "pixels": 1445019, "ms": 84.8 } ],
    "controller": "attention", "frames": 300, "frame_pixels": 132710400,
    "detector_calls": 29, "detector_pixels": 1445019, "detector_ms": 84.8,
    "controller_ms": 41230.5, "total_ms": 41315.3 }
```

- **`objects[].labels`** is the object file's accumulated label memory: the
  majority-vote class, its mean confidence, votes for it, and how often the
  object was inspected at all (an inspection with no recognition still counts —
  evidence of "looked, found nothing").
- **`annotations`** is the flat, frame-stamped log of every processor firing.
  `object` is the inspected object file (`-1` = a whole-frame run, the ungated
  baseline arm of the gated-recognition study). `class` is empty when nothing
  was recognized. Detection `box`es are in image coordinates in both arms, so
  gated and full-frame detections compare directly.
- **`processing`** totals the compute per processor — the cost side of the H2
  accuracy-vs-compute curves (`pixels` is the hardware-independent measure,
  `ms` the wall-clock). Since the H2 controls (docs/H2_CONTROLS_REDONE.md) the
  block also carries an honest cost split, additive and always present when
  processors were configured: `detector_*` is what the processors cost;
  `controller_ms` is everything else the arm needed to decide where to run
  them (saliency pipeline + second stage for `controller: "attention"`; the
  background model for `"mog2"`; nothing for `"none"` — the detector-only
  strided full-frame arm — and `"random-window"`); `total_ms` is their sum.
  `frames` / `frame_pixels` give the full-frame-every-frame budget. Frame
  decode and per-frame callbacks are excluded from every arm. Each
  annotation of a gated run also carries `roi: [x, y, w, h]`, the region
  handed to the processor.

### Belief extensions (additive — only present with `belief.model: posterior`)

A profile that sets `attention_system.belief.model: posterior`
(`configs/attend_belief.yaml`, docs/IDENTITY_CORE.md) keeps a probability for
each label on every object file. The fields below then appear; with the vote
counter, which is the default, none of them is written and the files are
unchanged.

In the scanpath file, each entry of `objects`:

```json
  { "label": 97, ..., "labels": {"best": "person", ...},
    "version": 0,
    "belief": {"claim": "person", "probability": 0.977, "none": 0.023} }
```

In a trace, each `frame_NNNN/state.json`:

```json
  "events": [ {"kind": "revival", "label": 4},
              {"kind": "duplicate_fold", "label": 7, "other": 12} ],
  "objects": [
    { "label": 30, ..., "version": 2,
      "belief": {"claim": "person", "p": {"person": 0.976}, "none": 0.024,
                 "unseen": 0, "observations": 1} }
  ]
```

- **`belief.claim`** is the label whose probability is at least
  `belief.claim` of the profile, or `null`. The scanpath gives its
  `probability`; the trace gives `p`, the probability of every label
  recognition has returned for the file since its belief last stood at the
  prior, and `observations`, the number of results taken in since then.
- **`belief.none`** is the probability that the file is on no object, and
  **`belief.unseen`** the probability of all labels of the vocabulary that were
  not returned, together. `p`, `none` and `unseen` sum to 1.
- **`events`**: what happened to a file's identity on the frame. `kind` is one
  of `merge`, `revival`, `reidentification`, `duplicate_fold`, `size_jump`,
  `position_jump` (docs/IDENTITY_CORE.md, "Tracking events"); `label` is the
  file, `other` the second file of a merge or fold. A file can have several
  events on a frame, and an event can name a file that a fold of the same
  frame removed: it is then in no `objects` list.
- **`version`** counts the file's tracking events. A recognition request is
  made for one version of a file; each entry of `annotations` for an object
  file carries that `version` too.
- **`events`** lists what the tracker did to file identities on this frame:
  `revival` (an inactive file was taken up again by position or features),
  `reidentification` (the same, by appearance, under persistent identity),
  `duplicate_fold` (file `other` was folded into `label`), `merge` (thesis
  rule: `label` is a new file made of two, one entry per predecessor in
  `other`; or `label` is a predecessor that continues after a merge, and
  `other` the merged file it replaces). The list is empty on most frames.
  `labels` (the vote counts) is written as before, so that the two can be
  compared on one run.
