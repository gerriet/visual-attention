#!/usr/bin/env python3
"""Which scene seeds are spent, and the check that keeps a confirmatory run on
fresh ones.

Every synthetic scene of the studies comes from one generator,
tools/make_dynamic_scene.py, and a scene is its seed. The project's bar for a
confirmatory result asks for "fresh seeds, touched once"
(docs/HYPOTHESIS_CLOSURE_PLAN.md). This is the ledger and the check behind that
sentence.

The ledger is eval/seed_registry.json, a tracked file. A block of seeds is in
one of three states:

  development  free for tuning, smoke tests and any exploratory run; never
               accepted by a confirmatory run
  spent        a run has used them and its results were looked at
  reserved     claimed by a confirmatory experiment that is not closed yet; no
               other run may generate these scenes

A confirmatory experiment moves through the ledger in three steps, and the two
that change it are commits:

  claim   reserves a block that nothing has used, and records before the run
          where the prediction is written and how the experiment answers the
          project's rules for experiments (CONTRIBUTING.md): the chance floor,
          the engineering baseline, the oracle, the controller's cost, and for
          synthetic scenes what keeps identity out of appearance. Commit it.
  run     a study started with `--confirmatory NAME` accepts only seeds of that
          claim, and only from a committed checkout: the revision in its
          outputs then contains the claim and the code that ran.
  close   marks the block spent and names the write-up. Commit it.

An exploratory run (no `--confirmatory`) is refused only on a reserved block.
On seeds that are in no block it runs, says so on stderr, and the seeds should
then be recorded with `spend`.

What a run used is in its outputs: every scene's gt.json carries its seed, and
a study's <out>/provenance.json carries the blocks it asked for. `scan` reads
both, and `claim` refuses a block that local outputs already contain.

What this does not do: it covers generated scenes only. The data sets a study
has used are listed in the same file for the record and are not checked by any
program. And it stops accidents, not intent: the ledger is a text file.

  eval/seed_registry.py                       the ledger as a table
  eval/seed_registry.py check --first 8000 --count 30
  eval/seed_registry.py claim --experiment h1-rerun --count 30 --purpose ... (see claim --help)
  eval/seed_registry.py close --experiment h1-rerun --doc docs/H1_RERUN.md
  eval/seed_registry.py spend --first 8000 --count 10 --used-by "what ran"
  eval/seed_registry.py scan results/
"""

import argparse
import datetime
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
REGISTRY = os.path.join(HERE, "seed_registry.json")
SCHEMA = "seed-registry/v1"
STATES = ("development", "spent", "reserved")

# A study passes the experiment's name to the scene generator through the
# environment, so that every scene it generates, in whatever worker process, is
# checked against the same claim without each call site handing it on.
ENVIRONMENT = "ATTENTION_EXPERIMENT"

# The project's bar: n >= 20 independent units per cell
# (docs/HYPOTHESIS_CLOSURE_PLAN.md, rule 4). A claim below it could not carry a
# confirmatory result.
MIN_CONFIRMATORY_SEEDS = 20

# What a claim states before the run. Each answer is free text; "n/a: <reason>"
# is an answer, an empty field is not. The first is rule 2 of the project's bar,
# the others are the rules the December 2026 review added (CONTRIBUTING.md).
DESIGN = (
    ("prediction", "the tracked file that holds the prediction, written before the run "
                   "(what is expected, and what would refute it)"),
    ("chance_floor", "the arm that picks at random at an identical budget"),
    ("baseline", "the plainest engineering baseline, and how it is tuned as carefully as the model's own arm"),
    ("oracle", "the arm that shows the best possible, so the distance to it is known"),
    ("cost", "how the controller's cost appears on the same axis as the saving it buys"),
    ("identity", "synthetic scenes: what keeps an object's identity from being readable off its appearance"),
)

CONFIRMATORY_HELP = ("run as the confirmatory experiment NAME: accept only scene seeds that " +
                     os.path.relpath(REGISTRY, REPO) + " reserves for it, and only from a committed checkout "
                     "(eval/seed_registry.py --help)")

_NAME = re.compile(r"^[a-z0-9][a-z0-9._-]*$")


class RegistryError(ValueError):
    """The ledger file does not say what it must."""


def _relative(path):
    return os.path.relpath(path, REPO) if os.path.abspath(path).startswith(REPO + os.sep) else path


def validate(registry):
    """Raise RegistryError unless `registry` is a ledger every check can rely on:
    blocks that do not overlap, each in a known state, and every reserved block
    with its experiment and a complete design."""
    if not isinstance(registry, dict) or registry.get("schema") != SCHEMA:
        raise RegistryError("not a %s file" % SCHEMA)
    blocks = registry.get("blocks")
    if not isinstance(blocks, list):
        raise RegistryError("'blocks' must be a list")
    state_of = {}
    for block in blocks:
        first, last = block.get("first"), block.get("last")
        where = "block %r-%r" % (first, last)
        if not (isinstance(first, int) and isinstance(last, int)) or isinstance(first, bool) or first < 0 or last < first:
            raise RegistryError("%s: 'first' and 'last' must be integers with 0 <= first <= last" % where)
        if block.get("state") not in STATES:
            raise RegistryError("%s: 'state' must be one of %s" % (where, ", ".join(STATES)))
        experiment = block.get("experiment")
        if experiment is not None and not (isinstance(experiment, str) and _NAME.match(experiment)):
            raise RegistryError("%s: experiment name %r (lower-case letters, digits, '.', '_', '-')" % (where, experiment))
        if block["state"] == "reserved":
            if not experiment:
                raise RegistryError("%s: a reserved block names its experiment" % where)
            design = block.get("design") or {}
            missing = [key for key, _ in DESIGN if not str(design.get(key) or "").strip()]
            if missing:
                raise RegistryError("%s: the claim of '%s' does not say: %s" % (where, experiment, ", ".join(missing)))
        if block["state"] == "development" and experiment:
            raise RegistryError("%s: a development block belongs to no experiment" % where)
        if experiment:
            if state_of.setdefault(experiment, block["state"]) != block["state"]:
                raise RegistryError("experiment '%s' has blocks in two states; an experiment is open or closed" % experiment)
    ordered = sorted(blocks, key=lambda b: b["first"])
    for before, after in zip(ordered, ordered[1:]):
        if after["first"] <= before["last"]:
            raise RegistryError("blocks %d-%d and %d-%d overlap" % (before["first"], before["last"],
                                                                 after["first"], after["last"]))
    if not isinstance(registry.get("data", []), list):
        raise RegistryError("'data' must be a list")
    return registry


def load(path=None):
    path = path or REGISTRY
    try:
        with open(path) as handle:
            registry = json.load(handle)
    except ValueError as error:
        raise RegistryError("%s: %s" % (_relative(path), error))
    try:
        return validate(registry)
    except RegistryError as error:
        raise RegistryError("%s: %s" % (_relative(path), error))


def save(registry, path=None):
    path = path or REGISTRY
    validate(registry)
    registry["blocks"].sort(key=lambda b: b["first"])
    with open(path, "w") as handle:
        json.dump(registry, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def ranges(pairs):
    """[(first, count), ...] as merged, sorted [first, last] ranges. Empty
    blocks (count <= 0) are dropped."""
    spans = sorted([first, first + count - 1] for first, count in pairs if count > 0)
    merged = []
    for first, last in spans:
        if merged and first <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], last)
        else:
            merged.append([first, last])
    return merged


def seeds_as_ranges(seeds):
    return ranges((seed, 1) for seed in set(seeds))


def show(span):
    return "%d" % span[0] if span[0] == span[1] else "%d-%d" % (span[0], span[1])


def label(first, last):
    """"seed 7" or "seeds 7-9", to open a message about them."""
    return ("seed %d" % first) if first == last else "seeds %d-%d" % (first, last)


def pieces(registry, span):
    """`span` cut along the ledger: [(first, last, block or None), ...] in
    order, where None marks seeds that are in no block."""
    first, last = span
    out = []
    at = first
    for block in sorted(registry["blocks"], key=lambda b: b["first"]):
        if block["last"] < at or block["first"] > last:
            continue
        if block["first"] > at:
            out.append((at, block["first"] - 1, None))
        out.append((max(at, block["first"]), min(last, block["last"]), block))
        at = block["last"] + 1
        if at > last:
            break
    if at <= last:
        out.append((at, last, None))
    return out


def _who(block):
    parts = [block.get("used_by") or block.get("purpose") or "no note"]
    if block.get("doc"):
        parts.append(block["doc"])
    return ", ".join(parts)


def open_claims(registry, experiment):
    return [b for b in registry["blocks"] if b.get("experiment") == experiment and b["state"] == "reserved"]


def decide(registry, spans, experiment=None):
    """(refusals, unregistered): why the seeds in `spans` may not be used by an
    exploratory run (`experiment` None) or by the confirmatory experiment named,
    and the ranges that are in no block.

    Exploratory: only a reserved block refuses; an exploratory run there would
    spend seeds an experiment was promised. Confirmatory: every seed has to be
    in an open claim of that experiment, so anything else refuses, each with
    its own reason.
    """
    refusals, unregistered = [], []
    if experiment is not None and not open_claims(registry, experiment):
        closed = [b for b in registry["blocks"] if b.get("experiment") == experiment]
        refusals.append("experiment '%s' is closed: its seeds %s are spent" %
                        (experiment, ", ".join(show((b["first"], b["last"])) for b in closed)) if closed else
                        "experiment '%s' has no claim in the ledger" % experiment)
    for span in spans:
        for first, last, block in pieces(registry, span):
            name = label(first, last)
            if block is None:
                unregistered.append([first, last])
                if experiment is not None:
                    refusals.append("%s: not claimed" % name)
            elif block["state"] == "reserved":
                if block["experiment"] != experiment:
                    refusals.append("%s: reserved for the confirmatory experiment '%s'" % (name, block["experiment"]))
            elif experiment is not None:
                refusals.append("%s: %s" % (name, "development" if block["state"] == "development"
                                            else "spent (%s)" % _who(block)))
    return refusals, unregistered


def _binary_sources_changed(revision):
    """True unless the C++ sources at HEAD are those of `revision`, the commit
    the binary was built from. A commit that only touches the ledger or a
    document leaves the binary valid, so equality of revisions is not asked."""
    try:
        done = subprocess.run(["git", "-C", REPO, "diff", "--quiet", revision, "HEAD", "--",
                               "src", "include", "cmake", "CMakeLists.txt"], capture_output=True)
        return done.returncode != 0
    except OSError:
        return True


def _committed(path):
    """Is `path` (relative to the repository) a file of the revision checked
    out? An untracked file is not: it leaves the checkout clean and is in no
    revision, so the outputs of a run could not point to it."""
    try:
        done = subprocess.run(["git", "-C", REPO, "cat-file", "-e", "HEAD:%s" % path], capture_output=True)
        return done.returncode == 0
    except OSError:
        return False


def _checkout_problems(record):
    """Why this checkout and binary cannot carry a confirmatory run."""
    problems = []
    git = record.get("git") or {}
    if git.get("revision", "unknown") == "unknown":
        problems.append("the checkout has no git revision, so the outputs could not say what ran")
    elif git.get("dirty"):
        problems.append("tracked files differ from revision %s. Commit first (the claim included), so that the "
                        "revision in the outputs contains the claim and the code that ran" % git["revision"][:12])
    if "binary" in record:
        build = (record["binary"] or {}).get("git")
        if not build or build.get("revision", "unknown") == "unknown":
            problems.append("the binary does not report the revision it was built from (--version); rebuild it")
        elif build.get("dirty"):
            problems.append("the binary was built from a tree with uncommitted changes; rebuild it from a commit")
        elif not git.get("dirty") and _binary_sources_changed(build["revision"]):
            problems.append("the binary was built from %s and the C++ sources differ at the current revision; "
                            "rebuild it" % build["revision"][:12])
    return problems


def guard(record, scene_seeds=(), experiment=None, development=(), registry=None):
    """Call once in a study, before its first scene is generated, with the
    provenance record of the invocation.

    `scene_seeds` are the blocks the results rest on, `development` the blocks
    used for tuning inside the same invocation, both as [(first, count), ...].
    Without `experiment` the run is exploratory. With it (the study's
    --confirmatory NAME) the run is that experiment's confirmatory run.

    Stops with SystemExit if the seeds may not be used this way. Otherwise
    returns `record` with a "seed_registry" entry that says which seeds the run
    asked for and under which claim, and sets the environment so that the scene
    generator applies the same check to every scene.
    """
    try:
        registry = registry or load()
    except (OSError, RegistryError) as error:
        raise SystemExit("seed registry: %s" % error)
    fresh, tuning = ranges(scene_seeds), ranges(development)
    problems = []
    if experiment is not None:
        if not fresh and not tuning:
            problems.append("this invocation generates no scenes, and the registry checks scene seeds only")
        problems += _checkout_problems(record)
        # The prediction has to be in the revision the outputs name. A claim is
        # made with the file on disk; only the run can ask that it is committed.
        for path in sorted({(claim.get("design") or {}).get("prediction") or ""
                            for claim in open_claims(registry, experiment)} - {""}):
            if not _committed(path):
                problems.append("the prediction %s, named by the claim, is not committed at the current "
                                "revision; commit it before the run" % path)
    refusals, unregistered = decide(registry, fresh, experiment)
    tuning_refusals, tuning_unregistered = decide(registry, tuning, None)
    problems += refusals + tuning_refusals
    if problems:
        kind = "--confirmatory %s" % experiment if experiment is not None else "scene seeds"
        hint = ("Claim a block before the run and commit the ledger: eval/seed_registry.py claim --help"
                if experiment is not None else
                "An exploratory run would spend them. Use other seeds, or run that experiment with --confirmatory.")
        raise SystemExit("%s refused (%s):\n  %s\n%s" % (kind, _relative(REGISTRY), "\n  ".join(problems), hint))

    entry = {"experiment": experiment, "scene_seeds": fresh}
    if tuning:
        entry["development_seeds"] = tuning
    loose = ranges((a, b - a + 1) for a, b in unregistered + tuning_unregistered)
    if loose:
        entry["unregistered"] = loose
        print("note: scene seeds %s are in no block of %s. This run spends them; record it:\n"
              "  eval/seed_registry.py spend --first %d --count %d --used-by \"...\"" %
              (", ".join(show(s) for s in loose), _relative(REGISTRY), loose[0][0], loose[0][1] - loose[0][0] + 1),
              file=sys.stderr)
    if experiment is not None:
        claims = open_claims(registry, experiment)
        entry["claim"] = {"seeds": [[b["first"], b["last"]] for b in claims], "purpose": claims[0].get("purpose"),
                          "claimed": claims[0].get("claimed"), "design": claims[0].get("design")}
        os.environ[ENVIRONMENT] = experiment
        # What was promised before the run, on the screen and in the log of the
        # run that has to keep it.
        print("confirmatory run of '%s' on seeds %s: %s\n%s" %
              (experiment, ", ".join(show(s) for s in fresh) or "none (development block only)",
               entry["claim"]["purpose"] or "no purpose recorded",
               "\n".join("  %s: %s" % (key, (entry["claim"]["design"] or {}).get(key)) for key, _ in DESIGN)),
              file=sys.stderr)
    else:
        # A name left in the shell by an earlier run must not turn this one
        # into a confirmatory run of that experiment.
        os.environ.pop(ENVIRONMENT, None)
    out = dict(record)
    out["seed_registry"] = entry
    return out


def check_scene(seed, experiment=None, registry_path=None):
    """The scene generator's check of one seed: None if it may be generated,
    else the reason. A generator that is used away from the repository has no
    ledger beside it and checks nothing."""
    registry_path = registry_path or REGISTRY
    if not os.path.exists(registry_path):
        return None
    registry = load(registry_path)
    experiment = experiment or None
    if experiment is not None and open_claims(registry, experiment):
        # One invocation of a confirmatory experiment may tune on development
        # seeds before it runs its fresh block (guard(): `development`), and
        # every scene of it is generated under the experiment's name. Without
        # this the run would pass guard() and stop at its first tuning scene.
        (_, _, block), = pieces(registry, [seed, seed])
        if block is not None and block["state"] == "development":
            return None
    refusals, _ = decide(registry, [[seed, seed]], experiment)
    return "; ".join(refusals) if refusals else None


def add_argument(parser):
    parser.add_argument("--confirmatory", metavar="NAME", default=None, help=CONFIRMATORY_HELP)


# --- what local outputs say --------------------------------------------------

_GT_SEED = re.compile(r'"seed":\s*(-?\d+)')


def _scene_seed(path):
    """The seed in a scene's gt.json, or None if the file is not one. The seed
    stands in the first lines, before the per-frame positions, so the head of
    the file is enough."""
    try:
        with open(path) as handle:
            head = handle.read(600)
    except (OSError, UnicodeDecodeError):
        return None
    if "dynamic-scene-gt/" not in head:
        return None
    found = _GT_SEED.search(head)
    return int(found.group(1)) if found else None


_MOST_SEEDS = 100000  # of one argument pair; a larger count is not a block of scenes


def _argument_seeds(arguments):
    """The blocks that a study's seed arguments describe: each `<name>seed0`
    with its `<name>seeds` (--seed0/--seeds, --fresh-seed0/--fresh-seeds, ...).
    For histories written before the registry existed, which record the
    arguments and not the blocks. It may name seeds of a study that generated
    no scenes; a claim then steps past a block that was free, which is the
    safe side."""
    seeds = []
    for key, first in (arguments or {}).items():
        if not key.endswith("seed0") or isinstance(first, bool) or not isinstance(first, int):
            continue
        count = arguments.get(key[:-len("seed0")] + "seeds")
        if isinstance(count, int) and not isinstance(count, bool) and 0 < count <= _MOST_SEEDS:
            seeds.extend(range(first, first + count))
    return seeds


def _history_seeds(path):
    """The seeds the invocations in a study's provenance.json asked for, or
    None if the file is not such a history. An invocation recorded before the
    registry existed is read through its seed arguments."""
    try:
        with open(path) as handle:
            runs = json.load(handle).get("runs")
    except (OSError, ValueError, AttributeError):
        return None
    if not isinstance(runs, list):
        return None
    seeds = []
    for run in runs:
        if not isinstance(run, dict):
            continue
        entry = run.get("seed_registry")
        if not isinstance(entry, dict):
            seeds.extend(_argument_seeds(run.get("seeds")))
            continue
        for key in ("scene_seeds", "development_seeds"):
            for first, last in entry.get(key) or []:
                seeds.extend(range(first, last + 1))
    return seeds


def scan(directories):
    """({seed: one file that names it}, number of scene ground truths and study
    histories read) under `directories`."""
    found, files = {}, 0
    for directory in directories:
        for root, _, names in os.walk(directory):
            for name in names:
                path = os.path.join(root, name)
                if name == "gt.json":
                    seed = _scene_seed(path)
                    seeds = None if seed is None else [seed]
                elif name == "provenance.json":
                    seeds = _history_seeds(path)
                else:
                    continue
                if seeds is None:
                    continue  # a file of that name that is something else
                files += 1
                for seed in seeds:
                    found.setdefault(seed, path)
    return found, files


def _worktrees():
    """The working trees of this repository, this one first. Results are
    ignored by git and stay in the working tree a study ran in, so a claim made
    in one has to look into the others as well."""
    trees = [REPO]
    try:
        done = subprocess.run(["git", "-C", REPO, "worktree", "list", "--porcelain"], capture_output=True, text=True)
        if done.returncode == 0:
            trees += [line[len("worktree "):] for line in done.stdout.splitlines() if line.startswith("worktree ")]
    except OSError:
        pass
    unique, seen = [], set()
    for tree in trees:
        real = os.path.realpath(tree)
        if real not in seen:
            seen.add(real)
            unique.append(tree)
    return unique


def default_scan_roots():
    """results/ of every working tree of the repository."""
    roots = [os.path.join(tree, "results") for tree in _worktrees()]
    return [root for root in roots if os.path.isdir(root)]


# --- the ledger's commands ---------------------------------------------------

def _table(registry):
    lines = ["%-13s %-12s %s" % ("seeds", "state", "used by")]
    for block in sorted(registry["blocks"], key=lambda b: b["first"]):
        note = _who(block)
        if block.get("experiment"):
            note = "[%s] %s" % (block["experiment"], note)
        lines.append("%-13s %-12s %s" % (show((block["first"], block["last"])), block["state"], note))
    if registry.get("data"):
        lines += ["", "data (listed for the record, not checked by any program):"]
        lines += ["  %s: %s" % (d.get("name"), d.get("used_by")) for d in registry["data"]]
    return "\n".join(lines)


def _next_free(registry, local_seeds):
    top = max([b["last"] for b in registry["blocks"]] + list(local_seeds) + [0])
    return (top // 1000 + 1) * 1000


def _overlap_with_outputs(span, found):
    hits = [seed for seed in found if span[0] <= seed <= span[1]]
    if not hits:
        return None
    return "local outputs already contain seeds %s, for example %s" % (
        ", ".join(show(s) for s in seeds_as_ranges(hits)), _relative(found[min(hits)]))


def command_claim(args, registry):
    if not _NAME.match(args.experiment):
        raise SystemExit("claim: experiment name %r (lower-case letters, digits, '.', '_', '-')" % args.experiment)
    if args.count < MIN_CONFIRMATORY_SEEDS:
        raise SystemExit("claim: %d seeds; a confirmatory result needs n >= %d per cell "
                         "(docs/HYPOTHESIS_CLOSURE_PLAN.md)" % (args.count, MIN_CONFIRMATORY_SEEDS))
    if any(b.get("experiment") == args.experiment and b["state"] != "reserved" for b in registry["blocks"]):
        raise SystemExit("claim: experiment '%s' is closed; a new run of it is a new experiment" % args.experiment)
    design = {key: (getattr(args, key) or "").strip() for key, _ in DESIGN}
    missing = ["--" + key.replace("_", "-") for key, value in design.items() if not value]
    if missing:
        raise SystemExit("claim: say before the run (\"n/a: <reason>\" is an answer): %s" % ", ".join(missing))
    # Stored as the path git knows it by, so that the run can ask whether it is
    # committed: relative to the repository, without "..".
    prediction = os.path.realpath(os.path.join(REPO, design["prediction"]))
    relative = os.path.relpath(prediction, os.path.realpath(REPO))
    if not os.path.isfile(prediction) or relative.startswith(os.pardir):
        raise SystemExit("claim: --prediction %s is not a file of this repository; the prediction is written "
                         "before the block is claimed" % design["prediction"])
    design["prediction"] = relative.replace(os.sep, "/")

    roots = default_scan_roots() + [root for root in args.results if root not in default_scan_roots()]
    found, files = scan(roots)
    first = args.first if args.first is not None else _next_free(registry, found)
    span = [first, first + args.count - 1]
    taken = ["%s: %s (%s)" % (label(a, b), block["state"], _who(block))
             for a, b, block in pieces(registry, span) if block is not None]
    in_outputs = _overlap_with_outputs(span, found)
    if in_outputs:
        taken.append(in_outputs)
    if taken:
        raise SystemExit("claim: seeds %s are not fresh:\n  %s" % (show(span), "\n  ".join(taken)))

    registry["blocks"].append({"first": span[0], "last": span[1], "state": "reserved", "experiment": args.experiment,
                               "purpose": args.purpose, "claimed": datetime.date.today().isoformat(),
                               "design": design})
    save(registry, args.registry)
    print("claimed seeds %s for '%s' in %s" % (show(span), args.experiment, _relative(args.registry)))
    print("checked against %d scene and history file(s) under: %s" %
          (files, ", ".join(_relative(r) for r in roots) or "nothing (no results directory)"))
    print("Commit the ledger and the prediction before the run; then: <study> --confirmatory %s ... "
          "(seeds %d to %d)" %
          (args.experiment, span[0], span[1]))


def command_close(args, registry):
    claims = open_claims(registry, args.experiment)
    if not claims:
        raise SystemExit("close: experiment '%s' has no open claim" % args.experiment)
    if not os.path.isfile(os.path.join(REPO, args.doc)):
        raise SystemExit("close: --doc %s is not a file of this repository" % args.doc)
    for block in claims:
        block.update({"state": "spent", "closed": datetime.date.today().isoformat(), "doc": args.doc,
                      "used_by": "confirmatory run: " + (block.get("purpose") or args.experiment)})
    save(registry, args.registry)
    print("closed '%s': seeds %s are spent. Commit the ledger." %
          (args.experiment, ", ".join(show((b["first"], b["last"])) for b in claims)))


def command_spend(args, registry):
    span = [args.first, args.first + args.count - 1]
    reserved = [show((a, b)) + " (" + block["experiment"] + ")" for a, b, block in pieces(registry, span)
                if block is not None and block["state"] == "reserved"]
    if reserved:
        raise SystemExit("spend: seeds %s are reserved; close the experiment instead" % ", ".join(reserved))
    added = []
    for first, last, block in pieces(registry, span):
        if block is None:
            entry = {"first": first, "last": last, "state": "spent", "used_by": args.used_by,
                     "recorded": datetime.date.today().isoformat()}
            if args.doc:
                entry["doc"] = args.doc
            registry["blocks"].append(entry)
            added.append(show((first, last)))
    if not added:
        print("seeds %s are in the ledger already; nothing to record" % show(span))
        return
    save(registry, args.registry)
    print("recorded seeds %s as spent in %s. Commit the ledger." % (", ".join(added), _relative(args.registry)))


def command_check(args, registry):
    refusals, unregistered = decide(registry, ranges([(args.first, args.count)]), args.experiment)
    kind = "confirmatory run of '%s'" % args.experiment if args.experiment else "exploratory run"
    if refusals:
        raise SystemExit("%s refused:\n  %s" % (kind, "\n  ".join(refusals)))
    print("%s allowed on seeds %s" % (kind, show((args.first, args.first + args.count - 1))))
    if unregistered:
        print("in no block of the ledger (an exploratory run spends them): %s" %
              ", ".join(show(s) for s in unregistered))


def command_scan(args, registry):
    roots = args.directories or default_scan_roots()
    if not roots:
        raise SystemExit("scan: no directory given and no results/ in the repository")
    found, files = scan(roots)
    print("%d scene and history file(s) read under: %s" % (files, ", ".join(_relative(r) for r in roots)))
    loose = []
    for span in seeds_as_ranges(found):
        for first, last, block in pieces(registry, span):
            state = block["state"] if block is not None else "IN NO BLOCK"
            print("  %-13s %-12s e.g. %s" % (show((first, last)), state, _relative(found[first])))
            if block is None:
                loose.append((first, last))
    if loose:
        # Non-zero, so that the command can serve as a check before a claim.
        raise SystemExit("seeds in outputs and not in the ledger: %s\nRecord them: eval/seed_registry.py spend ..." %
                         ", ".join(show(s) for s in loose))


def _count(text):
    """argparse type: a number of seeds, at least one."""
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("a block has at least one seed")
    return value


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--registry", default=REGISTRY, help="the ledger file (default: %(default)s)")
    sub = ap.add_subparsers(dest="command")
    sub.add_parser("list", help="the ledger as a table (the default)").add_argument("--json", action="store_true")

    p = sub.add_parser("check", help="may a run use these seeds? Exit status 1 if not")
    p.add_argument("--first", type=int, required=True)
    p.add_argument("--count", type=_count, required=True)
    p.add_argument("--experiment", default=None, help="as the confirmatory run of this experiment")

    p = sub.add_parser("claim", help="reserve a fresh block for a confirmatory experiment",
                       description="Reserve a block that no run has used. Every design option is required; "
                                   "\"n/a: <reason>\" is an answer. Commit the ledger and the prediction afterwards, "
                                               "before the run.")
    p.add_argument("--experiment", required=True, metavar="NAME")
    p.add_argument("--first", type=int, default=None, help="first seed (default: the next free thousand)")
    p.add_argument("--count", type=_count, required=True, help="number of seeds (at least %d)" % MIN_CONFIRMATORY_SEEDS)
    p.add_argument("--purpose", required=True, help="what the experiment tests, in one line")
    for key, text in DESIGN:
        p.add_argument("--" + key.replace("_", "-"), default=None, help=text)
    p.add_argument("--results", action="append", default=[], metavar="DIR",
                   help="also refuse seeds found in outputs under DIR (repeatable). results/ of every "
                        "working tree of the repository is always read")

    p = sub.add_parser("close", help="the experiment has run: mark its block spent")
    p.add_argument("--experiment", required=True, metavar="NAME")
    p.add_argument("--doc", required=True, help="the write-up of the result")

    p = sub.add_parser("spend", help="record seeds an exploratory run has used")
    p.add_argument("--first", type=int, required=True)
    p.add_argument("--count", type=_count, required=True)
    p.add_argument("--used-by", required=True, help="what ran on them")
    p.add_argument("--doc", default=None, help="the write-up, if there is one")

    p = sub.add_parser("scan", help="the seeds that local outputs name, against the ledger. Exit status 1 if some "
                                    "are in no block")
    p.add_argument("directories", nargs="*", help="default: results/ of every working tree of the repository")

    args = ap.parse_args(argv)
    try:
        registry = load(args.registry)
    except (OSError, RegistryError) as error:
        raise SystemExit("seed registry: %s" % error)
    command = args.command or "list"
    if command == "list":
        print(json.dumps(registry, indent=2) if getattr(args, "json", False) else _table(registry))
        return
    {"check": command_check, "claim": command_claim, "close": command_close, "spend": command_spend,
     "scan": command_scan}[command](args, registry)


if __name__ == "__main__":
    main()
