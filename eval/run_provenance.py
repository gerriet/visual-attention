"""What produced an output: the checkout, the command line, the binary, the
profiles and the seeds. Stdlib only, so every study script can use it.

The C++ binary writes a "provenance" object into each output it emits
(docs/INTERCHANGE_FORMAT.md): its git revision, its command line, and the
configuration it resolved to with that configuration's hash. This module is the
Python side of the same record:

  provenance(args)      goes into a study's summary, so that the question "which
                        profile, which binary, which seeds" is answered by the
                        file and not by whoever ran it;
  guard_resume(...)     keeps --resume from mixing, in one output directory,
                        results of different binaries or of changed profiles.
"""

import hashlib
import json
import os
import platform
import subprocess
import sys

HISTORY_FILE = "provenance.json"

MIXED_RESUME_HELP = ("with --resume: continue although the binary or a profile differs from the one that wrote the "
                     "results already there; the mix is recorded in <out>/" + HISTORY_FILE)


def _home_as_tilde(text):
    """A path under the home directory with "~" in its place, as the binary
    records its command line: an output can then be shared without the account
    name. Only a whole leading path component counts."""
    home = os.path.expanduser("~")
    if len(home) > 1 and (text == home or text.startswith(home + os.sep)):
        return "~" + text[len(home):]
    return text


def git_state(directory):
    """{"revision": full hash or "unknown", "dirty": tracked files differ}."""
    def git(*command):
        return subprocess.run(["git", "-C", directory] + list(command), capture_output=True, text=True, check=True)
    try:
        revision = git("rev-parse", "HEAD").stdout.strip()
        dirty = bool(git("status", "--porcelain", "--untracked-files=no").stdout.strip())
        return {"revision": revision, "dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"revision": "unknown", "dirty": False}


def binary_build(binary):
    """What `binary --version` reports: {"git": {...}, "build": {...}}. None if
    it does not answer, which a binary built before the option existed does not."""
    try:
        done = subprocess.run([binary, "--version"], capture_output=True, text=True, timeout=30)
        report = json.loads(done.stdout)
        return report if isinstance(report, dict) and "git" in report else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def file_sha256(path):
    with open(path, "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def _profiles_in(value):
    """Every existing .yaml file named by an argument value (a string, or a
    list of strings)."""
    values = value if isinstance(value, (list, tuple)) else [value]
    return [v for v in values if isinstance(v, str) and v.endswith((".yaml", ".yml")) and os.path.isfile(v)]


def provenance(args=None, binary=None, profiles=(), seeds=None):
    """The record for a study's summary.

    `args` is the script's argparse namespace. From it come, without the script
    naming them: the binary (an argument called `binary`), the profiles (every
    argument whose value is an existing .yaml file, or a list of them) and the
    seeds (every argument with "seed" in its name, under that name). `binary`,
    `profiles` and `seeds` add to what was found, for scripts that take them
    another way.

    The profile hash is of the file's bytes: it says which state of which file
    was passed. The hash of the configuration a run resolved to, which also
    covers the command-line overrides, is in each output of the binary.
    """
    found = vars(args) if args is not None else {}
    binary = binary or found.get("binary")
    all_profiles = list(profiles)
    all_seeds = dict(seeds or {})
    for name, value in sorted(found.items()):
        all_profiles += _profiles_in(value)
        if "seed" in name and value is not None:
            all_seeds.setdefault(name, value)

    record = {
        "git": git_state(os.path.dirname(os.path.abspath(__file__))),
        "command_line": [_home_as_tilde(a) for a in sys.argv],
        "python": platform.python_version(),
        "seeds": all_seeds,
        "profiles": {_home_as_tilde(p): {"sha256": file_sha256(p)} for p in sorted(set(all_profiles))},
    }
    if binary:
        record["binary"] = binary_build(binary)
    return record


def fingerprint(record):
    """The part of a record that decides whether two runs' results may share an
    output directory: the binary and the profiles. Not the command line or the
    seeds, which a resumed run changes on purpose, and not the checkout's own
    revision, which also moves with commits that touch no code a run uses.

    Two runs from a dirty tree of one revision count as the same: what differed
    cannot be told from here. The record says "dirty", so the doubt is visible.
    """
    build = record.get("binary") or {}
    return {
        "binary": {"git": build.get("git"), "type": (build.get("build") or {}).get("type")} if build else None,
        "profiles": {name: entry.get("sha256") for name, entry in sorted((record.get("profiles") or {}).items())},
    }


def _differences(old, new):
    out = []
    if old["binary"] != new["binary"]:
        out.append("binary: %s -> %s" % (json.dumps(old["binary"]), json.dumps(new["binary"])))
    for name in sorted(set(old["profiles"]) | set(new["profiles"])):
        if old["profiles"].get(name) != new["profiles"].get(name):
            out.append("profile %s: %s -> %s" % (name, (old["profiles"].get(name) or "not used")[:12],
                                                 (new["profiles"].get(name) or "not used")[:12]))
    return out


def guard_resume(out_dir, record, resume, allow_mixed=False):
    """Call once at the start of a study that writes into `out_dir`.

    Appends `record` to <out_dir>/provenance.json, the list of every invocation
    that wrote there. With `resume`, first compares the binary and the profiles
    with those of the invocation before: if they differ the results already
    there were computed by something else, and resuming would put both into one
    table. That stops with SystemExit unless `allow_mixed`.

    A directory that has results but no history was written before this check
    existed. Resuming there is allowed, with a note on stderr, and the history
    says so.

    A study that reuses what an earlier invocation left without being asked
    (cached scenes, or stages run as separate commands) passes resume=True and
    allow_mixed=True: it never stops, and a change of binary or profile between
    two invocations is in the history and on stderr.

    Returns the history, this invocation last.
    """
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, HISTORY_FILE)
    has_results = any(name != HISTORY_FILE for name in os.listdir(out_dir))
    runs = []
    if resume and os.path.exists(path):
        with open(path) as handle:
            runs = json.load(handle).get("runs", [])
    entry = dict(record)
    if resume and runs:
        differences = _differences(fingerprint(runs[-1]), fingerprint(record))
        if differences and not allow_mixed:
            raise SystemExit("--resume: the results under %s were written by a different binary or profile:\n  %s\n"
                             "Use a new --out, or --allow-mixed-resume to continue knowingly." %
                             (out_dir, "\n  ".join(differences)))
        if differences:
            print("note: %s holds results of a different binary or profile; recorded in %s:\n  %s" %
                  (out_dir, HISTORY_FILE, "\n  ".join(differences)), file=sys.stderr)
            entry["mixed_resume"] = differences
    elif resume and has_results:
        print("note: continuing in %s, which has no %s: what wrote the results there is not recorded" %
              (out_dir, HISTORY_FILE), file=sys.stderr)
        entry["resumed_without_history"] = True
    runs.append(entry)
    with open(path, "w") as handle:
        json.dump({"runs": runs}, handle, indent=1)
    return runs
