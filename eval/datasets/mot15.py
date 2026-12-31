"""MOT15 (MOTChallenge 2D 2015) train sequences: person-track ground truth.

Layout read in place (never copied into the repository):
  <root>/<SEQ>/img1/000001.jpg ...      1-based, zero-padded
  <root>/<SEQ>/gt/gt.txt                frame,id,x,y,w,h,conf,...

The train archive ships no seqinfo.ini, so the frame rates are the official
ones, tabulated here. Boxes are (x, y, w, h) in pixels; frames in the returned
ground truth are 0-based to match the interchange format.
"""

import os

import subprocess

_TAIL = os.path.join("data", "MOT15", "2DMOT2015", "train")


def default_root():
    """$MOT15_ROOT, else <repo>/data/MOT15/..., else the same path in the main
    checkout (git worktrees do not share untracked data directories)."""
    if os.environ.get("MOT15_ROOT"):
        return os.environ["MOT15_ROOT"]
    here = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.normpath(os.path.join(here, "..", ".."))
    candidates = [os.path.join(repo, _TAIL)]
    try:
        common = subprocess.run(["git", "-C", repo, "rev-parse", "--path-format=absolute", "--git-common-dir"],
                                capture_output=True, text=True, check=True).stdout.strip()
        candidates.append(os.path.join(os.path.dirname(common), _TAIL))
    except (OSError, subprocess.CalledProcessError):
        pass
    return next((c for c in candidates if os.path.isdir(c)), candidates[0])

FPS = {"PETS09-S2L1": 7, "TUD-Stadtmitte": 25, "TUD-Campus": 25,
       "ADL-Rundle-6": 30, "Venice-2": 30, "KITTI-17": 10}


def frames_dir(root, sequence):
    return os.path.join(root, sequence, "img1")


def load_gt(root, sequence, max_frames=None):
    """{frame0: {track_id: (x, y, w, h)}} for the rows flagged as considered
    (conf != 0), restricted to the first max_frames frames if given."""
    gt = {}
    with open(os.path.join(root, sequence, "gt", "gt.txt")) as fh:
        for line in fh:
            fields = line.strip().split(",")
            if len(fields) < 7 or float(fields[6]) == 0:
                continue
            frame = int(fields[0]) - 1
            if max_frames is not None and frame >= max_frames:
                continue
            box = tuple(float(v) for v in fields[2:6])
            gt.setdefault(frame, {})[int(fields[1])] = box
    return gt
