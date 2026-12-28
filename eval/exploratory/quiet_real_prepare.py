"""Prepare real clips with empty stretches for the fixed-scale check (exploratory).

Reads the downloaded archives (see docs/FIXED_SCALE_FUSION.md, "Real footage")
and writes, for each clip, a directory of uniformly named frames and one
gt.json that says for every frame whether it is annotated and where the
annotated objects are:

    <out>/<clip>/frames/frame_00000.jpg ...
    <out>/<clip>/gt.json

Three kinds of ground truth:
  boxes   CAVIAR: one box per annotated person per frame (XML).
  masks   CDnet: a foreground mask per frame inside the temporal region of
          interest; frames before it are not annotated. For the clips in
          STATIC_LEAD_IN the first frame was checked by eye to be empty, and a
          lead-in frame that does not differ from it counts as empty too.
  bgdiff  no annotation: a frame counts as occupied when it differs from the
          clip's median background in at least --bgdiff-min pixels.

Every clip also gets the background-difference pixel count per frame, as a
cross-check on the annotation.

Archives are untrusted input: members are read by name and written under a
name this script chooses; nothing is extracted to a path taken from the archive.

usage (repository root):
    eval/.venv/bin/python eval/exploratory/quiet_real_prepare.py \
        --data data --out data/quiet_real [clip ...]
"""
import argparse
import io
import json
import re
import tarfile
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

# name: (kind, archive relative to --data, annotation relative to --data or None, description)
CLIPS = {
    "caviar_browse_ww2": ("caviar", "CAVIAR/tars/Browse_WhileWaiting2_jpg.tar.gz",
                          "CAVIAR/gt/Browse_WhileWaiting2__bww2gt.xml",
                          "Entrance lobby, wide-angle; empty for the first 820 frames, then one person"),
    "caviar_walk3": ("caviar", "CAVIAR/tars/Walk3_jpg.tar.gz", "CAVIAR/gt/Walk3__wk3gt.xml",
                     "Entrance lobby; people cross, 323 empty frames in the middle"),
    "caviar_leftbag_pickedup": ("caviar", "CAVIAR/tars/LeftBag_PickedUp_jpg.tar.gz",
                                "CAVIAR/gt/LeftBag_PickedUp__lbpugt.xml",
                                "Entrance lobby; a bag is left and picked up, empty at the end"),
    "caviar_meet_together1": ("caviar", "CAVIAR/tars/Meet_WalkTogether1_jpg.tar.gz",
                              "CAVIAR/gt/Meet_WalkTogether1__mwt1gt.xml",
                              "Entrance lobby; two empty stretches around a meeting"),
    "caviar_shop_assistant_cor": ("caviar", "CAVIAR/tars/ShopAssistant1cor.tar.gz",
                                  "CAVIAR/gt/ShopAssistant1cor__csa1gt.xml",
                                  "Shopping-centre corridor, cluttered; 766 empty frames in the middle"),
    "cdnet_office": ("cdnet", "CDnet/zips/office.zip", None,
                     "Office; an unannotated lead-in, then one person who stays"),
    "cdnet_pedestrians": ("cdnet", "CDnet/zips/pedestrians.zip", None,
                          "Outdoor path in daylight; people pass with gaps"),
    "cdnet_people_in_shade": ("cdnet", "CDnet/zips/peopleInShade.zip", None,
                              "Outdoor, hard shadows; people pass with gaps"),
    "cdnet_bungalows": ("cdnet", "CDnet/zips/bungalows.zip", None,
                        "Street in front of houses; cars pass with gaps"),
    "terravic_irw01": ("plain", "Terravic/zips/irw01.zip", None,
                       "Thermal camera, outdoor; two people cross, empty before and after"),
    "terravic_irpl01": ("plain", "Terravic/zips/irpl01.zip", None,
                        "Thermal camera, dark sky above a textured horizon; a distant plane of a few pixels "
                        "crosses and is not marked, so every frame counts as empty"),
    "terravic_irpl01_sky": ("plain", "Terravic/zips/irpl01.zip", None,
                            "The upper 96 rows of the plane clip: dark sky and sensor noise only, the nearest "
                            "thing to a blank view in real footage; every frame counts as empty"),
}

# CDnet clips whose first frame shows no person or vehicle (checked by eye,
# 2026-12-28). bungalows is not here: cars pass during its lead-in.
STATIC_LEAD_IN = {"cdnet_office", "cdnet_pedestrians", "cdnet_people_in_shade"}

# Clips that are a part of the frame: (left, top, right, bottom). Re-encoded at
# JPEG quality 98 without chroma subsampling.
CROP = {"terravic_irpl01_sky": (0, 0, 320, 96)}

FRAME_RE = re.compile(r'<frame number="(\d+)">(.*?)</frame>', re.S)
BOX_RE = re.compile(r'<box h="(\d+)" w="(\d+)" xc="(\d+)" yc="(\d+)"')
NUM_RE = re.compile(r"(\d+)\.(?:jpe?g|png|bmp)$", re.I)


def trailing_number(name):
    """Frame number at the end of an archive member name, as (digits, value)."""
    m = NUM_RE.search(name)
    return int(m.group(1)) if m else None


def tar_images(path):
    """Yield (member name, bytes) for the image members of a tar archive."""
    with tarfile.open(path) as tar:
        for member in tar:
            if member.isfile() and member.name.lower().endswith((".jpg", ".jpeg")):
                yield member.name, tar.extractfile(member).read()


def save_frame(data, target):
    """Store an image under a name of ours. JPEG bytes are kept as they are."""
    target.write_bytes(data)


def boxes_from_mask(mask, min_area):
    """Bounding boxes [x, y, w, h] of the connected regions of a boolean mask."""
    labels, count = ndimage.label(mask)
    boxes = []
    for sl in ndimage.find_objects(labels):
        if sl is None:
            continue
        h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        if h * w >= min_area:
            boxes.append([int(sl[1].start), int(sl[0].start), int(w), int(h)])
    return boxes


def background_difference(frame_paths, threshold, samples=61):
    """Per-frame count of pixels that differ from the median background.

    The background is the per-pixel median of `samples` evenly spaced frames.
    A 3x3 opening removes single-pixel noise before counting. Returns the counts
    and, per frame, the boxes of the differing regions (area >= 40).
    """
    picks = np.linspace(0, len(frame_paths) - 1, min(samples, len(frame_paths))).astype(int)
    stack = np.stack([np.asarray(Image.open(frame_paths[i]).convert("L"), np.uint8) for i in picks])
    background = np.median(stack, axis=0).astype(np.int16)
    counts, boxes = [], []
    for path in frame_paths:
        gray = np.asarray(Image.open(path).convert("L"), np.int16)
        mask = ndimage.binary_opening(np.abs(gray - background) > threshold, structure=np.ones((3, 3)))
        counts.append(int(mask.sum()))
        boxes.append(boxes_from_mask(mask, 40))
    return counts, boxes


def difference_to_first(frame_paths, last, threshold):
    """Pixels of frames 0..last that differ from frame 0 (same rule as above)."""
    first = np.asarray(Image.open(frame_paths[0]).convert("L"), np.int16)
    counts = []
    for path in frame_paths[:last + 1]:
        gray = np.asarray(Image.open(path).convert("L"), np.int16)
        mask = ndimage.binary_opening(np.abs(gray - first) > threshold, structure=np.ones((3, 3)))
        counts.append(int(mask.sum()))
    return counts


def prepare_caviar(archive, annotation, frames_dir):
    images = sorted(tar_images(archive), key=lambda item: item[0])
    for i, (_, data) in enumerate(images):
        save_frame(data, frames_dir / ("frame_%05d.jpg" % i))
    text = Path(annotation).read_text(errors="replace")
    per_frame = {}
    for number, body in FRAME_RE.findall(text):
        per_frame[int(number)] = [[int(xc) - int(w) // 2, int(yc) - int(h) // 2, int(w), int(h)]
                                  for h, w, xc, yc in BOX_RE.findall(body)]
    if len(per_frame) != len(images):
        raise SystemExit("%s: %d annotated frames, %d images" % (archive, len(per_frame), len(images)))
    frames = [{"labelled": True, "boxes": per_frame[i]} for i in range(len(images))]
    return frames, "boxes"


def prepare_cdnet(archive, frames_dir):
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        inputs = sorted((n for n in names if "/input/" in n and trailing_number(n) is not None), key=trailing_number)
        truths = {trailing_number(n): n for n in names if "/groundtruth/" in n and trailing_number(n) is not None}
        roi_name = next(n for n in names if n.endswith("temporalROI.txt"))
        first, last = (int(v) for v in z.read(roi_name).split()[:2])
        frames = []
        for i, name in enumerate(inputs):
            number = trailing_number(name)
            save_frame(z.read(name), frames_dir / ("frame_%05d.jpg" % i))
            labelled = first <= number <= last and number in truths
            entry = {"labelled": bool(labelled), "boxes": []}
            if labelled:
                truth = np.asarray(Image.open(io.BytesIO(z.read(truths[number]))).convert("L"))
                moving = truth == 255
                entry["boxes"] = boxes_from_mask(moving, 20)
                entry["moving_pixels"] = int(moving.sum())
                entry["unknown_pixels"] = int((truth == 170).sum())
            frames.append(entry)
    return frames, "masks"


def prepare_plain(archive, frames_dir, crop=None):
    with zipfile.ZipFile(archive) as z:
        names = sorted((n for n in z.namelist() if trailing_number(n) is not None), key=trailing_number)
        for i, name in enumerate(names):
            target = frames_dir / ("frame_%05d.jpg" % i)
            if crop:
                Image.open(io.BytesIO(z.read(name))).convert("RGB").crop(crop).save(target, quality=98, subsampling=0)
            else:
                save_frame(z.read(name), target)
    return [{"labelled": False, "boxes": []} for _ in names], "bgdiff"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data", help="directory holding CAVIAR/, CDnet/, Terravic/")
    parser.add_argument("--out", default="data/quiet_real", help="output directory")
    parser.add_argument("--bgdiff-threshold", type=int, default=25, help="grey levels of difference that count")
    parser.add_argument("--bgdiff-min", type=int, default=60,
                        help="differing pixels from which an unannotated frame counts as occupied")
    parser.add_argument("clips", nargs="*", help="clip names (default: all whose archive exists)")
    args = parser.parse_args()
    data, out = Path(args.data), Path(args.out)
    for name in args.clips or CLIPS:
        kind, archive, annotation, description = CLIPS[name]
        archive = data / archive
        if not archive.exists():
            print("%s: archive missing, skipped (%s)" % (name, archive))
            continue
        frames_dir = out / name / "frames"
        if frames_dir.exists():
            for old in frames_dir.iterdir():
                old.unlink()
        frames_dir.mkdir(parents=True, exist_ok=True)
        if kind == "caviar":
            frames, gt_kind = prepare_caviar(archive, data / annotation, frames_dir)
        elif kind == "cdnet":
            frames, gt_kind = prepare_cdnet(archive, frames_dir)
        else:
            frames, gt_kind = prepare_plain(archive, frames_dir, CROP.get(name))
        paths = sorted(frames_dir.glob("frame_*.jpg"))
        counts, diff_boxes = background_difference(paths, args.bgdiff_threshold)
        for entry, count, boxes in zip(frames, counts, diff_boxes):
            entry["bgdiff_pixels"] = count
            if gt_kind == "bgdiff":
                entry["labelled"] = True
                entry["boxes"] = boxes if count >= args.bgdiff_min else []
        if name in STATIC_LEAD_IN:
            lead_in = next(i for i, entry in enumerate(frames) if entry["labelled"])
            for entry, count in zip(frames, difference_to_first(paths, lead_in - 1, args.bgdiff_threshold)):
                if count < args.bgdiff_min:
                    entry["labelled"] = True
                    entry["lead_in"] = True
        width, height = Image.open(paths[0]).size
        for entry in frames:
            entry["empty"] = bool(entry["labelled"] and not entry["boxes"]
                                  and not entry.get("unknown_pixels", 0) and not entry.get("moving_pixels", 0))
        labelled = sum(f["labelled"] for f in frames)
        empty = sum(f["empty"] for f in frames)
        json.dump({"clip": name, "description": description, "gt_kind": gt_kind, "width": width, "height": height,
                   "bgdiff_threshold": args.bgdiff_threshold, "bgdiff_min": args.bgdiff_min, "frames": frames},
                  open(out / name / "gt.json", "w"))
        print("%-28s %4dx%-4d frames %5d  annotated %5d  empty %5d  occupied %5d  (%s)"
              % (name, width, height, len(frames), labelled, empty, labelled - empty, gt_kind))


if __name__ == "__main__":
    main()
