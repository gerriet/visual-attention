"""Tables, figures and side-by-side videos for the fixed-scale check on real clips.

Reads what quiet_real_run.py wrote and produces, in --out:

    summary.json, summary.md      numbers per clip, empty and occupied frames apart
    <clip>_timeline.png           saliency level and events over the clip
    <clip>_foci_empty.png         where the focus was on the empty frames
    <clip>.mp4                    both variants side by side, frame by frame
    index.html                    one page that shows all of it

"Empty" and "occupied" are taken from the clip's gt.json (quiet_real_prepare.py);
frames without annotation belong to neither.

usage (repository root):
    eval/.venv/bin/python eval/exploratory/quiet_real_report.py \
        --clips data/quiet_real --runs results/fixed-scale-real \
        --out results/fixed-scale-real/report [--no-video] [clip ...]
"""
import argparse
import html
import json
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.stats import rankdata

A, B = "attend", "attend_fixed_scale"
NAMES = {A: "min-max (attend.yaml)", B: "fixed scale (attend_fixed_scale.yaml)"}
SHORT = {A: "min-max", B: "fixed scale"}
STAGE1 = {A: "stage1_modern", B: "stage1_modern_fixed_scale"}
# Two categorical series on a light surface; text and grid stay neutral.
COLOUR = {A: "#257de0", B: "#f47230"}
INK, INK_2, GRID, SPAN, SPAN_2 = "#191919", "#666666", "#e4e4e4", "#ececec", "#f7efe0"
SAME_FOCUS_PX = 20


def load(clips_root, runs_root, name):
    gt = json.load(open(clips_root / name / "gt.json"))
    runs = {p: json.load(open(runs_root / name / p / "frames.json"))["frames"] for p in (A, B)}
    peaks = {}
    for profile in (A, B):
        path = runs_root / name / STAGE1[profile] / "peaks.json"
        if path.exists():
            peaks[profile] = json.load(open(path))["peaks"]
    return gt, runs, peaks


def share(values):
    values = list(values)
    return float(np.mean(values)) if values else float("nan")


def shared_places(first, second):
    """Share of the foci of each profile that have a focus of the other within SAME_FOCUS_PX, any time.

    Order does not count: two scanpaths that visit the same places in a different
    order score 1. The mean of both directions.
    """
    if not first or not second:
        return float("nan")
    a, b = np.asarray(first, np.float32), np.asarray(second, np.float32)
    distance = np.hypot(a[:, None, 0] - b[None, :, 0], a[:, None, 1] - b[None, :, 1])
    return float(((distance.min(axis=1) <= SAME_FOCUS_PX).mean() + (distance.min(axis=0) <= SAME_FOCUS_PX).mean()) / 2)


def auc(positive, negative):
    """Probability that a value from `positive` exceeds one from `negative` (ties count half)."""
    if not len(positive) or not len(negative):
        return float("nan")
    ranks = rankdata(np.concatenate([positive, negative]))
    return float((ranks[:len(positive)].sum() - len(positive) * (len(positive) + 1) / 2.0)
                 / (len(positive) * len(negative)))


def summarise(gt, runs, peaks):
    """Numbers for one clip: per frame class and profile, plus agreement between the profiles."""
    result = {"frames": len(gt["frames"]), "classes": {}}
    for label, wanted in (("empty", True), ("occupied", False)):
        index = [i for i, f in enumerate(gt["frames"]) if f["labelled"] and f["empty"] == wanted]
        entry = {"frames": len(index)}
        for profile in (A, B):
            rows = [runs[profile][i] for i in index]
            focused = [r for r in rows if "focus" in r]
            entry[profile] = {
                "focus_share": share("focus" in r for r in rows),
                "on_object_share": share(r.get("on_object", False) for r in rows),
                "focus_targets": len({r["focus"]["label"] for r in focused}),
                "calls": int(sum(r["calls"] for r in rows)),
                "detections": int(sum(r["detections"] for r in rows)),
                "saliency_max_median": float(np.median([r["saliency_max"] for r in rows])) if rows else float("nan"),
                "focus_saliency_median": float(np.median([r["focus"]["saliency"] for r in focused]))
                if focused else float("nan"),
                "objects_median": float(np.median([r["objects"] for r in rows])) if rows else float("nan"),
            }
            if profile in peaks:
                entry[profile]["stage1_peaks_mean"] = share(peaks[profile][i] for i in index)
        both = [(runs[A][i], runs[B][i]) for i in index if "focus" in runs[A][i] and "focus" in runs[B][i]]
        entry["same_focus_share"] = share(
            np.hypot(a["focus"]["x"] - b["focus"]["x"], a["focus"]["y"] - b["focus"]["y"]) <= SAME_FOCUS_PX
            for a, b in both)
        places = {p: [(runs[p][i]["focus"]["x"], runs[p][i]["focus"]["y"]) for i in index if "focus" in runs[p][i]]
                  for p in (A, B)}
        entry["shared_places_share"] = shared_places(places[A], places[B])
        result["classes"][label] = entry
    # Could one fixed level tell an occupied frame from an empty one? 0.5 = no better than chance.
    occupied = [i for i, f in enumerate(gt["frames"]) if f["labelled"] and not f["empty"]]
    empty = [i for i, f in enumerate(gt["frames"]) if f["labelled"] and f["empty"]]
    result["separation"] = {}
    for profile in (A, B):
        rows = runs[profile]
        result["separation"][profile] = {
            "map_max_auc": auc([rows[i]["saliency_max"] for i in occupied], [rows[i]["saliency_max"] for i in empty]),
            "focus_saliency_auc": auc([rows[i]["focus"]["saliency"] for i in occupied if "focus" in rows[i]],
                                      [rows[i]["focus"]["saliency"] for i in empty if "focus" in rows[i]]),
        }
    return result


def spans(flags):
    """(first, last) index of each run of True values."""
    out, start = [], None
    for i, flag in enumerate(flags):
        if flag and start is None:
            start = i
        if not flag and start is not None:
            out.append((start, i - 1))
            start = None
    if start is not None:
        out.append((start, len(flags) - 1))
    return out


def style(axis):
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color(GRID)
    axis.tick_params(colors=INK_2, labelsize=9)
    axis.grid(axis="y", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)


def timeline(name, gt, runs, path):
    frames = np.arange(len(gt["frames"]))
    occupied = [f["labelled"] and not f["empty"] for f in gt["frames"]]
    unannotated = [not f["labelled"] for f in gt["frames"]]
    figure, axes = plt.subplots(3, 1, figsize=(11, 6.4), sharex=True, height_ratios=[2, 2, 1.5])
    for axis in axes:
        style(axis)
        for first, last in spans(occupied):
            axis.axvspan(first - 0.5, last + 0.5, color=SPAN, linewidth=0)
        for first, last in spans(unannotated):
            axis.axvspan(first - 0.5, last + 0.5, color=SPAN_2, linewidth=0)
    for profile in (A, B):
        rows = runs[profile]
        axes[0].plot(frames, [r["saliency_max"] for r in rows], color=COLOUR[profile], linewidth=1.4,
                     label=SHORT[profile])
        focus = [r["focus"]["saliency"] if "focus" in r else np.nan for r in rows]
        axes[1].plot(frames, focus, color=COLOUR[profile], linewidth=1.4)
    axes[0].set_ylabel("maximum of the\nfused saliency map", color=INK, fontsize=9)
    axes[1].set_ylabel("saliency of the\nfocused object", color=INK, fontsize=9)
    axes[0].set_ylim(0, 1.05)
    axes[1].set_ylim(0, 1.05)
    rows_of_events = []
    for what, getter in (("focus on annotated object", lambda r: r.get("on_object", False)),
                         ("recogniser call", lambda r: r["calls"] > 0),
                         ("person detected", lambda r: r["detections"] > 0)):
        for profile in (A, B):
            rows_of_events.append((what + ", " + SHORT[profile], COLOUR[profile],
                                   [i for i, r in enumerate(runs[profile]) if getter(r)]))
    for row, (label, colour, events) in enumerate(reversed(rows_of_events)):
        axes[2].eventplot([events], lineoffsets=row, linelengths=0.7, colors=[colour], linewidths=0.8)
    axes[2].set_yticks(range(len(rows_of_events)), [label for label, _, _ in reversed(rows_of_events)], fontsize=8)
    axes[2].grid(False)
    axes[2].set_xlabel("frame", color=INK, fontsize=9)
    axes[2].set_xlim(0, len(frames) - 1)
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(plt.Rectangle((0, 0), 1, 1, color=SPAN))
    labels.append("annotated object present")
    if any(unannotated):
        handles.append(plt.Rectangle((0, 0), 1, 1, color=SPAN_2))
        labels.append("not annotated")
    figure.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False, fontsize=9,
                  bbox_to_anchor=(0.5, 0.955))
    figure.suptitle(name, x=0.01, ha="left", fontsize=11, color=INK)
    figure.tight_layout(rect=(0, 0, 1, 0.93))
    figure.savefig(path, dpi=110)
    plt.close(figure)


def foci_on_empty(name, gt, runs, frames_dir, path):
    """Two panels: the focus positions on empty frames, per profile, over an empty frame."""
    empty = [i for i, f in enumerate(gt["frames"]) if f["empty"]]
    if not empty:
        return False
    background = np.asarray(Image.open(frames_dir / ("frame_%05d.jpg" % empty[len(empty) // 2])).convert("L"))
    figure, axes = plt.subplots(1, 2, figsize=(11, 5.3 * background.shape[0] / background.shape[1] + 0.9))
    for axis, profile in zip(axes, (A, B)):
        points = [(runs[profile][i]["focus"]["x"], runs[profile][i]["focus"]["y"]) for i in empty
                  if "focus" in runs[profile][i]]
        axis.imshow(background, cmap="gray", vmin=0, vmax=255, alpha=0.55)
        if points:
            xs, ys = zip(*points)
            axis.scatter(xs, ys, s=22, color=COLOUR[profile], alpha=0.35, edgecolors="white", linewidths=0.4)
        axis.set_title("%s: focus on %d of %d empty frames" % (SHORT[profile], len(points), len(empty)),
                       fontsize=10, color=INK, loc="left")
        axis.set_xticks([])
        axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_color(GRID)
    figure.suptitle(name + ": where the focus was while nothing annotated was in view", x=0.01, ha="left",
                    fontsize=11, color=INK)
    figure.tight_layout(rect=(0, 0, 1, 1 - 0.3 / figure.get_figheight()))
    figure.savefig(path, dpi=110)
    plt.close(figure)
    return True


def rgb(colour):
    return tuple(int(colour[i:i + 2], 16) for i in (1, 3, 5))


def video(name, gt, runs, frames_dir, runs_dir, path, fps):
    """2x2 grid per frame: the frame with each profile's focus, and each profile's saliency map."""
    width, height = gt["width"], gt["height"]
    header = 24
    font = ImageFont.load_default(size=12)
    small = ImageFont.load_default(size=11)
    encoder = subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
         "%dx%d" % (2 * width, 2 * height + header), "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt",
         "yuv420p", "-crf", "24", "-preset", "veryfast", "-movflags", "+faststart", str(path)],
        stdin=subprocess.PIPE)
    for index, truth in enumerate(gt["frames"]):
        canvas = Image.new("RGB", (2 * width, 2 * height + header), (255, 255, 255))
        draw = ImageDraw.Draw(canvas)
        frame = Image.open(frames_dir / ("frame_%05d.jpg" % index)).convert("RGB")
        state = "not annotated" if not truth["labelled"] else ("EMPTY" if truth["empty"] else "OBJECT PRESENT")
        draw.text((6, 5), "%s   frame %d   %s" % (name, index, state), fill=rgb(INK), font=font)
        for column, profile in enumerate((A, B)):
            record = runs[profile][index]
            x0 = column * width
            canvas.paste(frame, (x0, header))
            for x, y, w, h in truth["boxes"]:
                draw.rectangle([x0 + x, header + y, x0 + x + w, header + y + h], outline=(60, 200, 60))
            if "focus" in record:
                x, y, w, h = record["focus"]["bbox"]
                for grow, colour in ((1, (255, 255, 255)), (0, rgb(COLOUR[profile]))):
                    draw.rectangle([x0 + x - grow, header + y - grow, x0 + x + w + grow, header + y + h + grow],
                                   outline=colour)
                draw.ellipse([x0 + record["focus"]["x"] - 3, header + record["focus"]["y"] - 3,
                              x0 + record["focus"]["x"] + 3, header + record["focus"]["y"] + 3],
                             fill=rgb(COLOUR[profile]), outline=(255, 255, 255))
            saliency = np.asarray(Image.open(runs_dir / profile / "saliency" / ("frame_%05d.jpg" % index)), np.float32)
            shown = (np.sqrt(saliency / 255.0) * 255.0).astype(np.uint8)
            canvas.paste(Image.fromarray(shown).convert("RGB"), (x0, header + height))
            label = SHORT[profile]
            if "focus" in record:
                label += "   focus %.2f" % record["focus"]["saliency"]
            else:
                label += "   no focus"
            if record["calls"]:
                label += "   recogniser call" + (", person" if record["detections"] else "")
            label_width = 15 + draw.textlength(label, font=small)
            draw.rectangle([x0, header, x0 + label_width, header + 15], fill=(255, 255, 255))
            draw.rectangle([x0 + 2, header + 3, x0 + 8, header + 11], fill=rgb(COLOUR[profile]))
            draw.text((x0 + 11, header + 1), label, fill=rgb(INK), font=small)
            draw.text((x0 + 4, header + height + 2), "fused saliency, max %.2f (square-root display)"
                      % record["saliency_max"], fill=(255, 255, 255), font=small)
        encoder.stdin.write(canvas.tobytes())
    encoder.stdin.close()
    if encoder.wait() != 0:
        raise SystemExit("ffmpeg failed for " + name)


def fmt(value, digits=2):
    return "–" if value != value else ("%." + str(digits) + "f") % value


def table_rows(summaries, label):
    """Markdown rows for one frame class."""
    lines = ["| clip | frames | focus present | focus on annotated object | recogniser calls | persons detected "
             "| median map maximum | median object files | stage-1 peaks per frame | same focus on the frame "
             "| places in common |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, summary in summaries.items():
        entry = summary["classes"][label]
        pair = lambda key, digits=2: "%s / %s" % (fmt(entry[A].get(key, float("nan")), digits),
                                                  fmt(entry[B].get(key, float("nan")), digits))
        count = lambda key: "%d / %d" % (entry[A][key], entry[B][key])
        lines.append("| %s | %d | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            name, entry["frames"], pair("focus_share"), pair("on_object_share"), count("calls"), count("detections"),
            pair("saliency_max_median"), pair("objects_median", 0), pair("stage1_peaks_mean", 1),
            fmt(entry["same_focus_share"]), fmt(entry["shared_places_share"])))
    return lines


def totals(summaries):
    """Sums over the scene clips (those with occupied frames), per frame class and profile."""
    out = {}
    for label in ("empty", "occupied"):
        entry = {"frames": 0, A: {"focus": 0, "on_object": 0, "calls": 0, "detections": 0},
                 B: {"focus": 0, "on_object": 0, "calls": 0, "detections": 0}}
        for summary in summaries.values():
            if not summary["classes"]["occupied"]["frames"]:
                continue
            part = summary["classes"][label]
            entry["frames"] += part["frames"]
            for profile in (A, B):
                entry[profile]["focus"] += int(round(part[profile]["focus_share"] * part["frames"]))
                entry[profile]["on_object"] += int(round(part[profile]["on_object_share"] * part["frames"]))
                entry[profile]["calls"] += part[profile]["calls"]
                entry[profile]["detections"] += part[profile]["detections"]
        out[label] = entry
    return out


def totals_lines(summaries):
    scene = [n for n, s in summaries.items() if s["classes"]["occupied"]["frames"]]
    blank = [n for n in summaries if n not in scene]
    total = totals(summaries)
    empty, occupied = total["empty"], total["occupied"]
    lines = ["%d clips with empty and occupied frames: %d empty, %d occupied." % (
        len(scene), empty["frames"], occupied["frames"]),
        "Empty frames with a focus: %d / %d. Recogniser calls on them: %d / %d. Persons detected on them: %d / %d." % (
            empty[A]["focus"], empty[B]["focus"], empty[A]["calls"], empty[B]["calls"], empty[A]["detections"],
            empty[B]["detections"]),
        "Occupied frames with a focus: %d / %d; with the focus on an annotated object: %d / %d (%.3f / %.3f)." % (
            occupied[A]["focus"], occupied[B]["focus"], occupied[A]["on_object"], occupied[B]["on_object"],
            occupied[A]["on_object"] / max(1, occupied["frames"]), occupied[B]["on_object"] / max(1, occupied["frames"]))]
    for name in blank:
        entry = summaries[name]["classes"]["empty"]
        lines.append("%s (no annotated object, %d frames): frames with a focus %d / %d; stage-1 peaks per frame "
                     "%s / %s; median object files %s / %s; recogniser calls %d / %d." % (
                         name, entry["frames"], round(entry[A]["focus_share"] * entry["frames"]),
                         round(entry[B]["focus_share"] * entry["frames"]),
                         fmt(entry[A].get("stage1_peaks_mean", float("nan")), 1),
                         fmt(entry[B].get("stage1_peaks_mean", float("nan")), 1), fmt(entry[A]["objects_median"], 0),
                         fmt(entry[B]["objects_median"], 0), entry[A]["calls"], entry[B]["calls"]))
    return lines


def separation_rows(summaries):
    lines = ["| clip | map maximum, min-max | map maximum, fixed scale | focus saliency, min-max "
             "| focus saliency, fixed scale |", "|---|---|---|---|---|"]
    for name, summary in summaries.items():
        sep = summary["separation"]
        lines.append("| %s | %s | %s | %s | %s |" % (
            name, fmt(sep[A]["map_max_auc"]), fmt(sep[B]["map_max_auc"]), fmt(sep[A]["focus_saliency_auc"]),
            fmt(sep[B]["focus_saliency_auc"])))
    return lines


def write_index(out, summaries, descriptions, have_video, have_foci):
    parts = ["<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>",
             "<title>Fixed-scale fusion on real clips</title><style>",
             "body{font:15px/1.5 -apple-system,Helvetica,Arial,sans-serif;color:#191919;background:#f9f9f9;"
             "margin:0 auto;max-width:1180px;padding:24px}",
             "h1{font-size:22px}h2{font-size:18px;margin-top:44px;border-top:1px solid #ddd;padding-top:20px}",
             "table{border-collapse:collapse;font-size:13px;margin:10px 0}td,th{border:1px solid #ddd;"
             "padding:4px 8px;text-align:right}td:first-child,th:first-child{text-align:left}",
             "th{background:#f0f0f0;font-weight:600}img,video{max-width:100%;background:#fff;border:1px solid #ddd;"
             "margin:8px 0}.key span{display:inline-block;width:11px;height:11px;margin:0 5px 0 14px}",
             "p.note{color:#666}</style></head><body>",
             "<h1>Min-max against fixed-scale fusion on real clips with empty stretches</h1>",
             "<p class='key'>Every pair of numbers is <span style='background:%s'></span>min-max (attend.yaml) / "
             "<span style='background:%s'></span>fixed scale (attend_fixed_scale.yaml).</p>" % (COLOUR[A], COLOUR[B]),
             "<p class='note'>Empty and occupied follow each clip's annotation. \"Focus on annotated object\" is the "
             "share of frames whose focus lies on an annotated box. \"Same focus on the frame\" compares the two "
             "variants frame by frame (within %d px); \"places in common\" ignores the order of visits. Stage-1 "
             "peaks are from the first stage alone (modern.yaml / modern_fixed_scale.yaml).</p>" % SAME_FOCUS_PX]
    parts.append("<ul>" + "".join("<li>%s</li>" % html.escape(line) for line in totals_lines(summaries)) + "</ul>")
    parts.append("<p>Clips: " + " · ".join("<a href='#%s'>%s</a>" % (n, n) for n in summaries) + "</p>")
    for name, summary in summaries.items():
        parts.append("<h2 id='%s'>%s</h2><p>%s</p>" % (name, name, html.escape(descriptions[name])))
        parts.append("<table><tr><th>frames</th><th>count</th><th>focus present</th>"
                     "<th>focus on annotated object</th><th>recogniser calls</th><th>persons detected</th>"
                     "<th>median map maximum</th><th>median object files</th><th>stage-1 peaks per frame</th>"
                     "<th>same focus on the frame</th><th>places in common</th></tr>")
        for label in ("empty", "occupied"):
            entry = summary["classes"][label]
            pair = lambda key, digits=2: "%s / %s" % (fmt(entry[A].get(key, float("nan")), digits),
                                                      fmt(entry[B].get(key, float("nan")), digits))
            parts.append("<tr><td>%s</td><td>%d</td><td>%s</td><td>%s</td><td>%d / %d</td><td>%d / %d</td>"
                         "<td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td></tr>" % (
                             label, entry["frames"], pair("focus_share"), pair("on_object_share"),
                             entry[A]["calls"], entry[B]["calls"], entry[A]["detections"], entry[B]["detections"],
                             pair("saliency_max_median"), pair("objects_median", 0), pair("stage1_peaks_mean", 1),
                             fmt(entry["same_focus_share"]), fmt(entry["shared_places_share"])))
        parts.append("</table>")
        sep = summary["separation"]
        parts.append("<p class='note'>Could one fixed level tell an occupied frame from an empty one (0.5 = no "
                     "better than chance)? Map maximum: %s / %s. Saliency of the focus: %s / %s.</p>" % (
                         fmt(sep[A]["map_max_auc"]), fmt(sep[B]["map_max_auc"]), fmt(sep[A]["focus_saliency_auc"]),
                         fmt(sep[B]["focus_saliency_auc"])))
        parts.append("<img src='%s_timeline.png' alt='Timeline of %s'>" % (name, name))
        if name in have_foci:
            parts.append("<img src='%s_foci_empty.png' alt='Focus positions on empty frames of %s'>" % (name, name))
        if name in have_video:
            parts.append("<video src='%s.mp4' controls preload='none'></video>" % name)
            parts.append("<p class='note'>Top: the frame with each variant's focus; green boxes are the annotation. "
                         "Bottom: each variant's fused saliency map on the same scale.</p>")
    parts.append("</body></html>")
    (out / "index.html").write_text("\n".join(parts))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--clips", default="data/quiet_real")
    parser.add_argument("--runs", default="results/fixed-scale-real")
    parser.add_argument("--out", default="results/fixed-scale-real/report")
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--no-video", action="store_true", help="skip the side-by-side videos")
    parser.add_argument("clips_named", nargs="*", metavar="clip", help="clip names (default: all that were run)")
    args = parser.parse_args()
    clips_root, runs_root, out = Path(args.clips), Path(args.runs), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    names = args.clips_named or sorted(p.name for p in clips_root.iterdir()
                                       if (runs_root / p.name / B / "frames.json").exists())
    summaries, descriptions, have_video, have_foci = {}, {}, set(), set()
    for name in names:
        gt, runs, peaks = load(clips_root, runs_root, name)
        summaries[name] = summarise(gt, runs, peaks)
        descriptions[name] = gt["description"]
        timeline(name, gt, runs, out / (name + "_timeline.png"))
        if foci_on_empty(name, gt, runs, clips_root / name / "frames", out / (name + "_foci_empty.png")):
            have_foci.add(name)
        if not args.no_video:
            video(name, gt, runs, clips_root / name / "frames", runs_root / name, out / (name + ".mp4"), args.fps)
            have_video.add(name)
        print("reported", name, flush=True)
    json.dump(summaries, open(out / "summary.json", "w"), indent=1)
    lines = ["Each cell is min-max / fixed scale.", ""] + ["- " + line for line in totals_lines(summaries)]
    lines += ["", "**Empty frames**", ""] + table_rows(summaries, "empty")
    lines += ["", "**Frames with an annotated object**", ""] + table_rows(summaries, "occupied")
    lines += ["", "**Could one fixed level tell an occupied frame from an empty one?** Probability that the value on "
              "an occupied frame exceeds the value on an empty frame; 0.5 is chance.", ""] + separation_rows(summaries)
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    write_index(out, summaries, descriptions, have_video, have_foci)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
