"""A video eval's match table — so Tag analytics scores it like any dataset eval.

The trainer writes a match table next to every dataset eval
(``friendy_chachkalica.metrics.match_table``) and the whole Tag analytics page
is built on it. A video eval has everything that table needs without the
trainer: the predictions it stored per scored frame, and the boxes an
annotator tracked through the clip (:mod:`videos.services.video_labels`). This
module joins the two into a table of the **same version and contract**, so
the page, its curves, its cross-tabs and its drill-down work unchanged.

The contract, restated for what a video changes:

* **an image is a scored frame**, named ``v<video id>_<frame:06d>.jpg``;
  frames the model failed on are left out (there is no answer to score).
  Every clip of the run with labels by this annotator contributes all its
  scored frames, and so does every clip marked *negative* — labelled or not,
  its ground truth is "nothing", which is exactly what makes its detections
  false positives rather than unscorable;
* **ground truth** for a frame is every tracked box visible on it, as Label
  Studio draws it (:func:`video_labels.expand`); ``row`` is the box's position
  in that frame's list, which the track tag below joins on;
* **classes** are the test set's classes that the model also predicts — the
  same intersection-by-name the trainer scores in. A prediction of a class
  outside it is dropped, a labelled box of one is not scored;
* each **prediction** carries its best same-class IoU and that box's index,
  exactly as the trainer's ``_best_same_class_gt`` does; claims are resolved
  in score order by the reader. The stored set is already the served one
  (``/predict_image`` applies its own NMS), so there is no separate operating
  block, and boxes are kept at and above the operating threshold for the
  per-box geometry.

Two sidecars go beside it, in the formats the page already reads: an image
measures document (brightness and contrast, measured on the very frame the
model saw) and a tag document with two tags no annotator had to answer —
``clip`` (frame) and ``track`` (box).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from videos.services import video_eval, video_labels

#: The trainer's match table version this writes (``friendy_chachkalica/metrics.py``).
#: 4 adds ground-truth corners and cross-class overlaps; ``frames.views`` stays
#: null, since a video eval does not record how its model resized the frames.
MATCH_TABLE_VERSION = 4
IOU_THRESHOLDS = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
MATCH_TABLE_NAME = "video_matches.json"
MEASURES_NAME = "measures.json"
TAGS_NAME = "annotation_tags.json"
#: Version 2 stops writing a frame entry per scored frame: frame tags (clip,
#: folder, label source) are constant over a clip, so they go in
#: ``frame_ranges`` as ``[start, stop, {tag: value}]`` over the table's image
#: indices, and ``images`` keeps only the frames with boxes. A long run scores
#: millions of frames, and one JSON object each was half a gigabyte that took
#: the page down (see ``tag_analytics.MaskTable``).
TAGS_VERSION = 2

CLIP_TAG = "clip"
TRACK_TAG = "track"
FOLDER_TAG = "folder"
#: Which label source a frame's ground truth came from -- only on the
#: all-sources table, where it is the one way to slice the sources apart again.
SOURCE_TAG = "label_source"
NO_SOURCE = "(no labels — negative)"
ALL_SOURCES = video_labels.ALL_SOURCES


def video_folders(video_ids) -> dict[int, str]:
    """``{video id: folder path}`` for the Videos tab's folders on the main
    admin front (``admin_folders``); a clip in no folder is left out. A
    nested folder comes out as its full path (``parent/child``), so two
    subfolders of the same name stay apart."""
    from django.contrib.contenttypes.models import ContentType

    from admin_folders.models import AdminFolder, FolderItem
    from admin_folders.services import path_label
    from videos.models import Video

    content_type = ContentType.objects.get_for_model(Video)
    items = list(FolderItem.objects.filter(
        folder__content_type=content_type,
        folder__section__isnull=True,
        object_id__in=[str(i) for i in video_ids],
    ).values_list("object_id", "folder_id"))
    if not items:
        return {}
    by_id = {f.pk: f for f in AdminFolder.objects.filter(content_type=content_type, section__isnull=True)}
    return {int(object_id): path_label(by_id[folder_id], by_id, sep="/") for object_id, folder_id in items}


def frame_name(video_id: int, frame: int) -> str:
    return f"v{video_id}_{frame:06d}.jpg"


def parse_frame_name(name: str) -> tuple[int, int] | None:
    stem = Path(name).stem
    if not stem.startswith("v") or "_" not in stem:
        return None
    video, _, frame = stem[1:].partition("_")
    try:
        return int(video), int(frame)
    except ValueError:
        return None


def scoring_dir(run, username: str) -> Path:
    return video_eval.run_dir(run) / "scoring" / username


def model_class_names(run) -> list[str]:
    """The model's class space, from wherever its kind of model keeps it; ``[]``
    when it cannot be read (the classes it actually predicted stand in)."""
    try:
        if run.model_source == run.EXPORTED:
            from training.services import exports

            return list(exports.read_class_names(run.artifact_path) or [])
        if run.model_source == run.BUNDLE:
            from training.services import bundles

            return list(bundles.read_class_names(run.bundle_path) or [])
        if run.model_source == run.VLM:
            return list(run.vlm_classes or [])
        if run.trained_model_id:
            return list(run.trained_model.classes or [])
    except Exception:  # noqa: BLE001 - a missing sidecar is "unknown", not fatal
        return []
    return []


def labelled_annotators(run) -> list[str]:
    """Annotators with a label file for at least one of the run's clips."""
    root = video_labels.labels_root()
    ids = {str(key) for key in run.results}
    return [name for name in video_labels.label_sources(root)
            if any((root / name / f"{i}.json").is_file() for i in ids)]


def scoring_annotator(run) -> str | None:
    """The ground truth a run is scored against by default: every label source
    at once when its clips are labelled by more than one, else the one."""
    annotators = labelled_annotators(run)
    if len(annotators) > 1:
        return ALL_SOURCES
    return annotators[0] if annotators else None


def annotator_label(username: str) -> str:
    return "all label sources" if username == ALL_SOURCES else f"labels by {username}"


def _iou(a, b) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    iw = min(ax1, bx1) - max(ax0, bx0)
    ih = min(ay1, by1) - max(ay0, by0)
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    union = (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter
    return inter / union if union > 0 else 0.0


def _xyxy(cx, cy, w, h):
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


def _written_version(path: Path) -> int | None:
    """The version a table on disk was written at, read off its first bytes --
    ``version`` is the first key :func:`build` writes, and the tables run to
    tens of megabytes."""
    try:
        with path.open("r", encoding="utf-8") as handle:
            head = handle.read(64)
    except OSError:
        return None
    match = re.search(r'"version"\s*:\s*(\d+)', head)
    return int(match.group(1)) if match else None


def sources(run, username: str) -> list[Path]:
    """Every file the table is built from — its freshness is theirs."""
    run_dir = video_eval.run_dir(run)
    ids = [int(key) for key in run.results]
    paths = [run_dir / f"{i}.jsonl" for i in ids]
    paths = [p for p in paths if p.is_file()]
    paths += [path for _source, path in video_labels.clip_label_paths(username, ids).values()]
    return paths


def is_stale(run, username: str) -> bool:
    table = scoring_dir(run, username) / MATCH_TABLE_NAME
    if not table.is_file():
        return True
    if _written_version(table) != MATCH_TABLE_VERSION:
        return True
    if _written_version(scoring_dir(run, username) / TAGS_NAME) != TAGS_VERSION:
        return True
    built = table.stat().st_mtime_ns
    return any(p.stat().st_mtime_ns > built for p in sources(run, username))


def build(run, username: str) -> dict:
    """Write the match table and its two sidecars for ``run`` against
    ``username``'s labels; returns a summary. Raises ``ValueError`` when there
    is nothing to score."""
    model_classes = model_class_names(run)
    test_set_classes = video_labels.mapped_classes(
        run.test_set.class_names() if run.test_set_id else [], run.class_map)
    combined = username == ALL_SOURCES
    run_dir = video_eval.run_dir(run)
    label_paths = video_labels.clip_label_paths(username, [int(k) for k in run.results])

    clips = []  # (video id, header, frames, labels document or None, negative)
    clip_source = {}
    for key, summary in run.results.items():
        video_id = int(key)
        pred_path = run_dir / f"{video_id}.jsonl"
        if not pred_path.is_file():
            continue
        source, path = label_paths.get(video_id, (None, None))
        labels = video_labels.load_run_labels(run, username, video_id, path=path) if path else None
        negative = bool(summary.get("negative"))
        # One annotator's table leaves out the clips somebody else labelled.
        # Every source at once has no "somebody else": a clip none of them
        # labelled is footage with nothing in it, so it scores as a negative.
        if labels is None and not negative and not combined:
            continue
        clip_source[video_id] = source or NO_SOURCE
        header, frames = video_eval.read_predictions(pred_path)
        clips.append((video_id, header, frames, labels, negative))
    if not clips:
        raise ValueError(
            f"No clip of this run has {annotator_label(username)} or is marked negative, "
            "so there is no ground truth to score against.")

    # The labels' own class list where the test set has none recorded.
    label_classes = test_set_classes or sorted({
        t["label"] for _v, _h, _f, labels, _n in clips if labels for t in labels["tracks"]})
    if model_classes:
        names = [c for c in label_classes if c in set(model_classes)]
    else:
        predicted = {b[0] for _v, _h, frames, _l, _n in clips
                     for f in frames for b in f.get("b", ())}
        names = [c for c in label_classes if c in predicted]
    if not names and model_classes:
        # The labels name nothing the model predicts (a person/vehicle set under
        # a gun model): none of its classes is in this footage, so every clip is
        # a negative and every detection a false positive.
        names = list(model_classes)
    if not names:
        raise ValueError(
            "The test set's classes and the model's share no name "
            f"(labels: {', '.join(label_classes) or 'none'}; "
            f"model: {', '.join(model_classes) or 'unknown'}).")
    class_id = {name: i for i, name in enumerate(names)}

    images, frame_w, frame_h = [], [], []
    gt = {"image": [], "class": [], "row": [], "w": [], "h": [],
          "x0": [], "y0": [], "x1": [], "y1": []}
    pred = {"image": [], "class": [], "score": [], "iou": [], "gt": [],
            "iou_other": [], "gt_other": []}
    geom = {"cut": run.score_threshold, "index": [], "x0": [], "y0": [], "x1": [], "y1": []}
    measures, tag_images = {}, {}
    frame_ranges = []  # [first image index, stop, {frame tag: value}] per clip
    skipped_errors = 0
    clip_names = []
    region_tags: dict[str, set] = {}  # a track's own tags (e.g. an import's weapon_type)
    folders = video_folders(v for v, *_ in clips)

    for video_id, header, frames, labels, negative in clips:
        name = header.get("video_name") or str(video_id)
        clip_names.append(name)
        width, height = header.get("width") or -1, header.get("height") or -1
        scored = [f for f in frames if "error" not in f]
        skipped_errors += len(frames) - len(scored)
        boxes_at = (video_labels.expand(labels, frames=[f["f"] for f in scored])
                    if labels else {})
        track_names, track_tags = {}, {}
        if labels:
            for n, track in enumerate(labels["tracks"], start=1):
                track_names[track["id"]] = f"{name} #{n} ({track['label']})"
                track_tags[track["id"]] = track.get("tags") or {}
                for tag, value in track_tags[track["id"]].items():
                    region_tags.setdefault(tag, set()).add(str(value))

        clip_tags = {CLIP_TAG: name}
        if video_id in folders:
            clip_tags[FOLDER_TAG] = folders[video_id]
        if combined:
            clip_tags[SOURCE_TAG] = clip_source[video_id]
        clip_start = len(images)

        for frame in scored:
            image_index = len(images)
            image = frame_name(video_id, frame["f"])
            images.append(image)
            frame_w.append(width)
            frame_h.append(height)
            if frame.get("brightness") is not None:
                measures[image] = {"brightness": frame["brightness"],
                                   "contrast": frame.get("contrast"),
                                   "width": width, "height": height}

            offset = len(gt["image"])
            gt_boxes = []  # (eval class id, xyxy) in row order
            tag_boxes = []
            for row, (track_id, label, cx, cy, w, h) in enumerate(boxes_at.get(frame["f"], [])):
                if label not in class_id:
                    continue
                gt_row = len(gt_boxes)
                gt_boxes.append((class_id[label], _xyxy(cx, cy, w, h)))
                gt["image"].append(image_index)
                gt["class"].append(class_id[label])
                gt["row"].append(gt_row)
                gt["w"].append(round(w, 6))
                gt["h"].append(round(h, 6))
                for key, value in zip(("x0", "y0", "x1", "y1"), gt_boxes[-1][1]):
                    gt[key].append(round(value, 6))
                tag_boxes.append({"row": gt_row, "class_id": class_id[label],
                                  "tags": {**track_tags.get(track_id, {}),
                                           TRACK_TAG: track_names.get(track_id, track_id)}})
            if tag_boxes:
                tag_images[image] = {"boxes": tag_boxes}

            for cls, conf, cx, cy, w, h in frame.get("b", ()):
                if cls not in class_id:
                    continue
                box = _xyxy(cx, cy, w, h)
                best_iou, best_gt = 0.0, -1
                # As the trainer writes it: -1 where the frame has no other-class box.
                other_iou, other_gt = -1.0, -1
                for index, (gt_class, gt_box) in enumerate(gt_boxes):
                    iou = _iou(box, gt_box)
                    if gt_class != class_id[cls]:
                        if iou > other_iou:
                            other_iou, other_gt = iou, index
                        continue
                    if iou > best_iou:
                        best_iou, best_gt = iou, index
                row = len(pred["image"])
                pred["image"].append(image_index)
                pred["class"].append(class_id[cls])
                pred["score"].append(round(float(conf), 6))
                pred["iou"].append(round(best_iou, 6))
                pred["gt"].append(offset + best_gt if best_gt >= 0 else -1)
                pred["iou_other"].append(round(other_iou, 6))
                pred["gt_other"].append(offset + other_gt if other_gt >= 0 else -1)
                if conf >= run.score_threshold:
                    geom["index"].append(row)
                    for key, value in zip(("x0", "y0", "x1", "y1"), box):
                        geom[key].append(round(value, 6))
        if len(images) > clip_start:
            frame_ranges.append([clip_start, len(images), clip_tags])

    pred["geom"] = geom
    table = {
        "version": MATCH_TABLE_VERSION,
        "iou_thresholds": IOU_THRESHOLDS,
        "score_threshold": run.score_threshold,
        "score_floor": run.prediction_floor,
        "operating_nms_threshold": None,
        "classes": {str(i): n for n, i in class_id.items()},
        "images": images,
        "frames": {"w": frame_w, "h": frame_h, "views": None},
        "gt": gt,
        "pred": pred,
        "pred_operating": None,
        # Not part of the trainer's contract; read by nothing but people.
        "source": {"kind": "video", "run": run.pk, "annotator": username},
    }
    measures_doc = {
        "version": 1, "dataset": run.test_set_name_snapshot, "images": measures,
        "basename_collisions": [],
        "measures": [{"name": "brightness"}, {"name": "contrast"}],
    }
    tags_doc = {
        "version": TAGS_VERSION,
        "dataset": run.test_set_name_snapshot,
        "annotator": username,
        "tags": [
            {"name": CLIP_TAG, "scope": "frame", "widget": "radio",
             "choices": sorted(set(clip_names)), "max_rating": 5, "classes": []},
            {"name": TRACK_TAG, "scope": "region", "widget": "text",
             "choices": [], "max_rating": 5, "classes": []},
            *([{"name": FOLDER_TAG, "scope": "frame", "widget": "radio",
                "choices": sorted(set(folders.values())), "max_rating": 5, "classes": []}]
              if folders else []),
            *([{"name": SOURCE_TAG, "scope": "frame", "widget": "radio",
                "choices": sorted(set(clip_source.values())), "max_rating": 5, "classes": []}]
              if combined else []),
            *({"name": tag, "scope": "region", "widget": "radio",
               "choices": sorted(values), "max_rating": 5, "classes": []}
              for tag, values in sorted(region_tags.items())
              if tag not in (CLIP_TAG, TRACK_TAG, FOLDER_TAG, SOURCE_TAG)),
        ],
        "images": tag_images,
        "frame_ranges": frame_ranges,
    }

    out = scoring_dir(run, username)
    out.mkdir(parents=True, exist_ok=True)
    for filename, document in ((MEASURES_NAME, measures_doc), (TAGS_NAME, tags_doc),
                               (MATCH_TABLE_NAME, table)):
        tmp = out / (filename + ".tmp")
        tmp.write_text(json.dumps(document, separators=(",", ":")))
        tmp.replace(out / filename)
    return {"images": len(images), "gt": len(gt["image"]), "predictions": len(pred["image"]),
            "classes": names, "clips": len(clips), "failed_frames": skipped_errors,
            "unlabelled_negatives": sum(1 for v, _h, _f, labels, negative in clips
                                        if labels is None and not negative),
            "dropped_label_classes": sorted(set(label_classes) - set(names))}


def ensure(run, username: str) -> Path:
    """The match table for ``run`` against ``username``'s labels, rebuilt first
    when any prediction or label file is newer than it."""
    if is_stale(run, username):
        build(run, username)
    return scoring_dir(run, username) / MATCH_TABLE_NAME


def load_sidecar(run, username: str, name: str) -> dict | None:
    path = scoring_dir(run, username) / name
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None
