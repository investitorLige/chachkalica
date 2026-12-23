"""Import a folder of labelled clips as an evaluation-ready video test set.

The layout read is the one public action-recognition sets ship in, e.g.
``Gun_Action_Recognition_Dataset`` under the dataset source root::

    <source>/<class folder>/<clip>/video.mp4
    <source>/<class folder>/<clip>/label.json     # COCO, one "image" per frame

Per clip this does what a person would otherwise do by hand on the Videos tab
and in Label Studio:

* **The file.** Hard-linked to ``<videos root>/<source name>/<folder>/<clip>.mp4``
  (copied when the two are on different filesystems), so the Videos tab owns
  its own path and deleting the Video never touches the source. ``<folder>``
  is the class folder, or its new name from ``folder_names``
  (``{"Handgun": "pistol"}``). A ``Video`` row is created or updated in that
  folder on the Videos tab (``admin_folders``, the main ``/admin/`` front),
  named ``<folder> · <clip>``.
* **The ground truth.** The COCO boxes become a label document in exactly the
  format :func:`videos.services.video_labels.sync_project` writes, under the
  pseudo-annotator ``<source name>`` — so a video eval offers it as "labels by
  <source name>" and Tag analytics scores against it, as for boxes drawn in
  Label Studio. Every labelled frame is a keyframe; a frame with no box after a
  boxed one ends the track there (a disabled keyframe), so no box is ever
  interpolated across a gap.
* **Negatives.** A clip in a folder where no clip has labels (``No_Gun``) is
  marked negative: every alert on it is a false alarm. A clip with no labels in
  a folder that has them is imported with no ground truth and reported, rather
  than silently read as "nothing happens".
* **The test set.** One :class:`VideoTestSet` named after the source, holding
  every clip, its classes the label files' category names.
* **Optionally, one class and a tag.** ``as_class="gun"`` labels every box
  ``gun`` and, with ``tag_name``, keeps the original category as a per-track
  tag (``{"tags": {"weapon_type": "rifle"}}``, renamed by ``tag_values``) that
  Tag analytics slices recall by — one model class, still split by kind.

COCO ``images`` are frames in order — ``images[i]`` is frame ``i`` of the file
(checked: their count must equal OpenCV's frame count, or the clip's labels are
skipped, since a shifted box would score as both a miss and a false alarm).

Re-running is safe: rows and files are matched by path and refreshed in place.
"""

from __future__ import annotations

import json
import os
import re
import shutil
from datetime import datetime, timezone as dt_timezone
from pathlib import Path

from fleet.services.paths import videos_root
from videos.services import video_labels

VIDEO_NAMES = ("video.mp4",)
LABEL_NAMES = ("label.json",)
VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}
#: Minimum IoU for a box on the next frame to continue the same track. With
#: one object per frame, as in the gun-action set, every box links anyway.
LINK_IOU = 0.1


def _iou(a, b) -> float:
    ax0, ay0, aw, ah = a
    bx0, by0, bw, bh = b
    iw = min(ax0 + aw, bx0 + bw) - max(ax0, bx0)
    ih = min(ay0 + ah, by0 + bh) - max(ay0, by0)
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def find_clips(source: Path) -> list[dict]:
    """``[{"folder", "clip", "video", "labels"}]`` for every clip directory
    two levels down (``labels`` is ``None`` when it has no JSON), sorted."""
    clips = []
    for folder in sorted(p for p in source.iterdir() if p.is_dir()):
        for clip in sorted(p for p in folder.iterdir() if p.is_dir()):
            videos = [p for p in clip.iterdir()
                      if p.is_file() and p.suffix.lower() in VIDEO_SUFFIXES]
            if not videos:
                continue
            video = next((p for p in videos if p.name in VIDEO_NAMES), sorted(videos)[0])
            jsons = sorted(p for p in clip.iterdir() if p.is_file() and p.suffix == ".json")
            labels = next((p for p in jsons if p.name in LABEL_NAMES),
                          jsons[0] if jsons else None)
            clips.append({"folder": folder.name, "clip": clip.name,
                          "video": video, "labels": labels})
    return clips


def tracks_from_coco(coco: dict) -> tuple[list[dict], int, list[str]]:
    """``(tracks, frames, classes)`` from one clip's COCO file.

    Boxes on consecutive frames of the same class that overlap (IoU ≥
    :data:`LINK_IOU`) are one track, linked greedily by best overlap.
    """
    images = sorted(coco.get("images") or [], key=lambda i: i["id"])
    frame_of = {image["id"]: n for n, image in enumerate(images)}
    size = {image["id"]: (image.get("width") or 0, image.get("height") or 0)
            for image in images}
    names = {c["id"]: c["name"] for c in coco.get("categories") or []}

    by_frame: dict[int, list] = {}
    for ann in coco.get("annotations") or []:
        if ann.get("image_id") not in frame_of or not ann.get("bbox"):
            continue
        width, height = size[ann["image_id"]]
        x, y, w, h = (float(v) for v in ann["bbox"])
        if not width or not height or w <= 0 or h <= 0:
            continue
        # Clamped to the frame: some sets let a box run a pixel past the edge.
        x0, y0 = max(0.0, x / width), max(0.0, y / height)
        x1, y1 = min(1.0, (x + w) / width), min(1.0, (y + h) / height)
        if x1 <= x0 or y1 <= y0:
            continue
        label = names.get(ann.get("category_id"), str(ann.get("category_id")))
        by_frame.setdefault(frame_of[ann["image_id"]], []).append(
            (label, (x0, y0, x1 - x0, y1 - y0)))

    tracks: list[dict] = []
    open_tracks: list[dict] = []  # tracks with a box on the previous frame
    for frame in sorted(by_frame):
        boxes = by_frame[frame]
        candidates = sorted(
            ((_iou(t["_last"], box), ti, bi)
             for ti, t in enumerate(open_tracks) for bi, (label, box) in enumerate(boxes)
             if t["_frame"] == frame - 1 and t["label"] == label),
            reverse=True)
        used_t, used_b, continued = set(), set(), []
        for iou, ti, bi in candidates:
            if iou < LINK_IOU or ti in used_t or bi in used_b:
                continue
            used_t.add(ti)
            used_b.add(bi)
            continued.append((open_tracks[ti], boxes[bi][1]))
        for track, box in continued:
            track["keyframes"].append([frame, True, *box])
            track["_last"], track["_frame"] = box, frame
        for bi, (label, box) in enumerate(boxes):
            if bi in used_b:
                continue
            track = {"id": f"coco{len(tracks) + 1}", "label": label,
                     "keyframes": [[frame, True, *box]], "_last": box, "_frame": frame}
            tracks.append(track)
            continued.append((track, box))
        open_tracks = [t for t, _ in continued]

    for track in tracks:
        # Hidden after its last box (Label Studio would hold it to the end).
        track["keyframes"][-1][1] = False
        track["keyframes"] = [[f, on, *(round(v, 6) for v in box), 0.0]
                              for f, on, *box in track["keyframes"]]
        del track["_last"], track["_frame"]
    classes = [names[k] for k in sorted(names)]
    return tracks, len(images), classes


def _place(src: Path, dest: Path) -> str:
    """Hard-link ``src`` to ``dest`` (copy across filesystems); ``"linked"``,
    ``"copied"`` or ``"kept"`` when ``dest`` already is that file."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        if os.path.samefile(src, dest) or dest.stat().st_size == src.stat().st_size:
            return "kept"
        dest.unlink()
    try:
        os.link(src, dest)
        return "linked"
    except OSError:
        shutil.copy2(src, dest)
        return "copied"


def retag(tracks: list[dict], as_class: str | None, tag_name: str | None,
          tag_values: dict | None) -> list[dict]:
    """``tracks`` relabelled ``as_class``, the original label kept as tag
    ``tag_name`` (through ``tag_values``, else as-is)."""
    out = []
    for track in tracks:
        track = dict(track)
        if tag_name:
            original = track["label"]
            track["tags"] = {tag_name: (tag_values or {}).get(original, original)}
        if as_class:
            track["label"] = as_class
        out.append(track)
    return out


def file_in_admin_folders(by_folder: dict[str, list]) -> None:
    """File each folder's Videos into the Videos tab's folder of that name on
    the main admin front, created when missing (``admin_folders``)."""
    from django.contrib.contenttypes.models import ContentType

    from admin_folders.models import AdminFolder
    from admin_folders.services import move_to_folder
    from videos.models import Video

    content_type = ContentType.objects.get_for_model(Video)
    for name, videos in by_folder.items():
        folder, _ = AdminFolder.objects.get_or_create(
            content_type=content_type, section=None, parent=None, name=name[:100])
        move_to_folder(Video, None, videos, folder)


def _free_name(wanted: str, own_pk) -> str:
    """``wanted``, or ``wanted (2)``… when another Video already has it."""
    from videos.models import Video

    name, n = wanted, 1
    while Video.objects.filter(name=name).exclude(pk=own_pk).exists():
        n += 1
        name = f"{wanted} ({n})"
    return name


def import_source(source: Path, *, test_set_name: str | None = None,
                  gt_name: str | None = None, as_class: str | None = None,
                  tag_name: str | None = None, tag_values: dict | None = None,
                  folder_names: dict | None = None, log=print) -> dict:
    """Import every clip under ``source``; returns a summary dict."""
    from django.db import transaction

    from videos.models import Video, VideoTestSet

    source = Path(source)
    if not source.is_dir():
        raise ValueError(f"{source} is not a directory.")
    name = source.name
    test_set_name = test_set_name or name
    gt_name = gt_name or name
    if "/" in gt_name or ":" in gt_name or gt_name.startswith("."):
        raise ValueError(f"Ground-truth name {gt_name!r} must be a plain folder name.")

    for folder in (folder_names or {}).values():
        if not folder or "/" in folder or folder in (".", ".."):
            raise ValueError(f"Folder name {folder!r} must be a plain folder name.")

    clips = find_clips(source)
    if not clips:
        raise ValueError(f"No clip folders with a video under {source}.")
    labelled_folders = {c["folder"] for c in clips if c["labels"]}
    synced_at = datetime.now(dt_timezone.utc).isoformat(timespec="seconds")

    summary = {"clips": 0, "labelled": 0, "negative": 0, "unlabelled": [],
               "skipped_labels": [], "alternate_labels": [], "files": {},
               "classes": [], "boxes": 0, "tracks": 0, "moved": 0}
    moved_from: set[Path] = set()
    by_folder: dict[str, list] = {}
    classes: list[str] = []
    video_ids = []
    negative_ids = []
    for n, clip in enumerate(clips, start=1):
        folder = (folder_names or {}).get(clip["folder"], clip["folder"])
        suffix = clip["video"].suffix.lower()
        rel = Path(name) / folder / f"{clip['clip']}{suffix}"
        how = _place(clip["video"], videos_root() / rel)
        summary["files"][how] = summary["files"].get(how, 0) + 1

        video_name = f"{folder} · {clip['clip']}"
        negative = clip["folder"] not in labelled_folders
        # The row may predate a folder rename or this naming: it is found
        # wherever under <source name>/ an earlier run put this clip, so
        # re-running moves it instead of adding a second row.
        legacy_name = f"{name}/{clip['folder']}/{clip['clip']}"
        video = (Video.objects.filter(filename=str(rel)).first()
                 or Video.objects.filter(filename__regex=(
                     rf"^{re.escape(name)}/[^/]+/{re.escape(clip['clip'] + suffix)}$")).first()
                 or Video.objects.filter(name=legacy_name).first()
                 or Video())
        if video.filename and video.filename != str(rel):
            old = videos_root() / video.filename
            if old.is_file() and old != videos_root() / rel:
                old.unlink()
                moved_from.add(old.parent)
            summary["moved"] += 1
        if not video.pk or video.name != video_name:
            video.name = _free_name(video_name, video.pk)
        video.filename = str(rel)
        video.status = Video.READY
        video.last_error = ""
        video.save()
        video_ids.append(video.pk)
        by_folder.setdefault(folder, []).append(video)
        summary["clips"] += 1

        label_path = video_labels.labels_path(gt_name, video.pk)
        if negative:
            negative_ids.append(video.pk)
            summary["negative"] += 1
            label_path.unlink(missing_ok=True)
            continue
        if clip["labels"] is None:
            summary["unlabelled"].append(video_name)
            label_path.unlink(missing_ok=True)
            continue
        if clip["labels"].name not in LABEL_NAMES:
            summary["alternate_labels"].append(f"{video_name} ({clip['labels'].name})")

        coco = json.loads(clip["labels"].read_text())
        tracks, image_count, clip_classes = tracks_from_coco(coco)
        tracks = retag(tracks, as_class, tag_name, tag_values)
        if as_class:
            clip_classes = [as_class]
        probe = video_labels.probe(video)
        if image_count != probe["frames"]:
            summary["skipped_labels"].append(
                f"{video_name}: {image_count} labelled frames, file has {probe['frames']}")
            label_path.unlink(missing_ok=True)
            continue
        for cls in clip_classes:
            if cls not in classes:
                classes.append(cls)
        document = {
            "version": video_labels.FORMAT_VERSION,
            "video_id": video.pk,
            "video_name": video.name,
            "annotator": gt_name,
            "fps": probe["fps"],
            "frames_count": probe["frames"],
            "classes": clip_classes,
            "synced_at": synced_at,
            "source": str(clip["labels"]),
            "tracks": tracks,
        }
        video_labels._write_atomic(label_path, json.dumps(document, separators=(",", ":")))
        summary["labelled"] += 1
        summary["tracks"] += len(tracks)
        summary["boxes"] += sum(1 for t in tracks for _ in t["keyframes"])
        if n % 50 == 0:
            log(f"  {n}/{len(clips)} clips")

    for directory in moved_from:  # emptied by a folder rename
        try:
            directory.rmdir()
        except OSError:
            pass

    file_in_admin_folders(by_folder)

    with transaction.atomic():
        test_set, created = VideoTestSet.objects.get_or_create(name=test_set_name)
        test_set.classes_text = "\n".join(classes) or test_set.classes_text
        if not test_set.description:
            test_set.description = (
                f"Imported from {source}: {summary['labelled']} labelled clip(s) "
                f"(ground truth \"labels by {gt_name}\"), {summary['negative']} negative.")
        test_set.save()
        test_set.videos.add(*video_ids)
        # A clip with no labelled folder is negative in this set; a re-run
        # re-decides it for every imported clip.
        test_set.negative_videos.remove(*video_ids)
        test_set.negative_videos.add(*negative_ids)
    summary.update(classes=classes, test_set=test_set.name, test_set_id=test_set.pk,
                   test_set_created=created, gt_name=gt_name)
    return summary
