"""The measuring pass behind a video eval's frame-quality and box-visibility tags.

A dataset eval gets these from two CPU passes over the dataset's image folder
(``fleet.services.measures`` for the frame, ``training.services.local_quality``
for the neighbourhood of each box). A video eval has no image folder: its
frames live inside the clips. This pass walks each clip once, decodes the
frames the eval scored, and runs the very same formulas
(:func:`fleet.services.image_quality.frame_quality` and
:func:`~fleet.services.image_quality.box_quality`), so a video's "dark share"
or "local contrast" means exactly what a dataset image's does.

Two sidecars land in the eval's scoring directory, beside the match table:

* ``frame_quality.json`` — per scored frame, the frame-wide measures. They
  describe pixels only, so they survive a label re-sync; the page merges them
  into the brightness/contrast document the match table build writes.
* ``local_quality.json`` — the ``local_quality`` sidecar format, keyed by frame
  and match-table row with each box's corners, so a relabel since the pass is
  caught by the same corner check and shows as "not measured" rather than
  handing the values to whatever box now sits on that row.

CPU only; no GPU, no trainer, no re-inference.
"""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np

from videos.services import video_matches

FRAME_QUALITY_NAME = "frame_quality.json"
LOCAL_QUALITY_NAME = "local_quality.json"
PROGRESS_NAME = "measures_progress.json"
FRAME_QUALITY_VERSION = 1


def _write(path, document) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(document, separators=(",", ":")))
    tmp.replace(path)


def _progress(run, username: str, **fields) -> None:
    out = video_matches.scoring_dir(run, username)
    out.mkdir(parents=True, exist_ok=True)
    _write(out / PROGRESS_NAME, {**fields, "at": datetime.now(timezone.utc).isoformat(
        timespec="seconds")})


def progress(run, username: str) -> dict | None:
    return video_matches.load_sidecar(run, username, PROGRESS_NAME)


#: A "running" mark not refreshed for this long belongs to a pass that died
#: without recording why (a worker restart, an import error on an old image).
STALE_AFTER_SECONDS = 30 * 60


def in_flight(run, username: str) -> bool:
    state = progress(run, username) or {}
    if state.get("state") != "running":
        return False
    try:
        at = datetime.fromisoformat(state["at"])
    except (KeyError, TypeError, ValueError):
        return False
    return (datetime.now(timezone.utc) - at).total_seconds() < STALE_AFTER_SECONDS


def load_frame_quality(run, username: str) -> dict | None:
    document = video_matches.load_sidecar(run, username, FRAME_QUALITY_NAME)
    if not isinstance(document, dict) or document.get("version") != FRAME_QUALITY_VERSION:
        return None
    return document


def load_local_quality(run, username: str) -> dict | None:
    from training.services import local_quality

    document = video_matches.load_sidecar(run, username, LOCAL_QUALITY_NAME)
    if not isinstance(document, dict) or document.get("version") != local_quality.VERSION:
        return None
    return document


def merged_measures(run, username: str) -> dict | None:
    """The match table's brightness/contrast document with the pass's frame
    measures folded into each frame's entry."""
    measures = video_matches.load_sidecar(run, username, video_matches.MEASURES_NAME)
    quality = load_frame_quality(run, username)
    if not quality:
        return measures
    measures = dict(measures or {"version": 1, "images": {}, "basename_collisions": []})
    images = {name: dict(entry) for name, entry in (measures.get("images") or {}).items()}
    for name, values in (quality.get("images") or {}).items():
        images[name] = {**images.get(name, {}), **values}
    measures["images"] = images
    return measures


def measure(run, username: str) -> dict:
    """Decode every scored frame of ``run``, measure it and its labelled boxes,
    and write both sidecars. Returns a summary."""
    import cv2

    from fleet.services import image_quality
    from training.services import tag_analytics
    from videos.models import Video

    table = tag_analytics.load_table(video_matches.ensure(run, username))
    order = np.argsort(table.gt_image, kind="stable")
    bounds = np.searchsorted(table.gt_image[order], np.arange(table.num_images + 1))

    wanted: dict[int, dict[int, int]] = defaultdict(dict)  # video -> frame -> image index
    for index, name in enumerate(table.images):
        parsed = video_matches.parse_frame_name(name)
        if parsed is not None:
            wanted[parsed[0]][parsed[1]] = index

    total = table.num_images
    frames_out: dict[str, dict] = {}
    boxes_out: dict[str, dict] = {}
    skipped: dict[str, str] = {}
    done = boxes_done = 0
    _progress(run, username, state="running", done=0, total=total)

    for video_id, frames in sorted(wanted.items()):
        video = Video.objects.filter(pk=video_id).first()
        if video is None or not video.exists():
            for frame in frames:
                skipped[video_matches.frame_name(video_id, frame)] = "clip no longer on disk"
            done += len(frames)
            continue
        capture = cv2.VideoCapture(str(video.path()))
        last = max(frames)
        position = -1
        try:
            while position < last:
                if not capture.grab():
                    break
                position += 1
                image_index = frames.get(position)
                if image_index is None:
                    continue
                ok, colour = capture.retrieve()
                done += 1
                name = table.images[image_index]
                if not ok or colour is None or colour.size == 0:
                    skipped[name] = "could not be decoded"
                    continue
                gray = cv2.cvtColor(colour, cv2.COLOR_BGR2GRAY)
                frames_out[name] = image_quality.frame_quality(gray, colour)

                rows = order[bounds[image_index]:bounds[image_index + 1]]
                if len(rows) and table.has_gt_boxes:
                    lab = cv2.cvtColor(colour, cv2.COLOR_BGR2LAB)
                    height, width = gray.shape[:2]
                    measured = []
                    for row_position in rows:
                        corners = table.gt_box[row_position]
                        if corners[0] < 0:
                            continue
                        values = image_quality.box_quality(
                            gray, lab, corners * np.array([width, height, width, height]))
                        reliable = bool(values.pop("reliable", False))
                        measured.append({
                            "row": int(table.gt_row[row_position]),
                            "box": [round(float(v), 5) for v in corners],
                            "reliable": reliable,
                            "values": values if reliable else {},
                        })
                        boxes_done += 1
                    boxes_out[name] = {"boxes": measured}
                if done % 500 == 0:
                    _progress(run, username, state="running", done=done, total=total)
        finally:
            capture.release()
        for frame, image_index in frames.items():
            if frame > position:
                skipped[table.images[image_index]] = "past the end of the clip"
                done += 1

    _finish(run, username, table, frames_out, boxes_out, skipped)
    _progress(run, username, state="ok", done=done, total=total,
              frames=len(frames_out), boxes=boxes_done, skipped=len(skipped))
    return {"frames": len(frames_out), "boxes": boxes_done, "skipped": len(skipped)}


def _finish(run, username, table, frames_out, boxes_out, skipped) -> None:
    from fleet.services import image_quality
    from training.services import local_quality

    out = video_matches.scoring_dir(run, username)
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    _write(out / FRAME_QUALITY_NAME, {
        "version": FRAME_QUALITY_VERSION, "generated_at": stamp,
        "quality_version": image_quality.VERSION, "images": frames_out,
        "skipped": skipped,
    })
    _write(out / LOCAL_QUALITY_NAME, {
        "version": local_quality.VERSION, "kind": "local_quality", "generated_at": stamp,
        "dataset": run.test_set_name_snapshot, "annotator": username,
        "quality_version": image_quality.VERSION, "parameters": image_quality.PARAMETERS,
        "source_match_table": str(table.path),
        "measures": [key for key, *_rest in local_quality.MEASURES],
        "images": boxes_out, "skipped": skipped,
    })


def mark_failed(run, username: str, error: str) -> None:
    _progress(run, username, state="error", error=error)
