"""Box labels drawn on a clip in the console's own video labeller.

The labeller (console page ``/video-boxes/<pk>``) edits the same thing a Label
Studio video project produces: tracks of keyframes, one label document per
(annotator, clip) in exactly the format :mod:`videos.services.video_labels`
documents and its sync writes. So a clip labelled here is read by everything
that reads Label Studio labels — the player's overlays, video evals ("labels by
<username>"), the match table and Tag analytics — with nothing new downstream.

**Draft or done.** Any label document on disk makes its clip ground truth for
an eval that picks that annotator, and a half-labelled clip would charge every
object not yet boxed as a false alarm. So work in progress is saved as a
*draft* under ``<videos root>/label_drafts/<username>/`` — outside the labels
tree evals scan — and only a clip marked done is written to
``<videos root>/labels/<username>/<pk>.json``. Reopening a done clip and saving
it as a draft again takes its document back out of the labels tree (only one
this labeller wrote: a synced or imported document is never deleted here).

**Classes** offered: those of every test set the clip is in, then the lines of
``<videos root>/classes.txt``, then any label the clip's tracks already use.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone as dt_timezone
from pathlib import Path

from fleet.services.paths import videos_root
from videos.services import video_labels

SOURCE = "chachkalica video labeller"
MAX_TRACKS = 500
MAX_KEYFRAMES = 50_000
MAX_LABEL = 255


def drafts_dir(username: str) -> Path:
    return videos_root() / "label_drafts" / username


def draft_path(username: str, video_id: int) -> Path:
    return drafts_dir(username) / f"{video_id}.json"


def classes_file() -> Path:
    return videos_root() / "classes.txt"


def class_choices(video, tracks=()) -> list[str]:
    names: list[str] = []

    def add(name):
        name = (name or "").strip()
        if name and not name.startswith("#") and name not in names:
            names.append(name)

    for test_set in video.test_sets.all():
        for name in test_set.class_names():
            add(name)
    path = classes_file()
    if path.is_file():
        for line in path.read_text().splitlines():
            add(line)
    for track in tracks:
        add(track.get("label"))
    return names


def load(username: str, video) -> tuple[dict | None, bool]:
    """``(document, done)``: the draft when there is one, else the done
    document in the labels tree, else ``(None, False)``."""
    draft = draft_path(username, video.pk)
    if draft.is_file():
        return json.loads(draft.read_text()), False
    document = video_labels.load_labels(username, video.pk)
    return document, document is not None


def _number(value, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} is not a number.") from None
    if not math.isfinite(number):
        raise ValueError(f"{name} is not a finite number.")
    return number


def parse_tracks(items, frames_count: int) -> list[dict]:
    """Validate posted tracks into the label-document form; raises
    ``ValueError`` with a message for the page."""
    if not isinstance(items, list):
        raise ValueError("Expected a list of tracks.")
    if len(items) > MAX_TRACKS:
        raise ValueError(f"At most {MAX_TRACKS} tracks per clip.")
    tracks, seen = [], set()
    total = 0
    for n, item in enumerate(items, 1):
        if not isinstance(item, dict):
            raise ValueError(f"Track {n} is not an object.")
        label = str(item.get("label") or "").strip()
        if not label:
            raise ValueError(f"Track {n} has no class.")
        if len(label) > MAX_LABEL:
            raise ValueError(f"Track {n}'s class name is too long.")
        track_id = str(item.get("id") or f"t{n}")[:64]
        while track_id in seen:
            track_id += "_"
        seen.add(track_id)
        raw = item.get("keyframes")
        if not isinstance(raw, list):
            raise ValueError(f"Track {n} has no keyframe list.")
        by_frame: dict[int, list] = {}
        for point in raw:
            if not isinstance(point, list) or len(point) < 6:
                raise ValueError(f"Track {n} has a malformed keyframe.")
            frame = int(_number(point[0], f"Track {n}'s keyframe frame"))
            if frame < 0 or (frames_count and frame >= frames_count):
                raise ValueError(f"Track {n} has a keyframe outside the clip (frame {frame}).")
            x, y, w, h = (_number(v, f"Track {n}'s box") for v in point[2:6])
            x, y = min(max(x, 0.0), 1.0), min(max(y, 0.0), 1.0)
            w, h = min(max(w, 0.0), 1.0 - x), min(max(h, 0.0), 1.0 - y)
            enabled = bool(point[1])
            if enabled and (w <= 0 or h <= 0):
                raise ValueError(f"Track {n} has an empty box at frame {frame}.")
            by_frame[frame] = [frame, enabled, round(x, 6), round(y, 6),
                               round(w, 6), round(h, 6), 0.0]
        if not by_frame:
            continue
        total += len(by_frame)
        if total > MAX_KEYFRAMES:
            raise ValueError(f"At most {MAX_KEYFRAMES} keyframes per clip.")
        tags = item.get("tags")
        track = {"id": track_id, "label": label,
                 "keyframes": [by_frame[f] for f in sorted(by_frame)]}
        if isinstance(tags, dict) and tags:
            track["tags"] = {str(k)[:64]: str(v)[:255] for k, v in tags.items()}
        tracks.append(track)
    return tracks


def save(username: str, video, tracks: list[dict], *, fps: float, frames_count: int,
         done: bool) -> dict:
    """Write ``tracks`` as a draft or, ``done``, as the clip's label document;
    returns the document written."""
    classes = []
    for track in tracks:
        if track["label"] not in classes:
            classes.append(track["label"])
    document = {
        "version": video_labels.FORMAT_VERSION,
        "video_id": video.pk,
        "video_name": video.name,
        "annotator": username,
        "fps": fps,
        "frames_count": frames_count,
        "classes": classes,
        "synced_at": datetime.now(dt_timezone.utc).isoformat(timespec="seconds"),
        "source": SOURCE,
        "tracks": tracks,
    }
    text = json.dumps(document, separators=(",", ":"))
    draft = draft_path(username, video.pk)
    final = video_labels.labels_path(username, video.pk)
    if done:
        video_labels._write_atomic(final, text)
        draft.unlink(missing_ok=True)
    else:
        video_labels._write_atomic(draft, text)
        existing = video_labels.load_labels(username, video.pk)
        if existing is not None and existing.get("source") == SOURCE:
            final.unlink()
    return document
