"""Dense box labels for video, made in Label Studio and synced back.

A test set is labelled in each annotator's own Label Studio container like a
dataset is: one project per (test set, annotator), here with one task per clip
and a ``VideoRectangle`` tracking interface. The annotator boxes an object on a
few keyframes and Label Studio fills the frames between.

**How the clip reaches Label Studio.** The annotator containers mount only
``source/`` and ``target/``, so a task does not point at local storage — it
points at a signed streaming URL on this server (:func:`stream_url`), which the
annotator's *browser* fetches directly, Range requests and all. The token is
the capability: no login, nothing but that one file, no expiry (a task lives
as long as its project). The base URL is whatever host the operator's browser
used when setting the project up, so the annotators must reach this server at
the same address.

**What sync stores.** Per clip, ``<videos root>/labels/<username>/<video pk>.json``:

    {"version": 1, "video_id", "video_name", "annotator", "fps",
     "frames_count", "classes", "synced_at",
     "tracks": [{"id", "label", "keyframes": [[f, enabled, x, y, w, h, rot], …]}]}

``f`` is the 0-based frame index — the one OpenCV and the video evals use
(Label Studio counts from 1); ``x, y, w, h`` are the box's top-left corner and
size as fractions of the frame (Label Studio stores percent), before rotation;
``rot`` is Label Studio's rotation in degrees about that corner. The keyframes are what the annotator
actually set, kept rather than expanded: they are the source of truth, a few
hundred bytes per track rather than a box per frame, and :func:`box_at` /
:func:`expand` derive every frame from them.

**Interpolation, as Label Studio draws it** (``VideoRectangleRegion.getShape``,
``VideoRegion.isInLifespan`` and ``utils/props.interpolateProp`` in its
editor): before the first keyframe there is nothing; a frame takes its
visibility from the last keyframe at or before it — shown if that keyframe is
enabled, and also on the very frame of a disabling keyframe, hidden after it;
between two keyframes every property moves linearly (rotation along the
shorter turn); after the last keyframe its values hold to the end of the clip.
A rotated box is scored by its axis-aligned bounds. The frame numbering depends on the task's ``fps`` matching the file's
real rate — it is the rate the video eval decodes at, passed to Label Studio in
the task (``frameRate="$fps"``).
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone as dt_timezone
from pathlib import Path
from xml.sax.saxutils import escape

from django.core import signing
from django.urls import reverse

from fleet.reconcile.txt_format import latest_annotation
from fleet.services import lsapi
from fleet.services.paths import annotator_base_url, videos_root

FORMAT_VERSION = 1
_STREAM_SALT = "videos.ls-stream"

# Control names in the label config; sync reads results by them.
VIDEO_TAG = "video"
BOX_CONTROL = "box"
LABELS_CONTROL = "labels"


# --------------------------------------------------------------- streaming
def stream_token(video) -> str:
    return signing.dumps({"v": video.pk}, salt=_STREAM_SALT)


def video_id_from_token(token: str) -> int | None:
    try:
        return int(signing.loads(token, salt=_STREAM_SALT)["v"])
    except (signing.BadSignature, KeyError, TypeError, ValueError):
        return None


def stream_url(video, base_url: str) -> str:
    """Absolute, login-free URL of ``video`` for a Label Studio task. The file
    name rides along for readability only; the token decides what is served."""
    path = reverse("video-ls-stream", args=[stream_token(video), video.filename or "video.mp4"])
    return base_url.rstrip("/") + path


# ------------------------------------------------------------ label config
def label_config(classes: list[str]) -> str:
    labels = "\n".join(f'    <Label value="{escape(name)}"/>' for name in classes)
    return f"""
<View>
  <Header value="$name"/>
  <Labels name="{LABELS_CONTROL}" toName="{VIDEO_TAG}" allowEmpty="true">
{labels}
  </Labels>
  <Video name="{VIDEO_TAG}" value="$video" frameRate="$fps"/>
  <VideoRectangle name="{BOX_CONTROL}" toName="{VIDEO_TAG}"/>
</View>
"""


def probe(video) -> dict:
    """``{"fps", "frames", "width", "height"}`` as OpenCV decodes the file —
    the same numbers a video eval scores against."""
    import cv2

    capture = cv2.VideoCapture(str(video.path()))
    try:
        if not capture.isOpened():
            raise RuntimeError(f"Could not open video: {video.path()}")
        return {
            "fps": float(capture.get(cv2.CAP_PROP_FPS) or 0.0),
            "frames": int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0),
            "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        }
    finally:
        capture.release()


def make_task(video, base_url: str) -> dict:
    info = probe(video)
    if not info["fps"]:
        raise RuntimeError(f"{video.name}: the file reports no frame rate.")
    return {"data": {
        "video": stream_url(video, base_url),
        "video_id": video.pk,
        "name": video.name,
        "fps": info["fps"],
        "frames": info["frames"],
    }}


# ------------------------------------------------------------------ setup
def setup_project(project, base_url: str) -> dict:
    """Create ``project``'s Label Studio project if it has none, and import a
    task for every clip of the set not already in it.

    Re-running after clips were added to the set imports just those; a class
    list edited since is pushed as a new label config (Label Studio refuses one
    that drops a label already in use, and that refusal is the error).
    """
    test_set = project.test_set
    classes = test_set.class_names()
    if not classes:
        raise RuntimeError(f"{test_set.name}: list the classes to label first.")
    videos = list(test_set.videos.order_by("pk"))
    if not videos:
        raise RuntimeError(f"{test_set.name} has no videos.")
    missing = [v.name for v in videos if not v.exists()]
    if missing:
        raise RuntimeError(f"Video file(s) missing on disk: {', '.join(missing)}")

    annotator = project.annotator
    ls_url = annotator_base_url(annotator)
    token = annotator.token
    config = label_config(classes)

    created = False
    if project.ls_project_id is None:
        existing = lsapi.find_projects_by_title(ls_url=ls_url, api_token=token,
                                                title=project.title)
        if existing:
            project.ls_project_id = existing[0]["id"]
        else:
            project.ls_project_id = lsapi.create_project(
                ls_url=ls_url, api_token=token, title=project.title, label_config=config)
            created = True
    if not created:
        lsapi.update_project_label_config(
            ls_url=ls_url, api_token=token, project_id=project.ls_project_id,
            label_config=config)

    have = {
        (task.get("data") or {}).get("video_id")
        for task in lsapi.list_project_tasks(
            ls_url=ls_url, api_token=token, project_id=project.ls_project_id)
    }
    tasks = [make_task(v, base_url) for v in videos if v.pk not in have]
    if tasks:
        lsapi.import_tasks(ls_url=ls_url, api_token=token,
                           project_id=project.ls_project_id, tasks=tasks)
    project.stream_base_url = base_url
    project.save(update_fields=["ls_project_id", "title", "stream_base_url"])
    return {"project_id": project.ls_project_id, "created": created,
            "imported": len(tasks), "already": len(have)}


# ----------------------------------------------------------------- parsing
def _aabb(x, y, w, h, rotation) -> tuple[float, float, float, float]:
    """Axis-aligned bounds of a box rotated by ``rotation`` degrees about its
    top-left corner (Label Studio's pivot). Identity at 0°."""
    if not rotation:
        return x, y, w, h
    a = math.radians(rotation)
    cos, sin = math.cos(a), math.sin(a)
    xs = [x, x + w * cos, x - h * sin, x + w * cos - h * sin]
    ys = [y, y + w * sin, y + h * cos, y + w * sin + h * cos]
    return min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)


def tracks_from_result(result: list[dict]) -> tuple[list[dict], int]:
    """``(tracks, unlabelled)`` from one annotation's result list.

    A ``videorectangle`` item carries its sequence and, with a ``Labels``
    control on the video, its label in ``value.labels``. Label Studio may also
    emit the label as a separate ``labels`` item sharing the region id; both
    are read. A track nobody gave a label is counted and dropped — there is no
    class to score it as.
    """
    labels_by_id: dict[str, str] = {}
    for item in result:
        if item.get("type") == "labels":
            names = (item.get("value") or {}).get("labels") or []
            if names and item.get("id"):
                labels_by_id[item["id"]] = names[0]

    tracks = []
    unlabelled = 0
    for item in result:
        if item.get("type") != "videorectangle":
            continue
        value = item.get("value") or {}
        names = value.get("labels") or []
        label = names[0] if names else labels_by_id.get(item.get("id"))
        if not label:
            unlabelled += 1
            continue
        keyframes = []
        for point in sorted(value.get("sequence") or [], key=lambda p: p.get("frame", 0)):
            keyframes.append([
                int(point.get("frame", 1)) - 1, bool(point.get("enabled", True)),
                round(float(point.get("x", 0)) / 100, 6),
                round(float(point.get("y", 0)) / 100, 6),
                round(float(point.get("width", 0)) / 100, 6),
                round(float(point.get("height", 0)) / 100, 6),
                round(float(point.get("rotation", 0) or 0), 4),
            ])
        if keyframes:
            tracks.append({"id": item.get("id", ""), "label": label,
                           "keyframes": keyframes})
    return tracks, unlabelled


# ------------------------------------------------------------- expansion
def _normalize_angle(angle: float) -> float:
    """Into [-180, 180) — Label Studio's ``normalizeAngle``."""
    return (angle + 180.0) % 360.0 - 180.0


def box_at(track: dict, frame: int, frames_count: int | None = None):
    """The track's box at ``frame`` as ``(cx, cy, w, h)`` fractions, or ``None``
    where Label Studio shows nothing. See the module docstring for the rules."""
    keyframes = track["keyframes"]
    if not keyframes or frame < keyframes[0][0]:
        return None
    if frames_count and frame >= frames_count:
        return None
    lo, hi = 0, len(keyframes) - 1
    while lo < hi:  # last keyframe at or before ``frame``
        mid = (lo + hi + 1) // 2
        if keyframes[mid][0] <= frame:
            lo = mid
        else:
            hi = mid - 1
    prev = keyframes[lo]
    exact = prev[0] == frame
    if not prev[1] and not exact:
        return None
    rot_prev = prev[6] if len(prev) > 6 else 0.0
    if exact or lo + 1 == len(keyframes):
        x, y, w, h = prev[2:6]
        rotation = rot_prev
    else:
        nxt = keyframes[lo + 1]
        r = (frame - prev[0]) / (nxt[0] - prev[0])
        x, y, w, h = (prev[i] + (nxt[i] - prev[i]) * r for i in range(2, 6))
        rot_next = nxt[6] if len(nxt) > 6 else 0.0
        rotation = _normalize_angle(
            rot_prev + _normalize_angle(rot_next - rot_prev) * r)
    x, y, w, h = _aabb(x, y, w, h, rotation)
    return (x + w / 2, y + h / 2, w, h)


def expand(document: dict, frames=None) -> dict[int, list]:
    """``{frame: [[track id, label, cx, cy, w, h], …]}`` for every frame with a
    visible box (or just ``frames``, when given)."""
    count = document.get("frames_count") or None
    out: dict[int, list] = {}
    for track in document["tracks"]:
        keyframes = track["keyframes"]
        if not keyframes:
            continue
        if frames is None:
            last = count - 1 if count else keyframes[-1][0]
            span = range(keyframes[0][0], last + 1)
        else:
            span = frames
        for f in span:
            box = box_at(track, f, count)
            if box is not None:
                out.setdefault(f, []).append([track["id"], track["label"], *box])
    return out


# ------------------------------------------------------------------- files
#: Pseudo-annotator for "every label source at once": each clip is scored
#: against whichever source labelled it (see :func:`clip_label_paths`). Not a
#: directory under ``labels/`` -- the leading underscore keeps it from ever
#: colliding with a Label Studio username or an import's name.
ALL_SOURCES = "_all"


def labels_root() -> Path:
    """``<videos_root>/labels``. Resolve it once per pass: ``videos_root`` reads
    the settings row on every call."""
    return videos_root() / "labels"


def labels_dir(username: str) -> Path:
    return labels_root() / username


def labels_path(username: str, video_id: int) -> Path:
    return labels_dir(username) / f"{video_id}.json"


def load_labels(username: str, video_id: int) -> dict | None:
    path = labels_path(username, video_id)
    if not path.is_file():
        return None
    return json.loads(path.read_text())


def overlay_sources(video) -> list[dict]:
    """Every set of labels on disk for ``video``, expanded for the player's
    box overlay: ``[{"name", "fps", "frames", "classes", "boxes": {frame:
    [[label, x, y, w, h, tags], …]}}]`` with ``x, y`` the top-left corner as
    fractions of the frame and ``tags`` the track's tags joined into text."""
    root = labels_dir("x").parent
    if not root.is_dir():
        return []
    out = []
    for directory in sorted(d for d in root.iterdir() if d.is_dir()):
        document = load_labels(directory.name, video.pk)
        if document is None:
            continue
        tags = {t["id"]: " · ".join(str(v) for v in (t.get("tags") or {}).values())
                for t in document["tracks"]}
        boxes = {}
        for frame, items in expand(document).items():
            boxes[frame] = [[label, round(cx - w / 2, 5), round(cy - h / 2, 5),
                             round(w, 5), round(h, 5), tags.get(track_id, "")]
                            for track_id, label, cx, cy, w, h in items]
        out.append({"name": directory.name, "fps": document.get("fps"),
                    "frames": document.get("frames_count"),
                    "classes": sorted({t["label"] for t in document["tracks"]}),
                    "boxes": boxes})
    return out


def map_label(label: str, class_map: dict | None) -> str | None:
    """``label`` as an eval scores it: renamed by the run's class map, ``None``
    when the map drops it, unchanged when the map does not mention it — the
    same reading ``friendy_chachkalica.metrics.apply_class_map`` gives an image
    eval's map."""
    if not class_map or label not in class_map:
        return label
    return class_map[label] or None


def mapped_classes(classes: list[str], class_map: dict | None) -> list[str]:
    """A class list through ``class_map``, first-seen order, drops removed."""
    out = []
    for name in classes:
        mapped = map_label(name, class_map)
        if mapped and mapped not in out:
            out.append(mapped)
    return out


def apply_class_map(document: dict, class_map: dict | None) -> dict:
    """A copy of a label document with every track relabelled through
    ``class_map``; tracks of a dropped class are removed."""
    if not class_map:
        return document
    tracks = []
    for track in document["tracks"]:
        label = map_label(track["label"], class_map)
        if label:
            tracks.append({**track, "label": label})
    return {**document, "tracks": tracks,
            "classes": mapped_classes(document.get("classes") or [], class_map)}


def label_sources(root: Path | None = None) -> list[str]:
    """Every label source on disk (an annotator or an import), sorted."""
    root = root or labels_root()
    if not root.is_dir():
        return []
    return sorted(d.name for d in root.iterdir() if d.is_dir())


def clip_label_paths(username: str, video_ids, root: Path | None = None) -> dict[int, tuple[str, Path]]:
    """``{video id: (source, label file)}`` for the clips among ``video_ids``
    that ``username`` labelled. Under :data:`ALL_SOURCES` each clip takes the
    first source (alphabetically) with a file for it -- one source per clip,
    so a clip two sources both labelled is not scored against both sets of
    boxes at once."""
    root = root or labels_root()
    names = label_sources(root) if username == ALL_SOURCES else [username]
    out: dict[int, tuple[str, Path]] = {}
    for video_id in video_ids:
        for name in names:
            path = root / name / f"{int(video_id)}.json"
            if path.is_file():
                out[int(video_id)] = (name, path)
                break
    return out


def load_run_labels(run, username: str, video_id: int, path: Path | None = None) -> dict | None:
    """``username``'s labels for one of ``run``'s clips, in the run's class
    space (:attr:`VideoEvalRun.class_map`). Every scorer reads labels through
    this, so the alerts page, the match table and its frame tiles agree.
    ``username`` may be :data:`ALL_SOURCES`; ``path``, when the caller already
    resolved the file, skips the lookup."""
    if path is None:
        found = clip_label_paths(username, [video_id]).get(int(video_id))
        path = found[1] if found else None
    if path is None or not path.is_file():
        return None
    labels = json.loads(path.read_text())
    return apply_class_map(labels, getattr(run, "class_map", None))


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    tmp.replace(path)


# -------------------------------------------------------------------- sync
def sync_project(project) -> dict:
    """Rewrite every clip's label file from the project's Label Studio state.

    A clip whose latest annotation was deleted or skipped loses its file, so
    the directory is always a snapshot of what Label Studio holds — the same
    rule the image sync keeps for its ``.txt`` files.
    """
    from videos.models import Video

    if project.ls_project_id is None:
        raise RuntimeError(f"{project} has no Label Studio project yet — set it up first.")
    annotator = project.annotator
    tasks = lsapi.fetch_project_annotations(
        ls_url=annotator_base_url(annotator), api_token=annotator.token,
        project_id=project.ls_project_id)
    classes = project.test_set.class_names()
    names = {v.pk: v.name for v in Video.objects.filter(
        pk__in=[(t.get("data") or {}).get("video_id") for t in tasks])}
    synced_at = datetime.now(dt_timezone.utc).isoformat(timespec="seconds")

    summary = {}
    for task in tasks:
        data = task.get("data") or {}
        video_id = data.get("video_id")
        if video_id is None:
            continue
        path = labels_path(annotator.username, video_id)
        annotation = latest_annotation(task)
        if annotation is None:
            path.unlink(missing_ok=True)
            summary[str(video_id)] = {"name": data.get("name", ""), "status": "not labelled"}
            continue

        tracks, unlabelled = tracks_from_result(annotation.get("result") or [])
        frames_count = int(data.get("frames") or 0)
        for item in annotation.get("result") or []:
            # Label Studio's own count, measured in the annotator's browser; the
            # file's count is the fallback, for an annotation with no boxes.
            if item.get("type") == "videorectangle":
                frames_count = int((item.get("value") or {}).get("framesCount")
                                   or frames_count)
                break
        unknown = sorted({t["label"] for t in tracks} - set(classes))
        document = {
            "version": FORMAT_VERSION,
            "video_id": video_id,
            "video_name": names.get(video_id, data.get("name", "")),
            "annotator": annotator.username,
            "fps": data.get("fps"),
            "frames_count": frames_count,
            "classes": classes,
            "synced_at": synced_at,
            "tracks": tracks,
        }
        _write_atomic(path, json.dumps(document, separators=(",", ":")))
        summary[str(video_id)] = {
            "name": document["video_name"],
            "status": "labelled",
            "tracks": len(tracks),
            "keyframes": sum(len(t["keyframes"]) for t in tracks),
            "labelled_frames": len(expand(document)),
            "unlabelled_tracks": unlabelled,
            "unknown_classes": unknown,
        }
    return summary
