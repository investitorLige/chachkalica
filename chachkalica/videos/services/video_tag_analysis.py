"""The video half of the Tag analytics page.

The page (``eval_pipelines.admin`` — ``tag_analytics_view`` and its data and
image endpoints) addresses an eval as ``?kind=&eval=``. A video eval scored
against one annotator's labels is ``?kind=video&eval=<run pk>:<username>``,
and this module is everything that kind needs that a dataset eval gets from
its dataset: the match table (built here, see :mod:`video_matches`), the
sidecars, and the frames behind a bin — cut out of the clip rather than read
from an image folder.

What a video eval cannot do on that page is said rather than broken: there is
no label folder for a VLM to verify or rewrite, and no person/pose pass
(that one runs on the trainer over a dataset's image folder). Brightness and
contrast are measured during the eval itself; frame quality and the
neighbourhood of each box come from :mod:`video_measures`, a CPU pass over the
scored frames.
"""

from __future__ import annotations

import logging
import os
import pickle
import threading
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

from training.services import tag_analytics, tag_images
from videos.services import video_labels, video_matches, video_measures

logger = logging.getLogger(__name__)

KIND = "video"

#: The built analysis, pickled beside the match table it was built from. A
#: long run scores millions of frames: reading the JSON and building the index
#: is a minute or more, which the in-process memo only saves within one
#: gunicorn worker until it restarts. The pickle carries its memo key and is
#: ignored when that no longer matches.
ANALYSIS_CACHE_NAME = "tag_analysis.pkl"
#: Bump when what :func:`_build` produces changes shape.
ANALYSIS_CACHE_VERSION = 1


class VideoTagTarget:
    """Stands in for an ``EvalRun`` on the Tag analytics page: one video eval
    scored against one annotator's tracked boxes."""

    test_group = None
    metrics = None
    class_map: dict = {}

    def __init__(self, run, username: str):
        self.run = run
        self.username = username
        self.pk = f"{run.pk}:{username}"
        self.dataset = SimpleNamespace(name=f"{run.test_set_name_snapshot or 'videos'} (video)")
        self.output_dir = str(video_matches.scoring_dir(run, username))

    def __str__(self) -> str:
        return f"{self.run} — {video_matches.annotator_label(self.username)}"

    def model_label(self) -> str:
        return self.run.model_label()


def is_video(eval_obj) -> bool:
    return isinstance(eval_obj, VideoTagTarget)


def resolve(token: str) -> VideoTagTarget | None:
    from videos.models import VideoEvalRun

    run_pk, _, username = (token or "").partition(":")
    if not username or "/" in username or username.startswith("."):
        return None
    run = VideoEvalRun.objects.filter(pk=run_pk or None).first() if run_pk.isdigit() else None
    return VideoTagTarget(run, username) if run is not None else None


def analytics_url(run, username: str) -> str:
    from django.urls import reverse
    from django.utils.http import urlencode

    return reverse("admin:eval_pipelines_combinedeval_tag_analytics") + "?" + urlencode(
        {"kind": KIND, "eval": f"{run.pk}:{username}"})


#: The built analysis of the last few video evals opened, keyed on every file
#: it is read from. The page asks for the same analysis once for the shell and
#: again for each chart it fills in; building the index is most of a second on
#: a 700-clip run, and nothing about it changes until one of those files does.
_MEMO: OrderedDict = OrderedDict()
_MEMO_SIZE = 4
_MEMO_LOCK = threading.Lock()

_MEMO_FILES = (video_matches.MATCH_TABLE_NAME, video_matches.TAGS_NAME,
               video_matches.MEASURES_NAME, video_measures.FRAME_QUALITY_NAME,
               video_measures.LOCAL_QUALITY_NAME, video_measures.PROGRESS_NAME)


def _memo_key(run, username: str, in_flight: bool) -> tuple:
    out = video_matches.scoring_dir(run, username)
    stamps = []
    for name in _MEMO_FILES:
        try:
            stat = (out / name).stat()
            stamps.append((stat.st_mtime_ns, stat.st_size))
        except OSError:
            stamps.append(None)
    return (run.pk, username, run.score_threshold, in_flight, tuple(stamps))


def load(target: VideoTagTarget):
    """``((table, index, sources), None)`` or ``(None, fatal)`` — the video
    counterpart of ``eval_pipelines.admin._load_tag_analysis``."""
    run, username = target.run, target.username
    try:
        built = video_matches.is_stale(run, username)
        artifact = video_matches.ensure(run, username)
    except ValueError as exc:
        return None, str(exc)
    except OSError as exc:
        return None, f"Could not build this video eval's match table: {exc}"
    key = _memo_key(run, username, video_measures.in_flight(run, username))
    with _MEMO_LOCK:
        hit = _MEMO.get(key)
        if hit is not None:
            _MEMO.move_to_end(key)
    if hit is None and not built:
        hit = _read_cache(run, username, key)
        if hit is not None:
            _remember(key, hit)
    if hit is not None and not built:
        table, index, sources = hit
        return (table, index, [dict(row) for row in sources]), None
    try:
        loaded = _build(run, username, artifact)
    except (OSError, ValueError) as exc:
        return None, f"Could not read this video eval's match table: {exc}"
    # Pickled before anything else can hold it: the page's readers hang
    # per-request state off the table and index they are handed.
    _write_cache(run, username, key, loaded)
    _remember(key, loaded)
    table, index, sources = loaded
    sources = [dict(row) for row in sources]
    if built:
        sources[0]["detail"] += "; rebuilt just now because predictions or labels changed"
    return (table, index, sources), None


def _remember(key, loaded) -> None:
    with _MEMO_LOCK:
        _MEMO[key] = loaded
        _MEMO.move_to_end(key)
        while len(_MEMO) > _MEMO_SIZE:
            _MEMO.popitem(last=False)


def _cache_path(run, username: str) -> Path:
    return video_matches.scoring_dir(run, username) / ANALYSIS_CACHE_NAME


def _read_cache(run, username: str, key: tuple):
    path = _cache_path(run, username)
    try:
        with path.open("rb") as handle:
            version, stored_key, loaded = pickle.load(handle)
    except FileNotFoundError:
        return None
    except Exception:  # a torn or foreign file is a cache miss, never an error page
        logger.warning("ignoring unreadable %s", path, exc_info=True)
        return None
    if version != ANALYSIS_CACHE_VERSION or stored_key != key:
        return None
    return loaded


def _write_cache(run, username: str, key: tuple, loaded) -> None:
    path = _cache_path(run, username)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with tmp.open("wb") as handle:
            pickle.dump((ANALYSIS_CACHE_VERSION, key, loaded), handle,
                        protocol=pickle.HIGHEST_PROTOCOL)
        tmp.replace(path)
    except Exception:
        logger.warning("could not write %s", path, exc_info=True)
        tmp.unlink(missing_ok=True)


def _frame_codes(document: dict | None, num_images: int) -> dict:
    """``{tag: (codes, values)}`` from the tag sidecar's clip ranges."""
    import numpy as np

    ranges: dict[str, list] = {}
    for start, stop, tags in (document or {}).get("frame_ranges") or []:
        for name, value in tags.items():
            ranges.setdefault(name, []).append((int(start), int(stop), str(value)))
    out = {}
    for name, spans in ranges.items():
        values = sorted({value for _start, _stop, value in spans})
        code = {value: i for i, value in enumerate(values)}
        codes = np.full(num_images, -1, dtype=np.int32)
        for start, stop, value in spans:
            codes[start:stop] = code[value]
        out[name] = (codes, values)
    return out


def _build(run, username: str, artifact: Path):
    table = tag_analytics.load_table(artifact)
    label_files = video_labels.clip_label_paths(username, [int(key) for key in run.results])
    labelled = len(label_files)
    negatives = sum(1 for entry in run.results.values() if entry.get("negative"))
    if username == video_matches.ALL_SOURCES:
        by_source: dict[str, int] = {}
        for source, _path in label_files.values():
            by_source[source] = by_source.get(source, 0) + 1
        unlabelled = sum(1 for key, entry in run.results.items()
                         if int(key) not in label_files and not entry.get("negative"))
        whose = ("every label source's tracked boxes ("
                 + ", ".join(f"{name}: {n} clip(s)" for name, n in sorted(by_source.items()))
                 + "); a clip whose labels share no class with the model, or that has no "
                 "labels at all, scores as a negative"
                 + (f" — {unlabelled} clip(s) have no labels and are not marked negative"
                    if unlabelled else ""))
    else:
        whose = f"{username}'s tracked boxes"
    sources = [
        {"key": "match_table", "label": "Match outcomes", "state": "ok",
         "path": str(artifact),
         "detail": (f"built from this run's stored predictions and {whose} — "
                    f"{table.num_images} scored frame(s), {table.num_gt} box(es), "
                    f"{labelled} labelled clip(s), {negatives} negative clip(s)")},
    ]
    measures = video_measures.merged_measures(run, username)
    measured = len((measures or {}).get("images") or {})
    quality = video_measures.load_frame_quality(run, username)
    local = video_measures.load_local_quality(run, username)
    running = video_measures.progress(run, username) or {}
    in_flight = video_measures.in_flight(run, username)
    pass_note = (f" — measuring now, {running.get('done', 0)} of {running.get('total') or '?'} "
                 "frame(s) done; reload when it finishes" if in_flight
                 else f" — the last pass failed: {running.get('error')}"
                 if running.get("state") == "error" else "")
    quality_frames = len((quality or {}).get("images") or {})
    sources.append({
        "key": "video_measures", "label": "Image measurements",
        "state": ("ok" if quality_frames >= table.num_images and measured >= table.num_images
                  else "partial" if measured else "missing"),
        "can_measure": not in_flight,
        "path": "",
        "detail": (f"brightness and contrast of {measured} of {table.num_images} frame(s), "
                   "measured on the frame the model saw during the eval; "
                   + (f"frame quality (dark/clipped share, entropy, edges, noise, "
                      f"blockiness, colour) of {quality_frames} frame(s)"
                      if quality else
                      "frame quality (dark/clipped share, entropy, noise, colour…) not "
                      "measured yet — 'Measure now' decodes the scored frames on the worker, "
                      "CPU only")
                   + pass_note),
    })
    local_boxes = sum(len((entry or {}).get("boxes") or [])
                      for entry in ((local or {}).get("images") or {}).values())
    sources.append({
        "key": "video_local_quality", "label": "Local quality (around each box)",
        "state": "ok" if local and local_boxes >= table.num_gt else (
            "partial" if local else "missing"),
        "can_measure": not in_flight,
        "path": "",
        "detail": ((f"{local_boxes} of {table.num_gt} box(es) measured on "
                    f"{local.get('generated_at', 'an unknown date')}" if local else
                    "the neighbourhood of each tracked box (sharpness, contrast, colour, "
                    "texture) has not been measured yet — the same CPU pass as the frame "
                    "quality")
                   + pass_note),
    })
    document = video_matches.load_sidecar(run, username, video_matches.TAGS_NAME)
    sources.append({
        "key": "video_tags", "label": "Clip and track", "state": "ok", "path": "",
        "detail": "every frame is tagged with its clip and every box with its track — "
                  "no annotator answered these",
    })
    sources.append({
        "key": "video_unavailable", "label": "Not available for video", "state": "missing",
        "path": "",
        "detail": "person, pose and hand measures (a GPU pass over a dataset's image "
                  "folder), annotator tag answers, and VLM label checks need a dataset's "
                  "image folder and label files",
    })

    index = tag_analytics.build_tag_index(
        table, document, declared_specs=(document or {}).get("tags") or [],
        measures=measures, box_measures=None, reasons={},
        class_alias=None, persons=None, image_sources={}, local_quality=local,
        frame_codes=_frame_codes(document, table.num_images))
    return table, index, sources


# ------------------------------------------------------------------ frames
def frame_path(target: VideoTagTarget, name: str) -> Path:
    """A JPEG of the frame behind ``name``, cut from its clip once and kept.

    Raises ``FileNotFoundError`` for a name this run did not score or a clip
    no longer on disk.
    """
    import cv2

    from videos.models import Video

    parsed = video_matches.parse_frame_name(name)
    if parsed is None or str(parsed[0]) not in target.run.results:
        raise FileNotFoundError(f"{name} is not a frame of this run")
    video_id, frame = parsed
    cache = video_matches.scoring_dir(target.run, target.username) / "frames"
    path = cache / video_matches.frame_name(video_id, frame)
    if path.is_file():
        return path
    video = Video.objects.filter(pk=video_id).first()
    if video is None or not video.exists():
        raise FileNotFoundError(f"the clip behind {name} is no longer on disk")
    capture = cv2.VideoCapture(str(video.path()))
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, image = capture.read()
    finally:
        capture.release()
    if not ok or image is None:
        raise FileNotFoundError(f"frame {frame} of {video.name} could not be decoded")
    cache.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.jpg")
    cv2.imwrite(str(tmp), image)
    tmp.replace(path)
    return path


def label_boxes(target: VideoTagTarget, table, name: str) -> list[list[float]]:
    """The frame's scored ground-truth boxes as normalized xyxy, in ``row``
    order — the same filter and order the match table was built with."""
    parsed = video_matches.parse_frame_name(name)
    if parsed is None:
        return []
    video_id, frame = parsed
    labels = video_labels.load_run_labels(target.run, target.username, video_id)
    if labels is None:
        return []
    names = set(table.classes.values())
    out = []
    for _track, label, cx, cy, w, h in video_labels.expand(labels, frames=[frame]).get(frame, []):
        if label in names:
            out.append([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
    return out


def image_response(target: VideoTagTarget, params) -> bytes:
    """The bytes the page's image endpoint serves for a video frame: a tile
    (``gt_row=`` / ``box=`` focus, outlined by ``state=``), the whole frame
    annotated (``full=1``), or a plain thumbnail. Raises ``FileNotFoundError``
    / ``ValueError`` for the caller to turn into a 404."""
    import numpy as np

    from training.services import tag_curves

    name = params.get("image", "")
    image = frame_path(target, name)
    # The page's own analysis, memoized and pickled -- not a fresh parse of a
    # match table that runs to hundreds of megabytes on a long run.
    loaded, problem = load(target)
    if loaded is None:
        raise FileNotFoundError(problem)
    table = loaded[0]
    raw_iou = params.get("iou")
    try:
        table = tag_analytics.at_iou(table, float(raw_iou) if raw_iou else None)
    except ValueError:
        pass
    labelled = label_boxes(target, table, name)

    focus = None
    if params.get("box"):
        focus = [float(v) for v in params["box"].split(",")]
        if len(focus) != 4:
            raise ValueError("box needs four numbers")
    elif params.get("gt_row") not in (None, ""):
        row = int(params["gt_row"])
        if not 0 <= row < len(labelled):
            raise FileNotFoundError("no such labelled box")
        focus = labelled[row]

    if params.get("full"):
        drawn = []
        if name in table.images:
            frame = table.images.index(name)
            cut = tag_analytics.resolve_score_cut(table, None)
            score, _iou = tag_analytics.gt_claims(table, table.primary_iou)
            for position in np.nonzero(table.gt_image == frame)[0]:
                row = int(table.gt_row[position])
                if row < len(labelled):
                    found = score[position] >= cut
                    drawn.append((labelled[row],
                                  tag_images.FOUND if found else tag_images.MISSED, False))
            verdicts = tag_curves._op_verdicts(table)
            rows = table.op_geom_row
            keep = (table.op_image[rows] == frame) & (table.op_score[rows] >= cut)
            for row, box in zip(rows[keep], table.op_geom_box[keep]):
                drawn.append((box.tolist(), tag_images.PREDICTED if verdicts[row]
                              else tag_images.FALSE_POSITIVE, True))
        return tag_images.annotated(image, drawn, focus)
    colors = {"found": tag_images.FOUND, "ok": tag_images.FOUND,
              "missed": tag_images.MISSED, "error": tag_images.MISSED}
    if focus is not None:
        return tag_images.crop(image, focus, colors.get(params.get("state", ""),
                                                         tag_images.PREDICTED))
    return _thumbnail(image)


def _thumbnail(path: Path) -> bytes:
    import cv2

    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(f"unreadable frame {path.name}")
    height, width = image.shape[:2]
    scale = tag_images.CROP_WIDTH / max(1, width)
    image = cv2.resize(image, (tag_images.CROP_WIDTH, max(1, round(height * scale))),
                       interpolation=cv2.INTER_AREA)
    ok, buffer = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        raise ValueError("could not encode the frame")
    return buffer.tobytes()

