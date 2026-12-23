"""Video and camera pages the console draws itself: the three video players,
"Mark incidents", the camera live view and the video-eval head to head.

Each endpoint is the JSON form of what the classic template rendered
server-side. The bytes keep coming from the classic endpoints (``stream/``,
``mjpeg/``), the head to head's numbers from ``compare/data/``, and saving
incidents goes through ``VideoAdmin.segments_view`` so its rules stay in one
place.
"""

from django.http import JsonResponse
from django.urls import path
from django.utils.http import urlencode
from django.views.decorators.http import require_GET

from console.api import _model_admin, api_view, classic_prefix
from console.serialize import jsonable


def _video_stream_url(prefix, video):
    """The clip's stream URL, versioned by the file it serves: when a playback
    copy replaces it, the URL changes and browsers drop what they cached."""
    from videos.services import playback  # noqa: PLC0415

    url = f"{prefix}videos/video/stream/?video={video.pk}"
    try:
        stat = playback.stream_path(video).stat()
    except (OSError, ValueError):
        return url
    return f"{url}&v={stat.st_size:x}-{stat.st_mtime_ns:x}"


def _negative_in(video) -> list[str]:
    """Names of the test sets this clip is negative in (negative is per set)."""
    return sorted(video.negative_in_sets.filter(videos=video).values_list("name", flat=True))


def _row(request, app_label, model_name, pk):
    """``(model_admin, obj)`` through the (section-scoped) ModelAdmin, or an error response."""
    _model, ma = _model_admin(request, app_label, model_name)
    if ma is None:
        return None, JsonResponse({"error": "unknown resource"}, status=404)
    obj = ma.get_queryset(request).filter(pk=pk).first() if str(pk).isdigit() else None
    if obj is None:
        return ma, JsonResponse({"error": f"unknown {model_name} {pk!r}"}, status=404)
    return ma, obj


# ── players ─────────────────────────────────────────────────────────────────


@require_GET
@api_view
def video_play(request, pk):
    """``VideoAdmin.play_view``: the clip, and every label set on disk as box overlays."""
    from videos.services import video_labels  # noqa: PLC0415

    _ma, video = _row(request, "videos", "video", pk)
    if isinstance(video, JsonResponse):
        return video
    prefix = classic_prefix(request)
    exists = video.exists()
    return JsonResponse(jsonable({
        "pk": video.pk,
        "name": video.name,
        "filename": video.filename,
        "negative": bool(negative_in := _negative_in(video)),
        "negative_in": negative_in,
        "source_url": video.source_url,
        "status": video.status,
        "status_display": video.get_status_display(),
        "last_error": video.last_error,
        "incidents_marked": video.incidents_marked,
        "exists": exists,
        "label_sources": video_labels.overlay_sources(video) if exists else [],
        "urls": {
            "stream": _video_stream_url(prefix, video),
            "classic": f"{prefix}videos/video/play/?video={video.pk}",
            "change": f"{prefix}videos/video/{video.pk}/change/",
        },
    }))


@require_GET
@api_view
def inference_play(request, pk):
    """``InferenceJobAdmin.play_view`` (and the marketing tab's): the annotated output."""
    from videos.models import InferenceJob  # noqa: PLC0415

    job = InferenceJob.objects.filter(pk=pk).first() if str(pk).isdigit() else None
    # Marketing renders live on their own tab, with their own URL names.
    model_name = "marketingvideo" if job is not None and job.render_style else "inferencejob"
    _ma, job = _row(request, "videos", model_name, pk)
    if isinstance(job, JsonResponse):
        return job
    prefix = classic_prefix(request)
    base = f"{prefix}videos/{model_name}/"
    return JsonResponse(jsonable({
        "pk": job.pk,
        "resource": f"videos.{model_name}",
        "marketing": bool(job.render_style),
        "video": {"pk": job.video_id, "name": job.video.name},
        "model_label": job.model_label(),
        "pipeline": job.pipeline,
        "score_threshold": job.score_threshold,
        "frames_processed": job.frames_processed,
        "frames_total": job.frames_total,
        "status": job.status,
        "status_display": job.get_status_display(),
        "last_error": job.last_error,
        "exists": job.output_exists(),
        "output_filename": job.output_filename,
        "urls": {
            "stream": f"{base}stream/?job={job.pk}",
            "classic": f"{base}play/?job={job.pk}",
        },
    }))


@require_GET
@api_view
def vlm_play(request, pk):
    """``VlmVideoAdmin.play_view``: the clip and its probe facts."""
    _ma, video = _row(request, "vlm", "vlmvideo", pk)
    if isinstance(video, JsonResponse):
        return video
    prefix = classic_prefix(request)
    return JsonResponse(jsonable({
        "pk": video.pk,
        "name": video.name,
        "filename": video.filename,
        "source_url": video.source_url,
        "status": video.status,
        "status_display": video.get_status_display(),
        "last_error": video.last_error,
        "duration_seconds": video.duration_seconds,
        "source_fps": video.source_fps,
        "width": video.width,
        "height": video.height,
        "exists": video.exists(),
        "runs": [
            {"pk": run.pk, "model": run.model_label_snapshot or "VLM", "fps": run.fps,
             "status": run.status, "alerts": run.alerts_count, "created_at": run.created_at,
             "url": f"{prefix}vlm/vlmvideo/run-live/?run={run.pk}"}
            for run in video.runs.all()[:20]
        ],
        "urls": {
            "stream": f"{prefix}vlm/vlmvideo/stream/?video={video.pk}",
            "classic": f"{prefix}vlm/vlmvideo/play/?video={video.pk}",
        },
    }))


# ── mark incidents ──────────────────────────────────────────────────────────


@api_view
def video_segments(request, pk):
    """GET: ``VideoAdmin.segments_view``'s page context. POST (JSON
    ``{"segments": [...], "complete": bool}``): that view itself, which
    validates and replaces the clip's whole segment set."""
    from videos.services import video_segments as segments_svc  # noqa: PLC0415

    ma, video = _row(request, "videos", "video", pk)
    if isinstance(video, JsonResponse):
        return video
    if request.method == "POST":
        return ma.segments_view(request, video.pk)
    if request.method != "GET":
        return JsonResponse({"error": "method not allowed"}, status=405)
    prefix = classic_prefix(request)
    return JsonResponse(jsonable({
        "pk": video.pk,
        "name": video.name,
        "negative": bool(negative_in := _negative_in(video)),
        "negative_in": negative_in,
        "exists": video.exists(),
        "incidents_marked": video.incidents_marked,
        "can_change": ma.has_change_permission(request, video),
        "segments": segments_svc.serialize(video),
        "classes": segments_svc.class_choices(video),
        "urls": {
            "stream": _video_stream_url(prefix, video),
            "classic": f"{prefix}videos/video/{video.pk}/segments/",
            "change": f"{prefix}videos/video/{video.pk}/change/",
        },
    }))


# ── box labeller ────────────────────────────────────────────────────────────


@api_view
def video_boxes(request, pk):
    """The console's own video box labeller (see ``videos.services.video_boxes``).

    GET: the clip, its frame geometry as OpenCV decodes it (the frame numbering
    every eval uses), the classes on offer and the signed-in user's tracks.
    POST (JSON ``{"tracks": [...], "done": bool}``): replaces that user's
    tracks for the clip — a draft, or with ``done`` the label document evals
    read as "labels by <username>".
    """
    import json  # noqa: PLC0415

    from videos.services import video_boxes as boxes_svc  # noqa: PLC0415
    from videos.services import video_labels  # noqa: PLC0415

    ma, video = _row(request, "videos", "video", pk)
    if isinstance(video, JsonResponse):
        return video
    username = request.user.get_username()
    if not video.exists():
        info = {"fps": 0.0, "frames": 0, "width": 0, "height": 0}
    else:
        try:
            info = video_labels.probe(video)
        except RuntimeError as exc:
            return JsonResponse({"error": str(exc)}, status=400)
    if request.method == "POST":
        if not ma.has_change_permission(request, video):
            return JsonResponse({"error": "You may not label this video."}, status=403)
        if not info["fps"] or not info["frames"]:
            return JsonResponse({"error": "The file reports no frame rate or frame count."}, status=400)
        try:
            body = json.loads(request.body or b"{}")
            tracks = boxes_svc.parse_tracks(body.get("tracks"), info["frames"])
        except (ValueError, TypeError) as exc:
            return JsonResponse({"error": str(exc)}, status=400)
        done = bool(body.get("done"))
        boxes_svc.save(username, video, tracks, fps=info["fps"],
                       frames_count=info["frames"], done=done)
        return JsonResponse({"tracks": tracks, "done": done,
                             "classes": boxes_svc.class_choices(video, tracks)})
    if request.method != "GET":
        return JsonResponse({"error": "method not allowed"}, status=405)
    document, done = boxes_svc.load(username, video)
    tracks = (document or {}).get("tracks") or []
    prefix = classic_prefix(request)
    return JsonResponse(jsonable({
        "pk": video.pk,
        "name": video.name,
        "negative": bool(negative_in := _negative_in(video)),
        "negative_in": negative_in,
        "exists": video.exists(),
        "can_change": ma.has_change_permission(request, video),
        "annotator": username,
        "fps": info["fps"],
        "frames": info["frames"],
        "width": info["width"],
        "height": info["height"],
        "tracks": tracks,
        "done": done,
        "saved_at": (document or {}).get("synced_at"),
        "classes": boxes_svc.class_choices(video, tracks),
        "urls": {
            "stream": _video_stream_url(prefix, video),
            "change": f"{prefix}videos/video/{video.pk}/change/",
        },
    }))


# ── camera live view ────────────────────────────────────────────────────────


@require_GET
@api_view
def camera_live(request, pk):
    """``CameraAdmin.live_view``; polled, so the detections and the
    inference status stay current rather than a page-load snapshot."""
    from cameras.services import frame_cache  # noqa: PLC0415

    _ma, camera = _row(request, "cameras", "camera", pk)
    if isinstance(camera, JsonResponse):
        return camera
    annotated = request.GET.get("annotated") == "1"
    prefix = classic_prefix(request)
    config = getattr(camera, "inference", None)
    inference = None
    if config is not None:
        inference = {
            "enabled": config.enabled,
            "model_label": config.model_label(),
            "pipeline": config.pipeline,
            "status": config.status,
            "status_display": config.get_status_display(),
            "last_error": config.last_error,
            "last_latency_ms": config.last_latency_ms,
            "last_inference_at": config.last_inference_at,
            "last_box_count": config.last_box_count,
            "target_fps": config.target_fps,
        }
    try:
        boxes = frame_cache.get_boxes(camera.pk) if annotated else []
    except Exception:  # noqa: BLE001 - Redis down: the stream says so on its own
        boxes = []
    mjpeg = f"{prefix}cameras/camera/mjpeg/?camera={camera.pk}"
    live = f"{prefix}cameras/camera/live/?camera={camera.pk}"
    return JsonResponse(jsonable({
        "pk": camera.pk,
        "name": camera.name,
        "status": camera.status,
        "status_display": camera.get_status_display(),
        "last_error": camera.last_error,
        "last_checked_at": camera.last_checked_at,
        "annotated": annotated,
        "inference": inference,
        "boxes": [
            {"class_name": b.get("class_name"), "confidence": b.get("confidence")}
            for b in boxes if isinstance(b, dict)
        ],
        "urls": {
            "mjpeg": mjpeg + ("&annotated=1" if annotated else ""),
            "classic": live + ("&annotated=1" if annotated else ""),
            "change": f"{prefix}cameras/camera/{camera.pk}/change/",
        },
    }))


# ── video eval head to head ─────────────────────────────────────────────────


def _run_card(run, prefix):
    return {
        "pk": run.pk,
        "title": str(run),
        "model_label": run.model_label(),
        "pipeline": run.pipeline,
        "frame_stride": run.frame_stride,
        "score_threshold": run.score_threshold,
        "prediction_floor": run.prediction_floor,
        "status": run.status,
        "status_display": run.get_status_display(),
        "test_set": run.test_set_name_snapshot,
        "analytics": f"{prefix}videos/videoevalrun/{run.pk}/analytics/",
    }


@require_GET
@api_view
def video_eval_compare(request):
    """``VideoEvalRunAdmin.compare_view``'s context for ``?a=&b=``, or for
    ``?ids=x,y`` ordered the way the "Compare two runs" action orders them
    (older run is A)."""
    from videos.services import video_analytics, video_compare  # noqa: PLC0415

    _model, ma = _model_admin(request, "videos", "videoevalrun")
    if ma is None:
        return JsonResponse({"error": "unknown resource"}, status=404)
    qs = ma.get_queryset(request)
    ids = [i for i in (request.GET.get("ids") or "").split(",") if i.strip()]
    if ids:
        if len(ids) != 2 or not all(i.strip().isdigit() for i in ids):
            return JsonResponse(
                {"error": f"Select exactly two video evals of the same clips ({len(ids)} selected)."},
                status=400)
        runs = sorted(qs.filter(pk__in=[int(i) for i in ids]), key=lambda r: (r.created_at, r.pk))
        if len(runs) != 2:
            return JsonResponse({"error": "unknown video eval"}, status=404)
        a, b = runs
    else:
        pair = []
        for param in ("a", "b"):
            raw = request.GET.get(param) or ""
            run = qs.filter(pk=raw).first() if raw.isdigit() else None
            if run is None:
                return JsonResponse({"error": f"unknown video eval {raw!r}"}, status=404)
            pair.append(run)
        a, b = pair
    problems, warnings = video_compare.comparability(a, b)
    prefix = classic_prefix(request)
    gt = [] if problems else [{"value": v, "label": l} for v, l in ma._shared_gt_choices(a, b)]
    return JsonResponse(jsonable({
        "a": _run_card(a, prefix),
        "b": _run_card(b, prefix),
        "problems": problems,
        "warnings": warnings,
        "gt_choices": gt,
        "common_clips": 0 if problems else len(video_compare.common_clips(a, b)),
        "clips": [] if problems else [c for c in video_analytics.clip_index(a)
                                      if c["video_id"] in video_compare.common_clips(a, b)],
        "default_variants": video_analytics.DEFAULT_VARIANTS,
        "urls": {
            "data": f"{prefix}videos/videoevalrun/compare/data/",
            "rules": f"{prefix}videos/videoevalrun/compare/rules/",
            "best": f"{prefix}videos/videoevalrun/compare/best/",
            "classic": f"{prefix}videos/videoevalrun/compare/?" + urlencode({"a": a.pk, "b": b.pk}),
        },
    }))


# ── video eval: watch the model's boxes on a clip ───────────────────────────


@require_GET
@api_view
def video_eval_watch(request, pk):
    """One clip of a video eval with every box the model stored for it, for the
    console's "Watch the model's boxes" player. ``?video=`` picks the clip (the
    run's first clip with predictions by default). Boxes come back as stored —
    down to the run's ``prediction_floor`` — so the page thresholds them live;
    ``x, y`` are the top-left corner as fractions of the frame. The clip's
    ground-truth label sets ride along so the two can be drawn together."""
    from videos.services import video_eval, video_labels  # noqa: PLC0415

    _ma, run = _row(request, "videos", "videoevalrun", pk)
    if isinstance(run, JsonResponse):
        return run
    prefix = classic_prefix(request)
    clips = []
    negatives = set(run.negative_videos.values_list("pk", flat=True))
    for video in run.videos.order_by("name", "pk"):
        clips.append({
            "pk": video.pk,
            "name": video.name,
            "negative": video.pk in negatives,
            "has_predictions": video_eval.predictions_path(run, video.pk).is_file(),
            "summary": (run.results or {}).get(str(video.pk)) or {},
        })
    raw = request.GET.get("video") or ""
    picked = next((c for c in clips if str(c["pk"]) == raw), None)
    if picked is None and raw:
        return JsonResponse({"error": f"clip {raw!r} is not in this video eval"}, status=404)
    if picked is None:
        picked = next((c for c in clips if c["has_predictions"]), clips[0] if clips else None)

    clip = None
    if picked is not None:
        video = run.videos.get(pk=picked["pk"])
        exists = video.exists()
        header, predictions, errors, classes = {}, {}, [], []
        if picked["has_predictions"]:
            header, frames = video_eval.read_predictions(
                video_eval.predictions_path(run, video.pk))
            for rec in frames:
                if "error" in rec:
                    errors.append(rec["f"])
                    continue
                boxes = []
                for cls, conf, cx, cy, w, h in rec.get("b") or []:
                    if cls not in classes:
                        classes.append(cls)
                    boxes.append([cls, conf, round(cx - w / 2, 5), round(cy - h / 2, 5), w, h])
                predictions[str(rec["f"])] = boxes
        clip = {
            **picked,
            "exists": exists,
            "fps": header.get("fps"),
            "frames": header.get("frame_count"),
            "stride": header.get("stride") or run.frame_stride,
            "classes": classes,
            "predictions": predictions,
            "error_frames": errors,
            "label_sources": video_labels.overlay_sources(video) if exists else [],
            "stream": _video_stream_url(prefix, video),
        }
    return JsonResponse(jsonable({
        **_run_card(run, prefix),
        "vlm": run.model_source == run.VLM,
        "clips": clips,
        "clip": clip,
        "urls": {"classic": f"{prefix}videos/videoevalrun/{run.pk}/change/"},
    }))


@require_GET
@api_view
def video_eval_watch_confidence(request, pk):
    """Per clip, how many scored frames had their top box in each confidence
    bin from ``CONF_HIST_LO`` up — so the watch page's clip list can say which
    clips fired (and how often) at any threshold its slider picks without
    reading every clip's predictions. Clips without predictions are left out.
    The first call on a big run reads every file; after that it's cached."""
    from videos.services import video_eval  # noqa: PLC0415

    _ma, run = _row(request, "videos", "videoevalrun", pk)
    if isinstance(run, JsonResponse):
        return run
    clips = {}
    for vid in run.videos.values_list("pk", flat=True):
        hist = video_eval.confidence_histogram(run, vid)
        if hist is not None:
            clips[str(vid)] = hist
    return JsonResponse({
        "lo": video_eval.CONF_HIST_LO,
        "step": video_eval.CONF_HIST_STEP,
        "clips": clips,
    })


urlpatterns = [
    path("media/video-evals/<str:pk>/watch/confidence", video_eval_watch_confidence),
    path("media/videos/<str:pk>/play", video_play),
    path("media/videos/<str:pk>/segments", video_segments),
    path("media/videos/<str:pk>/boxes", video_boxes),
    path("media/inference/<str:pk>/play", inference_play),
    path("media/vlm/<str:pk>/play", vlm_play),
    path("media/cameras/<str:pk>/live", camera_live),
    path("media/video-evals/compare", video_eval_compare),
    path("media/video-evals/<str:pk>/watch", video_eval_watch),
]
