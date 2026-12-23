"""The overview: every long-running job across every app, in one feed.

Each job model stores its own status and progress on the row (see the apps'
``jobs.py``). This module knows, per model, which statuses count as live,
which counters make its progress, and which field holds its error, so the
console can show "what is running, what failed, what finished" without a
page per app.
"""

import datetime
import re

from django.apps import apps
from django.utils import timezone

from admin_sections.scoping import scope_queryset
from console.serialize import jsonable

# resource key, area, kind label, live statuses, (processed, total) or None, error field
JOB_SPECS = [
    ("training.trainingrun", "training", "Training", {"queued", "cropping", "awaiting_review", "running", "paused"}, None, "last_error"),
    ("training.evalrun", "evals", "Eval", {"queued", "running"}, None, "last_error"),
    ("eval_pipelines.pipelineevalrun", "evals", "Pipeline eval", {"queued", "running"}, None, "last_error"),
    ("training.exportrun", "training", "Export", {"queued", "running"}, None, "last_error"),
    ("fleet.datasetinferencerun", "datasets", "Dataset inference", {"queued", "running", "cancel_requested"}, ("images_processed", "images_total"), "last_error"),
    ("fleet.datasetmeasurerun", "datasets", "Measure", {"queued", "running"}, ("images_processed", "images_total"), "last_error"),
    ("fleet.groundingsamrun", "datasets", "Grounding SAM", {"queued", "running"}, ("images_processed", "images_total"), "error"),
    ("benchmarks.bundlebenchmark", "bundles", "Benchmark", {"queued", "running"}, None, "last_error"),
    ("videos.frameextractionjob", "video", "Frame extraction", {"queued", "running"}, None, "last_error"),
    ("videos.inferencejob", "video", "Video inference", {"queued", "running"}, ("frames_processed", "frames_total"), "last_error"),
    ("videos.videoevalrun", "video", "Video eval", {"queued", "running", "cancel_requested"}, ("frames_processed", "frames_total"), "last_error"),
    ("marketing_studio.render", "more", "Studio render", {"queued", "running"}, ("frames_processed", "frames_total"), "last_error"),
    ("vlm.vlmrun", "more", "VLM run", {"queued", "running", "cancel_requested"}, ("frames_processed", "frames_total"), "last_error"),
    ("vlm.vlmdatasetrun", "more", "VLM dataset run", {"queued", "running", "cancel_requested"}, ("images_processed", "images_total"), "last_error"),
    ("vlm.vlmcorrectionrun", "more", "VLM correction", {"queued", "running", "cancel_requested"}, ("frames_done", "frames_total"), "last_error"),
    ("genaug.augbuild", "more", "GenAug build", {"queued", "running", "cancel_requested"}, ("variants_attempted", "variants_planned"), "last_error"),
]

# Where the console shows a job's own page. Pipeline evals live under the
# combined-eval resource, whose pk is "pe-<id>" / "be-<id>".
ROUTE_KEY = {
    "training.evalrun": "eval_pipelines.baseeval",
    "eval_pipelines.pipelineevalrun": "eval_pipelines.combinedeval",
}

FAILED = {"error"}
DONE = {"ok", "cancelled"}


_ERROR_LINE = re.compile(r"(Error|Exception|Fatal|failed|Traceback)", re.I)


def error_summary(text):
    """The line of a job's error that names the problem, not the log around it.

    Error fields often hold a log tail ("[train] Predicted batch 256 ...") or a
    stack dump; the useful line is the last one that says Error/Exception/
    Fatal, falling back to the last non-empty line.
    """
    lines = [l.strip() for l in (text or "").splitlines() if l.strip()]
    if not lines:
        return ""
    for line in reversed(lines):
        if _ERROR_LINE.search(line):
            if len(line) <= 240:
                return line
            # Logs often run several records onto one line; keep the error's own sentence.
            m = re.search(r"[^\[\]]*?(\w*(Error|Exception|Fatal)[^\[]*)", line)
            return (m.group(1) if m else line).strip()[:240]
    return lines[-1][:240]


def _has(model, name):
    try:
        model._meta.get_field(name)
        return True
    except Exception:  # noqa: BLE001
        return False


def _item(obj, key, area, kind, progress, err_field):
    model = type(obj)
    done = total = None
    if progress:
        done = getattr(obj, progress[0], None)
        total = getattr(obj, progress[1], None)
    err = getattr(obj, err_field, "") if err_field and _has(model, err_field) else ""
    route_key = ROUTE_KEY.get(key, key)
    pk = obj.pk
    if key == "eval_pipelines.pipelineevalrun":
        pk = f"pe-{obj.pk}"
    return {
        "key": key,
        "route_key": route_key,
        "route_pk": jsonable(pk),
        "pk": jsonable(obj.pk),
        "area": area,
        "kind": kind,
        "label": str(obj),
        "status": getattr(obj, "status", None),
        "done": done,
        "total": total,
        "error": (err or "")[-2000:],
        "error_summary": error_summary(err),
        "created_at": jsonable(getattr(obj, "created_at", None)),
        "started_at": jsonable(getattr(obj, "started_at", None)),
        "finished_at": jsonable(getattr(obj, "finished_at", None)),
    }


def build(request):
    now = timezone.now()
    since = now - datetime.timedelta(days=7)
    live, failed, finished = [], [], []
    counts = {}
    for key, area, kind, live_statuses, progress, err_field in JOB_SPECS:
        try:
            model = apps.get_model(key)
        except LookupError:
            continue
        qs = scope_queryset(model._default_manager.all(), model, request)
        order = "-created_at" if _has(model, "created_at") else "-pk"
        for obj in qs.filter(status__in=live_statuses).order_by(order)[:40]:
            live.append(_item(obj, key, area, kind, progress, err_field))
        stamp = "finished_at" if _has(model, "finished_at") else ("created_at" if _has(model, "created_at") else None)
        recent = qs.filter(**{f"{stamp}__gte": since}) if stamp else qs.none()
        for obj in recent.filter(status__in=FAILED).order_by(f"-{stamp}")[:12]:
            failed.append(_item(obj, key, area, kind, progress, err_field))
        for obj in recent.filter(status__in=DONE).order_by(f"-{stamp}")[:12]:
            finished.append(_item(obj, key, area, kind, progress, err_field))
        counts[key] = {
            "kind": kind,
            "area": area,
            "live": qs.filter(status__in=live_statuses).count(),
            "failed_7d": recent.filter(status__in=FAILED).count(),
            "done_7d": recent.filter(status__in=DONE).count(),
        }

    def when(item):
        return item.get("finished_at") or item.get("started_at") or item.get("created_at") or ""

    timeline, daily = _history(request, now)

    failed.sort(key=when, reverse=True)
    finished.sort(key=when, reverse=True)
    live.sort(key=when, reverse=True)
    live.sort(key=lambda i: i["status"] != "running")  # stable: running first, newest first within
    return {
        "generated_at": now.isoformat(),
        "live": live,
        "failed": failed[:20],
        "finished": finished[:20],
        "counts": counts,
        "timeline": timeline,
        "daily": daily,
        "infra": _infra(request),
    }


DAILY_DAYS = 14
TIMELINE_DAYS = 7


def _history(request, now):
    """Every job that ended in the last week as a dot per kind lane, and done /
    failed counts per day over two weeks, for the overview's pictures."""
    since_week = now - datetime.timedelta(days=TIMELINE_DAYS)
    since_daily = (now - datetime.timedelta(days=DAILY_DAYS - 1)).date()
    timeline = []
    per_day = {}
    for key, area, kind, _live, _progress, _err in JOB_SPECS:
        try:
            model = apps.get_model(key)
        except LookupError:
            continue
        stamp = "finished_at" if _has(model, "finished_at") else ("created_at" if _has(model, "created_at") else None)
        if not stamp:
            continue
        qs = scope_queryset(model._default_manager.all(), model, request).filter(
            status__in=FAILED | DONE, **{f"{stamp}__date__gte": since_daily})
        for obj in qs.order_by(f"-{stamp}")[:400]:
            at = getattr(obj, stamp)
            day = timezone.localtime(at).date().isoformat()
            bucket = per_day.setdefault(day, {"done": 0, "failed": 0})
            bucket["failed" if obj.status in FAILED else "done"] += 1
            if at >= since_week:
                started = getattr(obj, "started_at", None)
                timeline.append({
                    "kind": kind, "area": area, "route_key": ROUTE_KEY.get(key, key),
                    "route_pk": jsonable(f"pe-{obj.pk}" if key == "eval_pipelines.pipelineevalrun" else obj.pk),
                    "label": str(obj), "status": obj.status, "at": at.isoformat(),
                    "seconds": (at - started).total_seconds() if started and at and at >= started else None,
                })
    daily = []
    for i in range(DAILY_DAYS):
        d = (since_daily + datetime.timedelta(days=i)).isoformat()
        daily.append({"day": d, **per_day.get(d, {"done": 0, "failed": 0})})
    return timeline, daily


def _infra(request):
    """The machines and people jobs depend on: annotators, cameras, build nodes."""
    out = []
    specs = [
        ("fleet.annotator", "fleet", "Annotators", "last_status", {"status": "active"}),
        ("cameras.camera", "cameras", "Cameras", "status", {}),
        ("training.buildnode", "bundles", "Build nodes", "last_status", {"status": "active"}),
    ]
    for key, area, label, field, active in specs:
        try:
            model = apps.get_model(key)
        except LookupError:
            continue
        qs = scope_queryset(model._default_manager.filter(**active), model, request)
        items = [{"pk": o.pk, "label": str(o), "status": getattr(o, field) or "unknown"} for o in qs.order_by("pk")[:40]]
        out.append({"key": key, "area": area, "label": label, "items": items})
    return out
