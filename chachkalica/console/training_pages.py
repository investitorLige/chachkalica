"""Console shells for the training group's classic custom pages.

Each endpoint calls the classic admin view itself and reads the context its
TemplateResponse would have rendered, so every number keeps one
implementation in ``training/admin.py`` / ``fleet/admin.py``. The pages then
poll and fetch images from the classic JSON/image endpoints directly:

- live training report   -> ``TrainingRunAdmin.live_report_view``
  (polls ``report/metrics/``; hard images via ``hard-images/data|image/``)
- person-crop review      -> ``TrainingRunAdmin.crop_review_view`` (GET and the
  approve/reject POST; crops via ``crop-review/image/``)
- best-epoch statistics   -> ``RunResultAdmin.show_best_epoch_stats`` (an action
  that renders a page directly, so it has no classic URL of its own)
- dataset inference report -> ``DatasetInferenceRunAdmin.report_view`` (polls
  ``report-progress/``; Stop calls ``cancel_view``; images via ``report-image/``)
"""

from __future__ import annotations

import json

from django.http import Http404, JsonResponse, QueryDict
from django.template.response import TemplateResponse
from django.urls import path

from console.api import _drain_messages, _model_admin, api_view, classic_prefix
from console.serialize import jsonable


def _with_get(request, **params):
    """The request with ``params`` merged into its query string (classic views read GET)."""
    get = request.GET.copy()
    for key, value in params.items():
        if value is None:
            get.pop(key, None)
        else:
            get[key] = str(value)
    request.GET = get
    return request


def _context(response) -> dict | None:
    if isinstance(response, TemplateResponse):
        return response.context_data or {}
    return None


def _body(request) -> dict:
    try:
        body = json.loads(request.body or b"{}")
    except ValueError:
        return {}
    return body if isinstance(body, dict) else {}


def _scoped(request, app_label, model_name, pk):
    """(ModelAdmin, row) through the admin's own queryset, so sections scope it."""
    _model, ma = _model_admin(request, app_label, model_name)
    if ma is None:
        return None, None
    return ma, ma.get_queryset(request).filter(pk=pk).first()


def _training_run(request, pk):
    """(ModelAdmin, run, model_name): a run lives on Runs or on Fine-tuning runs, never both."""
    for model_name in ("trainingrun", "finetuningrun"):
        ma, run = _scoped(request, "training", model_name, pk)
        if run is not None:
            return ma, run, model_name
    return None, None, None


def _not_found(what):
    return JsonResponse({"error": f"unknown {what}"}, status=404)


# ── live training report ─────────────────────────────────────────────────────


@api_view
def training_report(request, pk):
    """``live_report_view``'s context as JSON: the run, its epochs, the hard-image caption."""
    if request.method != "GET":
        return JsonResponse({"error": "method not allowed"}, status=405)
    ma, run, model_name = _training_run(request, pk)
    if run is None:
        return _not_found("training run")
    ctx = _context(ma.live_report_view(_with_get(request, run=run.pk)))
    base = f"{classic_prefix(request)}training/{model_name}/"
    return JsonResponse(jsonable({
        "pk": run.pk,
        "label": str(run),
        "status": run.status,
        "status_display": run.get_status_display(),
        "experiment": run.experiment.name if run.experiment_id else None,
        "experiment_pk": run.experiment_id,
        "resource": f"training.{model_name}",
        "started_at": run.started_at,
        "finished_at": run.finished_at,
        "last_error": run.last_error or "",
        "report": ctx["report_json"],
        "hard_images": {
            "metric": ctx["metric"],
            "metric_description": ctx["metric_description"],
            "iou_threshold": ctx["iou_threshold"],
            "score_threshold": ctx["score_threshold"],
            "operating_nms_threshold": ctx["operating_nms_threshold"],
            "max_display_predictions": ctx["max_display_predictions"],
        },
        "urls": {
            "metrics": f"{base}report/metrics/",
            "hard_data": f"{base}hard-images/data/",
            "hard_image": f"{base}hard-images/image/",
            "classic": f"{base}report/?run={run.pk}",
            "classic_change": f"{base}{run.pk}/change/",
        },
    }))


# ── person-crop review ───────────────────────────────────────────────────────


def _crop_payload(request, ma, run, model_name):
    ctx = _context(ma.crop_review_view(_with_get(request, run=run.pk)))
    selected = ctx["selected"]
    base = f"{classic_prefix(request)}training/{model_name}/"
    return {
        "pk": run.pk,
        "label": str(run),
        "status": run.status,
        "status_display": run.get_status_display(),
        "awaiting_review": ctx["awaiting_review"],
        "cropping": run.status == run.CROPPING,
        "datasets": [
            {"key": d["key"], "role": d["role"], "name": d["name"], "active": d["active"]}
            for d in ctx["datasets"]
        ],
        "selected": (
            {"key": selected["key"], "role": selected["role"], "name": selected["name"],
             "summary": selected["summary"] or {}}
            if selected else None
        ),
        "filters": [{"key": f["key"], "label": f["label"], "active": f["active"]} for f in ctx["filters"]],
        "cards": [
            {
                "entry": c["entry"],
                "source_name": c["source_name"],
                "image_url": c["image_url"],
                "boxes": json.loads(c["boxes_json"]),
            }
            for c in ctx["cards"]
        ],
        "matched": ctx["matched"],
        "page": ctx["page"],
        "pages": ctx["pages"],
        "page_size": ma._CROP_REVIEW_PAGE_SIZE,
        "resource": f"training.{model_name}",
        "urls": {
            "classic": f"{base}crop-review/?run={run.pk}",
            "classic_change": f"{base}{run.pk}/change/",
        },
    }


@api_view
def crop_review(request, pk):
    """GET the crop review page (``?dataset=&filter=&page=``); POST ``{"decision"}`` approves or rejects.

    The POST goes through ``crop_review_view`` itself, which applies the same
    ``_apply_crop_decision`` as the approve/reject list actions.
    """
    ma, run, model_name = _training_run(request, pk)
    if run is None:
        return _not_found("training run")
    if request.method == "POST":
        if not ma.has_change_permission(request, run):
            return JsonResponse({"error": "forbidden"}, status=403)
        decision = _body(request).get("decision")
        if decision not in ("approve", "reject"):
            return JsonResponse({"error": f"unknown decision {decision!r}"}, status=400)
        post = QueryDict(mutable=True)
        post["decision"] = decision
        request.POST = post
        ma.crop_review_view(_with_get(request, run=run.pk))
        run.refresh_from_db()
        msgs = _drain_messages(request)
        request.method = "GET"
        return JsonResponse(jsonable({"ok": True, "messages": msgs, **_crop_payload(request, ma, run, model_name)}))
    if request.method != "GET":
        return JsonResponse({"error": "method not allowed"}, status=405)
    return JsonResponse(jsonable(_crop_payload(request, ma, run, model_name)))


# ── best-epoch statistics ────────────────────────────────────────────────────


@api_view
def best_epoch_stats(request, pk):
    """The "Show best-epoch statistics" action's page as JSON, for one run result."""
    if request.method != "GET":
        return JsonResponse({"error": "method not allowed"}, status=405)
    ma, rr = _scoped(request, "training", "runresult", pk)
    if rr is None:
        return _not_found("run result")
    queryset = ma.get_queryset(request).filter(pk=rr.pk)
    ctx = _context(ma.show_best_epoch_stats(request, queryset))
    prefix = classic_prefix(request)
    return JsonResponse(jsonable({
        "pk": rr.pk,
        "run_name": rr.run_name,
        "run_pk": rr.run_id,
        "model_arch": rr.model_arch,
        "train_dataset_name": rr.train_dataset_name,
        "checkpoint": rr.best_checkpoint or rr.last_checkpoint,
        "run_dir": rr.run_dir,
        "best_epoch": rr.best_epoch,
        "best_loss": rr.best_loss,
        "map50": ma.map50(rr),
        "map50_95": ma.map50_95(rr),
        "error": rr.error,
        "entry": ctx["entry"],
        "entry_yaml": ctx["entry_yaml"],
        "val": rr.val_metrics or None,
        "val_yaml": ctx["val_yaml"],
        "test": rr.test_metrics or None,
        "test_yaml": ctx["test_yaml"],
        "urls": {
            "classic": f"{prefix}training/runresult/{rr.pk}/change/",
            "classic_list": f"{prefix}training/runresult/",
        },
    }))


# ── dataset inference report ─────────────────────────────────────────────────


def _inference_payload(request, ma, run):
    ctx = _context(ma.report_view(_with_get(request, run=run.pk)))
    prefix = classic_prefix(request)
    base = f"{prefix}fleet/datasetinferencerun/"
    timings = ctx["timings"] or {}
    return {
        "pk": run.pk,
        "title": ctx["title"],
        "dataset": run.dataset_name_snapshot,
        "dataset_pk": run.dataset_id,
        "model_label": run.model_label(),
        "model_source": run.model_source,
        "model_source_display": run.get_model_source_display(),
        "pipeline": run.pipeline,
        "image_limit": run.image_limit,
        "warmup": run.warmup,
        "run": {
            "status": run.status,
            "status_display": run.get_status_display(),
            "images_processed": run.images_processed,
            "images_total": run.images_total,
            "errors_count": run.errors_count,
            "detections_total": run.detections_total,
            "last_error": run.last_error,
            "terminal": ctx["is_terminal"],
            "fps": run.fps,
            "p50_ms": run.p50_ms,
            "timing_source": timings.get("timing_source"),
        },
        "timings": timings,
        "stage_rows": ctx["stage_rows"],
        "geometry": [{"label": label, "value": value} for label, value in ctx["geometry"]],
        "rows": [
            {
                "pk": row.pk, "seq": row.seq, "image": row.image_filename,
                "detections": row.detections, "model_ms": row.model_ms,
                "request_ms": row.request_ms, "error": row.error,
            }
            for row in ctx["rows"]
        ],
        "shown": ctx["shown"],
        "total_rows": ctx["total_rows"],
        "row_limit": ctx["row_limit"],
        "thumb_width": ctx["thumb_width"],
        "only_detections": ctx["only_detections"],
        "live_append": ctx["live_append"],
        "last_seq": ctx["last_seq"],
        "urls": {
            "progress": f"{base}report-progress/",
            "image": f"{base}report-image/",
            "classic": f"{base}report/?run={run.pk}",
            "classic_list": base,
        },
    }


@api_view
def inference_report(request, pk):
    """``DatasetInferenceRunAdmin.report_view``'s context as JSON (``?only=detections`` filters)."""
    if request.method != "GET":
        return JsonResponse({"error": "method not allowed"}, status=405)
    ma, run = _scoped(request, "fleet", "datasetinferencerun", pk)
    if run is None:
        return _not_found("dataset inference run")
    return JsonResponse(jsonable(_inference_payload(request, ma, run)))


@api_view
def inference_cancel(request, pk):
    """POST: the report's Stop button, through ``cancel_view`` (stop after the current image)."""
    if request.method != "POST":
        return JsonResponse({"error": "method not allowed"}, status=405)
    ma, run = _scoped(request, "fleet", "datasetinferencerun", pk)
    if run is None:
        return _not_found("dataset inference run")
    # The classic view only needs staff (it is behind admin_view); same here.
    request.POST = QueryDict(mutable=True)
    try:
        ma.cancel_view(_with_get(request, run=run.pk))
    except Http404 as exc:
        return JsonResponse({"error": str(exc)}, status=404)
    run.refresh_from_db()
    msgs = _drain_messages(request)
    request.method = "GET"
    _with_get(request, only=None)
    return JsonResponse(jsonable({"ok": True, "messages": msgs, **_inference_payload(request, ma, run)}))


urlpatterns = [
    path("training/runs/<int:pk>/report", training_report),
    path("training/runs/<int:pk>/crops", crop_review),
    path("training/results/<int:pk>/best-epoch", best_epoch_stats),
    path("datasets/inference-runs/<int:pk>/report", inference_report),
    path("datasets/inference-runs/<int:pk>/cancel", inference_cancel),
]
