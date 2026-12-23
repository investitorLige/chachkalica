"""Report pages the console draws itself: bundle benchmarks, VLM runs, GenAug builds.

Each endpoint is a thin JSON shell over the classic page's own view. The view
is called as the classic page would be, and its ``TemplateResponse`` context
(never rendered) is what gets serialized, so which rows a report shows, the
grading tables and the build summary stay defined once, in the admin. The live
and per-item endpoints (progress polls, images, the correction review's data /
save / apply) stay on the classic admins and the console calls them directly.

Mutations (stop a run, re-grade, stop a build) set ``request.POST`` and call
the classic handler, then hand back its messages and the refreshed shell.
"""

import json

from django.http import JsonResponse, QueryDict
from django.template.response import TemplateResponse
from django.urls import path

from console.api import _drain_messages, _model_admin, api_view, classic_prefix
from console.serialize import jsonable


def _admin(request, app_label, model_name):
    _model, ma = _model_admin(request, app_label, model_name)
    return ma


def _set_get(request, **params):
    query = request.GET.copy()
    for key, value in params.items():
        query[key] = str(value)
    request.GET = query


def _set_post(request, data: dict):
    post = QueryDict(mutable=True)
    for key, value in data.items():
        post[key] = str(value)
    request.POST = post


def _context(response):
    """The classic view's template context, or None when it redirected away."""
    if isinstance(response, TemplateResponse):
        return response.context_data
    return None


def _body(request):
    try:
        return json.loads(request.body or b"{}")
    except ValueError:
        return None


def _not_found(request, what):
    return JsonResponse({"error": f"unknown {what}", "messages": _drain_messages(request)}, status=404)


def _method_not_allowed():
    return JsonResponse({"error": "method not allowed"}, status=405)


# ── bundle benchmarks ────────────────────────────────────────────────────────


@api_view
def benchmark_report(request, pk):
    """One benchmark run's report (``BundleBenchmarkAdmin.report_view``)."""
    if request.method != "GET":
        return _method_not_allowed()
    ma = _admin(request, "benchmarks", "bundlebenchmark")
    if ma is None:
        return JsonResponse({"error": "unknown resource"}, status=404)
    _set_get(request, run=pk)
    ctx = _context(ma.report_view(request))
    if ctx is None:
        return _not_found(request, "benchmark")
    b = ctx["benchmark"]
    base = f"{classic_prefix(request)}benchmarks/bundlebenchmark/"
    return JsonResponse(jsonable({
        "pk": b.pk,
        "title": ctx["title"],
        "bundle_name": b.bundle_name,
        "bundle_path": b.bundle_path,
        "fmt": b.fmt,
        "status": b.status,
        "last_error": b.last_error,
        "contended": b.contended,
        "batch_sizes": b.batch_sizes,
        "concurrency": b.concurrency,
        "created_at": b.created_at,
        "started_at": b.started_at,
        "finished_at": b.finished_at,
        "result": ctx["report_json"] or None,
        # The download stays a classic file response.
        "nsys_url": f"{base}nsys/?run={b.pk}" if ctx["nsys_url"] else "",
        "classic": f"{base}report/?run={b.pk}",
    }))


@api_view
def benchmark_compare(request):
    """Two or more runs side by side (``BundleBenchmarkAdmin.compare_view``)."""
    if request.method != "GET":
        return _method_not_allowed()
    ma = _admin(request, "benchmarks", "bundlebenchmark")
    if ma is None:
        return JsonResponse({"error": "unknown resource"}, status=404)
    ctx = _context(ma.compare_view(request))
    if ctx is None:
        msgs = _drain_messages(request)
        return JsonResponse({
            "error": msgs[0]["text"] if msgs else "Select at least two finished benchmarks.",
            "messages": msgs,
        }, status=400)
    base = f"{classic_prefix(request)}benchmarks/bundlebenchmark/"
    return JsonResponse(jsonable({
        "title": ctx["title"],
        **ctx["compare_json"],
        "classic": f"{base}compare/?{request.GET.urlencode()}",
    }))


# ── VLM dataset run report ───────────────────────────────────────────────────


def _result_row(row):
    """One answer, in the shape the classic progress poll uses."""
    return {
        "pk": row.pk,
        "seq": row.seq,
        "image": row.image_filename,
        "text": row.text,
        "error": row.error,
        "latency_ms": row.latency_ms,
        "has_label": row.has_label,
        "gt": row.gt_classes,
        "predicted": row.predicted_classes,
        "matched": row.matched,
        "scores": row.scores or {},
    }


def _vlm_run_payload(request, ma, pk):
    _set_get(request, run=pk)
    ctx = _context(ma.report_view(request))
    run = ctx["run"]
    base = f"{classic_prefix(request)}vlm/vlmdatasetrun/"
    return {
        "pk": run.pk,
        "title": ctx["title"],
        "dataset": run.dataset_name_snapshot,
        "dataset_pk": run.dataset_id,
        "model_label": run.model_label_snapshot,
        "image_limit": run.image_limit,
        "grade": run.grade,
        "negation_aware": run.negation_aware,
        "scored": run.scored,
        "score_threshold": run.score_threshold,
        "unlabeled_as_negative": run.unlabeled_as_negative,
        "classes": run.classes_snapshot or [],
        "prompt": run.prompt_snapshot,
        "status": run.status,
        "status_display": run.get_status_display(),
        "last_error": run.last_error,
        "images_processed": run.images_processed,
        "images_total": run.images_total,
        "errors_count": run.errors_count,
        "created_at": run.created_at,
        "is_terminal": ctx["is_terminal"],
        "metrics": ctx["metrics"],
        "confusion": ctx["confusion"],
        "alias_rows": ctx["alias_rows"],
        "rows": [_result_row(row) for row in ctx["rows"]],
        "shown": ctx["shown"],
        "total_rows": ctx["total_rows"],
        "row_limit": ctx["row_limit"],
        "only_mismatches": ctx["only_mismatches"],
        "live_append": ctx["live_append"],
        "last_seq": ctx["last_seq"],
        "urls": {
            "progress": f"{base}report-progress/?run={run.pk}",
            "image": f"{base}report-image/",
            "classic": f"{base}report/?run={run.pk}",
        },
    }


@api_view
def vlm_run(request, pk):
    """A VLM dataset run's report (GET), and its Stop / Re-grade forms (POST).

    GET takes the classic ``only=mismatches``. POST ``{"action": "cancel"}`` or
    ``{"action": "regrade", "aliases": {class: "a, b"}, "negation_aware": bool}``
    runs the classic handler, so the re-grading rules live in one place.
    """
    from vlm.models import VlmDatasetRun  # noqa: PLC0415

    ma = _admin(request, "vlm", "vlmdatasetrun")
    if ma is None:
        return JsonResponse({"error": "unknown resource"}, status=404)
    if not ma.get_queryset(request).filter(pk=pk).exists():
        return _not_found(request, "dataset run")
    if request.method == "POST":
        body = _body(request)
        if body is None:
            return JsonResponse({"error": "bad json"}, status=400)
        action = body.get("action")
        if action == "cancel":
            _set_post(request, {"run": pk})
            ma.cancel_view(request)
        elif action == "regrade":
            run = VlmDatasetRun.objects.get(pk=pk)
            aliases = body.get("aliases") or {}
            data = {"run": pk}
            for name in run.classes_snapshot or []:
                raw = aliases.get(name, "")
                data[f"alias__{name}"] = ", ".join(raw) if isinstance(raw, list) else raw
            if body.get("negation_aware"):
                data["negation_aware"] = "on"
            if body.get("unlabeled_as_negative"):
                data["unlabeled_as_negative"] = "on"
            if body.get("score_threshold") is not None:
                data["score_threshold"] = str(body["score_threshold"])
            _set_post(request, data)
            ma.regrade_view(request)
        else:
            return JsonResponse({"error": f"unknown action {action!r}"}, status=400)
        messages = _drain_messages(request)
        request.method = "GET"
        request.GET = QueryDict(mutable=True)
        return JsonResponse(jsonable({"ok": True, "messages": messages, **_vlm_run_payload(request, ma, pk)}))
    if request.method != "GET":
        return _method_not_allowed()
    return JsonResponse(jsonable(_vlm_run_payload(request, ma, pk)))


# ── VLM label-correction review ─────────────────────────────────────────────


def _review_payload(request, ma, pk):
    _set_get(request, run=pk)
    ctx = _context(ma.review_view(request))
    run = ctx["run"]
    base = f"{classic_prefix(request)}vlm/vlmcorrectionrun/"
    config = ctx["page_config"]
    return {
        "pk": run.pk,
        "title": ctx["title"],
        "dataset": run.dataset_name_snapshot,
        "dataset_pk": run.dataset_id,
        "annotator": run.annotator_snapshot,
        "label_source": run.label_source,
        "model_label": run.model_label_snapshot,
        "propose_new_boxes": run.propose_new_boxes,
        "output_annotator": run.output_annotator.username if run.output_annotator else None,
        "output_annotator_pk": run.output_annotator_id,
        "output_dir": run.output_dir,
        "status": run.status,
        "status_display": run.get_status_display(),
        "is_terminal": run.is_terminal(),
        "classes": config["classes"] or [],
        "tag_specs": config["tagSpecs"] or [],
        "page_size": config["pageSize"],
        "urls": {
            "data": f"{base}review-data/",
            "image": f"{base}review-image/",
            "apply": f"{base}review-apply/",
            "save": f"{base}review-save/",
            "classic": f"{base}review/?run={run.pk}",
        },
    }


@api_view
def vlm_review(request, pk):
    """A label-correction run's review page shell (GET); POST ``{"action": "cancel"}`` stops it.

    Frames, picks and applying go straight to the classic ``review-data/``,
    ``review-save/`` and ``review-apply/`` JSON endpoints.
    """
    ma = _admin(request, "vlm", "vlmcorrectionrun")
    if ma is None:
        return JsonResponse({"error": "unknown resource"}, status=404)
    if not ma.get_queryset(request).filter(pk=pk).exists():
        return _not_found(request, "correction run")
    if request.method == "POST":
        body = _body(request)
        if body is None:
            return JsonResponse({"error": "bad json"}, status=400)
        if body.get("action") != "cancel":
            return JsonResponse({"error": f"unknown action {body.get('action')!r}"}, status=400)
        _set_post(request, {"run": pk})
        ma.cancel_view(request)
        messages = _drain_messages(request)
        request.method = "GET"
        request.GET = QueryDict(mutable=True)
        return JsonResponse(jsonable({"ok": True, "messages": messages, **_review_payload(request, ma, pk)}))
    if request.method != "GET":
        return _method_not_allowed()
    return JsonResponse(jsonable(_review_payload(request, ma, pk)))


# ── GenAug build report ─────────────────────────────────────────────────────


def _build_payload(request, ma, pk):
    _set_get(request, build=pk)
    ctx = _context(ma.report_view(request))
    build = ctx["build"]
    prefix = classic_prefix(request)
    base = f"{prefix}genaug/augbuild/report/"
    return {
        "pk": build.pk,
        "title": ctx["title"],
        "output_name": build.output_name,
        "source_dataset": build.source_dataset.name,
        "source_dataset_pk": build.source_dataset_id,
        "output_dataset_pk": build.output_dataset_id,
        "prompt_count": len(build.prompts_snapshot or []),
        "fraction": build.fraction,
        "variants_per_image": build.variants_per_image,
        "editor": build.editor,
        "transformer": build.transformer,
        "lightning": build.lightning,
        "keep_labels": build.keep_labels,
        "created_at": build.created_at,
        "counters": ctx["counters"],
        "summary": ctx["summary"],
        "records": ctx["records"],
        "urls": {
            "progress": f"{base}progress/?build={build.pk}",
            "image": f"{base}image/?build={build.pk}",
            # The studio stays a classic page.
            "studio": (f"{prefix}genaug/augsession/studio/?session={build.session_id}"
                       if build.session_id else None),
            "classic": f"{base}?build={build.pk}",
        },
    }


@api_view
def genaug_build(request, pk):
    """A GenAug dataset build's report (GET); POST ``{"action": "cancel"}`` stops it."""
    ma = _admin(request, "genaug", "augbuild")
    if ma is None:
        return JsonResponse({"error": "unknown resource"}, status=404)
    if not ma.get_queryset(request).filter(pk=pk).exists():
        return _not_found(request, "build")
    if request.method == "POST":
        body = _body(request)
        if body is None:
            return JsonResponse({"error": "bad json"}, status=400)
        if body.get("action") != "cancel":
            return JsonResponse({"error": f"unknown action {body.get('action')!r}"}, status=400)
        _set_post(request, {"build": pk})
        ma.cancel_view(request)
        messages = _drain_messages(request)
        request.method = "GET"
        request.GET = QueryDict(mutable=True)
        return JsonResponse(jsonable({"ok": True, "messages": messages, **_build_payload(request, ma, pk)}))
    if request.method != "GET":
        return _method_not_allowed()
    return JsonResponse(jsonable(_build_payload(request, ma, pk)))


urlpatterns = [
    path("benchmarks/<int:pk>/report", benchmark_report),
    path("benchmarks/compare", benchmark_compare),
    path("vlm/runs/<int:pk>", vlm_run),
    path("vlm/reviews/<int:pk>", vlm_review),
    path("genaug/builds/<int:pk>", genaug_build),
]
