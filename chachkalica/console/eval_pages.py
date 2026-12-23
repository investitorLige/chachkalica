"""Eval and model viewers the console draws itself.

- the model preview viewer (``TrainedModelAdmin.preview_view``)
- the hard / worst images viewer (a model's hardest val images, a training
  run's internal runs, an eval's worst images)
- "Analyze / compare" over several evals (``eval_analytics.html``)
- head to head over two evals (``compare-two/``)

Each endpoint is the JSON form of what the classic template rendered
server-side. The per-image data and the images keep coming from the classic
endpoints (``preview/data/``, ``hard-images/data/``, ``tag-analytics/image/``,
``tag-analytics/compare/``), and the compare pages call the classic action /
view itself and read its template context, so the rules (which evals are
skipped, which pairs are refused) live in one place.
"""

from django.contrib import admin
from django.http import Http404, JsonResponse
from django.template.response import TemplateResponse
from django.urls import path, reverse
from django.utils.http import urlencode
from django.views.decorators.http import require_GET

from console.api import _drain_messages, _model_admin, api_view, classic_prefix
from console.serialize import jsonable

# ── helpers ─────────────────────────────────────────────────────────────────


def _admin_for(request, app_label, model_name):
    """The front's ModelAdmin, else the main site's (custom views live there)."""
    model, ma = _model_admin(request, app_label, model_name)
    if ma is None and model is not None:
        ma = admin.site._registry.get(model)
    return ma


def _num(v):
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) else None


_IMAGE_FIELDS = ("difficulty", "precision", "recall", "f1", "missed", "false_positives",
                 "wrong_class", "loc_error", "localization_penalty", "total_errors",
                 "num_predictions", "num_ground_truth")


def _image_rows(images):
    """One summary row per hard image, for the strip and the grid (no boxes)."""
    rows = []
    for entry in images:
        entry = entry if isinstance(entry, dict) else {}
        row = {"name": entry.get("image_name", "")}
        for key in _IMAGE_FIELDS:
            row[key] = _num(entry.get(key))
        if row["num_ground_truth"] is None and isinstance(entry.get("ground_truth"), list):
            row["num_ground_truth"] = len(entry["ground_truth"])
        rows.append(row)
    return rows


def _payload_meta(payload):
    return {key: payload.get(key) for key in (
        "metric", "metric_description", "iou_threshold", "score_threshold",
        "operating_nms_threshold", "max_display_predictions")}


# ── model preview ───────────────────────────────────────────────────────────

#: The preview query keys the classic viewer forwards to ``preview/data/``.
PREVIEW_KEYS = (
    "model", "dataset", "pipeline", "detector_checkpoint", "detector_expand_ratio",
    "detector_min_box_size", "tile_size_px", "tile_width_pct", "tile_height_pct", "overlap",
    "merge_nms_iou", "chain", "score", "label_source", "annotator", "explicit_labels_path",
)


@require_GET
@api_view
def model_preview(request):
    """``TrainedModelAdmin.preview_view``'s shell: model, dataset, images, settings."""
    from eval_pipelines.models import PipelineEvalRun  # noqa: PLC0415
    from fleet.models import Annotator, Dataset  # noqa: PLC0415
    from fleet.services import lsapi  # noqa: PLC0415
    from fleet.services.paths import source_root  # noqa: PLC0415
    from training import admin as ta  # noqa: PLC0415

    ma = _admin_for(request, "training", "trainedmodel")
    if ma is None:
        return JsonResponse({"error": "unknown resource"}, status=404)
    raw_model, raw_dataset = request.GET.get("model", ""), request.GET.get("dataset", "")
    model = ma.get_queryset(request).filter(pk=raw_model).first() if raw_model.isdigit() else None
    dataset = Dataset.objects.filter(pk=raw_dataset).first() if raw_dataset.isdigit() else None
    if model is None or dataset is None:
        return JsonResponse({"error": "the preview needs ?model= and ?dataset="}, status=404)
    try:
        images = lsapi.list_dataset_images(source_root() / dataset.name)
    except (FileNotFoundError, NotADirectoryError):
        images = []
    label_dir = ta._preview_label_dir(request, dataset)
    pipeline = request.GET.get("pipeline") or ta.TrainedModelAdmin.RAW_PIPELINE[0]
    choices = dict([ta.TrainedModelAdmin.RAW_PIPELINE, *PipelineEvalRun.PIPELINE_CHOICES])
    settings = [{"key": k, "value": request.GET[k]} for k in PREVIEW_KEYS
                if k not in ("model", "dataset") and request.GET.get(k)]
    raw_annotator = request.GET.get("annotator", "")
    annotator = Annotator.objects.filter(pk=raw_annotator).first() if raw_annotator.isdigit() else None
    query = urlencode({k: request.GET[k] for k in PREVIEW_KEYS if request.GET.get(k)})
    prefix = classic_prefix(request)
    return JsonResponse(jsonable({
        "model": {"pk": model.pk, "name": model.name, "arch": getattr(model, "arch", "")},
        "dataset": {"pk": dataset.pk, "name": dataset.name},
        "pipeline": pipeline,
        "pipeline_label": str(choices.get(pipeline, pipeline)),
        "settings": settings,
        "label_source": request.GET.get("label_source") or "",
        "annotator": annotator.username if annotator else "",
        "has_labels": label_dir is not None,
        "label_dir": str(label_dir) if label_dir else "",
        "images": [p.name for p in images],
        "query": query,
        "urls": {
            "data": reverse("admin:training_trainedmodel_preview_data"),
            "image": reverse("admin:training_trainedmodel_preview_image"),
            "thumb": reverse("admin:fleet_dataset_overlap_image"),
            "classic": f"{prefix}training/trainedmodel/preview/?{query}",
        },
    }))


# ── hard / worst images ─────────────────────────────────────────────────────


@require_GET
@api_view
def hard_images(request):
    """The hard-images viewer's shell, for any of its three sources.

    ``?model=<pk>`` a trained model's hardest val images; ``?kind=&eval=`` an
    eval's worst images; ``?run=<pk>[&run_name=]`` one internal run of a
    training run (with the picker of the others). Per-image boxes and pixels
    come from that source's own classic ``hard-images/data/`` and ``image/``.
    """
    prefix = classic_prefix(request)
    run_choices = []
    dataset = None
    if request.GET.get("model"):
        ma = _admin_for(request, "training", "trainedmodel")
        model = ma.get_queryset(request).filter(pk=request.GET["model"]).first() if ma and request.GET["model"].isdigit() else None
        if model is None:
            return JsonResponse({"error": "unknown model"}, status=404)
        payload = ma._load_hard_images(model)
        if payload is None:
            return JsonResponse({"error": f"No hardest-val-images artifact for {model.name}: its training "
                                          "run predates this feature or had no val set with labels."}, status=404)
        source, subject, title = "model", model.name, f"Hardest val images · {model.name}"
        query = {"model": model.pk}
        urls = {"data": reverse("admin:training_trainedmodel_hard_images_data"),
                "image": reverse("admin:training_trainedmodel_hard_images_image"),
                "classic": f"{prefix}training/trainedmodel/hard-images/?{urlencode(query)}"}
    elif request.GET.get("run"):
        ma = _admin_for(request, "training", "trainingrun")
        run = ma.get_queryset(request).filter(pk=request.GET["run"]).first() if ma and request.GET["run"].isdigit() else None
        if run is None:
            return JsonResponse({"error": "unknown training run"}, status=404)
        artifacts = ma._hard_image_artifacts(run)
        artifact = ma._selected_hard_image_artifact(run, request.GET.get("run_name") or None)
        if artifact is None:
            return JsonResponse({"error": "No hardest-val-images artifact for this training run yet."}, status=404)
        payload = artifact["payload"]
        source, subject, title = "run", f"run #{run.pk} · {artifact['run_name']}", f"Hardest val images · run #{run.pk}"
        query = {"run": run.pk, "run_name": artifact["run_name"]}
        run_choices = [{"run_name": a["run_name"], "count": a["count"]} for a in artifacts]
        name = ma._url_name
        urls = {"data": reverse(f"admin:{name('hard_images_data')}"),
                "image": reverse(f"admin:{name('hard_images_image')}"),
                "classic": f"{prefix}training/trainingrun/report/?run={run.pk}"}
    else:
        from eval_pipelines import admin as ep  # noqa: PLC0415

        try:
            eval_obj = ep._resolve_eval_for_hard_images(request)
        except (Http404, ValueError) as exc:
            return JsonResponse({"error": str(exc) or "unknown eval"}, status=404)
        payload = ep._load_hard_images_for(eval_obj)
        if payload is None:
            return JsonResponse({"error": "No worst-images artifact for this eval."}, status=404)
        kind = "pipeline" if request.GET.get("kind") == "pipeline" else "base"
        source, subject, title = "eval", str(eval_obj), f"Worst images · {eval_obj}"
        query = {"kind": kind, "eval": eval_obj.pk}
        dataset = eval_obj.dataset
        urls = {"data": reverse("admin:eval_pipelines_combinedeval_hard_images_data"),
                "image": reverse("admin:eval_pipelines_combinedeval_hard_images_image"),
                "classic": f"{prefix}eval_pipelines/combinedeval/hard-images/?{urlencode(query)}",
                "tag_analytics": f"/tag-analytics?{urlencode(query)}"}
    images = payload.get("images", []) if isinstance(payload, dict) else []
    if dataset is not None:
        # Downscaled tiles, by name, when the images are known to be the dataset's.
        urls["thumb"] = reverse("admin:fleet_dataset_overlap_image")
    return JsonResponse(jsonable({
        "source": source,
        "title": title,
        "subject": subject,
        "query": urlencode(query),
        "run_choices": run_choices,
        "run_name": query.get("run_name"),
        "dataset": {"pk": dataset.pk, "name": dataset.name} if dataset is not None else None,
        **_payload_meta(payload if isinstance(payload, dict) else {}),
        "images": _image_rows(images),
        "urls": urls,
    }))


# ── analyze / compare ───────────────────────────────────────────────────────


def _column_json(column):
    out = {k: v for k, v in column.items() if k not in ("metrics", "output_dir")}
    for key in ("hard_images_url", "tag_analytics_url"):
        out[key] = out.get(key) or None
    query = urlencode({"kind": column["kind"], "eval": column["orig_id"]})
    out["console_hard_images"] = f"/hard-images?{query}" if column.get("hard_images_url") else None
    out["console_tag_analytics"] = f"/tag-analytics?{query}" if column.get("tag_analytics_url") else None
    return out


def _compare_json(ctx):
    return {
        "columns": [_column_json(c) for c in ctx.get("columns", [])],
        "overall_rows": ctx.get("overall_rows", []),
        "class_rows": ctx.get("class_rows", []),
        "confusion_matrices": ctx.get("confusion_matrices", []),
        "eval_tokens": ctx.get("eval_tokens", ""),
        "tag_compare_url": ctx.get("tag_compare_url", ""),
    }


@require_GET
@api_view
def eval_compare(request):
    """"Analyze / compare metrics of selected eval(s)" as JSON.

    ``?resource=eval_pipelines.baseeval&ids=1,2`` runs that list's own
    ``analyze_selected`` action on the selection; ``?evals=base:1,pipeline:7``
    (the compare page's own tokens) runs the same body on those evals. Either
    way the skip rules and their warnings are the classic action's.
    """
    from eval_pipelines import admin as ep  # noqa: PLC0415

    resource = request.GET.get("resource") or ""
    ids = [i.strip() for i in (request.GET.get("ids") or "").split(",") if i.strip()][:50]
    if resource and ids:
        app_label, _, model_name = resource.partition(".")
        if app_label != "eval_pipelines":
            return JsonResponse({"error": "not an eval list"}, status=400)
        ma = _admin_for(request, app_label, model_name)
        actions = (ma.get_actions(request) or {}) if ma else {}
        if "analyze_selected" not in actions:
            return JsonResponse({"error": "this list cannot compare evals"}, status=400)
        queryset = ma.get_queryset(request).filter(pk__in=ids)
        response = actions["analyze_selected"][0](ma, request, queryset)
        classic = f"{classic_prefix(request)}{app_label}/{model_name}/"
    else:
        evals = []
        for token in (request.GET.get("evals") or "").split(","):
            kind, _, pk = token.strip().partition(":")
            if pk.isdigit():
                obj = ep._eval_by_kind(kind, pk)
                if obj is not None:
                    evals.append(obj)
        if not evals:
            return JsonResponse({"error": "pick at least one eval"}, status=400)
        ma = _admin_for(request, "eval_pipelines", "combinedeval")
        response = ep._analyze(ma, request, evals, "Eval metrics comparison")
        classic = f"{classic_prefix(request)}eval_pipelines/combinedeval/"
    messages_ = _drain_messages(request)
    if not isinstance(response, TemplateResponse):
        return JsonResponse({"error": "; ".join(m["text"] for m in messages_) or "No evaluated metrics to analyze.",
                             "messages": messages_}, status=400)
    ctx = response.context_data or {}
    return JsonResponse(jsonable({
        "title": ctx.get("title", "Eval metrics comparison"),
        "messages": messages_,
        "classic": classic,
        **_compare_json(ctx),
    }))


@require_GET
@api_view
def head_to_head(request):
    """``CombinedEvalAdmin.compare_two_view`` as JSON: ``?a=base:12&b=pipeline:7[&limit=]``."""
    ma = _admin_for(request, "eval_pipelines", "combinedeval")
    if ma is None:
        return JsonResponse({"error": "unknown resource"}, status=404)
    try:
        response = ma.compare_two_view(request)
    except Http404 as exc:
        return JsonResponse({"error": str(exc) or "unknown eval"}, status=404)
    ctx = response.context_data or {}
    query = urlencode({"a": request.GET.get("a", ""), "b": request.GET.get("b", "")})
    classic = f"{classic_prefix(request)}eval_pipelines/combinedeval/compare-two/?{query}"
    if "h2h" not in ctx:
        return JsonResponse(jsonable({
            "refused": True,
            "problems": ctx.get("problems", []),
            "eval_a": str(ctx.get("eval_a", "")),
            "eval_b": str(ctx.get("eval_b", "")),
            "classic": classic,
        }))
    h2h = dict(ctx["h2h"])
    for side in ("a", "b"):
        h2h[side] = _column_json(h2h[side])
    h2h.pop("more_url", None)
    h2h.pop("swap_url", None)
    return JsonResponse(jsonable({
        "refused": False,
        "title": ctx.get("title", "Head to head"),
        "h2h": h2h,
        "classic": classic,
        **_compare_json(ctx),
    }))


urlpatterns = [
    path("models/preview", model_preview),
    path("hard-images", hard_images),
    path("evals/compare", eval_compare),
    path("evals/head-to-head", head_to_head),
]
