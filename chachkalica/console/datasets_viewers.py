"""Dataset viewers the console draws itself: duplicate review, overlap resolve,
the consensus report and label backups.

Each endpoint calls the classic ``DatasetAdmin`` action or view and reads its
template context (``TemplateResponse.context_data``) instead of re-deriving it,
so the hashing, grouping, caps and every rule (kept-as-is datasets are never
pruned, every group keeps a survivor, ...) stay in ``fleet/admin.py``. The
images themselves still come from the classic ``dataset-overlaps/image/``
endpoint. Mutations post the same fields the classic forms post and return the
messages the classic handler raised.
"""

import json

from django.contrib.admin.helpers import ACTION_CHECKBOX_NAME
from django.http import JsonResponse, QueryDict
from django.template.response import TemplateResponse
from django.urls import path, reverse

from console.api import _drain_messages, _model_admin, api_view, classic_prefix
from fleet.models import Dataset

#: The resolve grid's matches table lists this many rows per dataset pair, like
#: the classic page's ``slice:":200"``.
_MATCH_ROWS = 200


def _dataset_admin(request):
    _model, ma = _model_admin(request, "fleet", "dataset")
    return ma


def _ids(raw) -> list[str]:
    if isinstance(raw, str):
        raw = raw.split(",")
    return [str(i).strip() for i in (raw or ()) if str(i).strip().isdigit()]


def _body(request) -> dict | None:
    try:
        body = json.loads(request.body or b"{}")
    except ValueError:
        return None
    return body if isinstance(body, dict) else None


def _post(request, fields: dict | None = None, ids=()) -> None:
    post = QueryDict(mutable=True)
    for key, value in (fields or {}).items():
        if isinstance(value, (list, tuple)):
            post.setlist(key, [str(v) for v in value])
        else:
            post[key] = str(value)
    if ids:
        post.setlist(ACTION_CHECKBOX_NAME, list(ids))
    request.POST = post


def _scoped(request, ma, ids: list[str], origin: str):
    """The datasets an action runs on, with the classic duplicates page's scoping.

    Opened from a dataset's duplicates page (``origin``), the action runs on
    the unscoped rows like ``duplicates_view`` does: the check compares against
    every dataset, so a peer may be one this section doesn't list. The origin
    itself must be visible here. Otherwise only rows this admin lists count.
    """
    if origin and origin.isdigit() and ma.get_queryset(request).filter(pk=origin).exists():
        return Dataset.objects.filter(pk__in=ids)
    return ma.get_queryset(request).filter(pk__in=ids)


def _ds(d: Dataset) -> dict:
    return {"pk": d.pk, "name": d.name, "keep": bool(d.dup_keep), "local": d.storage_type == Dataset.LOCAL}


def _common_urls(request) -> dict:
    return {
        "image": reverse("admin:fleet_dataset_overlap_image"),
        "changelist": f"{classic_prefix(request)}fleet/dataset/",
    }


# ── review & prune duplicates (check_duplicate_images) ──────────────────────


def _duplicates_json(request, ctx: dict) -> dict:
    reports = []
    for r in ctx["reports"]:
        reports.append({
            "dataset": _ds(r["dataset"]),
            "image_count": r["image_count"],
            "duplicate_extra": r["duplicate_extra"],
            "group_count": len(r["groups"]),
            "has_pairs": bool(r["pairs"]),
            "pair_data": r["pair_data"],
        })
    return {
        "reports": reports,
        "min_similarity": ctx["min_similarity"],
        "default_similarity": ctx["default_similarity"],
        "thumb_width": ctx["thumb_width"],
        "urls": _common_urls(request),
    }


@api_view
def duplicates_review(request):
    """GET ``?ids=1,2[&origin=1]``: every within-dataset duplicate, at every threshold.

    POST ``{"ids", "origin", "prune": [pk], "similarity": {pk: percent}}``
    queues the prune exactly as the classic page's form does.
    """
    ma = _dataset_admin(request)
    if ma is None:
        return JsonResponse({"error": "unknown resource"}, status=404)
    if request.method == "POST":
        if not ma.has_change_permission(request):
            return JsonResponse({"error": "forbidden"}, status=403)
        body = _body(request)
        if body is None:
            return JsonResponse({"error": "bad json"}, status=400)
        ids = _ids(body.get("ids"))
        if not ids:
            return JsonResponse({"error": "pick at least one dataset"}, status=400)
        fields = {"action": "check_duplicate_images", "apply": "1", "prune": _ids(body.get("prune"))}
        for pk, value in (body.get("similarity") or {}).items():
            if str(pk).isdigit():
                fields[f"similarity_{pk}"] = value
        queryset = _scoped(request, ma, ids, str(body.get("origin") or ""))
        _post(request, fields, ids)
        ma.check_duplicate_images(request, queryset)
        return JsonResponse({"ok": True, "messages": _drain_messages(request)})
    if request.method != "GET":
        return JsonResponse({"error": "method not allowed"}, status=405)

    ids = _ids(request.GET.get("ids"))
    if not ids:
        return JsonResponse({"error": "pick at least one dataset"}, status=400)
    queryset = _scoped(request, ma, ids, request.GET.get("origin") or "")
    if not queryset.exists():
        return JsonResponse({"error": "unknown dataset"}, status=404)
    _post(request)
    response = ma.check_duplicate_images(request, queryset)
    if not isinstance(response, TemplateResponse):
        # Cloud storage, unreadable folders: the action said why in a message.
        return JsonResponse({"reports": [], "messages": _drain_messages(request), "urls": _common_urls(request)})
    return JsonResponse({**_duplicates_json(request, response.context_data), "messages": _drain_messages(request)})


# ── resolve overlaps (check_overlapping_images) ─────────────────────────────


def _overlaps_json(request, ctx: dict) -> dict:
    grouped = ctx["grouped"]
    return {
        "datasets": [_ds(d) for d in ctx["datasets"]],
        "pairs": [{
            "left": r["left"].pk, "right": r["right"].pk,
            "left_count": r["left_count"], "right_count": r["right_count"],
            "exact_count": r["exact_count"], "near_count": r["near_count"],
            "match_count": len(r["matches"]),
            "matches": [[m["left"].name, m["right"].name, m["kind"]] for m in r["matches"][:_MATCH_ROWS]],
        } for r in ctx["reports"]],
        "per_dataset": [{"pk": row["dataset"].pk, "image_count": row["image_count"],
                         "overlapping": row["overlapping"]} for row in grouped["per_dataset"]],
        "group_count": grouped["group_count"],
        "exact_group_count": grouped["exact_group_count"],
        "near_group_count": grouped["near_group_count"],
        "copy_count": grouped["copy_count"],
        "extra_count": grouped["extra_count"],
        # Only the cards the classic page renders (capped), numbered the same way.
        "groups": [{
            "number": g["number"],
            "kind": g["kind"],
            "items": [{"dataset": item["dataset"].pk, "name": item["name"], "token": item["token"]}
                      for item in g["items"]],
        } for g in ctx["resolve_groups"]],
        "hidden_group_count": ctx["hidden_group_count"],
        "max_cards": ctx["max_cards"],
        "thumb_width": ctx["thumb_width"],
        "origin": ctx["origin"],
        "match_rows": _MATCH_ROWS,
        "urls": _common_urls(request),
    }


@api_view
def overlaps_review(request):
    """GET ``?ids=1,2[&origin=1]``: the overlap report and its resolve groups.

    POST ``{"ids", "origin", "selection": {"groups": [{kind, tokens, delete}]}}``
    validates and queues the prune through the classic handler.
    """
    ma = _dataset_admin(request)
    if ma is None:
        return JsonResponse({"error": "unknown resource"}, status=404)
    if request.method == "POST":
        if not ma.has_change_permission(request):
            return JsonResponse({"error": "forbidden"}, status=403)
        body = _body(request)
        if body is None:
            return JsonResponse({"error": "bad json"}, status=400)
        ids = _ids(body.get("ids"))
        if len(ids) < 2:
            return JsonResponse({"error": "pick at least two datasets"}, status=400)
        queryset = _scoped(request, ma, ids, str(body.get("origin") or ""))
        _post(request, {"action": "check_overlapping_images", "apply": "1",
                        "selection": json.dumps(body.get("selection") or {})}, ids)
        ma.check_overlapping_images(request, queryset)
        return JsonResponse({"ok": True, "messages": _drain_messages(request)})
    if request.method != "GET":
        return JsonResponse({"error": "method not allowed"}, status=405)

    ids = _ids(request.GET.get("ids"))
    if not ids:
        return JsonResponse({"error": "pick at least two datasets"}, status=400)
    origin = request.GET.get("origin") or ""
    queryset = _scoped(request, ma, ids, origin)
    if not queryset.exists():
        return JsonResponse({"error": "unknown dataset"}, status=404)
    _post(request, {"origin": origin} if origin else None)
    response = ma.check_overlapping_images(request, queryset)
    if not isinstance(response, TemplateResponse):
        return JsonResponse({"datasets": [], "messages": _drain_messages(request), "urls": _common_urls(request)})
    return JsonResponse({**_overlaps_json(request, response.context_data), "messages": _drain_messages(request)})


# ── consensus report ────────────────────────────────────────────────────────


def _consensus_json(request, ma, dataset) -> dict:
    ctx = ma.consensus_view(request, dataset.pk).context_data
    report = ctx["report"]
    if report is not None:
        # The per-image rows go out as ``contested`` (capped like the classic page).
        report = {k: v for k, v in report.items() if k != "images"}
    from fleet.services import consensus as consensus_svc  # noqa: PLC0415

    prefix = classic_prefix(request)
    return {
        "dataset": {"pk": dataset.pk, "name": dataset.name},
        "report": report,
        "contested": ctx["contested"],
        "contested_total": ctx["contested_total"],
        "label_files": ctx["label_files"],
        "consensus_dir": str(consensus_svc.consensus_dir(dataset)),
        "urls": {"classic": f"{prefix}fleet/dataset/{dataset.pk}/consensus/"},
    }


@api_view
def consensus(request, pk):
    """GET: the last consensus run's report for one dataset."""
    ma = _dataset_admin(request)
    if ma is None:
        return JsonResponse({"error": "unknown resource"}, status=404)
    if request.method != "GET":
        return JsonResponse({"error": "method not allowed"}, status=405)
    dataset = ma.get_queryset(request).filter(pk=pk).first()
    if dataset is None:
        return JsonResponse({"error": "unknown dataset"}, status=404)
    return JsonResponse(_consensus_json(request, ma, dataset))


@api_view
def consensus_promote(request, pk):
    """POST: move the consensus labels into the source labels/ (backed up first)."""
    ma = _dataset_admin(request)
    if ma is None:
        return JsonResponse({"error": "unknown resource"}, status=404)
    if request.method != "POST":
        return JsonResponse({"error": "method not allowed"}, status=405)
    if not ma.has_change_permission(request):
        return JsonResponse({"error": "forbidden"}, status=403)
    dataset = ma.get_queryset(request).filter(pk=pk).first()
    if dataset is None:
        return JsonResponse({"error": "unknown dataset"}, status=404)
    _post(request)
    ma.consensus_promote_view(request, pk)
    messages = _drain_messages(request)
    return JsonResponse({"ok": True, "messages": messages, **_consensus_json(request, ma, dataset)})


# ── label backups ───────────────────────────────────────────────────────────


def _backups_json(request, dataset) -> dict:
    from fleet.services import label_backups as label_backups_svc  # noqa: PLC0415

    prefix = classic_prefix(request)
    return {
        "dataset": {"pk": dataset.pk, "name": dataset.name},
        "backups": [{
            "id": b["id"],
            "path": str(b["path"]),
            "created": b["created"].isoformat(),
            "reason": b["reason"],
            "label_files": b["label_files"],
            "has_tags": bool(b["has_tags"]),
        } for b in label_backups_svc.list_backups(dataset)],
        "urls": {"classic": f"{prefix}fleet/dataset/{dataset.pk}/label-backups/"},
    }


@api_view
def label_backups(request, pk):
    """GET: every backup of the source labels. POST ``{"backup": id}`` restores one."""
    ma = _dataset_admin(request)
    if ma is None:
        return JsonResponse({"error": "unknown resource"}, status=404)
    dataset = ma.get_queryset(request).filter(pk=pk).first()
    if dataset is None:
        return JsonResponse({"error": "unknown dataset"}, status=404)
    if request.method == "POST":
        if not ma.has_change_permission(request):
            return JsonResponse({"error": "forbidden"}, status=403)
        body = _body(request)
        if body is None:
            return JsonResponse({"error": "bad json"}, status=400)
        _post(request, {"backup": str(body.get("backup") or "")})
        ma.label_backups_view(request, pk)
        return JsonResponse({"ok": True, "messages": _drain_messages(request), **_backups_json(request, dataset)})
    if request.method != "GET":
        return JsonResponse({"error": "method not allowed"}, status=405)
    return JsonResponse(_backups_json(request, dataset))


# ── merge (merge_selected) ──────────────────────────────────────────────────


def _image_count(dataset: Dataset) -> int | None:
    from fleet.services import lsapi  # noqa: PLC0415
    from fleet.services.paths import source_root  # noqa: PLC0415

    try:
        folder = lsapi.image_source_dir(source_root() / dataset.name)
        return sum(1 for p in folder.iterdir() if p.suffix.lower() in lsapi.IMAGE_EXTENSIONS)
    except OSError:
        return None


@api_view
def merge(request):
    """GET ``?ids=1,2,…``: the selected datasets and every class with who has it.

    POST ``{"ids", "new_name", "classes": [name]}`` queues the merge through
    the classic ``merge_selected`` action (same checks, same messages).
    """
    from fleet.services import datasets as datasets_svc  # noqa: PLC0415
    from fleet.services import merge as merge_svc  # noqa: PLC0415

    ma = _dataset_admin(request)
    if ma is None:
        return JsonResponse({"error": "unknown resource"}, status=404)
    if request.method == "POST":
        if not ma.has_change_permission(request):
            return JsonResponse({"error": "forbidden"}, status=403)
        body = _body(request)
        if body is None:
            return JsonResponse({"error": "bad json"}, status=400)
        ids = _ids(body.get("ids"))
        if len(ids) < 2:
            return JsonResponse({"error": "pick at least two datasets"}, status=400)
        classes = [str(c) for c in (body.get("classes") or [])]
        _post(request, {"action": "merge_selected", "apply": "1", "pick_classes": "1",
                        "new_name": str(body.get("new_name") or ""), "classes": classes}, ids)
        ma.merge_selected(request, ma.get_queryset(request).filter(pk__in=ids))
        msgs = _drain_messages(request)
        ok = not any(m["level"] in ("error", "warning") for m in msgs)
        return JsonResponse({"ok": ok, "messages": msgs})
    if request.method != "GET":
        return JsonResponse({"error": "method not allowed"}, status=405)

    ids = _ids(request.GET.get("ids"))
    datasets = sorted(ma.get_queryset(request).filter(pk__in=ids), key=lambda d: d.name)
    if len(datasets) < 2:
        return JsonResponse({"error": "pick at least two datasets"}, status=400)
    cloud = [d.name for d in datasets if d.storage_type != Dataset.LOCAL]
    rows, problem, common, tools = [], None, [], []
    if not cloud:
        try:
            common, _dropped, tools = merge_svc.compute_intersection(datasets)
            rows = merge_svc.class_coverage(datasets)
        except Exception as exc:  # a missing classes.txt, mostly
            problem = str(exc)
    common_set = set(common)
    return JsonResponse({
        "datasets": [
            {**_ds(d),
             "labeled": d.storage_type == Dataset.LOCAL and datasets_svc.detect_labels(d, persist=False),
             "images": _image_count(d) if d.storage_type == Dataset.LOCAL else None}
            for d in datasets
        ],
        "classes": [{**row, "common": row["name"] in common_set} for row in rows],
        "tools": tools,
        "cloud": cloud,
        "problem": problem,
        "urls": _common_urls(request),
    })


urlpatterns = [
    path("datasets/merge", merge),
    path("datasets/duplicates-review", duplicates_review),
    path("datasets/overlaps-review", overlaps_review),
    path("datasets/<int:pk>/consensus", consensus),
    path("datasets/<int:pk>/consensus/promote", consensus_promote),
    path("datasets/<int:pk>/label-backups", label_backups),
]
