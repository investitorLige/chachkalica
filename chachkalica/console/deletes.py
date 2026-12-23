"""The console's own delete dialog: what a delete would take with it.

``delete_selected`` renders Django's confirmation page, and when another row
PROTECTs the selection that page has no form at all ("can't delete because of
…"), which used to send the console to the classic admin. This endpoint
returns the same facts as data instead: the rows, what cascades, what blocks,
and, for rows that own files (``trash.registry``), the paths "Delete with
files" would move to the trash. The dialog then runs ``delete_selected`` or
``delete_with_files`` through the ordinary action endpoint.
"""

import json

from django.http import JsonResponse
from django.urls import path
from django.views.decorators.http import require_POST

from console.api import _model_admin, api_view
from trash import registry
from trash import services as trash

OBJECT_LIMIT = 30
LIST_LIMIT = 200


@require_POST
@api_view
def delete_plan(request, app_label, model_name):
    model, ma = _model_admin(request, app_label, model_name)
    if ma is None:
        return JsonResponse({"error": "unknown resource"}, status=404)
    try:
        body = json.loads(request.body or b"{}")
    except ValueError:
        return JsonResponse({"error": "bad json"}, status=400)
    ids = [str(i) for i in body.get("ids", [])]
    if not ids:
        return JsonResponse({"error": "select at least one row"}, status=400)
    actions = ma.get_actions(request) or {}
    can_plain = "delete_selected" in actions
    can_trash = registry.ACTION_NAME in actions
    if not (can_plain or can_trash):
        return JsonResponse({"error": "you may not delete these"}, status=403)

    queryset = ma.get_queryset(request).filter(pk__in=ids)
    plan = trash.plan(request, ma, queryset, sizes=can_trash)
    meta = model._meta
    return JsonResponse({
        "verbose_name": str(meta.verbose_name),
        "verbose_name_plural": str(meta.verbose_name_plural),
        "count": len(plan["objects"]),
        "objects": plan["objects"][:OBJECT_LIMIT],
        "model_count": [{"label": k, "count": v} for k, v in plan["model_count"].items()],
        "protected": plan["protected"][:LIST_LIMIT],
        "protected_count": len(plan["protected"]),
        "perms_needed": plan["perms_needed"],
        "can_delete": can_plain,
        "plain_delete_removes_files": registry.plain_delete_removes_files(model),
        "trash": {
            "items": plan["items"][:LIST_LIMIT],
            "item_count": len(plan["items"]),
            "skipped": plan["skipped"][:LIST_LIMIT],
            "missing": plan["missing"],
            "total_size": plan["total_size"],
            "sizes_complete": plan["sizes_complete"],
            "retention_days": plan["retention_days"],
        } if can_trash else None,
    })


urlpatterns = [
    path("r/<str:app_label>/<str:model_name>/delete-plan", delete_plan),
]
