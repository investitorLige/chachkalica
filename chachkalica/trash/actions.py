"""The "Delete with files (to trash)" admin action, added by ``registry.install_actions``."""

from django.contrib import admin, messages
from django.contrib.admin.helpers import ACTION_CHECKBOX_NAME
from django.template.defaultfilters import filesizeformat
from django.template.response import TemplateResponse
from django.utils import timezone

from trash import services


@admin.action(description="Delete with files (to trash)…")
def delete_with_files(modeladmin, request, queryset):
    if request.POST.get("apply"):
        try:
            out = services.delete_with_files(request, modeladmin, queryset)
        except services.TrashError as e:
            modeladmin.message_user(request, str(e), level=messages.ERROR)
            return None
        when = timezone.localtime(out["purge_after"]).strftime("%-d %b %H:%M")
        if out["moved"]:
            modeladmin.message_user(
                request,
                f"Deleted {out['rows']} row(s) and moved {out['moved']} path(s) "
                f"({filesizeformat(out['size'])}) to the trash. They are purged after {when}; "
                f"restore them from Trash until then.")
        else:
            modeladmin.message_user(request, f"Deleted {out['rows']} row(s). No files on disk to move.")
        for s in out["skipped"]:
            modeladmin.message_user(request, f"Left in place: {s['path']} ({s['reason']}).",
                                    level=messages.WARNING)
        return None

    plan = services.plan(request, modeladmin, queryset)
    context = {
        **modeladmin.admin_site.each_context(request),
        "title": "Delete with files",
        "opts": modeladmin.model._meta,
        "plan": plan,
        "selected": [str(pk) for pk in queryset.values_list("pk", flat=True)],
        "action": "delete_with_files",
        "action_checkbox_name": ACTION_CHECKBOX_NAME,
    }
    return TemplateResponse(request, "admin/trash/delete_with_files.html", context)
