from django.contrib import admin, messages
from django.template.defaultfilters import filesizeformat

from trash import services
from trash.models import TrashItem


@admin.register(TrashItem)
class TrashItemAdmin(admin.ModelAdmin):
    list_display = ["original_path", "owner", "size_display", "state", "trashed_at", "purge_after", "trashed_by"]
    list_filter = ["state", "owner_model"]
    search_fields = ["original_path", "owner", "batch"]
    readonly_fields = [f.name for f in TrashItem._meta.fields]
    actions = ["restore_selected", "purge_selected"]
    console_action_groups = {"restore_selected": "Maintenance", "purge_selected": "Danger"}

    def has_add_permission(self, request):
        return False

    def has_change_permission(self, request, obj=None):
        return False

    @admin.display(description="size", ordering="size_bytes")
    def size_display(self, obj):
        return "—" if obj.size_bytes is None else filesizeformat(obj.size_bytes)

    @admin.action(description="Restore files to where they were")
    def restore_selected(self, request, queryset):
        ok = 0
        for item in queryset:
            err = services.restore(item)
            if err:
                self.message_user(request, err, level=messages.WARNING)
            else:
                ok += 1
        if ok:
            self.message_user(request, f"Restored {ok} path(s). The rows they belonged to stay deleted; "
                                       "re-add them if you need them.")

    @admin.action(description="Purge now (delete files for good)")
    def purge_selected(self, request, queryset):
        ok = 0
        for item in queryset:
            err = services.purge(item)
            if err:
                self.message_user(request, f"{item.trash_path}: {err}", level=messages.ERROR)
            elif item.state == TrashItem.PURGED:
                ok += 1
        self.message_user(request, f"Purged {ok} path(s).")
