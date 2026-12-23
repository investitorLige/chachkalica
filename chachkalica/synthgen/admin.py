import django_rq
from django.contrib import admin, messages
from django.shortcuts import redirect
from django.urls import path
from django.utils.html import format_html

from synthgen import jobs
from synthgen.models import (GenerationJob, ScoringJob, SynthFrame, SynthJob, SynthMigration, SynthRun,
                             TrainingJob)
from synthgen.services import launch, sync


def _report_href(run_pk) -> str:
    return f"/app/synth/runs/{run_pk}"


@admin.register(SynthRun)
class SynthRunAdmin(admin.ModelAdmin):
    list_display = ["report", "folder", "node", "created_on", "frame_count", "missed", "low",
                    "known", "signal", "status", "synced_at"]
    list_filter = ["status", "node", "scenario"]
    search_fields = ["title", "folder", "scenario", "summary"]
    actions = ["sync_selected", "hide_selected"]
    console_action_groups = {"sync_selected": "Data", "hide_selected": "Data"}
    readonly_fields = [f.name for f in SynthRun._meta.fields]

    def has_add_permission(self, request):
        return False  # runs come from the node, never typed in

    def get_changelist_instance(self, request):
        # Opening the list is what keeps it fresh: a sync is queued at most once a minute.
        try:
            sync.queue_if_stale()
        except Exception:  # Redis down must not break the list
            pass
        return super().get_changelist_instance(request)

    @admin.display(description="run", ordering="title")
    def report(self, obj):
        return format_html('<a href="{}">{}</a>', f"/admin/synthgen/synthrun/report/{obj.pk}/", obj.title or obj.folder)

    @admin.display(description="signal")
    def signal(self, obj):
        return "—" if obj.signal_pct is None else f"{obj.signal_pct:g}%"

    @admin.action(description="Re-sync selected runs from their node")
    def sync_selected(self, request, queryset):
        q = django_rq.get_queue("default")
        for run in queryset:
            q.enqueue(jobs.sync_run_job, run.pk)
        self.message_user(request, f"Queued a re-sync of {queryset.count()} run(s).", messages.SUCCESS)

    def get_queryset(self, request):
        return super().get_queryset(request).filter(hidden=False)

    @admin.action(description="Remove from Chackalica (the folder stays on the node)")
    def hide_selected(self, request, queryset):
        n = queryset.update(hidden=True)
        self.message_user(request, f"Removed {n} run(s); the sync will not bring them back.", messages.SUCCESS)

    def get_urls(self):
        view = self.admin_site.admin_view
        return [path("report/<int:pk>/", view(self.report_view), name="synthgen_synthrun_report"),
                *super().get_urls()]

    def report_view(self, request, pk):
        return redirect(_report_href(pk))


@admin.register(SynthFrame)
class SynthFrameAdmin(admin.ModelAdmin):
    list_display = ["key", "run_link", "bucket", "score", "rejected", "migrated_dataset"]
    list_filter = ["bucket", "rejected", "run"]
    search_fields = ["key", "prompt", "run__folder"]
    actions = ["reject_selected", "unreject_selected"]
    console_action_groups = {"reject_selected": "Organize", "unreject_selected": "Organize"}
    readonly_fields = [f.name for f in SynthFrame._meta.fields if f.name != "rejected"]

    def has_add_permission(self, request):
        return False

    @admin.display(description="run", ordering="run")
    def run_link(self, obj):
        return format_html('<a href="{}">{}</a>', f"/admin/synthgen/synthrun/report/{obj.run_id}/", obj.run)

    @admin.action(description="Reject selected frames (left out of migrations)")
    def reject_selected(self, request, queryset):
        n = queryset.update(rejected=True)
        self.message_user(request, f"Rejected {n} frame(s).", messages.SUCCESS)

    @admin.action(description="Un-reject selected frames")
    def unreject_selected(self, request, queryset):
        n = queryset.update(rejected=False)
        self.message_user(request, f"Restored {n} frame(s).", messages.SUCCESS)


@admin.register(SynthMigration)
class SynthMigrationAdmin(admin.ModelAdmin):
    list_display = ["created_at", "run", "dataset_name", "status", "copied", "labelled",
                    "unlabelled", "finished_at"]
    list_filter = ["status"]
    readonly_fields = [f.name for f in SynthMigration._meta.fields]

    def has_add_permission(self, request):
        return False


class _JobAdmin(admin.ModelAdmin):
    """Launched jobs. New ones are made from the console's launch forms, never here."""

    list_display = ["job", "node", "folder", "status", "progress_text", "run_link", "created_at", "finished_at"]
    list_filter = ["status", "node"]
    search_fields = ["title", "folder", "job_id"]
    actions = ["refresh_selected", "cancel_selected"]
    console_action_groups = {"refresh_selected": "Data", "cancel_selected": "Organize"}
    readonly_fields = [f.name for f in SynthJob._meta.fields]
    launch_href = "/app/synth/generate"

    def has_change_permission(self, request, obj=None):
        return False

    def add_view(self, request, form_url="", extra_context=None):
        return redirect(self.launch_href)

    def get_changelist_instance(self, request):
        try:  # the run sync refreshes the jobs too, at most once a minute
            sync.queue_if_stale()
        except Exception:
            pass
        return super().get_changelist_instance(request)

    @admin.display(description="job", ordering="title")
    def job(self, obj):
        return format_html('<a href="{}">{}</a>', f"/admin/synthgen/{self.model._meta.model_name}/job/{obj.pk}/",
                           obj.title or obj.folder)

    @admin.display(description="progress")
    def progress_text(self, obj):
        p = obj.progress or {}
        if p.get("total"):
            return f"{p.get('done') or 0} / {p['total']}"
        return "—"

    @admin.display(description="run", ordering="run")
    def run_link(self, obj):
        if not obj.run_id:
            return "—"
        return format_html('<a href="{}">{}</a>', _report_href(obj.run_id), obj.run)

    @admin.action(description="Refresh selected from the node")
    def refresh_selected(self, request, queryset):
        for job in queryset.select_related("node", "run"):
            launch.refresh(job, log=False, force=True)
        self.message_user(request, f"Refreshed {queryset.count()} job(s).", messages.SUCCESS)

    @admin.action(description="Cancel selected (asks the runner to stop them)")
    def cancel_selected(self, request, queryset):
        n = 0
        for job in queryset.filter(status__in=SynthJob.ACTIVE).select_related("node"):
            try:
                launch.cancel(job)
                n += 1
            except launch.LaunchError as exc:
                self.message_user(request, f"{job}: {exc}", messages.ERROR)
        self.message_user(request, f"Asked to cancel {n} job(s).", messages.SUCCESS)

    def get_urls(self):
        view = self.admin_site.admin_view
        name = f"synthgen_{self.model._meta.model_name}_job"
        return [path("job/<int:pk>/", view(self.job_view), name=name), *super().get_urls()]

    def job_view(self, request, pk):
        return redirect(f"/app/synth/jobs/{pk}")


@admin.register(GenerationJob)
class GenerationJobAdmin(_JobAdmin):
    list_display = ["job", "node", "folder", "frame_count", "status", "progress_text", "run_link",
                    "created_at", "finished_at"]
    launch_href = "/app/synth/generate"


@admin.register(ScoringJob)
class ScoringJobAdmin(_JobAdmin):
    list_display = ["job", "node", "folder", "detector", "status", "progress_text", "run_link",
                    "created_at", "finished_at"]
    launch_href = "/app/synth/score"

    @admin.display(description="detector")
    def detector(self, obj):
        d = (obj.params or {}).get("detector") or {}
        return f"{d.get('name', '')} @ {d.get('threshold', '')}"


@admin.register(TrainingJob)
class TrainingJobAdmin(_JobAdmin):
    """LoRA trainings. Launched through the MCP (launch_lora_training) or the API; no console form yet."""

    list_display = ["job", "node", "folder", "frame_count", "status", "progress_text", "lora_file",
                    "created_at", "finished_at"]

    def has_add_permission(self, request):
        return False

    @admin.display(description="LoRA file")
    def lora_file(self, obj):
        return (obj.result or {}).get("file") or "—"


from synthgen.models import McpToken  # noqa: E402


@admin.register(McpToken)
class McpTokenAdmin(admin.ModelAdmin):
    """Tokens for /mcp/synth. Made with ``manage.py synth_mcp_token``; revoked here."""

    list_display = ("name", "prefix", "user", "created_at", "last_used_at", "revoked")
    readonly_fields = ("user", "name", "prefix", "created_at", "last_used_at")
    exclude = ("digest",)
    actions = ["revoke_selected"]
    console_action_groups = {"revoke_selected": "Organize"}

    def has_add_permission(self, request):
        return False

    @admin.action(description="Revoke selected tokens")
    def revoke_selected(self, request, queryset):
        n = queryset.update(revoked=True)
        self.message_user(request, f"Revoked {n} token(s).", messages.SUCCESS)
