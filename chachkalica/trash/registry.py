"""Which paths on disk each kind of row owns, and the action that trashes them.

``OWNED`` maps a concrete model (``app_label.model_name``) to a function that
returns the paths a row of it owns outright: its output dir, its generated
config, its own video file. Never an input it only reads (a dataset's labels a
measure run looked at, a bundle an eval ran, a source video a job rendered),
since another row still needs those.

Every ModelAdmin whose model (or the real rows behind it, see ``TARGETS``) is
listed here gets the "Delete with files (to trash)" action. Deleting through
it moves the paths into the trash folder first, then deletes the rows; the
existing ``post_delete`` cleanups then find nothing left to remove.
"""

from pathlib import Path

ACTION_NAME = "delete_with_files"


def _training_settings():
    from training.models import TrainingSettings  # noqa: PLC0415

    return TrainingSettings.load()


def _run(run):
    return [run.output_dir, run.config_yaml_path]


def _eval(ev):
    return [ev.output_dir, ev.request_yaml_path]


def _dataset(ds):
    # Cloud datasets live in a bucket: nothing on this disk is theirs.
    from fleet.models import Dataset  # noqa: PLC0415
    from fleet.services.paths import source_root, target_root  # noqa: PLC0415

    if ds.storage_type != Dataset.LOCAL or not ds.name.strip():
        return []
    return [source_root() / ds.name, target_root() / ds.name]


def _measure(run):
    return [run.output_dir, run.request_yaml_path]


def _video(v):
    if not v.filename:
        return []
    from videos.services import playback  # noqa: PLC0415

    return [v.path(), playback.playback_path(v)]


def _inference_job(job):
    return [job.output_path()] if job.output_filename else []


def _video_eval(run):
    from videos.services import video_eval  # noqa: PLC0415

    return [video_eval.evals_dir() / str(run.pk)]


def _plain_video(v):
    return [v.path()] if v.filename else []


def _render(r):
    return [r.output_path()] if r.output_filename else []


def _benchmark(b):
    return [b.resolved_output_dir()] if b.pk else []


OWNED = {
    "training.trainingrun": _run,
    "training.runresult": lambda r: [r.run_dir],
    "training.trainedmodel": lambda m: [m.checkpoint_path],
    "training.exportrun": lambda e: [e.output_path, e.bundle_dir],
    "training.evalrun": _eval,
    "eval_pipelines.pipelineevalrun": _eval,
    "fleet.dataset": _dataset,
    "fleet.datasetmeasurerun": _measure,
    "videos.video": _video,
    "videos.inferencejob": _inference_job,
    "videos.videoevalrun": _video_eval,
    "marketing_studio.video": _plain_video,
    "marketing_studio.render": _render,
    "vlm.vlmvideo": _plain_video,
    "benchmarks.bundlebenchmark": _benchmark,
}

# Rows whose plain Delete already removes their files for good, through the
# post_delete cleanups in training/, eval_pipelines/, videos/ and
# marketing_studio/. The console says so next to the plain Delete.
PLAIN_DELETE_REMOVES_FILES = {
    "training.trainingrun", "training.runresult", "training.trainedmodel",
    "training.exportrun", "training.evalrun", "eval_pipelines.pipelineevalrun",
    "videos.video", "videos.inferencejob", "videos.videoevalrun",
    "marketing_studio.video", "marketing_studio.render",
}


def _combined_targets(model_admin, queryset):
    return [model_admin._eval_target(row)[0] for row in queryset]


# Admin lists that show something other than the rows that get deleted.
# CombinedEval is a read-only union view; its rows stand for real evals.
TARGETS = {
    "eval_pipelines.combinedeval": _combined_targets,
}


def key_of(model) -> str:
    meta = model._meta.concrete_model._meta
    return f"{meta.app_label}.{meta.model_name}"


def owned_paths(obj) -> list[Path]:
    fn = OWNED.get(key_of(type(obj)))
    if fn is None:
        return []
    out = []
    for p in fn(obj) or []:
        if p:
            out.append(Path(str(p)))
    return out


def targets(model_admin, queryset):
    """The rows a delete from this list really removes."""
    fn = TARGETS.get(key_of(model_admin.model))
    return fn(model_admin, queryset) if fn else list(queryset)


def supports(model) -> bool:
    k = key_of(model)
    return k in OWNED or k in TARGETS


def plain_delete_removes_files(model) -> bool:
    return key_of(model) in PLAIN_DELETE_REMOVES_FILES


def install_actions():
    """Add the trash action to every admin, on both sites, whose rows own files."""
    from django.contrib import admin  # noqa: PLC0415

    from admin_sections.sites import section_site  # noqa: PLC0415
    from trash.actions import delete_with_files  # noqa: PLC0415

    class TrashActionAdmin:
        def get_actions(self, request):
            actions = super().get_actions(request)
            if self.has_delete_permission(request) or key_of(self.model) in TARGETS:
                actions[ACTION_NAME] = (delete_with_files, ACTION_NAME, delete_with_files.short_description)
            return actions

    cache = {}
    for site in (admin.site, section_site):
        for model, model_admin in site._registry.items():
            if not supports(model):
                continue
            base = model_admin.__class__
            if base not in cache:
                cache[base] = type(base.__name__, (TrashActionAdmin, base), {})
            model_admin.__class__ = cache[base]
