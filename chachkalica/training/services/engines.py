"""The DeepStream engine store: TensorRT engines in a Triton model repository
under the export root, recorded as :class:`training.models.Engine` rows.

Layout (``<exports_root>/triton/``)::

    model_repository/<name>/config.pbtxt, 1/model.plan, ds_meta.json, source/
    sources/<name>/model.onnx, model.meta.json     # the trainer's ONNX export

``model_repository`` is a plain Triton repository: the directory the VMS team's
DeepStream loads, and what the ``ds-eval`` service builds into and runs from.
An engine is reused for as long as its name matches (the name carries the
checkpoint file's stamp, see ``videos.services.ds_eval.model_name``); every use
moves ``last_used_at``, and :func:`sweep`, run daily on the worker, deletes the
ones unused for :func:`retention_days` — the next eval that wants one builds it
again (about a minute).
"""

from __future__ import annotations

import json
import logging
import os
import shutil
from datetime import timedelta
from pathlib import Path

from django.db.models import F
from django.utils import timezone

logger = logging.getLogger(__name__)

DEFAULT_RETENTION_DAYS = 14
SWEEP_JOB = "training.jobs.sweep_engines"
SWEEP_INTERVAL = 24 * 3600
SWEEP_KEY = "training:engine-sweep"


def retention_days() -> int:
    try:
        return max(1, int(os.environ.get("ENGINE_RETENTION_DAYS") or DEFAULT_RETENTION_DAYS))
    except ValueError:
        return DEFAULT_RETENTION_DAYS


def root() -> Path:
    from training.services import exports

    return exports.exports_root() / "triton"


def repo_root() -> Path:
    return root() / "model_repository"


def sources_root() -> Path:
    return root() / "sources"


def _within(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except (OSError, ValueError):
        return False


def _dir_size(path: Path) -> int:
    total = 0
    for p in path.rglob("*"):
        try:
            if p.is_file():
                total += p.stat().st_size
        except OSError:
            pass
    return total


def _mtime(path: Path):
    from datetime import datetime, timezone as dt_tz

    try:
        return datetime.fromtimestamp(path.stat().st_mtime, tz=dt_tz.utc)
    except OSError:
        return timezone.now()


def _fields(meta: dict, model_dir: Path) -> dict:
    provenance = meta.get("provenance") or {}
    return {
        "arch": str(meta.get("arch") or "")[:64],
        "precision": str(meta.get("precision") or "")[:16],
        "tensorrt_version": str(provenance.get("tensorrt_version") or "")[:32],
        "max_batch": int(meta.get("max_batch") or 1),
        "input_size": (meta.get("input") or {}).get("size"),
        "classes": meta.get("classes") or {},
        "path": str(model_dir),
        "source_onnx": str(meta.get("source") or ""),
        "size_bytes": _dir_size(model_dir),
        "build_seconds": meta.get("built_s"),
        "meta": meta,
        "built_at": _mtime(model_dir / "1" / "model.plan"),
    }


def record(meta: dict, *, trained_model=None, used: bool = False):
    """Create or refresh the row for the engine ``meta`` (its ``ds_meta.json``)
    describes; ``used`` counts this as a use."""
    from training.models import Engine

    name = meta["name"]
    model_dir = repo_root() / name
    fields = _fields(meta, model_dir)
    now = timezone.now()
    engine, created = Engine.objects.get_or_create(
        name=name, defaults={**fields, "trained_model": trained_model, "last_used_at": now})
    if not created:
        for key, value in fields.items():
            setattr(engine, key, value)
        if trained_model is not None:
            engine.trained_model = trained_model
        engine.save()
    if used:
        Engine.objects.filter(pk=engine.pk).update(last_used_at=now, use_count=F("use_count") + 1)
        engine.refresh_from_db()
    return engine


def delete_files(engine) -> None:
    """Remove an engine's directory and its source ONNX — only ever inside the
    store, whatever the row says."""
    for path in (Path(engine.path) if engine.path else None, sources_root() / engine.name):
        if path is None or not path.exists():
            continue
        if not _within(path, root()) or path.resolve() == root().resolve():
            logger.warning("engine %s: not deleting %s, it is outside %s", engine.name, path, root())
            continue
        shutil.rmtree(path, ignore_errors=True)


def in_use() -> set[str]:
    """Engines a queued or running DeepStream video eval needs."""
    from videos.models import VideoEvalRun
    from videos.services import ds_eval

    names = set()
    active = VideoEvalRun.objects.filter(
        backend=VideoEvalRun.DEEPSTREAM, trained_model__isnull=False,
        status__in=[VideoEvalRun.QUEUED, VideoEvalRun.RUNNING, VideoEvalRun.CANCEL_REQUESTED],
    ).select_related("trained_model")
    for run in active:
        try:
            names.add(ds_eval.model_name(run))
        except OSError:  # the checkpoint is gone: nothing could rebuild it either
            pass
    return names


def discover() -> dict:
    """Bring the rows in line with the disk: record engines built without a row
    (by hand, or before rows existed), drop rows whose directory is gone."""
    from training.models import Engine

    added, dropped = [], []
    repo = repo_root()
    on_disk = set()
    if repo.is_dir():
        for d in sorted(repo.iterdir()):
            if d.name.startswith(".") or not (d / "ds_meta.json").is_file():
                continue
            on_disk.add(d.name)
            if Engine.objects.filter(name=d.name).exists():
                continue
            try:
                meta = json.loads((d / "ds_meta.json").read_text())
            except (OSError, ValueError):
                continue
            meta["name"] = d.name
            fields = _fields(meta, d)
            Engine.objects.create(name=d.name, trained_model=_trained_model_for(d.name),
                                  last_used_at=fields["built_at"], **fields)
            added.append(d.name)
    for engine in Engine.objects.exclude(name__in=on_disk):
        dropped.append(engine.name)
        Engine.objects.filter(pk=engine.pk).delete()  # files already gone
    return {"added": added, "dropped": dropped}


def _trained_model_for(name: str):
    """``tm<pk>_…`` names point at their TrainedModel."""
    from training.models import TrainedModel

    head = name.split("_", 1)[0]
    if head.startswith("tm") and head[2:].isdigit():
        return TrainedModel.objects.filter(pk=int(head[2:])).first()
    return None


def expires_at(engine):
    return engine.last_used_at + timedelta(days=retention_days())


def sweep(now=None) -> dict:
    """Delete engines unused for :func:`retention_days` that no active eval needs."""
    from training.models import Engine

    now = now or timezone.now()
    found = discover()
    cutoff = now - timedelta(days=retention_days())
    keep = in_use()
    deleted = []
    for engine in Engine.objects.filter(last_used_at__lt=cutoff):
        if engine.name in keep:
            continue
        deleted.append(engine.name)
        engine.delete()  # post_delete removes the files
    if deleted:
        logger.info("engine sweep: deleted %s (unused for %d days)", deleted, retention_days())
    return {**found, "deleted": deleted, "retention_days": retention_days()}


# -- the daily chain on the worker ------------------------------------------

def _queue():
    import django_rq

    return django_rq.get_queue("default")


def _pending(queue) -> bool:
    from rq.registry import ScheduledJobRegistry

    ids = list(ScheduledJobRegistry(queue=queue).get_job_ids()) + list(queue.get_job_ids())
    return any(job is not None and job.func_name == SWEEP_JOB
               for job in queue.job_class.fetch_many(ids, connection=queue.connection))


def schedule_next(queue=None) -> None:
    queue = queue or _queue()
    queue.connection.set(SWEEP_KEY, "1", ex=SWEEP_INTERVAL * 2)
    if not _pending(queue):
        queue.enqueue_in(timedelta(seconds=SWEEP_INTERVAL), SWEEP_JOB)


def ensure_sweeping() -> None:
    """Start the daily sweep chain unless one is scheduled. Safe on every
    worker start (needs ``rqworker --with-scheduler``)."""
    try:
        queue = _queue()
        if not _pending(queue):
            queue.connection.delete(SWEEP_KEY)
        if queue.connection.set(SWEEP_KEY, "1", ex=SWEEP_INTERVAL * 2, nx=True):
            queue.enqueue_in(timedelta(minutes=5), SWEEP_JOB)
    except Exception:  # noqa: BLE001 - never stop a worker from starting
        logger.exception("could not start the engine sweep")
