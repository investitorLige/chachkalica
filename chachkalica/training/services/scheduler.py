"""The GPU pool: every GPU Chackalica can train on, shared by a queue.

The pool is this box's own trainer plus every active full build node. A job — a
training run, an eval or a pipeline eval — is :func:`submit`-ted as a pending
:class:`~training.models.GpuJob`; :func:`dispatch` gives it a free GPU (a
:class:`~training.models.GpuAssignment`), points the row's ``node`` at it, and
enqueues :func:`training.scheduler_jobs.run_gpu_job` on the ``gpu`` RQ queue,
which runs the very same ``training.jobs`` function a hand-queued job always
ran. Nothing below the row's ``node`` changes: staging, launch, polling and
collection are ``training.jobs`` / ``training.services.compute`` as before.

**A machine reset must never kill the work.** Postgres is the source of truth;
RQ jobs and trainer processes are disposable:

* :func:`finish` with ``"lost"`` (the machine stopped answering past
  ``TrainingSettings.pool_node_lost_after_s``, or came back with no record of the
  job) puts the job back in the queue as a **resume** — it continues from its
  last checkpoint on whatever GPU is free. Capped by ``max_resets``.
* :func:`reconcile` finds jobs whose driving worker died (its heartbeat went
  stale — a worker restart, or this whole box rebooting) and re-attaches a new
  worker to them: a run still training on a node is simply followed again.
* The partial unique constraint on ``GpuAssignment.slot_key`` makes handing one
  GPU to two jobs impossible, whatever races the dispatcher loses.

``run_scheduler`` (a management command, its own compose service) calls
:func:`tick` in a loop: refresh node health, reconcile, dispatch.
"""

from __future__ import annotations

import logging
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import timedelta

from django.conf import settings
from django.contrib.contenttypes.models import ContentType
from django.db import connection, transaction
from django.db.models import Q
from django.utils import timezone

from training.models import BuildNode, GpuAssignment, GpuJob, TrainingSettings

logger = logging.getLogger(__name__)

#: The RQ queue pool jobs run on — its own workers, so long-polling GPU jobs
#: never starve the short jobs on "default".
GPU_QUEUE = getattr(settings, "GPU_RQ_QUEUE", "gpu")
#: pg_advisory_xact_lock key: one dispatcher at a time, across every process.
LOCK_KEY = 0x67707570  # "gpup"

#: A worker driving a job refreshes ``GpuJob.heartbeat_at`` this often...
HEARTBEAT_INTERVAL = 20
#: ...and a job whose heartbeat is older than this has lost its worker.
HEARTBEAT_STALE = 180
#: A job handed a GPU that turned out busy (work the pool does not know about,
#: e.g. a hand-launched job or a TensorRT build) waits this long before retrying.
BUSY_BACKOFF = 120
#: The local trainer's /health must answer within this, or this box sits out.
LOCAL_HEALTH_TIMEOUT = 3

#: Out-of-memory on a small GPU: retried once on a GPU with at least this much.
OOM_RETRY_VRAM_GB = 24
SMALL_GPU_MB = 20_000
_OOM_MARKERS = ("CUDA out of memory", "OutOfMemoryError", "CUBLAS_STATUS_ALLOC_FAILED")

#: Placement values for :func:`submit` (besides a BuildNode).
AUTO = None
LOCAL = "local"

#: Where a pool job wants its GPU: :data:`AUTO`, :data:`LOCAL` or a BuildNode.
Pin = BuildNode | str | None


class AlreadyRunning(RuntimeError):
    """The row already has a job on a GPU; it cannot be queued again until it ends."""


# ── the pool ─────────────────────────────────────────────────────────────────


@dataclass
class Slot:
    """One GPU of the pool, as of now."""

    key: str
    node: BuildNode | None
    name: str
    gpu_name: str = ""
    vram_mb: int | None = None
    usable: bool = False
    #: Why it is not usable, for the Cluster page.
    reason: str = ""
    #: Busy with work the pool did not start (it still counts as unusable).
    external_busy: bool = False
    boot_id: str = ""
    versions: dict = field(default_factory=dict)

    @property
    def is_local(self) -> bool:
        return self.node is None

    @property
    def free_for_pool(self) -> bool:
        return self.usable and not self.external_busy

    def as_dict(self) -> dict:
        return {
            "key": self.key, "name": self.name, "node_id": self.node.pk if self.node else None,
            "local": self.is_local, "gpu_name": self.gpu_name, "vram_mb": self.vram_mb,
            "usable": self.usable, "reason": self.reason, "external_busy": self.external_busy,
        }


def _local_slot(ts: TrainingSettings) -> Slot:
    from training.services import runner

    slot = Slot(key=GpuAssignment.LOCAL, node=None, name="this box")
    if not ts.pool_use_local_gpu:
        slot.reason = "taken out of the pool (Training settings)"
        return slot
    try:
        body = runner.health(ts, timeout=LOCAL_HEALTH_TIMEOUT)
    except Exception as exc:  # noqa: BLE001 - a down trainer is a state, not an error
        slot.reason = f"trainer not answering: {exc}"[:300]
        return slot
    gpu = body.get("gpu") or {}
    slot.gpu_name = gpu.get("name") or ""
    slot.vram_mb = gpu.get("total_mb")
    slot.boot_id = body.get("boot_id") or ""
    slot.versions = body.get("versions") or {}
    slot.external_busy = int(body.get("active") or 0) > 0
    slot.usable = True
    return slot


def _node_slot(node: BuildNode, ts: TrainingSettings, now) -> Slot:
    health = node.last_health or {}
    compute = health.get("compute") or {}
    trainer = compute.get("trainer") or {}
    slot = Slot(key=GpuAssignment.key_for(node), node=node, name=node.name,
                gpu_name=node.gpu_name, vram_mb=health.get("total_mem_mb"),
                boot_id=health.get("boot_id") or "", versions=trainer.get("versions") or {})
    fresh = timedelta(seconds=max(60, ts.pool_node_lost_after_s))
    if node.status != BuildNode.ACTIVE:
        slot.reason = "retired"
    elif not node.in_gpu_pool:
        slot.reason = "kept out of the GPU pool"
    elif node.last_status != BuildNode.OK:
        slot.reason = f"not answering: {node.last_error}"[:300] if node.last_error else "not answering"
    elif not node.can_compute:
        slot.reason = ("engine node (DeepStream engines and VMS bundles only)"
                       if health.get("role") == "engines" else "build-only node (no trainer)")
    elif node.last_seen_at is None or now - node.last_seen_at > fresh:
        slot.reason = "not seen recently (is the scheduler running?)"
    elif not trainer.get("reachable"):
        slot.reason = "its trainer is not answering"
    else:
        slot.usable = True
        slot.external_busy = int(trainer.get("active") or 0) > 0 or bool(health.get("busy"))
    return slot


def slots(ts: TrainingSettings | None = None) -> list[Slot]:
    """Every GPU of the pool with its current state: build nodes from their last
    health snapshot (kept fresh by :func:`refresh_nodes`), this box live."""
    ts = ts or TrainingSettings.load()
    now = timezone.now()
    pool = [_node_slot(n, ts, now) for n in BuildNode.objects.filter(status=BuildNode.ACTIVE)]
    pool.append(_local_slot(ts))
    return pool


def refresh_nodes() -> None:
    """Ping every active build node in parallel and store its health."""
    from training.services import buildnode

    nodes = list(BuildNode.objects.filter(status=BuildNode.ACTIVE))
    if not nodes:
        return

    def ping(node):
        try:
            buildnode.record_health(node)
        finally:
            connection.close()  # the thread's own DB connection

    with ThreadPoolExecutor(max_workers=min(8, len(nodes))) as pool:
        list(pool.map(ping, nodes))


# ── queueing ─────────────────────────────────────────────────────────────────


def _kind_for(row) -> str:
    from eval_pipelines.models import PipelineEvalRun
    from training.models import EvalRun, TrainingRun

    if isinstance(row, TrainingRun):
        return GpuJob.TRAIN
    if isinstance(row, EvalRun):
        return GpuJob.EVAL
    if isinstance(row, PipelineEvalRun):
        return GpuJob.PIPELINE_EVAL
    raise TypeError(f"{type(row).__name__} cannot run on the GPU pool")


def _jobs_for(row):
    ct = ContentType.objects.get_for_model(row)
    return GpuJob.objects.filter(content_type=ct, object_id=row.pk)


def active_job(row) -> GpuJob | None:
    """The row's pending or live pool job, if it has one."""
    return _jobs_for(row).filter(status__in=GpuJob.ACTIVE_STATUSES).first()


def owns(row) -> bool:
    """Whether the pool currently drives ``row`` (so nothing else should touch it)."""
    return _jobs_for(row).filter(status__in=GpuJob.ACTIVE_STATUSES).exists()


def describe_pin(pin: Pin) -> str:
    if pin is AUTO:
        return "any free GPU"
    if pin == LOCAL:
        return "this box"
    return f"build node {pin.name}"


def submit(row, *, resume: bool = False, pin: Pin = AUTO, prefer: BuildNode | None = None,
           priority: int = 0, min_vram_gb: int | None = None,
           gpus: tuple[int, int] = (1, 1)) -> GpuJob:
    """Queue ``row`` (a TrainingRun, EvalRun or PipelineEvalRun) on the pool.

    Sets the row to ``queued``. A row already waiting is re-queued with the new
    options (its old pending job is replaced); a row whose job is already on a
    GPU raises :class:`AlreadyRunning`. ``pin`` restricts it to one machine;
    ``prefer`` is a soft wish (a node whose caches are already warm).
    """
    kind = _kind_for(row)
    gmin, gmax = gpus
    if gmin != 1 or gmax != 1:
        raise ValueError("multi-GPU jobs are not supported yet")
    if pin not in (AUTO, LOCAL) and not isinstance(pin, BuildNode):
        raise TypeError(f"bad pin {pin!r}")
    with transaction.atomic():
        ct = ContentType.objects.get_for_model(row)
        for old in (GpuJob.objects.select_for_update()
                    .filter(content_type=ct, object_id=row.pk,
                            status__in=GpuJob.ACTIVE_STATUSES)):
            if old.status != GpuJob.PENDING:
                raise AlreadyRunning(
                    f"#{row.pk} is already on a GPU (GPU job #{old.pk}); pause or wait for it")
            old.status = GpuJob.CANCELLED
            old.finished_at = timezone.now()
            old.log("replaced")
            old.save(update_fields=["status", "finished_at", "events"])
        job = GpuJob(
            content_type=ct, object_id=row.pk, kind=kind,
            resume=bool(resume) and kind == GpuJob.TRAIN,
            priority=priority, min_vram_gb=min_vram_gb, gpus_min=gmin, gpus_max=gmax,
            pinned_node=pin if isinstance(pin, BuildNode) else None,
            pin_local=pin == LOCAL, prefer_node=prefer,
        )
        job.log("queued", where=describe_pin(pin), resume=job.resume)
        job.save()
        row.status = row.QUEUED
        row.last_error = ""
        row.save(update_fields=["status", "last_error"])
    transaction.on_commit(kick)
    return job


def kick() -> None:
    """Ask for a dispatch soon (a short job on "default"); the scheduler loop
    dispatches every few seconds anyway, so a failure here only costs latency."""
    try:
        import django_rq

        django_rq.get_queue("default").enqueue(
            "training.services.scheduler.dispatch", job_timeout=120, result_ttl=0)
    except Exception as exc:  # noqa: BLE001
        logger.warning("pool: could not request a dispatch: %s", exc)


def cancel(job: GpuJob) -> bool:
    """Cancel a pending job (a job on a GPU is stopped through its row: Pause)."""
    with transaction.atomic():
        job = GpuJob.objects.select_for_update().get(pk=job.pk)
        if job.status != GpuJob.PENDING:
            return False
        job.status = GpuJob.CANCELLED
        job.finished_at = timezone.now()
        job.log("cancelled")
        job.save(update_fields=["status", "finished_at", "events"])
        row = job.target
        if row is not None and row.status == row.QUEUED:
            row.status = row.CREATED
            row.save(update_fields=["status"])
    return True


# ── dispatch ─────────────────────────────────────────────────────────────────


def _previous_assignment(job: GpuJob) -> GpuAssignment | None:
    return job.assignments.filter(active=False).order_by("-created_at").first()


def _fits(job: GpuJob, slot: Slot) -> bool:
    if job.pin_local and not slot.is_local:
        return False
    if job.pinned_node_id and (slot.node is None or slot.node.pk != job.pinned_node_id):
        return False
    if job.min_vram_gb and slot.vram_mb is not None:
        # A "24 GB" card reports 24564 MiB; count in thousands, not 1024s.
        if slot.vram_mb < job.min_vram_gb * 1000:
            return False
    return True


def _choose(job: GpuJob, free: list[Slot], ts: TrainingSettings) -> Slot | None:
    cands = [s for s in free if _fits(job, s)]
    if not cands:
        return None
    prev = _previous_assignment(job)
    prev_key = prev.slot_key if prev else None

    def score(s: Slot):
        return (
            0 if job.prefer_node_id and s.node and s.node.pk == job.prefer_node_id else 1,
            0 if prev_key and s.key == prev_key else 1,
            1 if ts.pool_prefer_remote and s.is_local else 0,
            -(s.vram_mb or 0),  # the biggest (fastest) free GPU first
            s.name,
        )

    return min(cands, key=score)


def _waiting(row) -> bool:
    return row is not None and row.status == row.QUEUED


def _assign(job: GpuJob, row, slot: Slot) -> None:
    now = timezone.now()
    GpuAssignment.objects.create(
        job=job, node=slot.node, slot_key=slot.key,
        slot_name=f"{slot.name}{f' ({slot.gpu_name})' if slot.gpu_name else ''}",
        vram_mb=slot.vram_mb, boot_id=slot.boot_id,
    )
    job.status = GpuJob.STARTING
    job.started_at = job.started_at or now
    job.current_world = 1
    job.lease = ""
    job.heartbeat_at = now  # the worker has HEARTBEAT_STALE to pick it up
    job.log("dispatched", slot=slot.name, gpu=slot.gpu_name)
    job.save(update_fields=["status", "started_at", "current_world", "lease",
                            "heartbeat_at", "events"])
    row.node = slot.node
    row.save(update_fields=["node"])
    pk = job.pk
    transaction.on_commit(lambda: enqueue_worker(pk))


def enqueue_worker(job_pk: int, *, attach: bool = False) -> None:
    """Start (or, with ``attach``, re-attach) the worker that drives ``job_pk``."""
    import django_rq

    from training.jobs import JOB_TIMEOUT

    rq_job = django_rq.get_queue(GPU_QUEUE).enqueue(
        "training.scheduler_jobs.run_gpu_job", job_pk, attach=attach,
        job_timeout=JOB_TIMEOUT, result_ttl=24 * 3600, failure_ttl=7 * 24 * 3600,
    )
    GpuJob.objects.filter(pk=job_pk).update(rq_job_id=rq_job.id, heartbeat_at=timezone.now())


def dispatch() -> list[int]:
    """Give pending jobs free GPUs, highest priority first. Returns the job pks started.

    A job that fits nowhere free (pinned to a busy machine, needs a bigger GPU)
    does not hold up the jobs behind it.
    """
    ts = TrainingSettings.load()
    if ts.pool_paused:
        return []
    now = timezone.now()
    pending = (GpuJob.objects.filter(status=GpuJob.PENDING)
               .filter(Q(not_before__isnull=True) | Q(not_before__lte=now)))
    if not pending.exists():
        return []
    pool = slots(ts)  # health calls happen outside the transaction
    started: list[int] = []
    with transaction.atomic():
        with connection.cursor() as cursor:
            cursor.execute("SELECT pg_advisory_xact_lock(%s)", [LOCK_KEY])
        taken = set(GpuAssignment.objects.filter(active=True)
                    .values_list("slot_key", flat=True))
        free = [s for s in pool if s.free_for_pool and s.key not in taken]
        for job in (pending.select_related("content_type").select_for_update(skip_locked=True)
                    .order_by("-priority", "created_at")):
            row = job.target
            if not _waiting(row):
                # Paused, deleted, or finished by hand while it waited.
                job.status = GpuJob.CANCELLED
                job.finished_at = now
                job.log("dropped", reason="row is no longer queued"
                        if row is not None else "row deleted")
                job.save(update_fields=["status", "finished_at", "events"])
                continue
            if not free:
                break
            slot = _choose(job, free, ts)
            if slot is None:
                continue
            free.remove(slot)
            _assign(job, row, slot)
            started.append(job.pk)
    if started:
        logger.info("pool: dispatched job(s) %s", started)
    return started


# ── the end of a job ─────────────────────────────────────────────────────────


def _is_oom(text: str) -> bool:
    return any(marker in (text or "") for marker in _OOM_MARKERS)


def _requeue(job: GpuJob, row, *, note: str, resume: bool, not_before=None) -> None:
    job.status = GpuJob.PENDING
    job.resume = resume and job.kind == GpuJob.TRAIN
    job.not_before = not_before
    job.lease = ""
    if row is not None:
        row.status = row.QUEUED
        row.last_error = note
        row.finished_at = None
        row.save(update_fields=["status", "last_error", "finished_at"])


def finish(job_pk: int, outcome: str, error: str = "", *, lease: str | None = None) -> GpuJob | None:
    """Release a job's GPU and decide what happens next. Called by its worker.

    ``outcome``: ``ok``, ``cancelled``, ``error``, ``lost`` (its machine went
    away — resumed elsewhere), ``busy`` (its GPU turned out taken — retried after
    :data:`BUSY_BACKOFF`). A worker whose ``lease`` was handed to another (it was
    presumed dead and replaced) changes nothing.
    """
    requeued = False
    with transaction.atomic():
        job = GpuJob.objects.select_for_update().select_related("content_type").get(pk=job_pk)
        if lease is not None and job.lease and job.lease != lease:
            logger.warning("pool: job #%s finished by a stale worker (%s); ignored",
                           job.pk, outcome)
            return None
        if not job.is_active:
            return job
        now = timezone.now()
        released = list(job.assignments.filter(active=True))
        job.assignments.filter(active=True).update(active=False, released_at=now)
        where = ", ".join(a.slot_name or a.slot_key for a in released) or "?"
        row = job.target
        job.last_error = (error or "")[-4000:]

        if outcome == "ok":
            job.status = GpuJob.DONE
        elif outcome == "cancelled":
            job.status = GpuJob.CANCELLED
        elif outcome == "busy":
            _requeue(job, row, note=f"{where} was busy with another job; waiting for a GPU.",
                     resume=job.resume, not_before=now + timedelta(seconds=BUSY_BACKOFF))
            requeued = True
        elif outcome == "lost":
            if job.resets < job.max_resets:
                job.resets += 1
                _requeue(job, row, resume=True, note=(
                    f"Lost {where}: {error or 'it stopped answering'}. "
                    f"Resuming from the last checkpoint on the next free GPU "
                    f"(reset {job.resets} of {job.max_resets})."))
                requeued = True
            else:
                job.status = GpuJob.FAILED
                if row is not None:
                    row.status = row.ERROR
                    row.last_error = (f"Lost its machine {job.resets + 1} times; giving up. "
                                      f"Last: {error}")
                    row.finished_at = now
                    row.save(update_fields=["status", "last_error", "finished_at"])
        else:  # error
            small = any((a.vram_mb or 0) and a.vram_mb < SMALL_GPU_MB for a in released)
            if (_is_oom(error) and small and job.attempts < job.max_attempts
                    and (job.min_vram_gb or 0) < OOM_RETRY_VRAM_GB):
                job.attempts += 1
                job.min_vram_gb = OOM_RETRY_VRAM_GB
                _requeue(job, row, resume=True, note=(
                    f"Ran out of GPU memory on {where}; retrying on a GPU with "
                    f"≥{OOM_RETRY_VRAM_GB} GB."))
                requeued = True
            else:
                job.status = GpuJob.FAILED
        job.log(outcome, where=where, **({"error": error[-300:]} if error else {}))
        if not requeued:
            job.finished_at = now
            job.lease = ""
        job.save()
    if requeued or released:
        transaction.on_commit(kick)
    return job


# ── workers ──────────────────────────────────────────────────────────────────


def take_lease(job_pk: int, *, attach: bool) -> tuple[GpuJob, str] | tuple[None, None]:
    """Claim ``job_pk`` for the calling worker. ``(None, None)`` if it is no
    longer live (finished or requeued meanwhile)."""
    with transaction.atomic():
        job = GpuJob.objects.select_for_update().select_related("content_type").get(pk=job_pk)
        if job.status not in GpuJob.LIVE_STATUSES:
            return None, None
        lease = str(uuid.uuid4())
        job.lease = lease
        job.heartbeat_at = timezone.now()
        job.status = GpuJob.RUNNING
        job.log("re-attached" if attach else "started")
        job.save(update_fields=["lease", "heartbeat_at", "status", "events"])
    return job, lease


def heartbeat(job_pk: int, lease: str) -> bool:
    """Refresh the job's heartbeat. False when the lease has moved on."""
    return bool(GpuJob.objects.filter(pk=job_pk, lease=lease)
                .update(heartbeat_at=timezone.now()))


def _rq_waiting(job: GpuJob) -> bool:
    """Whether the job's RQ job is still queued (no worker has taken it yet)."""
    if not job.rq_job_id:
        return False
    try:
        import django_rq
        from rq.job import Job

        rq_job = Job.fetch(job.rq_job_id, connection=django_rq.get_connection(GPU_QUEUE))
        return rq_job.get_status() in ("queued", "deferred", "scheduled")
    except Exception:  # noqa: BLE001 - gone from Redis (it restarted): not waiting
        return False


def reconcile() -> dict:
    """Re-attach a worker to every live job whose worker died.

    A worker refreshes its job's heartbeat every :data:`HEARTBEAT_INTERVAL`; one
    silent for :data:`HEARTBEAT_STALE` is gone (a worker restart, this box
    rebooting). The new worker follows the run where it is — a run that kept
    training on a build node meanwhile loses nothing; one whose machine went too
    is resumed from its checkpoint (the worker reports it lost).
    """
    stale = timezone.now() - timedelta(seconds=HEARTBEAT_STALE)
    out = {}
    for job in GpuJob.objects.filter(status__in=GpuJob.LIVE_STATUSES).filter(
            Q(heartbeat_at__lt=stale) | Q(heartbeat_at__isnull=True)):
        if _rq_waiting(job):
            continue  # every gpu worker is busy; it has not been picked up yet
        with transaction.atomic():
            locked = GpuJob.objects.select_for_update().get(pk=job.pk)
            if locked.status not in GpuJob.LIVE_STATUSES or (
                    locked.heartbeat_at and locked.heartbeat_at >= stale):
                continue
            locked.lease = ""  # whoever had it can no longer finish it
            locked.heartbeat_at = timezone.now()
            locked.log("worker lost; re-attaching")
            locked.save(update_fields=["lease", "heartbeat_at", "events"])
        enqueue_worker(job.pk, attach=True)
        out[job.pk] = "re-attached"
        logger.warning("pool: job #%s lost its worker; re-attached", job.pk)
    return out


def tick() -> dict:
    """One scheduler loop pass: node health, reconcile, dispatch."""
    refresh_nodes()
    return {"reattached": reconcile(), "dispatched": dispatch()}


def overview() -> dict:
    """The pool at a glance — the Cluster page's data."""
    ts = TrainingSettings.load()
    pool = slots(ts)
    live = {a.slot_key: a for a in GpuAssignment.objects.filter(active=True)
            .select_related("job", "job__content_type")}
    out_slots = []
    for slot in pool:
        entry = slot.as_dict()
        a = live.get(slot.key)
        entry["job"] = _job_dict(a.job) if a else None
        out_slots.append(entry)
    pending = list(GpuJob.objects.filter(status=GpuJob.PENDING)
                   .select_related("content_type").order_by("-priority", "created_at"))
    recent = list(GpuJob.objects.exclude(status__in=GpuJob.ACTIVE_STATUSES)
                  .select_related("content_type").order_by("-finished_at")[:20])
    return {
        "settings": {"use_local_gpu": ts.pool_use_local_gpu, "paused": ts.pool_paused,
                     "prefer_remote": ts.pool_prefer_remote},
        "slots": out_slots,
        "queue": [_job_dict(j, position=i + 1) for i, j in enumerate(pending)],
        "recent": [_job_dict(j) for j in recent],
    }


def _job_dict(job: GpuJob, position: int | None = None) -> dict:
    row = job.target
    return {
        "id": job.pk, "kind": job.kind, "status": job.status, "priority": job.priority,
        "resume": job.resume, "resets": job.resets, "position": position,
        "object_id": job.object_id, "label": str(row) if row is not None else "(deleted)",
        "row_status": getattr(row, "status", None),
        "pin": ("this box" if job.pin_local else
                job.pinned_node.name if job.pinned_node_id else None),
        "min_vram_gb": job.min_vram_gb, "last_error": job.last_error[-500:],
        "created_at": job.created_at, "started_at": job.started_at,
        "finished_at": job.finished_at,
        "events": (job.events or [])[-10:],
    }
