"""The RQ job that drives one GPU-pool job (``gpu`` queue).

``run_gpu_job`` claims the :class:`~training.models.GpuJob` (a lease), keeps its
heartbeat fresh from a side thread, runs the ordinary ``training.jobs`` function
for the row in pool mode, and reports the outcome to
:func:`training.services.scheduler.finish`. See ``training.services.scheduler``
for why a lost machine or a dead worker never costs more than the time since the
last checkpoint.
"""

from __future__ import annotations

import logging
import threading
from types import SimpleNamespace

from django.db import connection

from training import jobs
from training.models import GpuJob
from training.services import scheduler

logger = logging.getLogger(__name__)


class _Heartbeat(threading.Thread):
    """Refreshes ``GpuJob.heartbeat_at`` while the job's worker is alive."""

    def __init__(self, job_pk: int, lease: str):
        super().__init__(daemon=True, name=f"gpu-job-{job_pk}-heartbeat")
        self.job_pk = job_pk
        self.lease = lease
        self._stop = threading.Event()

    def run(self) -> None:
        try:
            while not self._stop.wait(scheduler.HEARTBEAT_INTERVAL):
                try:
                    if not scheduler.heartbeat(self.job_pk, self.lease):
                        logger.warning("GPU job #%s: lease taken over by another worker",
                                       self.job_pk)
                        return
                except Exception as exc:  # noqa: BLE001 - retried next beat
                    logger.warning("GPU job #%s: heartbeat failed: %s", self.job_pk, exc)
        finally:
            connection.close()

    def stop(self) -> None:
        self._stop.set()


def _recover_checkpoint(job: GpuJob, row) -> None:
    """Before resuming a run that lost its machine: bring the newest checkpoint home.

    The machine it ran on keeps its disk through a reset. If it answers again,
    its copy of the output (written up to the moment it went down) beats the one
    synced here every few minutes — pull it, and stop anything of this run still
    going there, before staging the run onto its new GPU. If it does not answer,
    the copy here is what the run resumes from.
    """
    from training.services import compute, runner

    prev = scheduler._previous_assignment(job)
    if prev is None or prev.node is None or not getattr(row, "output_dir", ""):
        return
    old = SimpleNamespace(pk=row.pk, node=prev.node)
    try:
        runner.stop(old, grace=5)
    except Exception as exc:  # noqa: BLE001 - down is fine: nothing runs there then
        logger.info("GPU job #%s: could not reach %s to stop it: %s", job.pk, prev.node.name, exc)
        return
    try:
        compute.NodeSync(prev.node, row.output_dir).collect(release_after=False)
        logger.info("GPU job #%s: pulled the newest checkpoint back from %s",
                    job.pk, prev.node.name)
    except Exception as exc:  # noqa: BLE001
        logger.warning("GPU job #%s: resuming from the copy here; %s", job.pk, exc)


def _outcome(result: dict | None, row) -> tuple[str, str]:
    status = (result or {}).get("status")
    if status in ("ok", "awaiting_review"):
        return "ok", ""
    if status == "paused":
        return "cancelled", ""
    return "error", getattr(row, "last_error", "") or f"job ended with status {status!r}"


def run_gpu_job(job_pk: int, attach: bool = False) -> dict:
    job, lease = scheduler.take_lease(job_pk, attach=attach)
    if job is None:
        return {"status": "skipped", "reason": "job is no longer live"}
    beat = _Heartbeat(job.pk, lease)
    beat.start()
    outcome, error, result = "error", "", None
    try:
        row = job.target
        if row is None:
            outcome = "cancelled"
            return {"status": "cancelled", "reason": "row deleted"}
        if job.kind == GpuJob.TRAIN:
            if job.resume and not attach:
                _recover_checkpoint(job, row)
            result = jobs.run_training(row.pk, resume=job.resume, scheduled=True, attach=attach)
        elif job.kind == GpuJob.EVAL:
            result = jobs.run_eval(row.pk, scheduled=True, attach=attach)
        else:
            result = jobs.run_pipeline_eval(row.pk, scheduled=True, attach=attach)
        row.refresh_from_db()
        outcome, error = _outcome(result, row)
        return result
    except jobs.TrainerLost as exc:
        outcome, error = "lost", str(exc)
        return {"status": "lost", "error": error}
    except jobs.SlotBusy as exc:
        outcome, error = "busy", str(exc)
        return {"status": "busy", "error": error}
    except Exception as exc:
        outcome, error = "error", f"{type(exc).__name__}: {exc}"
        raise
    finally:
        beat.stop()
        try:
            scheduler.finish(job.pk, outcome, error, lease=lease)
        except Exception:  # noqa: BLE001 - reconcile re-attaches if this was lost
            logger.exception("GPU job #%s: could not record the outcome %s", job.pk, outcome)
