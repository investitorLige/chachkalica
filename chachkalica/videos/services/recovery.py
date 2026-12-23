"""Video evals left behind by a worker that stopped.

A run's row says ``running`` (or ``queued``) for as long as its RQ job is
supposed to be working on it. When that job dies without reaching its own
error handler — RQ kills the work-horse at its timeout, a rebuild restarts the
worker, the machine resets — the row keeps saying so forever and nothing
works on it. :func:`recover` finds such rows (no queued job and no worker's
current job is theirs) and queues them again with ``resume=True``, which keeps
every clip already finished (and, for a node run, adopts the node's job if it
is still going).

:func:`watch` runs that every :data:`WATCH_INTERVAL` as a self-rescheduling RQ
job (``rqworker --with-scheduler`` runs it); every worker start calls
:func:`ensure_watching` so the chain is restarted after a restart or a flush.
"""

from __future__ import annotations

import logging
import time
from datetime import timedelta

from django.utils import timezone

logger = logging.getLogger(__name__)

RUN_JOB = "videos.jobs.run_video_eval"
WATCH_JOB = "videos.jobs.watch_video_evals"
#: Seconds between sweeps.
WATCH_INTERVAL = 5 * 60
#: Held while a next sweep is scheduled; lapses if the chain breaks, so the
#: next worker start schedules one again.
WATCH_KEY = "videos:video-eval-watch"
#: A row must look orphaned on two looks this far apart: rides out the instant
#: between a row being set to queued and its job reaching the queue, or a job
#: being dequeued and a worker taking it.
RECHECK_SECONDS = 10
#: Automatic resumes of one run before it is left as an error instead: a run
#: that keeps taking its worker down should not loop forever.
AUTO_RESUME_LIMIT = 5
_COUNT_KEY = "videos:video-eval-auto-resumes:{}"


def _queue():
    import django_rq

    return django_rq.get_queue("default")


def _run_id(job) -> int | None:
    try:
        if job is not None and job.func_name == RUN_JOB and job.args:
            return int(job.args[0])
    except Exception:  # noqa: BLE001 - an unreadable job is not ours
        pass
    return None


def live_run_ids(queue) -> set[int]:
    """Runs some RQ job is waiting to work on or working on right now."""
    from rq import Worker
    from rq.job import Job

    from datamachine.queues import all_of

    # Every front's queue: a run waiting on another front is not an orphan.
    queues = all_of(queue)
    ids = {_run_id(job) for q in queues for job in q.get_jobs()}
    # Deferred jobs too: a run chained behind another with depends_on waits in
    # the deferred registry, not the queue. Missing them, every sweep took
    # those runs for orphans and started them early, next to the job still
    # waiting for its turn (#46, #48, #50, 2026-12-14).
    job_ids = {i for q in queues for i in q.scheduled_job_registry.get_job_ids()}
    job_ids |= {i for q in queues for i in q.deferred_job_registry.get_job_ids()}
    for worker in Worker.all(connection=queue.connection):
        current = worker.get_current_job_id()
        if current:
            job_ids.add(current)
    for job in Job.fetch_many(list(job_ids), connection=queue.connection):
        ids.add(_run_id(job))
    ids.discard(None)
    return ids


def _candidates(queue) -> dict:
    from videos.models import VideoEvalRun

    rows = VideoEvalRun.objects.filter(status__in=[
        VideoEvalRun.QUEUED, VideoEvalRun.RUNNING, VideoEvalRun.CANCEL_REQUESTED])
    live = live_run_ids(queue)
    return {run.pk: run for run in rows if run.pk not in live}


def recover(queue=None, *, recheck: float = RECHECK_SECONDS) -> list[int]:
    """Queue every orphaned run again (resume). Returns the ids handled."""
    from videos import jobs
    from videos.models import VideoEvalRun

    queue = queue or _queue()
    first = _candidates(queue)
    if not first:
        return []
    if recheck:
        time.sleep(recheck)
    orphans = [run for pk, run in _candidates(queue).items() if pk in first]
    handled = []
    for run in orphans:
        run.refresh_from_db()
        if run.status == VideoEvalRun.CANCEL_REQUESTED:
            # Stop was pressed and nothing is left to see it.
            run.status = VideoEvalRun.CANCELLED
            run.finished_at = timezone.now()
            run.save(update_fields=["status", "finished_at"])
            logger.info("video eval #%s: orphaned while stopping; marked cancelled", run.pk)
            handled.append(run.pk)
            continue
        if run.status not in (VideoEvalRun.QUEUED, VideoEvalRun.RUNNING):
            continue
        key = _COUNT_KEY.format(run.pk)
        count = int(queue.connection.incr(key))
        queue.connection.expire(key, 30 * 24 * 3600)
        if count > AUTO_RESUME_LIMIT:
            run.status = VideoEvalRun.ERROR
            run.last_error = (f"Its worker stopped {count} times; not resumed again "
                              f"automatically. Resume it by hand once the cause is fixed.")
            run.finished_at = timezone.now()
            run.save(update_fields=["status", "last_error", "finished_at"])
            logger.error("video eval #%s: orphaned %d times; left as error", run.pk, count)
        else:
            run.status = VideoEvalRun.QUEUED
            run.save(update_fields=["status"])
            queue.enqueue(RUN_JOB, run.pk, resume=True,
                          job_timeout=jobs.VIDEO_EVAL_JOB_TIMEOUT)
            logger.warning("video eval #%s: its worker stopped; resumed automatically "
                           "(%d of %d)", run.pk, count, AUTO_RESUME_LIMIT)
        handled.append(run.pk)
    return handled


def forget(run_id: int) -> None:
    """Reset the automatic-resume count (a run resumed or re-run by hand)."""
    try:
        _queue().connection.delete(_COUNT_KEY.format(run_id))
    except Exception:  # noqa: BLE001
        pass


def schedule_next(queue=None) -> None:
    queue = queue or _queue()
    queue.connection.set(WATCH_KEY, "1", ex=WATCH_INTERVAL * 3)
    if not _watch_pending(queue):  # ensure_watching may have started one meanwhile
        queue.enqueue_in(timedelta(seconds=WATCH_INTERVAL), WATCH_JOB)


def _watch_pending(queue) -> bool:
    """Whether a sweep is scheduled or waiting in the queue (not one that is
    running: a worker that just started cannot tell a live sweep from one
    whose worker was killed, and a duplicate sweep is harmless)."""
    from rq.registry import ScheduledJobRegistry  # noqa: PLC0415

    ids = list(ScheduledJobRegistry(queue=queue).get_job_ids()) + list(queue.get_job_ids())
    for job in queue.job_class.fetch_many(ids, connection=queue.connection):
        if job is not None and job.func_name == WATCH_JOB:
            return True
    return False


def ensure_watching() -> None:
    """Start the sweep chain unless one is already scheduled. Safe to call from
    every worker start."""
    try:
        queue = _queue()
        # The key alone is not proof: a sweep killed mid-run (an OOM kill takes
        # the workers down together) leaves it set for up to 15 minutes with
        # nothing scheduled, and every worker starting in that window would
        # skip the restart — the chain then stays dead. Look for the job.
        if not _watch_pending(queue):
            queue.connection.delete(WATCH_KEY)
        if queue.connection.set(WATCH_KEY, "1", ex=WATCH_INTERVAL * 3, nx=True):
            # The first sweep soon: a restart is exactly when runs get orphaned.
            queue.enqueue_in(timedelta(seconds=60), WATCH_JOB)
    except Exception:  # noqa: BLE001 - never stop a worker from starting
        logger.exception("could not start the video eval watcher")


def watch() -> list[int]:
    """One sweep, then the next one scheduled — whatever the sweep did."""
    try:
        return recover()
    finally:
        try:
            schedule_next()
        except Exception:  # noqa: BLE001
            logger.exception("could not schedule the next video eval sweep")
