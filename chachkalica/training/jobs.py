"""RQ jobs for executing training runs.

Mirrors ``fleet.jobs``: an admin action enqueues one of these, the worker drives
the long-running work and updates the row's status as it goes. A single job owns
a whole run — it launches training on the trainer service, polls until the run
terminates, then ingests the results from the shared output directory.
"""

import logging
import time
from pathlib import Path

from django.utils import timezone
from rq.job import Dependency, Job

from training.models import EvalRun, ExportRun, TrainingRun
import requests

from training.services import (
    autoeval, buildnode, bundles, compute, crop_review, exports, ingest, label_fingerprint,
    runner,
)

logger = logging.getLogger(__name__)

POLL_INTERVAL = 10       # seconds between status checks
MAX_WAIT = 60 * 60 * 48  # give up after 48h

# A single run_training/run_eval job polls for the *whole* run (up to MAX_WAIT),
# so its RQ work-horse timeout must comfortably exceed MAX_WAIT. Otherwise RQ
# kills the poller mid-run (the queue DEFAULT_TIMEOUT is only minutes) and the
# row is stranded at "running" while training carries on in the trainer service.
# Enqueue every run_training/run_eval with job_timeout=JOB_TIMEOUT.
JOB_TIMEOUT = MAX_WAIT + 60 * 60  # poll window + an hour for launch/ingest


def depends_on(prev_job) -> Dependency | None:
    """``depends_on=`` for chaining a queued job onto ``prev_job``.

    The trainer service allows only one train/eval/pipeline job at a time (see
    ``friendy_chachkalica.service.MAX_CONCURRENT``) and rejects a second launch
    with a 409. RQ pulls jobs off one shared queue with several worker
    processes, so a batch enqueued back-to-back — the auto-eval scheduler
    after a training run, or a "Launch selected" bulk admin action — used to
    race each other for that single slot, with the loser's row landing on
    ``error`` ("launch failed: 409 ..."). Chain every job in a batch onto the
    one before it with this so a worker never even picks up job N+1 until job
    N's RQ call has actually returned.

    ``allow_failure=True``: the point is strict ordering, not gating later
    jobs on earlier ones succeeding — one bad run must not strand the rest of
    a batch. Guarded on ``isinstance(prev_job, Job)`` because ``Dependency``
    validates its ``jobs`` eagerly and raises on anything else; real
    ``queue.enqueue()`` always returns a ``Job``, but a caller with a stubbed
    queue (as in the test suite) does not, and that must not blow up the
    scheduling loop.
    """
    if not isinstance(prev_job, Job):
        return None
    return Dependency(jobs=[prev_job], allow_failure=True)


# ── build-node glue ─────────────────────────────────────────────────────────
# A row with a ``node`` runs on that build node (training.services.compute): its
# inputs are staged there before launch, its output is pulled back while it runs
# and collected at the end. ``runner`` already routes every trainer call to the
# node, so the poll loops below are the same loops either way.

#: How long a node job waits for the node's single slot before giving up — the
#: node may be busy with a job sent by another batch (or a TensorRT build).
NODE_BUSY_WAIT = 12 * 60 * 60
NODE_BUSY_POLL = 60

# ── GPU pool jobs (training.services.scheduler) ─────────────────────────────
# A job the pool started runs with ``scheduled=True``: instead of failing the
# row when its machine goes away, it raises TrainerLost and the scheduler resumes
# it from its last checkpoint on whatever GPU is free; a GPU that turns out busy
# raises SlotBusy and the job waits for another. ``attach=True`` follows a run
# that is already going (its previous worker died) without launching it again.

#: A pool job hands its GPU back after waiting this long for a busy trainer.
POOL_BUSY_WAIT = 120
POOL_BUSY_POLL = 15
#: A pool training run copies its output (checkpoints first of all) back from a
#: build node this often, so a machine that resets costs at most this much.
POOL_SYNC_INTERVAL = 90


class TrainerLost(RuntimeError):
    """The machine running a pool job stopped answering past the grace period,
    or answers with no record of the job (its trainer restarted)."""


class SlotBusy(RuntimeError):
    """A pool job's GPU is busy with work the pool did not start."""


def _where(obj) -> str:
    node = getattr(obj, "node", None)
    return f"build node {node.name}" if node is not None else "this box's trainer"


def _lost_grace() -> int:
    from training.models import TrainingSettings

    return TrainingSettings.load().pool_node_lost_after_s


def _poll(fetch, obj, state: dict) -> dict | None:
    """One status poll of a pool job. ``None`` while the trainer is not answering
    (inside the grace period); :class:`TrainerLost` once it has been silent too long."""
    try:
        status = fetch(obj)
    except (requests.ConnectionError, requests.Timeout, requests.HTTPError) as exc:
        resp = getattr(exc, "response", None)
        if resp is not None and resp.status_code < 500:
            raise  # a 4xx is a real answer (bad token, bad request), not an outage
        now = time.monotonic()
        state.setdefault("silent_since", now)
        grace = state.setdefault("grace", _lost_grace())
        silent = now - state["silent_since"]
        if silent >= grace:
            raise TrainerLost(f"{_where(obj)} stopped answering for {int(silent)} s "
                              f"({exc})") from exc
        logger.warning("%s #%s: %s not answering (%ds): %s", type(obj).__name__, obj.pk,
                       _where(obj), int(silent), exc)
        return None
    state.pop("silent_since", None)
    return status


def _fetch(fetch, obj, state: dict, scheduled: bool) -> dict | None:
    return _poll(fetch, obj, state) if scheduled else fetch(obj)


def _launch_failed(obj, exc: Exception, scheduled: bool, mark) -> None:
    """A launch (stage + start) that raised: for a pool job, a machine that is
    down or busy hands the job back to the scheduler; anything else is an error
    on the row. Always raises."""
    if scheduled:
        if isinstance(exc, (SlotBusy, TrainerLost)):
            raise exc
        down = isinstance(exc, (requests.ConnectionError, requests.Timeout)) or (
            isinstance(exc, compute.ComputeError)
            and ("unreachable" in str(exc) or "not answering" in str(exc)))
        if down:
            raise TrainerLost(f"{_where(obj)} could not take the job: {exc}") from exc
    mark(f"launch failed: {exc}")
    raise exc


def _stage(obj, yaml_path: str) -> None:
    if getattr(obj, "node_id", None):
        stats = compute.stage_yaml_job(obj.node, yaml_path, obj.output_dir)
        logger.info("%s #%s staged on %s: %s", type(obj).__name__, obj.pk, obj.node.name, stats)


def _launch(obj, launch, *, busy_wait: int | None = None, **kwargs):
    """``launch(obj, **kwargs)``, waiting out a busy trainer instead of failing on it.

    ``busy_wait`` (pool jobs): wait at most that long, then raise :class:`SlotBusy`
    so the job goes back to the queue. Otherwise a node job waits up to
    :data:`NODE_BUSY_WAIT` and a local one tries once.
    """
    if busy_wait is None and not getattr(obj, "node_id", None):
        return launch(obj, **kwargs)
    limit = NODE_BUSY_WAIT if busy_wait is None else busy_wait
    step = NODE_BUSY_POLL if busy_wait is None else POOL_BUSY_POLL
    waited = 0
    while True:
        try:
            return launch(obj, **kwargs)
        except requests.HTTPError as exc:
            busy = exc.response is not None and exc.response.status_code == 409
            if not busy:
                raise
            if waited >= limit:
                if busy_wait is not None:
                    raise SlotBusy(f"{_where(obj)} is busy with another job") from exc
                raise
            logger.info("%s #%s: %s busy, waiting", type(obj).__name__, obj.pk, _where(obj))
            time.sleep(step)
            waited += step


def _sync(obj, *, interval: int | None = None) -> compute.NodeSync:
    return compute.NodeSync(getattr(obj, "node", None), obj.output_dir, interval=interval)


def _collect(obj, *, release_after: bool = True) -> None:
    """Bring a node job's whole output home before anything reads it. No-op locally."""
    if getattr(obj, "node_id", None):
        _sync(obj).collect(release_after=release_after)


def _mark(run: TrainingRun, status: str, *, error: str = "", finished: bool = False):
    run.status = status
    run.last_error = error
    if finished:
        run.finished_at = timezone.now()
    run.save(update_fields=["status", "last_error", "finished_at"])


def run_training(run_id: int, resume: bool = False, *, scheduled: bool = False,
                 attach: bool = False) -> dict:
    """Drive one training run on its trainer (this box, or ``run.node``) to the end.

    ``scheduled``: a GPU-pool job — a machine that goes away raises
    :class:`TrainerLost` (the pool resumes the run elsewhere) instead of failing
    the row. ``attach``: follow a run that is already going (the worker that
    started it died) without staging or launching anything.
    """
    run = TrainingRun.objects.get(pk=run_id)
    # people_detect_first runs train in two stages: until an operator approves
    # the person crops, a launch (fresh or resume) only builds them and parks
    # the run at awaiting_review. See training.services.crop_review.
    if run.crops_approved_at is None and crop_review.needs_review(run):
        return run_crop_stage(run, scheduled=scheduled, attach=attach)
    if not attach:
        run.status = TrainingRun.RUNNING
        run.started_at = timezone.now()
        run.last_error = ""
        run.save(update_fields=["status", "started_at", "last_error"])

    sync = _sync(run, interval=POOL_SYNC_INTERVAL if scheduled else None)
    if not attach:
        try:
            _stage(run, run.config_yaml_path)
            _launch(run, runner.launch, busy_wait=POOL_BUSY_WAIT if scheduled else None,
                    resume=resume)
        except Exception as exc:  # noqa: BLE001 - surface launch failures to the row
            _launch_failed(run, exc, scheduled, lambda msg: _mark(
                run, TrainingRun.ERROR, error=msg, finished=True))

    waited = 0
    poll_state: dict = {}
    while waited < MAX_WAIT:
        # A "Pause run" admin action sets this row to paused and asks the
        # trainer to stop out-of-band; check for that before trusting the
        # trainer's status, since a killed process reports as errored there.
        run.refresh_from_db(fields=["status"])
        if run.status == TrainingRun.PAUSED:
            # Keep the node's copy: a resume there then uploads almost nothing.
            sync.collect_quietly(release_after=False)
            return {"status": "paused"}
        sync.tick()
        status = _fetch(runner.fetch_status, run, poll_state, scheduled)
        if status is None:  # not answering, still inside the grace period
            time.sleep(POLL_INTERVAL)
            waited += POLL_INTERVAL
            continue
        state = status.get("status")
        if state == "ok":
            break
        if state == "error":
            sync.collect_quietly()
            _mark(run, TrainingRun.ERROR, error=status.get("log_tail", "")[-4000:], finished=True)
            return {"status": "error"}
        if state == "unknown":
            # Service has no record; trust the filesystem if the run finished.
            sync.collect_quietly(release_after=False)
            if ingest.is_complete(run.output_dir):
                break
            if scheduled:
                raise TrainerLost(f"{_where(run)} has no record of run #{run.pk} "
                                  f"(it restarted?)")
            _mark(run, TrainingRun.ERROR, error="trainer lost the run and no summary was written",
                  finished=True)
            return {"status": "error"}
        if attach and state == "running" and run.status != TrainingRun.RUNNING:
            run.status = TrainingRun.RUNNING
            run.save(update_fields=["status"])
        time.sleep(POLL_INTERVAL)
        waited += POLL_INTERVAL
    else:
        _mark(run, TrainingRun.ERROR, error="timed out waiting for the run to finish", finished=True)
        return {"status": "error"}

    return finalize_success(run)


def run_crop_stage(run: TrainingRun, *, scheduled: bool = False, attach: bool = False) -> dict:
    """Stage one of a reviewed run: build the person crops, then wait for review.

    Launches the trainer with ``crop_only`` (``run.py --crop-only``), polls it
    like a training run, and on success parks the row at ``awaiting_review`` —
    not finished, nothing ingested. The "Approve crops & train" admin action
    stamps ``crops_approved_at`` and re-queues :func:`run_training`, which then
    trains on the same cache. Any previous cache is discarded first so the
    review always shows what this launch produced. ``scheduled`` / ``attach``
    as in :func:`run_training`.
    """
    sync = _sync(run)
    if not attach:
        crop_review.discard_crops(run)
        run.status = TrainingRun.CROPPING
        run.started_at = timezone.now()
        run.finished_at = None
        run.last_error = ""
        run.save(update_fields=["status", "started_at", "finished_at", "last_error"])
        logger.info("run #%s: crop stage (review required before training)", run.pk)
        try:
            _stage(run, run.config_yaml_path)
            _launch(run, runner.launch, busy_wait=POOL_BUSY_WAIT if scheduled else None,
                    crop_only=True)
        except Exception as exc:  # noqa: BLE001 - surface launch failures to the row
            _launch_failed(run, exc, scheduled, lambda msg: _mark(
                run, TrainingRun.ERROR, error=f"crop stage {msg}", finished=True))

    waited = 0
    poll_state: dict = {}
    while waited < MAX_WAIT:
        run.refresh_from_db(fields=["status"])
        if run.status == TrainingRun.PAUSED:
            sync.collect_quietly(release_after=False)
            return {"status": "paused"}
        status = _fetch(runner.fetch_status, run, poll_state, scheduled)
        if status is None:
            time.sleep(POLL_INTERVAL)
            waited += POLL_INTERVAL
            continue
        state = status.get("status")
        if state == "unknown":
            sync.collect_quietly(release_after=False)
        if state == "ok" or (state == "unknown" and crop_review.crops_ready(run)):
            return finalize_crop_stage(run)
        if state == "error":
            sync.collect_quietly()
            _mark(run, TrainingRun.ERROR, error=status.get("log_tail", "")[-4000:], finished=True)
            return {"status": "error"}
        if state == "unknown":
            if scheduled:
                raise TrainerLost(f"{_where(run)} has no record of run #{run.pk}'s crop "
                                  f"stage (it restarted?)")
            _mark(run, TrainingRun.ERROR,
                  error="trainer lost the crop stage and no crops were written", finished=True)
            return {"status": "error"}
        time.sleep(POLL_INTERVAL)
        waited += POLL_INTERVAL
    _mark(run, TrainingRun.ERROR, error="timed out waiting for the crop stage", finished=True)
    return {"status": "error"}


def finalize_crop_stage(run: TrainingRun) -> dict:
    """Park a run whose crop stage finished at ``awaiting_review``. Shared with reconcile."""
    # The review reads the crops here. The node keeps its copy until training
    # finishes, so the approved training stage starts without re-uploading them.
    _collect(run, release_after=False)
    if not crop_review.crops_ready(run):
        _mark(run, TrainingRun.ERROR,
              error="crop stage exited cleanly but wrote no crops_ready.json", finished=True)
        return {"status": "error"}
    _mark(run, TrainingRun.AWAITING_REVIEW)
    logger.info("run #%s: crops ready, awaiting review", run.pk)
    return {"status": TrainingRun.AWAITING_REVIEW}


def finalize_success(run: TrainingRun) -> dict:
    """Ingest a finished run, mark it OK, and schedule test evals.

    The tail of a successful run — factored out so the reconcile sweep can
    finalize a run whose poller died before reaching here (see
    ``training.services.reconcile``).
    """
    try:
        _collect(run)
    except compute.ComputeError as exc:
        _mark(run, TrainingRun.ERROR, error=str(exc), finished=True)
        return {"status": "error"}
    summary = ingest.ingest_run(run)
    _mark(run, TrainingRun.OK, finished=True)

    if run.experiment_id and run.experiment.is_finetune:
        _auto_promote_finetune(run)

    # Best-effort: training succeeded, so an auto-eval hiccup must not fail the
    # run. Per-eval build errors are already captured on their EvalRun rows.
    try:
        queued = autoeval.schedule_test_evals(run)
    except Exception as exc:  # noqa: BLE001 - never let auto-eval flip an OK run
        run.last_error = f"training ok, but scheduling test evals failed: {exc}"
        run.save(update_fields=["last_error"])
        return {"status": "ok", "auto_eval_error": str(exc), **summary}
    return {"status": "ok", "auto_evals": queued, **summary}


def _auto_promote_finetune(run: TrainingRun) -> None:
    """Register the fine-tuned checkpoint as a new TrainedModel, no click needed.

    An ordinary experiment leaves promotion to the operator (they may be
    comparing several archs/datasets and only want the winner registered); a
    fine-tune run has exactly one architecture and one train dataset by
    construction (see ``training.services.finetune``), so there is exactly one
    RunResult to promote — the whole point of "Fine-tune model…" is getting a
    new model out the other end without an extra step. Skips a RunResult that
    recorded a training error (``ingest`` still creates the row so the failure
    is visible); never lets a promotion problem flip an otherwise-OK run to
    error — it's surfaced on ``last_error`` instead, same as an auto-eval hiccup.
    """
    from training.services import promote

    experiment = run.experiment
    for rr in run.run_results.filter(error=""):
        try:
            promote.promote_run_result(rr, name=experiment.name, parent_model=experiment.finetune_source)
        except Exception as exc:  # noqa: BLE001 - reported, not fatal to the run
            run.last_error = f"training ok, but auto-promote failed: {exc}"
            run.save(update_fields=["last_error"])


def _mark_eval(eval_run: EvalRun, status: str, *, error: str = "", finished: bool = False):
    eval_run.status = status
    eval_run.last_error = error
    if finished:
        eval_run.finished_at = timezone.now()
    eval_run.save(update_fields=["status", "last_error", "finished_at"])


def run_eval(eval_run_id: int, *, scheduled: bool = False, attach: bool = False) -> dict:
    """Drive one eval through the trainer service's /eval. ``scheduled`` /
    ``attach`` as in :func:`run_training` (a lost eval simply runs again)."""
    eval_run = EvalRun.objects.get(pk=eval_run_id)
    sync = _sync(eval_run)
    if not attach:
        eval_run.status = EvalRun.RUNNING
        eval_run.started_at = timezone.now()
        eval_run.last_error = ""
        eval_run.save(update_fields=["status", "started_at", "last_error"])
        label_fingerprint.record(eval_run)
        try:
            _stage(eval_run, eval_run.request_yaml_path)
            _launch(eval_run, runner.launch_eval,
                    busy_wait=POOL_BUSY_WAIT if scheduled else None)
        except Exception as exc:  # noqa: BLE001
            _launch_failed(eval_run, exc, scheduled, lambda msg: _mark_eval(
                eval_run, EvalRun.ERROR, error=msg, finished=True))

    waited = 0
    poll_state: dict = {}
    while waited < MAX_WAIT:
        status = _fetch(runner.fetch_eval_status, eval_run, poll_state, scheduled)
        if status is None:
            time.sleep(POLL_INTERVAL)
            waited += POLL_INTERVAL
            continue
        state = status.get("status")
        if state == "ok":
            break
        if state == "error":
            sync.collect_quietly()
            _mark_eval(eval_run, EvalRun.ERROR, error=status.get("log_tail", "")[-4000:],
                       finished=True)
            return {"status": "error"}
        if state == "unknown":
            sync.collect_quietly(release_after=False)
            if ingest.eval_is_complete(eval_run.output_dir):
                break
            if scheduled:
                raise TrainerLost(f"{_where(eval_run)} has no record of eval #{eval_run.pk} "
                                  f"(it restarted?)")
            _mark_eval(eval_run, EvalRun.ERROR, error="trainer lost the eval and wrote no result",
                       finished=True)
            return {"status": "error"}
        time.sleep(POLL_INTERVAL)
        waited += POLL_INTERVAL
    else:
        _mark_eval(eval_run, EvalRun.ERROR, error="timed out waiting for eval", finished=True)
        return {"status": "error"}

    return finalize_eval_success(eval_run)


def finalize_eval_success(eval_run: EvalRun) -> dict:
    """Ingest a finished eval and mark it OK. Shared with the reconcile sweep."""
    try:
        _collect(eval_run)
    except compute.ComputeError as exc:
        _mark_eval(eval_run, EvalRun.ERROR, error=str(exc), finished=True)
        return {"status": "error"}
    summary = ingest.ingest_eval(eval_run)
    _mark_eval(eval_run, EvalRun.OK, finished=True)
    return {"status": "ok", **summary}


def _mark_pipeline(pe, status: str, *, error: str = "", finished: bool = False):
    pe.status = status
    pe.last_error = error
    if finished:
        pe.finished_at = timezone.now()
    pe.save(update_fields=["status", "last_error", "finished_at"])


def build_box_measures(run_id: int) -> dict:
    """Measure a label set's boxes in the trainer, then record what it found.

    Same shape as :func:`run_eval` — launch, poll, finalize — because it is the
    same kind of work: a spawned trainer job whose progress the app can only
    learn by asking. The measurements themselves land in the sidecar next to the
    labels; the counters copied onto the row are just so the pass can be watched.
    """
    from fleet.models import DatasetMeasureRun

    run = DatasetMeasureRun.objects.get(pk=run_id)
    run.status = DatasetMeasureRun.RUNNING
    run.started_at = timezone.now()
    run.save(update_fields=["status", "started_at"])
    try:
        runner.launch_measures(run.pk, run.request_yaml_path)
        waited = 0
        while waited < MAX_WAIT:
            time.sleep(POLL_INTERVAL)
            waited += POLL_INTERVAL
            status = runner.fetch_measures_status(run.pk)
            progress = status.get("progress") or {}
            if progress:
                run.images_total = progress.get("images", run.images_total)
                run.images_processed = progress.get("images_done", run.images_processed)
                run.boxes_measured = progress.get("boxes", run.boxes_measured)
                run.boxes_without_person = progress.get(
                    "without_person", run.boxes_without_person)
                run.save(update_fields=["images_total", "images_processed",
                                        "boxes_measured", "boxes_without_person"])
            # The trainer's vocabulary is running / ok / error, plus unknown
            # when it has no record of the job at all (see service.py's
            # _job_status and runner.fetch_measures_status). Polling for
            # "finished"/"failed" -- names it never emits -- meant a finished
            # pass span out the full MAX_WAIT and a *failed* one did too, then
            # fell through to the OK below: a failure reported as a success,
            # 48 hours late. Mirrors run_eval above, which had it right.
            state = status.get("status")
            if state == "ok":
                break
            if state == "error":
                raise RuntimeError(
                    status.get("log_tail") or "the measuring pass failed; see the trainer log")
            if state == "unknown":
                # The trainer forgot the job (it keeps jobs in memory, so a
                # restart loses them). The sidecar is the product, so trust it
                # if it is there and fail loudly if it is not, rather than
                # treating a lost job as a completed one.
                from training.services import tag_analytics
                if tag_analytics.load_box_measures(run.labels_dir_snapshot):
                    break
                raise RuntimeError(
                    "the trainer lost this measuring pass and no measurements "
                    "were written; re-run it")
    except Exception as exc:
        run.status = DatasetMeasureRun.ERROR
        run.error = str(exc)
        run.finished_at = timezone.now()
        run.save(update_fields=["status", "error", "finished_at"])
        raise
    run.status = DatasetMeasureRun.OK
    run.finished_at = timezone.now()
    run.save(update_fields=["status", "finished_at"])
    return {"run": run.pk, "boxes": run.boxes_measured}


def measure_local_quality(run_id: int) -> dict:
    """Measure the neighbourhood of every box of one label set (CPU, this worker).

    The boxes come from the match table the run names; see
    :mod:`training.services.local_quality`.
    """
    from fleet.models import DatasetMeasureRun
    from training.services import local_quality, tag_analytics

    run = DatasetMeasureRun.objects.get(pk=run_id)
    run.status = DatasetMeasureRun.RUNNING
    run.started_at = timezone.now()
    run.save(update_fields=["status", "started_at"])
    try:
        table = tag_analytics.load_table(run.match_table_path)
        result = local_quality.measure_table(
            table, run.dataset.name, run.labels_dir_snapshot, run=run)
    except Exception as exc:
        run.status = DatasetMeasureRun.ERROR
        run.error = str(exc)
        run.finished_at = timezone.now()
        run.save(update_fields=["status", "error", "finished_at"])
        raise
    run.status = DatasetMeasureRun.OK
    run.finished_at = timezone.now()
    run.save(update_fields=["status", "finished_at"])
    return result


def run_pipeline_eval(pe_id: int, *, scheduled: bool = False, attach: bool = False) -> dict:
    """Drive one chachak pipeline eval through the trainer service's /pipeline.
    ``scheduled`` / ``attach`` as in :func:`run_training`."""
    from eval_pipelines.models import PipelineEvalRun

    pe = PipelineEvalRun.objects.get(pk=pe_id)
    sync = _sync(pe)
    if not attach:
        pe.status = PipelineEvalRun.RUNNING
        pe.started_at = timezone.now()
        pe.last_error = ""
        pe.save(update_fields=["status", "started_at", "last_error"])
        label_fingerprint.record(pe)
        try:
            _stage(pe, pe.request_yaml_path)
            _launch(pe, runner.launch_pipeline, busy_wait=POOL_BUSY_WAIT if scheduled else None)
        except Exception as exc:  # noqa: BLE001
            _launch_failed(pe, exc, scheduled, lambda msg: _mark_pipeline(
                pe, PipelineEvalRun.ERROR, error=msg, finished=True))

    waited = 0
    poll_state: dict = {}
    while waited < MAX_WAIT:
        status = _fetch(runner.fetch_pipeline_status, pe, poll_state, scheduled)
        if status is None:
            time.sleep(POLL_INTERVAL)
            waited += POLL_INTERVAL
            continue
        state = status.get("status")
        if state == "ok":
            break
        if state == "error":
            sync.collect_quietly()
            _mark_pipeline(pe, PipelineEvalRun.ERROR, error=status.get("log_tail", "")[-4000:],
                           finished=True)
            return {"status": "error"}
        if state == "unknown":
            sync.collect_quietly(release_after=False)
            if ingest.pipeline_is_complete(pe.output_dir):
                break
            if scheduled:
                raise TrainerLost(f"{_where(pe)} has no record of pipeline eval #{pe.pk} "
                                  f"(it restarted?)")
            _mark_pipeline(pe, PipelineEvalRun.ERROR,
                           error="trainer lost the pipeline eval and wrote no result",
                           finished=True)
            return {"status": "error"}
        time.sleep(POLL_INTERVAL)
        waited += POLL_INTERVAL
    else:
        _mark_pipeline(pe, PipelineEvalRun.ERROR, error="timed out waiting for pipeline eval",
                       finished=True)
        return {"status": "error"}

    return finalize_pipeline_success(pe)


def finalize_pipeline_success(pe) -> dict:
    """Ingest a finished pipeline eval and mark it OK. Shared with reconcile."""
    try:
        _collect(pe)
    except compute.ComputeError as exc:
        _mark_pipeline(pe, pe.ERROR, error=str(exc), finished=True)
        return {"status": "error"}
    summary = ingest.ingest_pipeline_eval(pe)
    _mark_pipeline(pe, pe.OK, finished=True)
    return {"status": "ok", **summary}


# Each export job runs the primary export (ONNX/TRT) then, best-effort, a bundle —
# so its RQ job_timeout must cover both, not just runner.EXPORT_TIMEOUT/TRT_BUILD_TIMEOUT.
EXPORT_ONNX_JOB_TIMEOUT = runner.EXPORT_TIMEOUT + runner.BUNDLE_TIMEOUT + 60
EXPORT_TRT_JOB_TIMEOUT = runner.TRT_BUILD_TIMEOUT + runner.BUNDLE_TIMEOUT + 60


def _bundle_after_export(
    run: ExportRun, artifact_path: Path, *, fmt: str, precision: str = "auto",
    gpu_infer: bool = False,
):
    """Best-effort infer bundle next to ``artifact_path``, mirroring what
    ``TrainedModelAdmin._export_bundle`` used to do synchronously in the admin
    request. A bundle failure is recorded on ``run.bundle_error`` but does not
    fail the export itself — the primary artifact already exported fine.

    ``build_bundle_request`` is inside the guard too: it resolves checkpoint paths
    and reads the artifact's sidecar, so it can raise for the same environmental
    reasons the bundle call can, and a raise here used to escape the job entirely.
    """
    try:
        bundle_request = exports.build_bundle_request(run.model, artifact_path)
        if bundle_request is None:
            return
        bundle_dir = artifact_path.parent / f"{artifact_path.stem}-bundle"
        result = runner.export_bundle(
            bundle_request, bundle_dir, fmt=fmt, precision=precision, gpu_infer=gpu_infer
        )
    except Exception as exc:  # noqa: BLE001 - non-fatal, recorded on the row
        run.bundle_error = str(exc)
        return
    run.bundle_dir = result.get("bundle_dir", "")
    if gpu_infer and run.bundle_dir and not (Path(run.bundle_dir) / "infer_gpu.py").exists():
        # A trainer service predating this option accepts the request and ignores the field --
        # ExportBundleRequest is a plain pydantic model with no extra="forbid", so the POST
        # succeeds with 200 and the bundle simply lacks the script. Nothing additive can make
        # an old peer honour a flag it has never heard of, so the bundle on disk is the only
        # honest answer. Non-fatal: everything else about the export is fine.
        run.bundle_error = (
            "GPU inference was requested but the bundle has no infer_gpu.py -- the trainer "
            "service is older than this option. Redeploy it and re-export."
        )


def _finish_export(
    run: ExportRun, result: dict, *, fmt: str, precision: str = "auto",
    gpu_infer: bool = False,
) -> dict:
    """Run the post-export steps, then mark ``run`` terminal. Never raises.

    Everything here happens *after* the artifact is already on disk, so none of it
    may fail the export — but none of it may strand the row either. Both steps used
    to sit outside any guard: a raise from either left the row at ``RUNNING`` with
    an empty ``last_error`` forever (RQ logs the traceback, but nothing reads it
    back onto the row, and ``reconcile`` has no ExportRun handling), where the old
    synchronous admin action messaged every error to the operator. Failures are
    recorded on ``bundle_error`` — the row's non-fatal error channel — labelled by
    stage, since a missing pipeline sidecar and a missing bundle are different
    problems with the same non-fatal weight.
    """
    artifact_path = Path(run.output_path)
    problems = []
    run.bundle_error = ""  # a retried job reports this attempt, not the last one

    try:
        exports.export_pipeline_sidecar(run.model, artifact_path)
    except Exception as exc:  # noqa: BLE001 - non-fatal, recorded on the row
        problems.append(f"pipeline sidecar: {exc}")

    try:
        _bundle_after_export(
            run, artifact_path, fmt=fmt, precision=precision, gpu_infer=gpu_infer
        )
    except Exception as exc:  # noqa: BLE001 - belt and braces; the helper guards itself
        problems.append(f"bundle: {exc}")
    if run.bundle_error:
        problems.append(f"bundle: {run.bundle_error}")

    run.bundle_error = "; ".join(problems)
    run.status, run.result, run.finished_at = ExportRun.OK, result, timezone.now()
    run.save(update_fields=["status", "result", "bundle_dir", "bundle_error", "finished_at"])
    return result


def run_export_onnx(export_id: int) -> dict:
    """Export one checkpoint to ONNX, then sidecar + bundle it. See ``ExportRun``."""
    run = ExportRun.objects.get(pk=export_id)
    run.status, run.started_at = ExportRun.RUNNING, timezone.now()
    run.save(update_fields=["status", "started_at"])

    try:
        result = runner.export_onnx(run.checkpoint_path, run.output_path)
    except Exception as exc:  # noqa: BLE001 - surface service/network errors on the row
        run.status, run.last_error, run.finished_at = ExportRun.ERROR, str(exc), timezone.now()
        run.save(update_fields=["status", "last_error", "finished_at"])
        raise

    return _finish_export(run, result, fmt="onnx")


EXPORT_PT_BUNDLE_JOB_TIMEOUT = 300  # pure file I/O + hashing; no trainer/GPU round-trip


def run_export_pt_bundle(export_id: int) -> dict:
    """Package one checkpoint + its catalog/pipeline/training provenance into a
    self-contained ``.tar.gz``. See ``ExportRun`` / ``exports.build_pt_bundle``.

    Unlike ``run_export_onnx``/``run_export_trt`` there is no ``_finish_export``
    step afterward: the pipeline sidecar (and person-detector copy) are already
    folded into ``build_pt_bundle`` itself, staged inside the archive rather than
    written beside a loose artifact, so this job is just a status wrapper.
    """
    run = ExportRun.objects.get(pk=export_id)
    run.status, run.started_at = ExportRun.RUNNING, timezone.now()
    run.save(update_fields=["status", "started_at"])

    try:
        result = exports.build_pt_bundle(run.model, run.checkpoint_path, Path(run.output_path))
    except Exception as exc:  # noqa: BLE001 - surface service/network errors on the row
        run.status, run.last_error, run.finished_at = ExportRun.ERROR, str(exc), timezone.now()
        run.save(update_fields=["status", "last_error", "finished_at"])
        raise

    run.status, run.result, run.bundle_dir, run.finished_at = (
        ExportRun.OK, result, result["bundle_path"], timezone.now())
    run.save(update_fields=["status", "result", "bundle_dir", "finished_at"])
    return result


#: Engine build (≈1 min, longer for D-FINE AutoCast) + ONNX export + packaging.
EXPORT_TRITON_BUNDLE_JOB_TIMEOUT = 2 * 3600
#: The batch the DeepStream video evals build engines with (dsrunner.build's default).
EVAL_ENGINE_BATCH = 8


def triton_engine_name(trained_model, max_batch: int, node=None) -> str:
    """The engine store name for a bundle: the very engine the DeepStream evals
    run when the batch matches theirs, otherwise a sibling built from the same
    ONNX (an engine's batch profile is fixed when it is built)."""
    from videos.services import ds_eval

    base = ds_eval.model_name_for(trained_model)
    name = base if int(max_batch) == EVAL_ENGINE_BATCH else f"{base}_b{int(max_batch)}"
    # A node's engine is for that node's GPU: its own name, never the eval engine.
    return f"{name}_n{node.pk}" if node is not None else name


def triton_person_stage(trained_model, options: dict, max_batch: int) -> dict | None:
    """The bundle request's person stage for a model trained on a person pipeline
    (``people_detect_first`` / ``people_gate_full`` in its ``pipeline_metadata``),
    or None for a whole-frame model: ``{pipeline, detector, regions}`` as
    ``deepstream/dsrunner/bundle.py`` takes them. The detector is the model's own
    (``options['detector_checkpoint']`` overrides it), at the DeepStream evals'
    floor, and its engine is the evals' when the batch matches theirs."""
    from types import SimpleNamespace

    from videos.services import ds_eval

    meta = dict(trained_model.pipeline_metadata or {})
    pipeline = options.get("pipeline") or meta.get("pipeline") or ""
    if pipeline not in ds_eval.REGION_PIPELINES:
        return None
    checkpoint = (options.get("detector_checkpoint") or meta.get("detector_checkpoint")
                  or "").strip()
    if not checkpoint:
        raise RuntimeError(f"{trained_model.name} runs {pipeline} but names no person detector")
    name, onnx = ds_eval.ensure_detector_onnx(SimpleNamespace(detector_checkpoint=checkpoint))
    if int(max_batch) != EVAL_ENGINE_BATCH:
        name = f"{name}_b{int(max_batch)}"
    nms = meta.get("merge_nms_iou")
    return {
        "pipeline": pipeline,
        "detector": {"name": name, "onnx_path": str(onnx), "checkpoint": checkpoint,
                     "score_threshold": ds_eval.DETECTOR_SCORE_THRESHOLD},
        "regions": {
            "expand_ratio": float(meta.get("detector_expand_ratio") or 0.0),
            "min_box_size": float(meta.get("detector_min_box_size") or 0.0),
            "min_person_box_area": float(meta.get("detector_min_person_box_area") or 0.0),
            "merge_nms_iou": float(nms if nms is not None else ds_eval.MERGE_NMS_IOU),
        },
    }


def _triton_engine_on_node(run: ExportRun, node, onnx: Path, engine_name: str) -> dict:
    """Build the DeepStream engine on ``node`` (its GPU, DeepStream's TensorRT —
    ``buildnode/triton.py``) and unpack it into the engine store. Returns the
    node's build result."""
    from training.services import engines

    # The caller has checked triton_capability(node) already.
    meta = onnx.with_suffix(".meta.json")
    spec = {"kind": buildnode.TRITON_KIND, "name": engine_name, "precision": "auto",
            "max_batch": run.max_batch, "require_tensorrt": buildnode.DEEPSTREAM_TENSORRT}
    build_id = buildnode.submit_build(node, spec, {"model": onnx, "model_meta": meta})
    run.remote_build_id = build_id
    run.save(update_fields=["remote_build_id"])
    try:
        status = buildnode.wait(node, build_id)
        if status.get("status") != "ok":
            raise RuntimeError(
                f"build node {node.name} failed the engine build: "
                f"{status.get('error') or 'no error reported'}\n"
                f"{(status.get('log_tail') or '')[-2000:]}")
        repo = engines.repo_root()
        tarball = repo / f".{build_id}.tar.gz"
        try:
            buildnode.download_artifact(node, build_id, tarball)
            buildnode.extract_engine(tarball, repo, engine_name)
        finally:
            tarball.unlink(missing_ok=True)
    finally:
        buildnode.cleanup(node, build_id)
    return dict(status.get("result") or {})


def _triton_bundle_on_node(run: ExportRun, node, onnx: Path, engine_name: str,
                           bundle: dict) -> tuple[dict, dict]:
    """Build the engine AND the whole VMS bundle on ``node`` (an engine node on the
    DeepStream image: build kind ``triton_bundle``). The engine goes into the
    engine store like any node engine; the bundle lands at ``run.output_path``.
    Returns ``(manifest, node result)``."""
    from training.services import engines

    meta = onnx.with_suffix(".meta.json")
    spec = {"kind": buildnode.TRITON_BUNDLE_KIND, "name": engine_name, "precision": "auto",
            "max_batch": run.max_batch, "require_tensorrt": buildnode.DEEPSTREAM_TENSORRT,
            "bundle": bundle}
    build_id = buildnode.submit_build(node, spec, {"model": onnx, "model_meta": meta})
    run.remote_build_id = build_id
    run.save(update_fields=["remote_build_id"])
    try:
        status = buildnode.wait(node, build_id)
        if status.get("status") != "ok":
            raise RuntimeError(
                f"build node {node.name} failed the bundle build: "
                f"{status.get('error') or 'no error reported'}\n"
                f"{(status.get('log_tail') or '')[-2000:]}")
        repo = engines.repo_root()
        tarball = repo / f".{build_id}.tar.gz"
        try:
            buildnode.download_artifact(node, build_id, tarball)
            manifest = buildnode.extract_triton_bundle(
                tarball, repo, engine_name, Path(run.output_path))
        finally:
            tarball.unlink(missing_ok=True)
    finally:
        buildnode.cleanup(node, build_id)
    return manifest, dict(status.get("result") or {})


def run_export_triton_bundle(export_id: int) -> dict:
    """Package one checkpoint as a DeepStream/Triton bundle for the VMS team.

    ONNX from the trainer (cached in the engine store), engine + parser + configs
    + tarball from the ds-eval service (``deepstream/dsrunner/bundle.py``), on
    the TensorRT 10.16 that DeepStream 9.1 ships. See ``ExportRun.TRITON``.

    With ``run.node`` set the engine is built on that build node instead (for
    its GPU architecture) and pulled into the engine store under its own name.
    An engine node (DeepStream image, ``/health`` ``triton.bundle``) assembles
    the whole bundle itself; any other node returns just the engine and the
    bundle is assembled here around it.
    """
    from training.services import engines
    from videos.services import ds_eval

    run = ExportRun.objects.select_related("model", "node").get(pk=export_id)
    run.status, run.started_at = ExportRun.RUNNING, timezone.now()
    run.save(update_fields=["status", "started_at"])
    options = dict(run.options or {})
    node_result = None
    try:
        tm = run.model
        base = ds_eval.model_name_for(tm)
        engine_name = triton_engine_name(tm, run.max_batch, run.node)
        onnx = ds_eval.ensure_onnx_for(tm, base)
        bundle = {
            "model_name": options.get("model_name") or tm.name,
            "interval": int(options.get("interval") or 0),
            "threshold": options.get("threshold", 0.3),
            "title": tm.name,
            "source": {
                "trained_model_id": tm.pk, "trained_model": tm.name, "arch": tm.arch,
                "classes": list(tm.classes or []), "metrics": tm.metrics,
                "checkpoint_path": tm.checkpoint_path, "export_run_id": run.pk,
                **({"build_node": run.node.name} if run.node is not None else {}),
            },
        }
        person = triton_person_stage(tm, options, run.max_batch)
        if person is not None:
            if run.node is not None:
                raise RuntimeError(
                    f"{tm.name} runs {person['pipeline']}: person-pipeline bundles are built "
                    f"on the ds-eval GPU only so far (leave 'Build engine on' empty)")
            bundle.update(person)
            bundle["source"]["pipeline"] = person["pipeline"]
            bundle["source"]["detector_checkpoint"] = person["detector"]["checkpoint"]
        info = buildnode.triton_capability(run.node) if run.node is not None else {}
        if run.node is not None and not info.get("available"):
            raise RuntimeError(f"build node {run.node.name} cannot build DeepStream engines: "
                               f"{info.get('error') or 'not available'}")
        if info.get("bundle"):
            out = Path(run.output_path)
            bundle["stem"] = out.name[: -len(".tar.gz")] if out.name.endswith(".tar.gz") \
                else out.name
            manifest, node_result = _triton_bundle_on_node(run, run.node, onnx, engine_name, bundle)
        else:
            if run.node is not None:
                node_result = _triton_engine_on_node(run, run.node, onnx, engine_name)
            resp = requests.post(
                f"{ds_eval.base_url()}/bundles/build",
                json={
                    "onnx_path": str(onnx),
                    "engine_name": engine_name,
                    "repo": str(engines.repo_root()),
                    "max_batch": run.max_batch,
                    "output_path": run.output_path,
                    "use_existing": run.node is not None,
                    **bundle,
                },
                timeout=ds_eval.BUILD_TIMEOUT,
            )
            if resp.status_code != 200:
                raise RuntimeError(f"Triton bundle failed (HTTP {resp.status_code}): "
                                   f"{resp.text[:2000]}")
            manifest = resp.json()
        engines.record(manifest.pop("engine_meta"), trained_model=tm, used=True)
        if manifest.get("detector_engine_meta"):
            engines.record(manifest.pop("detector_engine_meta"), trained_model=None, used=True)
    except Exception as exc:  # noqa: BLE001 - surface service/network errors on the row
        run.status, run.last_error, run.finished_at = ExportRun.ERROR, str(exc), timezone.now()
        run.save(update_fields=["status", "last_error", "finished_at"])
        raise

    manifest.pop("files", None)  # every file's sha256 is in the bundle's MANIFEST.json
    if node_result is not None:
        manifest["build_node"] = {"node": run.node.name, **node_result}
    run.status, run.result, run.bundle_dir, run.finished_at = (
        ExportRun.OK, manifest, manifest["bundle_path"], timezone.now())
    run.precision = str((manifest.get("model") or {}).get("precision") or "")[:8]
    run.save(update_fields=["status", "result", "bundle_dir", "finished_at", "precision"])
    return manifest


def run_export_trt(export_id: int) -> dict:
    """Build one checkpoint's TensorRT engine, then sidecar + bundle it. See ``ExportRun``."""
    run = ExportRun.objects.get(pk=export_id)
    run.status, run.started_at = ExportRun.RUNNING, timezone.now()
    run.save(update_fields=["status", "started_at"])

    input_hw = tuple(run.input_hw) if run.input_hw else None
    try:
        result = runner.export_trt(
            run.checkpoint_path, run.output_path, precision=run.precision, input_hw=input_hw,
            min_batch=run.min_batch, opt_batch=run.opt_batch, max_batch=run.max_batch)
    except Exception as exc:  # noqa: BLE001 - surface service/network errors on the row
        run.status, run.last_error, run.finished_at = ExportRun.ERROR, str(exc), timezone.now()
        run.save(update_fields=["status", "last_error", "finished_at"])
        raise

    return _finish_export(
        run, result, fmt="engine", precision=run.precision, gpu_infer=run.gpu_infer
    )


# ── remote builds ────────────────────────────────────────────────────────────
#
# A remote export is the same operator intent as run_export_trt — "give me an
# engine and a bundle for this model" — but almost none of the same steps, which
# is why it is a separate job rather than a branch inside that one. The trainer
# writes its artifact onto a filesystem we share and we bundle it afterwards; a
# node shares nothing, so we ship it a graph and it hands back a finished bundle.
# What the two have in common is the ExportRun row, and that is enough.

# The ONNX export runs locally first, then the whole remote round trip.
EXPORT_REMOTE_JOB_TIMEOUT = (
    runner.EXPORT_TIMEOUT + buildnode.MAX_WAIT
    + buildnode.SUBMIT_TIMEOUT + buildnode.DOWNLOAD_TIMEOUT + 60
)


def _remote_graph(run: ExportRun) -> tuple[Path, bool]:
    """The ONNX to upload, and whether it is EfficientNMS-prepared.

    A node compiles without torch, which the DETR-family archs allow straight from
    their standard export but yolox/retinanet/fasterrcnn do not — those need their
    baked NMS replaced first, off the torch model. ``/export_trt_onnx`` decides
    which case applies and does the re-export when needed, so this always returns
    something the node can actually compile.
    """
    staging = exports.exports_root() / "_remote"
    staging.mkdir(parents=True, exist_ok=True)
    checkpoint = Path(run.checkpoint_path)

    if checkpoint.suffix.lower() != ".pt":
        # Already an exported graph. Only the passthrough archs can be sent as-is;
        # for the rest we have no checkpoint to re-export from, so let the node
        # refuse it with its own (clearer) message rather than guessing here.
        return checkpoint, False

    target = staging / f"{Path(run.output_path).stem}.trt.onnx"
    result = runner.export_trt_onnx(checkpoint, target)
    return Path(result["onnx_path"]), bool(result.get("prepared"))


def _remote_spec(run: ExportRun, graph: Path, prepared: bool) -> dict:
    """The build spec, with every path reduced to a name the node will accept."""
    request = exports.build_bundle_request(run.model, graph)
    if request is None:
        raise RuntimeError(
            f"{run.model.name} has no pipeline geometry to bundle (it was trained on "
            f"plain full frames), so there is nothing for a build node to assemble."
        )

    # The node resolves uploads by fixed basename; anything else in the request
    # would be a path on THIS machine that means nothing over there.
    request["model_checkpoint"] = "model.onnx"
    if isinstance(request.get("detector"), dict):
        # Never upload the detector: ours is models/people/best_ckpt.engine, an
        # engine compiled for this box's GPU, which is exactly the artifact that
        # cannot travel. The node compiles its own from the graph baked into its
        # image. This is the whole reason a remote bundle is usable at all.
        request["detector"] = {**request["detector"], "checkpoint": "builtin"}

    return {
        "name": Path(run.output_path).stem,
        "fmt": "engine",
        "precision": run.precision or "fp16",
        "gpu_infer": run.gpu_infer,
        "conf": request.get("score_threshold"),
        "input_hw": list(run.input_hw) if run.input_hw else None,
        "model_prepared": prepared,
        "request": request,
    }


def _finish_remote_export(run: ExportRun, bundle_dir: Path, status: dict) -> dict:
    """Mark a remote export done. The sibling of :func:`_finish_export`.

    Not a reuse of it: that one writes a pipeline sidecar beside a local artifact
    and then bundles it, and neither step applies here — the node already
    assembled the bundle, and the artifact only exists inside it.
    """
    result = dict(status.get("result") or {})
    result["node"] = run.node.name if run.node else None
    result["remote_build_id"] = run.remote_build_id

    run.bundle_dir = str(bundle_dir)
    run.output_path = str(bundle_dir / "models" / "model.engine")
    run.result = result
    run.status = ExportRun.OK
    run.finished_at = timezone.now()

    # `bundle_error` is added to update_fields only when there is something to report.
    # Listing it unconditionally would make every remote export write that column, clobbering
    # whatever a previous attempt left there -- a real behaviour change for exports that never
    # asked for the GPU extra. This is the one place in this feature that is not purely
    # additive, so it is built conditionally rather than appended.
    fields = ["bundle_dir", "output_path", "result", "status", "finished_at"]
    if run.gpu_infer and not (bundle_dir / "infer_gpu.py").exists():
        node_name = run.node.name if run.node else "the build node"
        run.bundle_error = (
            f"GPU inference was requested but {node_name} returned a bundle without "
            f"infer_gpu.py -- that node is older than this option, so its spec whitelist "
            f"dropped the flag. Update the node and re-export."
        )
        fields.append("bundle_error")

    run.save(update_fields=fields)
    return result


def run_export_remote(export_id: int) -> dict:
    """Build one model's engine + bundle on a remote node. See ``ExportRun.node``.

    Export the graph locally (CPU), upload it, wait, download the bundle, unpack
    it under ``bundles_root/<node>/``. The bundle is the deliverable — there is no
    loose artifact on this machine, because the engine inside it was compiled for
    the node's GPU and would not load here anyway.
    """
    run = ExportRun.objects.get(pk=export_id)
    run.status, run.started_at = ExportRun.RUNNING, timezone.now()
    run.save(update_fields=["status", "started_at"])

    node = run.node
    if node is None:
        run.status, run.last_error = ExportRun.ERROR, "no build node on this export run"
        run.finished_at = timezone.now()
        run.save(update_fields=["status", "last_error", "finished_at"])
        raise RuntimeError(run.last_error)

    build_id = ""
    try:
        graph, prepared = _remote_graph(run)
        meta = graph.with_suffix(".meta.json")
        if not meta.exists():
            raise RuntimeError(
                f"{graph.name} has no {meta.name} beside it; a node cannot compile a "
                f"graph without its Contract-B meta."
            )

        spec = _remote_spec(run, graph, prepared)
        build_id = buildnode.submit_build(
            node, spec, {"model": graph, "model_meta": meta})
        run.remote_build_id = build_id
        run.save(update_fields=["remote_build_id"])

        status = buildnode.wait(node, build_id)
        if status.get("status") != "ok":
            raise RuntimeError(
                f"build node {node.name} failed the build: "
                f"{status.get('error') or 'no error reported'}\n"
                f"{(status.get('log_tail') or '')[-2000:]}"
            )

        # Namespaced by node: an engine is only valid on the GPU that built it, so
        # which machine a bundle came from is part of what it IS, not metadata.
        destination = bundles.bundles_root() / node.name
        tarball = destination / f".{build_id}.tar.gz"
        try:
            buildnode.download_artifact(node, build_id, tarball)
            bundle_dir = buildnode.extract_bundle(tarball, destination)
        finally:
            tarball.unlink(missing_ok=True)
    except Exception as exc:  # noqa: BLE001 - surface node/network errors on the row
        run.status, run.last_error, run.finished_at = ExportRun.ERROR, str(exc), timezone.now()
        run.save(update_fields=["status", "last_error", "finished_at"])
        if build_id:
            buildnode.cleanup(node, build_id)
        raise

    buildnode.cleanup(node, build_id)
    return _finish_remote_export(run, bundle_dir, status)


def sweep_engines() -> dict:
    """Daily: delete DeepStream engines nobody used for the retention period,
    then schedule the next sweep — whatever this one did."""
    from training.services import engines

    try:
        return engines.sweep()
    finally:
        engines.schedule_next()
