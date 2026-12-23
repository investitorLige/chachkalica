"""RQ tasks for the VLM section: downloading a video, and running a VLM over
a video or a dataset.

Mirrors :mod:`videos.jobs` — flip the row's status, do the work, record the
outcome. Failures are recorded AND re-raised so they also land in django-rq's
failed-job registry.
"""

import logging

from django.db import IntegrityError
from django.utils import timezone

from fleet.services.paths import vlm_videos_root
from videos.services import downloader
from vlm.models import (
    VlmCorrectionRun, VlmDatasetRun, VlmLabelReview, VlmModel, VlmRun, VlmVideo,
)
from vlm.services import (
    backend, dataset_runner, label_corrections, label_review, runner, videos as video_services,
)

logger = logging.getLogger(__name__)

# The "default" queue's DEFAULT_TIMEOUT is 900s. Downloads can exceed it, and a
# VLM run over a long video certainly will, so both are enqueued with an
# explicit job_timeout — the same per-call override videos.jobs already uses
# rather than standing up a second queue.
DOWNLOAD_JOB_TIMEOUT = 1800

# A VLM answer takes on the order of a second per frame, so an hour of footage
# sampled at 1 fps is already hours of work. Budget generously; the run stops
# early on its own when nobody is watching.
VLM_JOB_TIMEOUT = 6 * 3600


def _unique_name(base: str, exclude_pk: int | None = None) -> str:
    """A ``VlmVideo.name`` derived from ``base`` that no other row uses."""
    base = (base or "").strip() or "video"
    candidate = base
    n = 2
    while VlmVideo.objects.filter(name=candidate).exclude(pk=exclude_pk).exists():
        candidate = f"{base} ({n})"
        n += 1
    return candidate


def download_vlm_video(video_id: int) -> dict:
    video = VlmVideo.objects.get(pk=video_id)
    video.status = VlmVideo.DOWNLOADING
    video.last_error = ""
    video.save(update_fields=["status", "last_error", "updated_at"])

    quality = int(video.quality) if video.quality.isdigit() else None
    try:
        path = downloader.download(video.source_url, vlm_videos_root(), quality)
    except Exception as exc:
        video.refresh_from_db()
        video.status = VlmVideo.ERROR
        video.last_error = str(exc)
        video.save(update_fields=["status", "last_error", "updated_at"])
        raise

    video.refresh_from_db()
    video.filename = path.name
    video.name = _unique_name(path.stem, exclude_pk=video.pk)
    video.status = VlmVideo.READY
    video.last_error = ""
    try:
        video.save(update_fields=["filename", "name", "status", "last_error", "updated_at"])
    except IntegrityError:
        # Extremely unlikely race on the unique name — fall back to a pk suffix.
        video.name = f"{path.stem} #{video.pk}"
        video.save(update_fields=["filename", "name", "status", "last_error", "updated_at"])

    video_services.apply_probe(video)
    return {"filename": video.filename, "name": video.name}


def run_vlm_inference(run_id: int) -> dict:
    run = VlmRun.objects.select_related("video", "vlm_model").get(pk=run_id)
    run.status = VlmRun.RUNNING
    run.started_at = timezone.now()
    run.last_error = ""
    run.save(update_fields=["status", "started_at", "last_error"])

    try:
        result = runner.run_vlm_on_video(run)
    except Exception as exc:
        # Refresh before writing so a cancel requested mid-flight is not
        # clobbered by this error write — the ordering videos.jobs relies on too.
        run.refresh_from_db()
        run.status = VlmRun.ERROR
        run.last_error = str(exc)
        run.finished_at = timezone.now()
        run.save(update_fields=["status", "last_error", "finished_at"])
        raise

    run.refresh_from_db()
    run.status = VlmRun.CANCELLED if result["cancelled"] else VlmRun.OK
    run.finished_at = timezone.now()
    run.save(update_fields=["status", "finished_at"])
    return result


def run_vlm_on_dataset(run_id: int) -> dict:
    """Run one :class:`~vlm.models.VlmDatasetRun` to completion.

    The same shape as :func:`run_vlm_inference` — flip to running, do the work,
    record the outcome — and it shares that function's ``VLM_JOB_TIMEOUT``: a
    dataset of a few thousand images at a second an image is the same order of
    work as an hour of video at 1 fps. The difference is that nothing pauses
    this one, so the budget has to cover the whole dataset rather than however
    long someone keeps a tab open.
    """
    run = VlmDatasetRun.objects.select_related("dataset", "vlm_model").get(pk=run_id)
    run.status = VlmDatasetRun.RUNNING
    run.started_at = timezone.now()
    run.last_error = ""
    run.save(update_fields=["status", "started_at", "last_error"])

    try:
        result = dataset_runner.run_vlm_on_dataset(run)
    except Exception as exc:
        # Refresh before writing so a cancel requested mid-flight is not
        # clobbered by this error write — the ordering videos.jobs relies on too.
        run.refresh_from_db()
        run.status = VlmDatasetRun.ERROR
        run.last_error = str(exc)
        run.finished_at = timezone.now()
        run.save(update_fields=["status", "last_error", "finished_at"])
        raise

    run.refresh_from_db()
    run.status = VlmDatasetRun.CANCELLED if result["cancelled"] else VlmDatasetRun.OK
    run.finished_at = timezone.now()
    run.save(update_fields=["status", "finished_at"])
    return result


#: RQ functions whose jobs hold the GPU for as long as they run (the trainer's
#: training/eval pollers). A VLM eval queued while one of them is in flight
#: waits for it instead of loading a 31B model next to it.
_GPU_JOB_PREFIXES = ("training.jobs.",)


def gpu_jobs_in_flight(queue) -> list:
    """Running, queued and deferred training/eval jobs on ``queue``.

    There is one ``default`` queue served by several workers, so a plain
    enqueue does *not* wait behind a running training job -- an idle worker
    picks it up at once. Depending on these jobs is what puts it behind them.
    """
    from rq.job import Job

    ids = list(queue.started_job_registry.get_job_ids())
    ids += list(queue.deferred_job_registry.get_job_ids())
    ids += list(queue.job_ids)
    seen, found = set(), []
    for job in Job.fetch_many(ids, connection=queue.connection):
        if job is None or job.id in seen:
            continue
        seen.add(job.id)
        if (job.func_name or "").startswith(_GPU_JOB_PREFIXES):
            found.append(job)
    return found


def relaunch_dataset_run(run: VlmDatasetRun, queue, after=None) -> tuple:
    """Queue a fresh copy of ``run`` with the same snapshots and settings.

    A copy rather than a restart: the old row keeps its partial answers and
    its status, so a cancelled or failed run stays readable next to the new
    one. The copy waits for any training/eval job in flight (and for ``after``,
    the previous run of a batch, so a batch runs one at a time on the VLM
    backend). Returns ``(new run, its RQ job, the jobs it waits on)``.
    """
    from rq.job import Dependency

    new = VlmDatasetRun.objects.create(
        dataset=run.dataset,
        dataset_name_snapshot=run.dataset_name_snapshot,
        vlm_model=run.vlm_model,
        model_config_snapshot=run.model_config_snapshot,
        prompt_snapshot=run.prompt_snapshot,
        model_label_snapshot=run.model_label_snapshot,
        node=run.node,
        image_limit=run.image_limit,
        grade=run.grade,
        negation_aware=run.negation_aware,
        classes_snapshot=run.classes_snapshot,
        alias_map=run.alias_map,
        scored=run.scored,
        score_threshold=run.score_threshold,
        unlabeled_as_negative=run.unlabeled_as_negative,
        status=VlmDatasetRun.QUEUED,
    )
    waits = gpu_jobs_in_flight(queue)
    if after is not None:
        waits.append(after)
    dependency = Dependency(jobs=waits, allow_failure=True) if waits else None
    job = queue.enqueue(run_vlm_on_dataset, new.pk, depends_on=dependency,
                        job_timeout=VLM_JOB_TIMEOUT)
    return new, job, waits


def release_gpu_if_idle() -> bool:
    """Unload the backend's model when no VLM work is waiting for it.

    Label reviews come in bursts; reloading a 31B model between two batches
    queued back to back costs a minute, so the model only goes when nothing
    is left -- no review queued or running, and no video or dataset run in
    flight. A batch queued a moment later just loads it again.
    """
    busy = (
        VlmLabelReview.objects.filter(verify_status__in=[VlmLabelReview.QUEUED,
                                                         VlmLabelReview.RUNNING]).exists()
        or VlmLabelReview.objects.filter(reannotate_status__in=[VlmLabelReview.QUEUED,
                                                                VlmLabelReview.RUNNING]).exists()
        or VlmRun.objects.filter(status__in=[VlmRun.QUEUED, VlmRun.RUNNING]).exists()
        or VlmDatasetRun.objects.filter(status__in=[VlmDatasetRun.QUEUED,
                                                    VlmDatasetRun.RUNNING]).exists()
        or VlmCorrectionRun.objects.filter(status__in=[VlmCorrectionRun.QUEUED,
                                                       VlmCorrectionRun.RUNNING]).exists()
    )
    if busy:
        return False
    try:
        backend.unload()
    except Exception:  # noqa: BLE001 - freeing memory is a courtesy, not the job
        logger.exception("could not unload the VLM backend's model")
        return False
    return True


def verify_labels(review_ids: list[int], model_id: int) -> dict:
    """Ask one VLM how wrong each of these images' labels are, in order.

    Per-image failures land on their own row (``verify_error``) rather than
    ending the batch: one undecodable frame says nothing about the next.
    """
    model = VlmModel.objects.get(pk=model_id)
    done = errors = 0
    try:
        for review_id in review_ids:
            review = VlmLabelReview.objects.select_related("dataset").filter(pk=review_id).first()
            if review is None:
                continue
            review = label_review.verify(review, model)
            done += 1
            errors += review.verify_status == VlmLabelReview.ERROR
    finally:
        # A batch killed mid-way leaves its rest queued forever otherwise.
        VlmLabelReview.objects.filter(pk__in=review_ids, verify_status__in=[
            VlmLabelReview.QUEUED, VlmLabelReview.RUNNING]).update(
            verify_status=VlmLabelReview.ERROR, verify_error="the batch stopped before this frame")
        release_gpu_if_idle()
    return {"verified": done, "errors": errors}


def reannotate_labels(review_id: int, model_id: int) -> dict:
    """Replace one image's label file with a VLM's own boxes."""
    model = VlmModel.objects.get(pk=model_id)
    review = VlmLabelReview.objects.select_related("dataset").get(pk=review_id)
    try:
        review = label_review.reannotate(review, model)
    finally:
        release_gpu_if_idle()
    return {"status": review.reannotate_status, "error": review.reannotate_error}


def run_label_corrections(run_id: int) -> dict:
    """Ask a VLM for corrections to every annotated frame of one LS project."""
    run = VlmCorrectionRun.objects.select_related(
        "vlm_model", "project__annotator").get(pk=run_id)
    try:
        return label_corrections.run(run)
    except Exception as exc:
        run.status = VlmCorrectionRun.ERROR
        run.last_error = str(exc)[:2000]
        run.finished_at = timezone.now()
        run.save(update_fields=["status", "last_error", "finished_at"])
        raise
    finally:
        release_gpu_if_idle()
