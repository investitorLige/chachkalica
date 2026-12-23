"""RQ task for downloading a video off the request path.

Mirrors :mod:`fleet.jobs`: flip the row to ``downloading``, run the download,
then record ``ready``/``error`` on the row. Failures are recorded AND re-raised
so they also land in django-rq's failed-job registry.
"""

import logging

from django.db import IntegrityError
from rq.timeouts import JobTimeoutException
from django.utils import timezone

from fleet.services.paths import videos_root
from videos.models import (
    FrameExtractionJob, InferenceJob, Video, VideoAnnotationProject, VideoEvalRun,
)
from videos.services import downloader, frame_extraction, inference, video_eval, video_labels

logger = logging.getLogger(__name__)

# The queue's DEFAULT_TIMEOUT is only 900s; a long/densely-sampled video can run
# past that, so extract_frames is always enqueued with job_timeout=JOB_TIMEOUT.
JOB_TIMEOUT = 1800

# Running a model over every frame + encoding the result is heavier than sampled
# frame extraction, so inference jobs get a longer budget.
INFERENCE_JOB_TIMEOUT = 3600

# A video eval walks every clip of a test set, so its budget is a test set's
# worth of inference jobs rather than one.
VIDEO_EVAL_JOB_TIMEOUT = 48 * 3600


def _unique_name(base: str, exclude_pk: int | None = None) -> str:
    """A ``Video.name`` derived from ``base`` that no other row uses."""
    base = base.strip() or "video"
    candidate = base
    n = 2
    while (
        Video.objects.filter(name=candidate).exclude(pk=exclude_pk).exists()
    ):
        candidate = f"{base} ({n})"
        n += 1
    return candidate


def download_video(video_id: int) -> dict:
    video = Video.objects.get(pk=video_id)
    video.status = Video.DOWNLOADING
    video.last_error = ""
    video.updated_at = timezone.now()
    video.save(update_fields=["status", "last_error", "updated_at"])

    quality = int(video.quality) if video.quality.isdigit() else None
    try:
        path = downloader.download(video.source_url, videos_root(), quality)
    except Exception as exc:
        video.refresh_from_db()
        video.status = Video.ERROR
        video.last_error = str(exc)
        video.save(update_fields=["status", "last_error", "updated_at"])
        raise

    video.refresh_from_db()
    video.filename = path.name
    video.name = _unique_name(path.stem, exclude_pk=video.pk)
    video.status = Video.READY
    video.last_error = ""
    try:
        video.save(update_fields=["filename", "name", "status", "last_error", "updated_at"])
    except IntegrityError:
        # Extremely unlikely race on the unique name — fall back to a pk suffix.
        video.name = f"{path.stem} #{video.pk}"
        video.save(update_fields=["filename", "name", "status", "last_error", "updated_at"])
    return {"filename": video.filename, "name": video.name}


def extract_frames(job_id: int) -> dict:
    job = FrameExtractionJob.objects.select_related("video").get(pk=job_id)
    job.status = FrameExtractionJob.RUNNING
    job.started_at = timezone.now()
    job.last_error = ""
    job.save(update_fields=["status", "started_at", "last_error"])

    classes = [line.strip() for line in job.classes_text.splitlines() if line.strip()]
    try:
        result = frame_extraction.extract_to_dataset(
            job.video, job.dataset_name, job.every_n_frames, job.max_frames_per_video,
            job.image_ext, classes,
            only_with_people=job.only_with_people,
            similarity_threshold=job.similarity_threshold,
        )
    except Exception as exc:
        job.refresh_from_db()
        job.status = FrameExtractionJob.ERROR
        job.last_error = str(exc)
        job.finished_at = timezone.now()
        job.save(update_fields=["status", "last_error", "finished_at"])
        raise

    job.refresh_from_db()
    job.status = FrameExtractionJob.OK
    job.frames_extracted = result["frames"]
    job.frames_dropped_similar = result.get("dropped_similar")
    job.frames_dropped_no_person = result.get("dropped_no_person")
    job.dataset_id = result["dataset_id"]
    job.finished_at = timezone.now()
    job.save(update_fields=[
        "status", "frames_extracted", "frames_dropped_similar", "frames_dropped_no_person",
        "dataset", "finished_at",
    ])
    return result


def run_inference(job_id: int) -> dict:
    job = InferenceJob.objects.select_related("video", "trained_model").get(pk=job_id)
    job.status = InferenceJob.RUNNING
    job.started_at = timezone.now()
    job.last_error = ""
    job.save(update_fields=["status", "started_at", "last_error"])

    try:
        result = inference.run_inference_on_video(job)
    except Exception as exc:
        job.refresh_from_db()
        job.status = InferenceJob.ERROR
        job.last_error = str(exc)
        job.finished_at = timezone.now()
        job.save(update_fields=["status", "last_error", "finished_at"])
        raise

    job.refresh_from_db()
    job.status = InferenceJob.OK
    job.frames_total = result["frames_total"]
    job.frames_processed = result["frames_processed"]
    job.finished_at = timezone.now()
    job.save(update_fields=["status", "frames_total", "frames_processed", "finished_at"])
    return result


def run_video_eval(run_id: int, resume: bool = False) -> dict:
    """Score a model over a video test set — see :mod:`videos.services.video_eval`.

    Status transitions live here (queued -> running -> ok/error/cancelled); the
    per-frame progress and per-clip results are written by the service as it
    goes. A cancel is not a failure: the clips already scored keep their files.
    """
    run = VideoEvalRun.objects.select_related("trained_model").get(pk=run_id)
    if run.status == VideoEvalRun.CANCEL_REQUESTED:
        # Stopped while still queued: nothing ran, nothing to keep.
        run.status = VideoEvalRun.CANCELLED
        run.finished_at = timezone.now()
        run.save(update_fields=["status", "finished_at"])
        return {"cancelled": True}
    run.status = VideoEvalRun.RUNNING
    run.started_at = timezone.now()
    run.last_error = ""
    run.save(update_fields=["status", "started_at", "last_error"])

    try:
        result = video_eval.run_video_eval(run, resume=resume)
    except JobTimeoutException:
        # Out of time is not a failure of the run: leave it running, and the
        # watcher (videos.services.recovery) resumes it from the clips it kept.
        logger.warning("Video eval %s hit its job timeout; the watcher will resume it",
                       run.pk)
        raise
    except Exception as exc:
        run.refresh_from_db()
        run.status = VideoEvalRun.ERROR
        run.last_error = str(exc)
        run.finished_at = timezone.now()
        run.save(update_fields=["status", "last_error", "finished_at"])
        raise

    run.refresh_from_db()
    run.status = VideoEvalRun.CANCELLED if result["cancelled"] else VideoEvalRun.OK
    run.finished_at = timezone.now()
    run.save(update_fields=["status", "finished_at"])
    from videos.services import recovery

    recovery.forget(run.pk)
    # Read the prediction files into the analytics cache now, so the first
    # visit to the alerts page does not wait for it.
    try:
        from videos.services import video_arrays

        video_arrays.warm(run)
    except Exception:  # noqa: BLE001 -- a cold cache only costs time later
        logger.exception("Video eval %s: could not warm the analytics cache", run.pk)
    return result


def watch_video_evals() -> list:
    """Resume video evals whose worker stopped; reschedules itself
    (see :mod:`videos.services.recovery`)."""
    from videos.services import recovery

    return recovery.watch()


def _mark(project: VideoAnnotationProject, status: str, error: str = "") -> None:
    project.last_status = status
    project.last_error = error
    project.last_run_at = timezone.now()
    project.save(update_fields=["last_status", "last_error", "last_run_at"])


def setup_video_annotation(project_id: int, base_url: str) -> dict:
    """Create/refresh a test set's Label Studio project for one annotator — see
    :func:`videos.services.video_labels.setup_project`."""
    project = VideoAnnotationProject.objects.select_related(
        "test_set", "annotator").get(pk=project_id)
    _mark(project, "running")
    try:
        result = video_labels.setup_project(project, base_url)
    except Exception as exc:
        _mark(project, "error", str(exc))
        raise
    _mark(project, "ok")
    return result


def sync_video_annotation(project_id: int) -> dict:
    """Pull a video annotation project's tracks into the label files."""
    project = VideoAnnotationProject.objects.select_related(
        "test_set", "annotator").get(pk=project_id)
    _mark(project, "syncing")
    try:
        summary = video_labels.sync_project(project)
    except Exception as exc:
        _mark(project, "error", str(exc))
        raise
    project.sync_summary = summary
    project.last_synced_at = timezone.now()
    project.save(update_fields=["sync_summary", "last_synced_at"])
    _mark(project, "ok")
    return summary


def make_playback_copies(video_ids: list[int]) -> dict:
    """Browser-playable copies for ``video_ids``, one after another (see
    :mod:`videos.services.playback`)."""
    from videos.services import playback

    outcome: dict[str, int] = {}
    failures = []
    for video in Video.objects.filter(pk__in=video_ids).order_by("pk"):
        try:
            result = playback.make_copy(video)
        except (RuntimeError, OSError) as exc:
            failures.append(str(exc))
            result = "failed"
        outcome[result] = outcome.get(result, 0) + 1
    return {**outcome, "failures": failures[:20]}


#: A test set's worth of frames decoded once and measured on the CPU.
MEASURE_JOB_TIMEOUT = 6 * 3600


def measure_video_eval(run_id: int, username: str) -> dict:
    """Frame-quality and box-visibility measures for one video eval against one
    annotator's labels — see :mod:`videos.services.video_measures`."""
    from videos.services import video_measures

    run = VideoEvalRun.objects.get(pk=run_id)
    try:
        return video_measures.measure(run, username)
    except Exception as exc:
        video_measures.mark_failed(run, username, str(exc))
        raise
