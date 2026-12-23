"""Signal handlers wiring Video/InferenceJob deletion to on-disk cleanup.

Mirrors ``training.signals``: deleting a :class:`~videos.models.Video` should
remove its file under ``videos_root``, and deleting an
:class:`~videos.models.InferenceJob` should remove its annotated output video.
``post_delete`` is used rather than a ``ModelAdmin`` override so cleanup also
fires when a row disappears by cascade — e.g. deleting a
:class:`training.TrainedModel` CASCADEs to its ``InferenceJob`` rows, which
never goes through ``InferenceJobAdmin``'s own delete flow. ``post_delete``
fires for single deletes, bulk "delete selected", and cascades alike, so this
is the one place that covers every deletion path. Cleanup never raises — a
filesystem hiccup must not roll back the row deletion.
"""

import logging

from django.conf import settings
from django.db import transaction
from django.db.models.signals import post_delete, post_save, pre_save
from django.dispatch import receiver

from videos.models import InferenceJob, Video, VideoEvalRun

logger = logging.getLogger(__name__)


@receiver(post_delete, sender=Video, dispatch_uid="video_cleanup")
def _video_deleted(sender, instance, **kwargs):
    try:
        if instance.filename:
            instance.path().unlink(missing_ok=True)
            from videos.services import playback

            playback.remove_copy(instance)
    except Exception:  # noqa: BLE001 - never let cleanup break the delete
        logger.exception("cleanup failed for Video #%s", instance.pk)


@receiver(post_delete, sender=InferenceJob, dispatch_uid="inference_job_cleanup")
def _inference_job_deleted(sender, instance, **kwargs):
    try:
        if instance.output_filename:
            instance.output_path().unlink(missing_ok=True)
    except Exception:  # noqa: BLE001
        logger.exception("cleanup failed for InferenceJob #%s", instance.pk)


@receiver(post_delete, sender=VideoEvalRun, dispatch_uid="video_eval_run_cleanup")
def _video_eval_run_deleted(sender, instance, **kwargs):
    try:
        from videos.services import video_eval

        video_eval.remove_outputs(instance)
    except Exception:  # noqa: BLE001
        logger.exception("cleanup failed for VideoEvalRun #%s", instance.pk)


def _auto_playback_copy() -> bool:
    return getattr(settings, "VIDEOS_AUTO_PLAYBACK_COPY", True)


@receiver(pre_save, sender=Video, dispatch_uid="video_remember_filename")
def _remember_filename(sender, instance, **kwargs):
    instance._filename_before_save = (
        Video.objects.filter(pk=instance.pk).values_list("filename", flat=True).first()
        if instance.pk else None)


@receiver(post_save, sender=Video, dispatch_uid="video_playback_copy")
def _queue_playback_copy(sender, instance, created, **kwargs):
    """Queue a browser-playable copy check whenever a clip gets a (new) file,
    however it arrived: download, upload, folder import. The job keeps clips a
    browser plays as they are and copies the rest: codecs a browser lacks, and
    clips with corrupt frames that stop Chrome with ``PIPELINE_ERROR_DECODE``
    (see :mod:`videos.services.playback`). Waits for the commit so the worker
    sees the row."""
    if not _auto_playback_copy() or instance.status != Video.READY or not instance.filename:
        return
    if not created and getattr(instance, "_filename_before_save", None) == instance.filename:
        return

    def enqueue():
        try:
            import django_rq

            from videos import jobs

            django_rq.get_queue("default").enqueue(
                jobs.make_playback_copies, [instance.pk], job_timeout=3600)
        except Exception:  # noqa: BLE001 - a queue hiccup must not fail the save
            logger.exception("could not queue a playback copy for Video #%s", instance.pk)

    transaction.on_commit(enqueue)
