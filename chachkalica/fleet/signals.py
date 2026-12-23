"""Signal receivers for the fleet app.

Wired up from ``FleetConfig.ready()``.
"""

import logging

from django.conf import settings
from django.db import transaction
from django.db.models.signals import post_delete, post_save, pre_delete
from django.dispatch import receiver

from fleet.models import Dataset, Project
from fleet.services import datasets as datasets_svc

logger = logging.getLogger(__name__)


@receiver(pre_delete, sender=Project)
def delete_ls_project(sender, instance: Project, **kwargs):
    """Delete the matching Label Studio project before its row goes.

    Fires for every way a row is removed: the Projects page's delete action,
    a single-row delete, and the cascade from deleting its dataset or
    annotator. Best-effort — failures are logged, never raised, so a down
    container can't block the deletion.
    """
    try:
        entry = datasets_svc.teardown_project(instance)
    except Exception:  # noqa: BLE001 - never let cleanup block a delete
        logger.exception("Failed tearing down LS project for %s", instance)
        return
    logger.info(
        "project %s teardown: %s project=%s -> %s",
        instance, entry["username"], entry["project_id"], entry["status"],
    )


def _auto_duplicate_check() -> bool:
    return getattr(settings, "FLEET_AUTO_DUPLICATE_CHECK", True)


@receiver(post_save, sender=Dataset)
def queue_duplicate_check(sender, instance: Dataset, created: bool, **kwargs):
    """Queue the duplicate check for every newly added dataset, however it was added.

    Rows are created from the admin form, merges, splits, frame extraction,
    augmentation builds and management commands; hooking the save covers all of
    them. Every one of those writes the folder before creating the row, and the
    enqueue waits for the commit so the worker never looks for a row that
    isn't visible yet.
    """
    if not created or not _auto_duplicate_check():
        return
    from fleet import jobs

    transaction.on_commit(lambda: jobs.enqueue_duplicate_check(instance.pk))


@receiver(post_delete, sender=Dataset)
def recheck_after_dataset_delete(sender, instance: Dataset, **kwargs):
    """Re-check the datasets that overlapped a deleted one, so they stop citing it.

    Only once the folder's last row is gone — another row for the same folder
    still holds those images.
    """
    if not _auto_duplicate_check():
        return

    def recheck():
        from fleet import jobs

        if Dataset.objects.filter(name=instance.name).exists():
            return
        seen = set()
        for row in Dataset.objects.filter(
                dup_status__in=(Dataset.DUP_FOUND, Dataset.DUP_SHARED, Dataset.DUP_KEPT)).order_by("pk"):
            if row.name not in seen and instance.name in jobs.overlap_names(row.dup_summary):
                seen.add(row.name)
                jobs.enqueue_duplicate_check(row.pk, recheck_peers=False)

    transaction.on_commit(recheck)
