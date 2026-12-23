"""RQ jobs for synthetic runs."""

from synthgen.models import SynthMigration
from synthgen.services import migrate, sync

#: A migration downloads every chosen frame over the LAN (~4 MB per 2048 px PNG).
MIGRATE_TIMEOUT = 4 * 3600


def sync_all_job(force: bool = False) -> dict:
    return sync.sync_all(force=force)


def sync_run_job(run_id: int) -> None:
    from synthgen.models import SynthRun

    sync.sync_run(SynthRun.objects.select_related("node").get(pk=run_id))


def migrate_job(migration_id: int) -> dict:
    m = migrate.run_migration(SynthMigration.objects.select_related("run__node").get(pk=migration_id))
    return {"copied": m.copied, "labelled": m.labelled, "unlabelled": m.unlabelled}


def migrate_export_job(migration_id: int) -> dict:
    """A migration with camera-style export. Its own name on purpose: a worker still on
    older code fails it loudly instead of copying clean renders as if no export was asked."""
    return migrate_job(migration_id)


def stage_train_job(job_pk: int) -> str:
    from synthgen.models import SynthJob
    from synthgen.services import training

    return training.stage(SynthJob.objects.select_related("node").get(pk=job_pk)).status
