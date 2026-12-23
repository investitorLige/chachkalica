"""RQ task functions — the long operations run here, off the request path.

Each is a thin wrapper: flip the row to ``running``, call the service function,
then record the outcome (``ok``/``error`` + ``last_error``/``last_run_at``) on
the row. Failures are recorded AND re-raised, so they also land in django-rq's
failed-job registry (visible under /django-rq/ in the admin).

Admin actions and management commands enqueue these via ``django_rq``.
"""

import django_rq
from django.utils import timezone

from fleet.models import (
    Annotator, Dataset, DatasetInferenceRun, DatasetMeasureRun, GroundingSamRun, Project,
)
from fleet.services import dataset_inference as dataset_inference_svc
from fleet.services import datasets as datasets_svc
from fleet.services import grounding_sam as grounding_sam_svc
from fleet.services import measures as measures_svc
from fleet.services import merge as merge_svc
from fleet.services import overlap as overlap_svc
from fleet.services import provisioning, sync as sync_svc
from fleet.services import split as split_svc
from fleet.services.paths import source_root

# Fingerprinting reads and decodes every image (MD5 + a grayscale dhash) rather
# than trusting metadata, so cost scales with dataset size, not with how many
# duplicates actually exist. Measured cold-cache at ~26ms/image; the largest
# dataset on disk today (person_all, ~79k images) alone already takes ~35min,
# well past the queue's 900s DEFAULT_TIMEOUT. Sized with headroom for that to
# grow rather than the current count exactly.
PRUNE_INTRA_DUPLICATES_JOB_TIMEOUT = 3600
# prune_overlap_selection hashes nothing — the report page already decided which
# copies go — so its cost is one directory listing per dataset plus a backup copy
# per deletion. Sized off the intra-duplicate timeout anyway: copying tens of
# thousands of full-resolution frames to the backup dir is slow on its own.
PRUNE_OVERLAP_SELECTION_JOB_TIMEOUT = PRUNE_INTRA_DUPLICATES_JOB_TIMEOUT
# The check queued for every new dataset compares it against every other one,
# so the first run after an empty fingerprint cache hashes the whole source
# tree, not just the new dataset. Prints are cached as they are made (see
# overlap.fingerprint_dataset), so a run killed by this timeout still leaves the
# next one less to do; once warm, a check is a stat per image.
CHECK_DUPLICATES_JOB_TIMEOUT = 6 * 3600

# One model call per image, on a GPU shared with training and every other
# inference surface, and a run may cover thousands of images. The queue's 900s
# DEFAULT_TIMEOUT is nowhere near that; sized like the video inference job
# (videos.jobs.INFERENCE_JOB_TIMEOUT), doubled, because a dataset run's images
# are full-resolution frames and a person-crop pipeline runs the model several
# times per image.
DATASET_INFERENCE_JOB_TIMEOUT = 7200


def _mark_running(obj, action: str | None):
    if action is not None:
        obj.last_action = action
    obj.last_status = "running"
    obj.last_error = ""
    obj.last_run_at = timezone.now()
    obj.save()


def _mark_done(obj, status: str, error: str = ""):
    obj.last_status = status
    obj.last_error = error
    obj.last_run_at = timezone.now()
    obj.save()


def provision_annotator(annotator_id: int) -> dict:
    annotator = Annotator.objects.get(pk=annotator_id)
    _mark_running(annotator, "provision")
    try:
        result = provisioning.add_annotator(annotator)
    except Exception as exc:
        annotator.refresh_from_db()
        _mark_done(annotator, "error", str(exc))
        raise
    annotator.refresh_from_db()  # service updated token/status
    _mark_done(annotator, "ok", "")
    return result


def remove_annotator(annotator_id: int, purge: bool = False) -> dict:
    annotator = Annotator.objects.get(pk=annotator_id)
    if purge:
        # The row is deleted by the service, so there is nothing to record on it.
        return provisioning.remove_annotator(annotator, purge=True)

    _mark_running(annotator, "remove")
    try:
        result = provisioning.remove_annotator(annotator, purge=False)
    except Exception as exc:
        annotator.refresh_from_db()
        _mark_done(annotator, "error", str(exc))
        raise
    annotator.refresh_from_db()  # service set status -> retired
    _mark_done(annotator, "ok", "")
    return result


def setup_project(dataset_id: int, annotator_id: int) -> dict:
    """Create (or refresh) one annotator's project for a dataset + its webhook."""
    dataset = Dataset.objects.get(pk=dataset_id)
    annotator = Annotator.objects.get(pk=annotator_id)
    results = datasets_svc.setup_dataset(dataset, [annotator])
    result = results[0] if results else {"status": "no result"}

    # setup_dataset created/updated the Project row; record outcome on it.
    project = Project.objects.filter(annotator=annotator, dataset=dataset).first()
    if project:
        status = "error" if str(result.get("status", "")).startswith("skipped") else "ok"
        _mark_done(project, status, "" if status == "ok" else result.get("status", ""))
    return result


def setup_and_sync_project(dataset_id: int, annotator_id: int) -> dict:
    """Set up one annotator's project for a dataset, then sync it — in order.

    Running both in a single job guarantees the sync never races ahead of the
    Project row that setup creates. Both steps mark Project.last_status.
    """
    setup_result = setup_project(dataset_id, annotator_id)
    project = Project.objects.filter(annotator_id=annotator_id, dataset_id=dataset_id).first()
    if project and project.ls_project_id is not None:
        return sync_project(project.id)
    return setup_result


def apply_dataset_tags(dataset_id: int) -> dict:
    """Push a dataset's edited annotation tags onto its existing LS projects.

    Marks each ``Project`` row with the per-project outcome, so a container that
    was down (or an LS rejection) is visible on the Projects page rather than
    only in the job log.
    """
    dataset = Dataset.objects.get(pk=dataset_id)
    try:
        results = datasets_svc.apply_tags_to_projects(dataset)
    except RuntimeError as exc:
        # The edited sets no longer fit this dataset (a tag tied to a class its
        # classes.txt lacks) — nothing was pushed; say so on every project
        # rather than leave them "queued".
        for project in dataset.projects.all():
            _mark_done(project, "error", str(exc))
        raise

    by_username = {entry["username"]: entry for entry in results}
    for project in dataset.projects.select_related("annotator"):
        entry = by_username.get(project.annotator.username)
        if entry is None:
            continue
        status = entry["status"]
        ok = status == "updated"
        _mark_done(project, "ok" if ok else "error", "" if ok else status)
    return {"dataset": dataset.name, "projects": results}


def generate_grounding_sam_labels(run_id: int) -> dict:
    """Auto-label a dataset's unlabeled images via the Grounding SAM backend.

    The run row is updated (queued -> running -> ok/error) around the call;
    progress counters (images_processed/images_labeled/detections_written)
    are updated by the service itself as it works through each batch.
    """
    run = GroundingSamRun.objects.get(pk=run_id)
    run.status = GroundingSamRun.RUNNING
    run.started_at = timezone.now()
    run.save(update_fields=["status", "started_at"])
    try:
        result = grounding_sam_svc.generate_labels_for_dataset(
            run.dataset, confidence=run.confidence, run=run
        )
    except Exception as exc:
        run.status = GroundingSamRun.ERROR
        run.error = str(exc)
        run.finished_at = timezone.now()
        run.save(update_fields=["status", "error", "finished_at"])
        raise
    run.status = GroundingSamRun.OK
    run.finished_at = timezone.now()
    run.save(update_fields=["status", "finished_at"])
    return result


def measure_dataset_images(run_id: int) -> dict:
    """Measure every image in a dataset and cache the result beside it.

    Status transitions live here (queued -> running -> ok/error); the per-image
    counters are written by the service as it walks, so a long pass can be
    watched rather than only awaited. Nothing about this needs a model, a GPU or
    the trainer — it is a decode and a histogram per frame.
    """
    run = DatasetMeasureRun.objects.get(pk=run_id)
    run.status = DatasetMeasureRun.RUNNING
    run.started_at = timezone.now()
    run.save(update_fields=["status", "started_at"])
    try:
        result = measures_svc.measure_dataset(run.dataset, run=run)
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


def run_dataset_inference(run_id: int) -> dict:
    """Run a model over a dataset's images and record what it measured.

    Status transitions live here (queued -> running -> ok/error/cancelled) and
    the per-image progress + timing counters are written by the service as it
    goes, so the report can be watched while it runs.

    A cancel is not a failure: the operator pressed Stop, and the images already
    measured keep their numbers — the run lands on ``cancelled`` with whatever it
    got through.
    """
    run = DatasetInferenceRun.objects.select_related("trained_model").get(pk=run_id)
    run.status = DatasetInferenceRun.RUNNING
    run.started_at = timezone.now()
    run.last_error = ""
    run.save(update_fields=["status", "started_at", "last_error"])

    try:
        result = dataset_inference_svc.run_model_on_dataset(run)
    except Exception as exc:
        run.refresh_from_db()
        run.status = DatasetInferenceRun.ERROR
        run.last_error = str(exc)
        run.finished_at = timezone.now()
        run.save(update_fields=["status", "last_error", "finished_at"])
        raise

    run.refresh_from_db()
    run.status = (DatasetInferenceRun.CANCELLED if result["cancelled"]
                  else DatasetInferenceRun.OK)
    run.finished_at = timezone.now()
    run.save(update_fields=["status", "finished_at"])
    return result


# One shapely IoU per box pair per image; a few ms an image even when crowded,
# but a dataset can hold tens of thousands of images.
CONSENSUS_JOB_TIMEOUT = 3600


def build_consensus(dataset_id: int, participants: list[dict], iou_threshold: float) -> dict:
    """Combine several label sets of a dataset into ``target/<dataset>/_consensus/``.

    ``participants`` are ``{name, dir}`` pairs. The service imports scipy and
    shapely, so it is only loaded here, when a consensus is actually built.
    """
    from fleet.services import consensus as consensus_svc

    dataset = Dataset.objects.get(pk=dataset_id)
    try:
        report = consensus_svc.build_consensus(dataset, participants, iou_threshold)
    except Exception as exc:
        consensus_svc.write_status(dataset, "error", error=str(exc))
        raise
    return {"dataset": dataset.name, "totals": report["totals"]}


def merge_datasets(dataset_ids: list[int], new_name: str, classes: list[str] | None = None) -> dict:
    """Merge several datasets into a new dataset (images + merged classes.txt).

    ``classes`` are the class names to keep (None: the ones every dataset has).
    """
    datasets = list(Dataset.objects.filter(pk__in=dataset_ids))
    # Preserve a deterministic order (by name) regardless of pk ordering.
    datasets.sort(key=lambda d: d.name)
    return merge_svc.merge_datasets(datasets, new_name, classes)


def append_to_dataset(target_id: int, source_ids: list[int]) -> dict:
    """Add datasets' images and labels to an existing dataset (see merge.append_to_dataset)."""
    target = Dataset.objects.get(pk=target_id)
    sources = list(Dataset.objects.filter(pk__in=source_ids))
    return merge_svc.append_to_dataset(target, sources)


def split_dataset(
    dataset_id: int, left_name: str, right_name: str, left_percent: int, *, shuffle: bool
) -> dict:
    """Split a dataset into two new datasets by percentage, then delete the source."""
    dataset = Dataset.objects.get(pk=dataset_id)
    return split_svc.split_by_percentage(dataset, left_name, right_name, left_percent, shuffle=shuffle)


def enqueue_duplicate_check(dataset_id: int, recheck_peers: bool = True) -> None:
    """Flip a dataset (and every row sharing its folder) to "under review" and queue its check."""
    dataset = Dataset.objects.filter(pk=dataset_id).first()
    if dataset is None:
        return
    Dataset.objects.filter(name=dataset.name).update(dup_status=Dataset.DUP_REVIEWING, dup_error="")
    django_rq.get_queue("default").enqueue(
        check_dataset_duplicates, dataset_id, recheck_peers=recheck_peers,
        job_timeout=CHECK_DUPLICATES_JOB_TIMEOUT,
    )


def _record_dup_check(dataset: Dataset, status: str, summary: dict | None = None, error: str = ""):
    # By name: rows sharing a folder share its images, so they share the verdict.
    Dataset.objects.filter(name=dataset.name).update(
        dup_status=status, dup_summary=summary or {}, dup_error=error[:2000],
        dup_checked_at=timezone.now(),
    )


def overlap_names(summary: dict | None) -> set[str]:
    """Every dataset a check summary says shares images, kept-as-is ones included."""
    summary = summary or {}
    return {entry["name"] for key in ("overlaps", "kept_overlaps")
            for entry in summary.get(key, ())}


def dup_verdict(summary: dict, keep: bool) -> str:
    """The ``dup_status`` a check summary earns.

    Repeats inside the dataset make it "has duplicates" whether or not it also
    shares images; with none of its own but copies elsewhere it is "shared".
    A dataset marked "keep as is" still records what it has, but its verdict
    stays the operator's decision rather than changing colour again. Copies
    in kept-as-is datasets (``kept_overlaps``) don't count against anyone else.
    """
    if keep and (summary.get("intra_extra") or summary.get("overlaps")
                 or summary.get("kept_overlaps")):
        return Dataset.DUP_KEPT
    if not (summary.get("intra_extra") or summary.get("overlaps")):
        return Dataset.DUP_CLEAN
    return Dataset.DUP_FOUND if summary.get("intra_extra") else Dataset.DUP_SHARED


def check_dataset_duplicates(dataset_id: int, recheck_peers: bool = True) -> dict:
    """Look for duplicate images inside one dataset and shared with every other.

    Queued for each new dataset (``fleet.signals``) and after every prune. An
    overlap is symmetric, so the datasets this one overlapped before or overlaps
    now are re-checked too — a new dataset copying images out of another turns
    that one "has duplicates" as well, and a prune can clear both sides. Those
    follow-up checks pass ``recheck_peers=False`` so the ripple stops there.
    """
    dataset = Dataset.objects.filter(pk=dataset_id).first()
    if dataset is None:
        return {"status": "deleted"}
    previous = overlap_names(dataset.dup_summary)

    if dataset.storage_type != Dataset.LOCAL:
        _record_dup_check(dataset, Dataset.DUP_UNSUPPORTED, error="Only local datasets are checked.")
        return {"status": Dataset.DUP_UNSUPPORTED}
    if not (source_root() / dataset.name).is_dir():
        _record_dup_check(dataset, Dataset.DUP_UNSUPPORTED, error="No source folder on disk.")
        return {"status": Dataset.DUP_UNSUPPORTED}

    Dataset.objects.filter(name=dataset.name).update(dup_status=Dataset.DUP_REVIEWING, dup_error="")
    try:
        summary = overlap_svc.check_dataset(dataset)
    except Exception as exc:
        _record_dup_check(dataset, Dataset.DUP_ERROR, error=str(exc))
        raise

    _record_dup_check(dataset, dup_verdict(summary, dataset.dup_keep), summary)

    if recheck_peers:
        for name in sorted(previous | overlap_names(summary)):
            peer = Dataset.objects.filter(name=name).order_by("pk").first()
            if peer is not None:
                enqueue_duplicate_check(peer.pk, recheck_peers=False)
    return summary


def prune_overlap_selection(selection: dict[int, list[str]]) -> dict:
    """Delete the copies an operator marked for deletion on the overlap report.

    ``selection`` maps a dataset id to the image filenames to remove from it.
    Unlike the duplicate-detection jobs there is nothing to re-derive on the
    worker: re-hashing would produce a *different* set of matches from the one
    the operator looked at and agreed to, which is the opposite of what re-
    hashing is for elsewhere in this module. A dataset that has since been
    deleted, or a filename already gone, is skipped rather than failing the job,
    and so is a dataset marked "keep as is".
    """
    resolved = []
    for dataset_id, names in selection.items():
        dataset = Dataset.objects.filter(pk=dataset_id).first()
        if dataset is not None and not dataset.dup_keep:
            resolved.append((dataset, names))
    result = overlap_svc.prune_paths(resolved)
    for dataset, _names in resolved:
        enqueue_duplicate_check(dataset.pk)
    return result


def prune_intra_duplicates(dataset_id: int, min_similarity: float = overlap_svc.DEFAULT_SIMILARITY) -> dict:
    """Re-fingerprint one dataset and delete images ``min_similarity``% alike or more.

    Queued rather than run inline from the analytics page for the same reason
    as the analytics page's other long jobs: re-hashing every image can run
    long enough to hit the request timeout.
    """
    dataset = Dataset.objects.get(pk=dataset_id)
    if dataset.dup_keep:
        return {"skipped": "kept as is"}
    result = overlap_svc.prune_intra_duplicates(dataset, min_similarity)
    enqueue_duplicate_check(dataset.pk)
    return result


def prune_shared_with_others(dataset_id: int) -> dict:
    """Delete every image of one dataset that also exists in another dataset.

    Re-checked afterwards with its peers, so both sides' badges update.
    """
    dataset = Dataset.objects.get(pk=dataset_id)
    if dataset.dup_keep:
        return {"skipped": "kept as is"}
    result = overlap_svc.prune_shared_with_others(dataset)
    enqueue_duplicate_check(dataset.pk)
    return result


def sync_project(project_id: int) -> dict:
    project = Project.objects.get(pk=project_id)
    _mark_running(project, None)
    try:
        result = sync_svc.sync_project(project)
    except Exception as exc:
        project.refresh_from_db()
        _mark_done(project, "error", str(exc))
        raise
    errors = result.get("errors") or []
    _mark_done(project, "ok" if not errors else "warning", "; ".join(errors)[:1000])
    return result
