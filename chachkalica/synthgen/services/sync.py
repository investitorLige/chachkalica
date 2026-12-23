"""Pull the run list and manifests from every node that serves synthetic runs.

Cheap when nothing changed: the node's run list carries a digest per run (size
and mtime of its manifest files), and a run is only fetched again when its
digest moves. Runs that vanish from a node are marked ``gone``, never deleted:
a migration or a rejection made on them is still worth seeing.
"""

from __future__ import annotations

import logging

from django.core.cache import cache
from django.db import transaction
from django.utils import timezone

from synthgen.models import SynthFrame, SynthRun
from synthgen.services import manifest, node as node_api
from training.models import BuildNode
from training.services.buildnode import BuildNodeError

log = logging.getLogger(__name__)

#: How old a sync may be before opening the list queues another.
STALE_SECONDS = 60
LOCK = "synthgen:sync:queued"

#: Manifest fields copied onto each frame row on every sync.
_FRAME_FIELDS = ["file", "index", "attrs", "metrics", "detections", "labels", "score",
                 "bucket", "width", "height", "prompt", "seed", "extra"]


def synth_nodes():
    return [n for n in BuildNode.objects.filter(status=BuildNode.ACTIVE) if node_api.has_synth(n)]


def sync_all(*, force: bool = False) -> dict:
    out = {"nodes": 0, "runs": 0, "updated": 0, "errors": []}
    for node in synth_nodes():
        out["nodes"] += 1
        try:
            res = sync_node(node, force=force)
            out["runs"] += res["runs"]
            out["updated"] += res["updated"]
        except BuildNodeError as exc:
            out["errors"].append(str(exc))
            log.warning("synth sync of %s failed: %s", node.name, exc)
    try:  # launched jobs: their state, and the run they made once they end
        from synthgen.services import launch

        out["jobs"] = launch.refresh_active()
    except Exception as exc:  # noqa: BLE001 - a job refresh must not fail the run sync
        log.warning("synth job refresh failed: %s", exc)
    cache.set("synthgen:last_sync", timezone.now().isoformat(), None)
    return out


def sync_node(node, *, force: bool = False) -> dict:
    listed = node_api.list_runs(node)
    hidden = set(SynthRun.objects.filter(node=node, hidden=True).values_list("folder", flat=True))
    seen = set(hidden)  # hidden runs are left exactly as they are, never marked gone
    updated = 0
    for entry in listed:
        folder = entry.get("id")
        if not folder or folder.startswith("preview_"):
            continue  # previews are shown from their job, not listed as runs
        if folder in hidden:
            continue
        seen.add(folder)
        run, _ = SynthRun.objects.get_or_create(node=node, folder=folder)
        run.image_count = int(entry.get("images") or 0)
        if not entry.get("has_manifest"):
            run.status = SynthRun.NO_MANIFEST
            run.problems = [f"missing {', '.join(entry.get('missing') or [])}"]
            run.title = run.title or entry.get("title") or ""
            run.synced_at = timezone.now()
            run.save()
            continue
        if not force and run.digest == entry.get("digest") and run.status != SynthRun.GONE:
            continue
        sync_run(run)
        updated += 1
    gone = SynthRun.objects.filter(node=node).exclude(folder__in=seen).exclude(status=SynthRun.GONE)
    gone.update(status=SynthRun.GONE)
    return {"runs": len(seen), "updated": updated}


def sync_run(run: SynthRun) -> SynthRun:
    """Fetch one run's manifest and store it, keeping our per-frame state."""
    body = node_api.get_run(run.node, run.folder)
    parsed = manifest.parse(body.get("run") or "", body.get("frames") or "")
    apply(run, parsed, digest=body.get("digest") or "")
    return run


@transaction.atomic
def apply(run: SynthRun, parsed: manifest.Parsed, *, digest: str = "") -> None:
    meta = parsed.meta
    run.meta = meta
    run.title = str(meta.get("title") or run.folder)[:255]
    run.summary = str(meta.get("summary") or "")
    run.notes = str(meta.get("notes") or "")
    run.scenario = str(meta.get("scenario") or "")[:128]
    try:
        run.round = int(meta["round"]) if meta.get("round") not in (None, "") else None
    except (TypeError, ValueError):
        run.round = None
    run.created_on = manifest.created_on(meta)
    run.known_at = manifest.known_at(meta)
    run.problems = parsed.problems
    run.status = SynthRun.AVAILABLE if parsed.frames else SynthRun.INVALID
    run.digest = digest
    run.synced_at = timezone.now()

    existing = {f.key: f for f in run.frames.all()} if run.pk else {}
    run.save()
    keep, create, update = set(), [], []
    for rec in parsed.frames:
        keep.add(rec["key"])
        row = existing.get(rec["key"])
        if row is None:
            create.append(SynthFrame(run=run, key=rec["key"], **{k: rec[k] for k in _FRAME_FIELDS}))
        else:
            for k in _FRAME_FIELDS:
                setattr(row, k, rec[k])
            update.append(row)
    SynthFrame.objects.bulk_create(create, batch_size=500)
    if update:
        SynthFrame.objects.bulk_update(update, _FRAME_FIELDS, batch_size=500)
    stale = [k for k in existing if k not in keep]
    if stale:
        run.frames.filter(key__in=stale).delete()
    recount(run)


def recount(run: SynthRun) -> None:
    counts = {b: 0 for b in ("missed", "low", "known", "failed", "unscored")}
    for bucket in run.frames.values_list("bucket", flat=True):
        counts[bucket] = counts.get(bucket, 0) + 1
    run.frame_count = sum(counts.values())
    run.missed, run.low, run.known, run.failed = (counts["missed"], counts["low"],
                                                  counts["known"], counts["failed"])
    run.save(update_fields=["frame_count", "missed", "low", "known", "failed"])


def queue_if_stale() -> bool:
    """Queue a sync unless one ran or was queued in the last minute."""
    if not cache.add(LOCK, 1, STALE_SECONDS):
        return False
    import django_rq

    from synthgen import jobs

    django_rq.get_queue("default").enqueue(jobs.sync_all_job)
    return True
