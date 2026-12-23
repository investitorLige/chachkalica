"""Plan a delete, move a row's files into the trash, put them back, purge them.

The trash folder sits on the same filesystem as ``data/`` (by default
``data/.trash``), so moving a dataset of any size is one rename. Each delete
gets its own folder in there, ``<timestamp>-<batch>/``, holding every path it
moved; a ``TrashItem`` per path remembers where it came from.

Safety rules for a path to be moved:
* it exists and resolves inside the data root;
* it is not one of the configured roots (source, target, runs, videos, ...),
  nor a folder that contains one;
* it is not already in the trash;
* for a dataset, no other Dataset row that stays behind names the same folder
  (two rows may share a folder, one per admin section).
"""

import logging
import os
import shutil
import time
import uuid
from collections import defaultdict
from datetime import timedelta
from pathlib import Path

from django.conf import settings
from django.contrib.admin.utils import NestedObjects, get_deleted_objects
from django.db import router, transaction
from django.utils import timezone

from datamachine import organize
from trash import registry
from trash.models import TrashItem

logger = logging.getLogger(__name__)

SIZE_BUDGET_S = 4.0


def retention_days() -> int:
    return int(getattr(settings, "TRASH_RETENTION_DAYS", 7))


def data_root() -> Path:
    return Path(getattr(settings, "TRASH_DATA_ROOT", Path(settings.BASE_DIR) / "data")).resolve()


def trash_root() -> Path:
    return Path(getattr(settings, "TRASH_DIR", data_root() / ".trash")).resolve()


def _configured_roots() -> set[Path]:
    """Folders that hold many rows' files: never moved, nor anything above them."""
    roots = {data_root(), trash_root()}
    try:
        from fleet.services import paths as fp  # noqa: PLC0415

        for fn in (fp.source_root, fp.target_root, fp.videos_root, fp.vlm_videos_root,
                   fp.marketing_videos_root, fp.marketing_bundles_root):
            roots.add(fn())
        from training.models import TrainingSettings  # noqa: PLC0415
        from training.services.config_gen import _resolve  # noqa: PLC0415

        ts = TrainingSettings.load()
        for r in (ts.configs_root, ts.runs_root, ts.exports_root, ts.bundles_root):
            if r:
                roots.add(_resolve(r))
        from videos.services import inference, playback, video_eval  # noqa: PLC0415

        roots.update({inference.output_dir(), playback.playback_dir(), video_eval.evals_dir()})
        roots.add(fp.videos_root() / "inferred")
    except Exception:  # noqa: BLE001 - a missing optional root only means one less guard
        logger.exception("trash: could not list every configured root")
    return {Path(r).resolve() for r in roots}


def _inside(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def _norm(path: Path) -> Path:
    """Absolute, with every parent resolved but the last part kept: a symlink is
    moved as the link, never the folder it points at. ``..`` is collapsed first."""
    path = Path(os.path.normpath(path))
    return path.parent.resolve() / path.name


def refusal(path: Path, roots: set[Path] | None = None) -> str | None:
    """Why ``path`` may not be moved, or None if it may."""
    roots = roots if roots is not None else _configured_roots()
    data, bin_ = data_root(), trash_root()
    if not path.is_absolute():
        return "not an absolute path"
    resolved = _norm(path)
    if not _inside(resolved, data) or resolved == data:
        return "outside the data folder"
    if _inside(resolved, bin_):
        return "already in the trash"
    for r in roots:
        if resolved == r or _inside(r, resolved):
            return "a shared folder, not this row's own"
    return None


def tree_size(path: Path, deadline: float) -> tuple[int, bool]:
    """Bytes under ``path`` and whether the count finished before ``deadline``."""
    try:
        if not path.is_dir() or path.is_symlink():
            return path.lstat().st_size, True
    except OSError:
        return 0, True
    total, stack = 0, [str(path)]
    while stack:
        if time.monotonic() > deadline:
            return total, False
        try:
            with os.scandir(stack.pop()) as it:
                for e in it:
                    try:
                        if e.is_dir(follow_symlinks=False):
                            stack.append(e.path)
                        else:
                            total += e.stat(follow_symlinks=False).st_size
                    except OSError:
                        pass
        except OSError:
            pass
    return total, True


def _group_by_class(objs):
    groups = defaultdict(list)
    for o in objs:
        groups[type(o)].append(o)
    return groups


def _flatten(nested, out):
    for item in nested:
        if isinstance(item, (list, tuple)):
            _flatten(item, out)
        else:
            out.append(str(item))


def _protected_entry(obj, site, request) -> dict:
    """``{label, href}`` for a row that blocks the delete, linked to an admin
    that lists it (its own, or a proxy's: EvalRun is listed as BaseEval)."""
    meta = obj._meta
    label = f"{str(meta.verbose_name).capitalize()}: {obj}"
    concrete = meta.concrete_model
    candidates = sorted((m for m in site._registry if m._meta.concrete_model is concrete),
                        key=lambda m: m is not type(obj))
    href = None
    if candidates:
        m = candidates[0]._meta
        slug = getattr(request, "admin_section_slug", None)
        prefix = f"/admin/s/{slug}/" if slug else "/admin/"
        href = f"{prefix}{m.app_label}/{m.model_name}/{obj.pk}/change/"
    return {"label": label, "href": href}


def plan(request, model_admin, queryset, *, sizes=True) -> dict:
    """What a delete of these rows would remove, block on, and move to the trash."""
    objs = registry.targets(model_admin, queryset)
    site = model_admin.admin_site
    model_count, perms, protected, to_delete = {}, set(), [], []
    # get_deleted_objects gives the counts and permissions; a second collector
    # gives the instances themselves (for their paths and the blocking rows).
    instances = []
    for cls, group in _group_by_class(objs).items():
        nested, counts, needed, _prot = get_deleted_objects(group, request, site)
        for k, v in counts.items():
            model_count[str(k)] = model_count.get(str(k), 0) + v
        perms |= {str(p) for p in needed}
        _flatten(nested, to_delete)
        collector = NestedObjects(using=router.db_for_write(cls))
        collector.collect(group)
        protected += [_protected_entry(o, site, request) for o in collector.protected]
        for inst_set in collector.data.values():
            instances.extend(inst_set)

    roots = _configured_roots()
    deleting = {(registry.key_of(type(i)), i.pk) for i in instances}
    wanted, skipped, missing = [], [], 0
    for inst in instances:
        key = registry.key_of(type(inst))
        if key not in registry.OWNED:
            continue
        owner = f"{inst._meta.verbose_name.capitalize()} #{inst.pk} · {inst}"
        shared_with = _dataset_sharers(inst, deleting) if key == "fleet.dataset" else []
        for p in registry.owned_paths(inst):
            if not p.exists() and not p.is_symlink():
                missing += 1
                continue
            if shared_with:
                skipped.append({"path": str(p), "owner": owner,
                                "reason": f"also used by dataset row {', '.join(shared_with)}, which stays"})
                continue
            why = refusal(p, roots)
            if why:
                skipped.append({"path": str(p), "owner": owner, "reason": why})
                continue
            wanted.append((_norm(p), owner, key))

    # One entry per path; a path inside another one being moved goes with it.
    wanted.sort(key=lambda t: len(t[0].parts))
    items, kept = [], []
    for path, owner, key in wanted:
        if any(path == k or _inside(path, k) for k in kept):
            continue
        kept.append(path)
        items.append({"path": str(path), "owner": owner, "model": key,
                      "is_dir": path.is_dir() and not path.is_symlink(),
                      "size": None})

    complete = True
    if sizes:
        deadline = time.monotonic() + SIZE_BUDGET_S
        for it in items:
            size, done = tree_size(Path(it["path"]), deadline)
            it["size"] = size if done else None
            it["size_at_least"] = None if done else size
            complete = complete and done

    return {
        "objects": [str(o) for o in objs],
        "targets": objs,
        "to_delete": to_delete,
        "model_count": model_count,
        "perms_needed": sorted(perms),
        "protected": protected,
        "items": items,
        "skipped": skipped,
        "missing": missing,
        "total_size": sum(i["size"] or i.get("size_at_least") or 0 for i in items),
        "sizes_complete": complete,
        "retention_days": retention_days(),
    }


def _dataset_sharers(ds, deleting) -> list[str]:
    from fleet.models import Dataset  # noqa: PLC0415

    others = Dataset.objects.filter(name=ds.name, storage_type=ds.storage_type).exclude(pk=ds.pk)
    return [f"#{pk}" for pk in others.values_list("pk", flat=True) if ("fleet.dataset", pk) not in deleting]


def _move(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.rename(src, dst)
    except OSError as e:
        if e.errno != 18:  # EXDEV: another filesystem, copy then remove
            raise
        shutil.move(str(src), str(dst))


class TrashError(Exception):
    pass


def delete_with_files(request, model_admin, queryset) -> dict:
    """Move every owned path into the trash, then delete the rows.

    All or nothing: if a move fails, the paths already moved go back and no row
    is deleted; if deleting the rows fails, every path goes back.
    """
    p = plan(request, model_admin, queryset)
    if p["protected"]:
        raise TrashError(f"{len(p['protected'])} other row(s) still point at these and block the delete: "
                         + "; ".join(e["label"] for e in p["protected"][:5]))
    if p["perms_needed"]:
        raise TrashError("You may not delete: " + ", ".join(p["perms_needed"]))

    batch = uuid.uuid4().hex[:12]
    now = timezone.now()
    folder = trash_root() / f"{now:%Y%m%d-%H%M%S}-{batch}"
    moved = []
    try:
        organize.release([it["path"] for it in p["items"]])
    except organize.DataMachineError as e:
        raise TrashError(f"The data machine could not prepare the files ({e}); nothing was deleted.") from e
    try:
        for i, it in enumerate(p["items"]):
            src = Path(it["path"])
            dst = folder / f"{i:03d}-{src.name}"
            _move(src, dst)
            moved.append((src, dst, it))
    except OSError as e:
        _put_back(moved)
        raise TrashError(f"Could not move {it['path']} to the trash ({e}); nothing was deleted.") from e

    purge_after = now + timedelta(days=retention_days())
    user = getattr(getattr(request, "user", None), "get_username", lambda: "")()
    try:
        with transaction.atomic():
            targets = p["targets"]
            if registry.key_of(model_admin.model) in registry.TARGETS:
                for obj in targets:
                    obj.delete()
            else:
                _log_deletions(model_admin, request, queryset)
                model_admin.delete_queryset(request, queryset)
            TrashItem.objects.bulk_create([
                TrashItem(batch=batch, owner=it["owner"][:512], owner_model=it["model"],
                          original_path=str(src), trash_path=str(dst), is_dir=it["is_dir"],
                          size_bytes=it["size"] if it["size"] is not None else it.get("size_at_least"),
                          trashed_by=user, trashed_at=now, purge_after=purge_after)
                for src, dst, it in moved
            ])
    except Exception:
        _put_back(moved)
        raise
    if moved:
        transaction.on_commit(lambda: schedule_purge(purge_after))
    else:
        _rmdir_quiet(folder)
    return {"rows": len(p["targets"]), "moved": len(moved), "size": p["total_size"],
            "skipped": p["skipped"], "purge_after": purge_after, "batch": batch}


def _log_deletions(model_admin, request, queryset):
    try:
        if hasattr(model_admin, "log_deletions"):  # Django >= 5.1
            model_admin.log_deletions(request, queryset)
        else:
            for obj in queryset:
                model_admin.log_deletion(request, obj, str(obj))
    except Exception:  # noqa: BLE001 - the admin log is a nicety, not part of the delete
        logger.exception("trash: could not write the admin log")


def _put_back(moved):
    for src, dst, _ in reversed(moved):
        try:
            _move(dst, src)
        except OSError:
            logger.exception("trash: could not put %s back from %s", src, dst)


def _rmdir_quiet(path: Path):
    try:
        path.rmdir()
    except OSError:
        pass


def schedule_purge(when):
    """Ask the worker to purge once ``when`` has passed (needs ``rqworker --with-scheduler``)."""
    try:
        import django_rq  # noqa: PLC0415

        django_rq.get_queue("default").enqueue_at(when + timedelta(minutes=1), "trash.jobs.purge_expired")
    except Exception:  # noqa: BLE001 - the next purge sweep still catches it
        logger.exception("trash: could not schedule the purge")


def ensure_purge_scheduled() -> None:
    """Schedule the next purge unless one is waiting: attaching to a data machine
    changes Redis, and the purges scheduled in the old one stay behind."""
    try:
        import django_rq  # noqa: PLC0415

        due = TrashItem.objects.filter(state=TrashItem.TRASHED).order_by("purge_after").first()
        if due is None:
            return
        queue = django_rq.get_queue("default")
        waiting = queue.job_class.fetch_many(
            queue.scheduled_job_registry.get_job_ids(), connection=queue.connection)
        if not any(job and job.func_name == "trash.jobs.purge_expired" for job in waiting):
            schedule_purge(max(due.purge_after, timezone.now()))
    except Exception:  # noqa: BLE001 - never stop a worker from starting
        logger.exception("trash: could not check the scheduled purge")


def restore(item: TrashItem) -> str | None:
    """Move one item back where it came from. Returns an error, or None."""
    if item.state != TrashItem.TRASHED:
        return f"{item.original_path} is {item.get_state_display()}, not in the trash."
    src, dst = Path(item.trash_path), Path(item.original_path)
    if dst.exists() or dst.is_symlink():
        return f"{dst} exists again; move it away first."
    if not src.exists() and not src.is_symlink():
        return f"{src} is no longer in the trash."
    try:
        _move(src, dst)
    except OSError as e:
        return f"Could not restore {dst}: {e}"
    item.state, item.finished_at = TrashItem.RESTORED, timezone.now()
    item.save(update_fields=["state", "finished_at"])
    _rmdir_quiet(src.parent)
    return None


def purge(item: TrashItem) -> str | None:
    """Remove one item's files for good. Returns an error, or None."""
    if item.state not in (TrashItem.TRASHED, TrashItem.FAILED):
        return None
    path = Path(item.trash_path)
    if not _inside(path.resolve(), trash_root()) or path.resolve() == trash_root():
        item.state, item.error = TrashItem.FAILED, "not inside the trash folder; left alone"
        item.save(update_fields=["state", "error"])
        return item.error
    try:
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        elif path.exists() or path.is_symlink():
            path.unlink()
    except OSError as e:
        item.state, item.error = TrashItem.FAILED, str(e)
        item.save(update_fields=["state", "error"])
        return str(e)
    item.state, item.finished_at, item.error = TrashItem.PURGED, timezone.now(), ""
    item.save(update_fields=["state", "finished_at", "error"])
    _rmdir_quiet(path.parent)
    return None


def purge_expired(now=None) -> dict:
    now = now or timezone.now()
    done = failed = 0
    for item in TrashItem.objects.filter(state__in=(TrashItem.TRASHED, TrashItem.FAILED), purge_after__lte=now):
        if purge(item):
            failed += 1
        else:
            done += 1
    return {"purged": done, "failed": failed}
