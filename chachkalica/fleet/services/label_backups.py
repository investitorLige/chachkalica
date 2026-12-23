"""Snapshots of a dataset's source labels, taken before anything replaces them.

Every promote (annotator, consensus, eval predictions) overwrites
``source/<dataset>/labels/``. Before it does, :func:`snapshot` copies the whole
folder — every ``.txt`` at any depth plus the ``annotation_tags.json`` sidecar
whose rows point into them — to ``source/<dataset>/backup_labels/<id>/``. The
backup is an ordinary label folder, so it can be previewed or trained / evaluated
on through the "explicit path" label source, and :func:`restore` makes one the
source labels again (snapshotting the current labels first, so a restore can be
undone the same way).

``backup_labels/`` is also where the trainer's ``/promote_labels`` used to move
the old ``.txt`` files on its own (one folder per eval run, no record of when);
those folders are listed too, as backups without metadata.
"""

import json
import re
import shutil
from datetime import datetime
from pathlib import Path

from django.utils import timezone

from fleet.models import Dataset, FleetSettings
from fleet.reconcile import tag_values
from fleet.services import datasets as datasets_svc
from fleet.services.paths import source_root

BACKUPS_SUBDIR = "backup_labels"
# Hidden, so a backup folder still holds nothing but labels for whatever reads it.
META_FILE = ".backup.json"


def backups_root(dataset: Dataset, fs: FleetSettings | None = None) -> Path:
    return source_root(fs) / dataset.name / BACKUPS_SUBDIR


def _label_files(directory: Path) -> list[Path]:
    """Label ``.txt`` files and the tag sidecar under ``directory``, relative to it.

    Hidden folders (``.quality_fix_backups`` and the like) are skipped: they are
    other tools' backups, not labels.
    """
    if not directory.is_dir():
        return []
    sidecar = tag_values.tags_path(directory).name
    found = []
    for path in directory.rglob("*"):
        rel = path.relative_to(directory)
        if any(part.startswith(".") for part in rel.parts) or not path.is_file():
            continue
        if path.suffix.lower() == ".txt" or rel.as_posix() == sidecar:
            found.append(rel)
    return sorted(found)


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "-", text).strip("-")[:60] or "backup"


def snapshot(dataset: Dataset, reason: str, fs: FleetSettings | None = None) -> dict | None:
    """Copy the current source labels into a new backup folder.

    Returns the backup's entry (as :func:`list_backups` would list it), or
    ``None`` when the dataset has no source labels to keep.
    """
    labels_dir = datasets_svc.labels_source_dir(dataset, fs)
    files = _label_files(labels_dir)
    if not files:
        return None
    created = timezone.localtime()
    backup_id = f"{created:%Y%m%d-%H%M%S-%f}-{_slug(reason)}"
    dest = backups_root(dataset, fs) / backup_id
    for rel in files:
        (dest / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(labels_dir / rel, dest / rel)
    (dest / META_FILE).write_text(json.dumps({
        "created": created.isoformat(), "reason": reason, "files": len(files),
    }), encoding="utf-8")
    return _entry(dest)


def _entry(directory: Path) -> dict:
    meta = {}
    meta_path = directory / META_FILE
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            meta = {}
    try:
        created = datetime.fromisoformat(meta["created"])
    except (KeyError, TypeError, ValueError):
        created = datetime.fromtimestamp(directory.stat().st_mtime, tz=timezone.get_current_timezone())
    files = _label_files(directory)
    return {
        "id": directory.name,
        "path": directory,
        "created": created,
        "reason": meta.get("reason") or "earlier promote (no record kept)",
        "label_files": sum(1 for rel in files if rel.suffix.lower() == ".txt"),
        "has_tags": tag_values.tags_path(directory).exists(),
    }


def list_backups(dataset: Dataset, fs: FleetSettings | None = None) -> list[dict]:
    """Every backup of the dataset's source labels, newest first."""
    root = backups_root(dataset, fs)
    if not root.is_dir():
        return []
    entries = [_entry(d) for d in root.iterdir() if d.is_dir() and not d.name.startswith(".")]
    return sorted(entries, key=lambda e: e["created"], reverse=True)


def restore(dataset: Dataset, backup_id: str, fs: FleetSettings | None = None) -> dict:
    """Make a backup the dataset's source labels again.

    The current labels are snapshotted first, then removed (only label files and
    the sidecar — anything else in ``labels/`` is left alone) and replaced by the
    backup's. The backup itself is kept, so it can be restored again later.
    """
    backup = next((b for b in list_backups(dataset, fs) if b["id"] == backup_id), None)
    if backup is None:
        raise FileNotFoundError(f"{dataset.name}: no label backup {backup_id!r}.")

    saved = snapshot(dataset, f"before restoring {backup_id}", fs)
    labels_dir = datasets_svc.labels_source_dir(dataset, fs)
    for rel in _label_files(labels_dir):
        (labels_dir / rel).unlink()
    files = _label_files(backup["path"])
    for rel in files:
        (labels_dir / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(backup["path"] / rel, labels_dir / rel)

    datasets_svc.detect_labels(dataset)
    return {
        "dataset": dataset.name,
        "restored": backup_id,
        "label_files": backup["label_files"],
        "saved_current": saved["id"] if saved else "",
    }
