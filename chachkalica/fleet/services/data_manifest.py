"""Which Chackalica rows own and use each folder of the shared data.

The database is the source of truth. This module reads it and describes every
*item* (a dataset, a training run, an eval, a folder of clips) as a small
``chachkalica.json`` next to the files, so someone looking at the data machine
without a Chackalica front can tell what a folder is for:

    {"schema": 1, "kind": "dataset", "name": "EXAMPLE_TEST_v2", "path": "source/EXAMPLE_TEST_v2",
     "rows":    [{"model": "fleet.dataset", "id": 100, "name": "…", "projects": ["gun"]}],
     "used_by": [{"model": "training.evalrun", "id": 7, "name": "…", "via": ["dataset"]}],
     "generated_at": "…"}

A folder of clips lists its files instead (``"files": {name: {rows, used_by}}``),
with ``used_by`` as ``{model: [ids]}``: one clip can sit in dozens of evals.

*Owns* comes from :mod:`trash.registry`, the same list "Delete with files" uses.
*Uses* is every foreign key and many-to-many that points at an owning row, plus
every path column that names something inside the item. Nothing here reads file
contents, moves files or changes the database.
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from django.apps import apps
from django.conf import settings
from django.db import models
from django.utils import timezone

from fleet.reconcile.writer import write_atomic

SCHEMA = 1
FILENAME = "chachkalica.json"

#: Owning models that get a manifest: what each one's folder is called.
KINDS = {
    "fleet.dataset": "dataset",
    "training.trainingrun": "training_run",
    "training.evalrun": "eval",
    "eval_pipelines.pipelineevalrun": "eval",
    "fleet.datasetmeasurerun": "measure_run",
    "videos.videoevalrun": "video_eval",
    "benchmarks.bundlebenchmark": "benchmark",
    "videos.video": "videos",
    "vlm.vlmvideo": "videos",
    "marketing_studio.video": "videos",
}
#: These own loose files, described by one manifest in the folder holding them.
FILE_KINDS = {"videos.video", "vlm.vlmvideo", "marketing_studio.video"}


def data_root() -> Path:
    # Not resolved: the DB stores /app/data/… as written, links or not.
    return Path(getattr(settings, "TRASH_DATA_ROOT", Path(settings.BASE_DIR) / "data"))


def model_key(model) -> str:
    meta = model._meta.concrete_model._meta
    return f"{meta.app_label}.{meta.model_name}"


@dataclass
class Row:
    model: str
    pk: object
    name: str
    projects: list[str]

    def as_json(self) -> dict:
        return {"model": self.model, "id": self.pk, "name": self.name, "projects": self.projects}


@dataclass
class Item:
    """One folder (or, inside a clip folder, one file) and the rows behind it."""

    kind: str
    rel: str
    rows: list[Row] = field(default_factory=list)
    #: (model, pk) -> {"name", "via"}
    users: dict = field(default_factory=dict)

    @property
    def projects(self) -> list[str]:
        return sorted({p for row in self.rows for p in row.projects})

    def add_user(self, model: str, pk, name: str, via: str) -> None:
        if any((r.model, r.pk) == (model, pk) for r in self.rows):
            return
        self.users.setdefault((model, pk), {"name": name, "via": set()})["via"].add(via)


@dataclass
class Index:
    folders: dict[str, Item] = field(default_factory=dict)
    files: dict[str, Item] = field(default_factory=dict)

    def owner_of(self, rel: str) -> Item | None:
        """The innermost item holding ``rel``."""
        if rel in self.files:
            return self.files[rel]
        while rel and rel != ".":
            if rel in self.folders:
                return self.folders[rel]
            rel = os.path.dirname(rel)
        return None


def relative(value) -> str | None:
    """``value`` (absolute, or relative to the project like the settings) as a
    path inside the data root, or None when it is not one."""
    text = str(value or "").strip()
    if not text:
        return None
    path = Path(text)
    if not path.is_absolute():
        path = Path(settings.BASE_DIR) / path
    rel = os.path.relpath(os.path.normpath(path), os.path.normpath(data_root()))
    return None if rel == "." or rel == ".." or rel.startswith("../") else rel


def _projects_by_row() -> dict[tuple[str, str], list[str]]:
    from admin_sections.models import SectionAssignment

    out = defaultdict(list)
    rows = SectionAssignment.objects.values_list(
        "content_type__app_label", "content_type__model", "object_id", "section__slug")
    for app, model, pk, slug in rows:
        out[(f"{app}.{model}", pk)].append(slug)
    return {key: sorted(slugs) for key, slugs in out.items()}


def _label(obj) -> str:
    return str(getattr(obj, "name", "") or obj)


def build_index() -> Index:
    from trash.registry import owned_paths

    index, projects = Index(), _projects_by_row()
    by_row: dict[tuple[str, object], list[Item]] = defaultdict(list)
    for key, kind in KINDS.items():
        model = apps.get_model(key)
        for obj in model._default_manager.all():
            row = Row(key, obj.pk, _label(obj), projects.get((key, str(obj.pk)), []))
            for path in owned_paths(obj):
                rel = relative(path)
                # A run's generated YAML is owned too, but it is no folder to describe.
                if rel is None or (key not in FILE_KINDS and path.suffix in (".yaml", ".yml")):
                    continue
                bucket = index.files if key in FILE_KINDS else index.folders
                item = bucket.setdefault(rel, Item(kind, rel))
                item.rows.append(row)
                by_row[(key, obj.pk)].append(item)
    _add_relation_users(by_row)
    _add_path_users(index)
    return index


def _add_relation_users(by_row) -> None:
    for key in KINDS:
        model = apps.get_model(key)
        for rel in model._meta.get_fields(include_hidden=True):
            if not (rel.auto_created and rel.is_relation and not rel.concrete):
                continue
            source, name = rel.related_model, rel.field.name
            # Through tables repeat what the many-to-many itself already says, and
            # unmanaged models are database views over rows found here anyway.
            if source._meta.auto_created or source._meta.proxy or not source._meta.managed:
                continue
            labels: dict = {}
            pairs = source._default_manager.filter(**{f"{name}__isnull": False})
            for pk, target in pairs.values_list("pk", name).iterator():
                items = by_row.get((key, target))
                if not items:
                    continue
                if not labels:
                    labels = {o.pk: _label(o) for o in source._default_manager.all()}
                for item in items:
                    item.add_user(model_key(source), pk, labels.get(pk, ""), name)


def _path_fields(model) -> list[str]:
    return [f.name for f in model._meta.concrete_fields
            if isinstance(f, (models.CharField, models.TextField))
            and (f.name == "path" or f.name.endswith(("_path", "_dir")))]


def _add_path_users(index: Index) -> None:
    for model in apps.get_models():
        # The trash and the settings name folders without using what is in them.
        if model._meta.proxy or model._meta.app_label == "trash" or not model._meta.managed \
                or model.__name__.endswith("Settings"):
            continue
        fields = _path_fields(model)
        if not fields:
            continue
        for obj in model._default_manager.all():
            for name in fields:
                rel = relative(getattr(obj, name))
                item = index.owner_of(rel) if rel else None
                if item is not None:
                    item.add_user(model_key(model), obj.pk, _label(obj), name)


def _folder_json(item: Item) -> dict:
    return {
        "schema": SCHEMA, "kind": item.kind, "name": os.path.basename(item.rel), "path": item.rel,
        "rows": [r.as_json() for r in sorted(item.rows, key=lambda r: (r.model, r.pk))],
        "used_by": [
            {"model": model, "id": pk, "name": user["name"], "via": sorted(user["via"])}
            for (model, pk), user in sorted(item.users.items(), key=lambda kv: (kv[0][0], kv[0][1]))
        ],
    }


def _file_json(item: Item) -> dict:
    used = defaultdict(list)
    for model, pk in sorted(item.users):
        used[model].append(pk)
    return {"rows": [r.as_json() for r in item.rows], "used_by": dict(used)}


def manifests(index: Index) -> dict[str, dict]:
    """Manifest content by folder (relative to the data root), existing folders only."""
    root, out = data_root(), {}
    for rel, item in sorted(index.folders.items()):
        if (root / rel).is_dir():
            out[rel] = _folder_json(item)
    for rel, item in sorted(index.files.items()):
        folder = os.path.dirname(rel)
        if not folder or not (root / rel).is_file():
            continue
        body = out.setdefault(folder, {
            "schema": SCHEMA, "kind": item.kind, "name": os.path.basename(folder), "path": folder})
        body.setdefault("files", {})[os.path.basename(rel)] = _file_json(item)
    return out


def write(folder: str, body: dict) -> bool:
    """Write one manifest unless it already says the same. Returns whether it did:
    an untouched file keeps its mtime, so nothing re-syncs it for no reason."""
    path = data_root() / folder / FILENAME
    try:
        current = json.loads(path.read_text(encoding="utf-8"))
        current.pop("generated_at", None)
    except (OSError, ValueError, AttributeError):
        current = None
    # Through JSON first, so tuples and the like compare as they will be stored.
    if current == json.loads(json.dumps(body, default=str)):
        return False
    stamped = {**body, "generated_at": timezone.now().isoformat(timespec="seconds")}
    write_atomic(path, json.dumps(stamped, indent=2, ensure_ascii=False, default=str) + "\n")
    return True


#: Folders whose direct children should each belong to some row.
CATEGORIES = ("source", "target", "training/runs", "videos/evals")


def orphans(index: Index) -> list[str]:
    """Children of the category folders that no row owns or sits inside."""
    known = set(index.folders) | set(index.files)
    parents = {p for rel in known for p in _parents(rel)}
    out = []
    for category in CATEGORIES:
        folder = data_root() / category
        if not folder.is_dir():
            continue
        for entry in sorted(os.scandir(folder), key=lambda e: e.name):
            rel = f"{category}/{entry.name}"
            if not entry.name.startswith(".") and entry.name != FILENAME \
                    and rel not in known and rel not in parents:
                out.append(rel)
    return out


def _parents(rel: str):
    while (rel := os.path.dirname(rel)):
        yield rel
