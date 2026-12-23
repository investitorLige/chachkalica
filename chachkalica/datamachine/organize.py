"""Keeping the data machine's files in one folder per project.

    projects/<slug>/datasets|labels|videos|evals|training/…   the real files
    projects/<slug>/project.json, nodes/<node>.json
    shared/…      used by several projects          unsorted/…   by none yet
    archive/unused/…   set aside on request         archive/deleted/…  see below
    source/<name>, videos/<clip>, …                 links, so every stored path works

:func:`fleet.services.data_layout.plan` decides where things go, from the project tags.
``files/organize.py`` does the moves on the machine itself: they are renames, and a
front could not make links through its mount anyway. Through the mount a link looks
like the thing it points at, so no front notices.

The exception is deleting by name, which would only take the link. The trash asks
:func:`release` first, which puts the real thing back at its old name. What other code
deletes is found on the next run and kept in ``archive/deleted``.

The first run is asked for on the settings page; after that the home front repeats it
every 15 minutes (:mod:`datamachine.watch`) for new items and changed projects.
"""

from __future__ import annotations

import json
import shlex
import time
from collections import Counter, defaultdict
from pathlib import Path

from django.conf import settings

from datamachine import ssh
from datamachine import state as front_state
from datamachine.ssh import DataMachineError

CONTAINER = "chachkalica-data-organize"
SCRIPT = Path(__file__).resolve().parent / "files" / "organize.py"
EVERY = 15 * 60
#: Leave what changed in the last quarter of an hour: it may still be being written.
SETTLE = 15 * 60


def status_file() -> Path:
    return front_state.front_dir() / "organize.json"


def status() -> dict:
    return front_state.read_json(status_file())


def active() -> bool:
    return bool(settings.DATA_MACHINE_ATTACHED and front_state.load()["organized"])


def _send(state: dict, job: dict, *, timeout: float = 1800) -> dict:
    out = ssh.remote(state, f"python3 -c {shlex.quote(SCRIPT.read_text())} {shlex.quote(state['root_path'])}",
                     stdin=json.dumps(job, default=str), timeout=timeout)
    return json.loads(out)


def release(paths) -> None:
    """Put real folders back at their old names, before they are moved or deleted there."""
    from fleet.services.data_manifest import relative

    if not active():
        return
    rels = [r for r in map(relative, paths) if r]
    out = _send(front_state.load(), {"put_back": rels})
    if out["problems"]:
        raise DataMachineError("; ".join(out["problems"]))


def build_job(archive=()) -> tuple[dict, list[str]]:
    """Everything the machine has to do, from the database."""
    from admin_sections.models import AdminSection
    from fleet.services import data_layout, data_manifest
    from training.models import BuildNode

    index = data_manifest.build_index()
    moves, problems = data_layout.plan(index)
    where = {m.src: m.dst for m in moves}
    files: dict[str, dict] = {}
    for rel, body in data_manifest.manifests(index).items():
        clips = body.pop("files", None)
        if rel in index.folders:
            files[f"{rel}/{data_manifest.FILENAME}"] = {**body, "folder": where.get(rel, rel)}
        # Clips of one folder can belong to different projects.
        for name, clip in (clips or {}).items():
            folder = str(Path(where.get(f"{rel}/{name}", f"{rel}/{name}")).parent)
            files.setdefault(f"{folder}/{data_manifest.FILENAME}", {
                "schema": data_manifest.SCHEMA, "kind": "videos", "folder": folder, "files": {},
            }).setdefault("files", {})[name] = clip

    counts = defaultdict(Counter)
    shared = defaultdict(list)
    for move in moves:
        counts[move.place][move.kind] += 1
        if move.place == "shared":
            item = index.files.get(move.src) or index.folders[move.src]
            for slug in item.projects:
                shared[slug].append(move.dst)
    nodes = defaultdict(list)
    rows = data_manifest._projects_by_row()
    for node in BuildNode.objects.all():
        for slug in rows.get(("training.buildnode", str(node.pk)), []):
            nodes[slug].append(node)
    only = {}
    for section in AdminSection.objects.all():
        base = f"projects/{section.slug}"
        files[f"{base}/project.json"] = {
            "schema": 1, "slug": section.slug, "name": section.name,
            "items": dict(counts[base]), "uses_shared": sorted(shared[section.slug])}
        for node in nodes[section.slug]:  # never its token
            files[f"{base}/nodes/{node.name}.json"] = {
                "schema": 1, "id": node.pk, "name": node.name, "address": node.base_url,
                "status": node.status, "in_gpu_pool": node.in_gpu_pool}
        only[f"{base}/nodes"] = [f"{n.name}.json" for n in nodes[section.slug]]
    files["index.json"] = {"schema": 1, "items": {m.src: {"at": m.dst, "kind": m.kind} for m in moves}}

    used = set(index.folders) | set(index.files)
    for rel in archive:
        if rel not in data_manifest.orphans(index) or any(u.startswith(rel + "/") for u in used):
            raise DataMachineError(f"{rel} is not a folder without a row, so it is not archived.")
    return {"moves": [[m.src, m.dst] for m in moves], "archive": list(archive), "files": files,
            "only": only, "settle": SETTLE}, problems


def run(*, archive=(), undo: bool = False) -> dict:
    state = front_state.load()
    if not (state["attached"] and settings.DATA_MACHINE_ATTACHED):
        raise DataMachineError("This front is not attached to a data machine.")
    front_state.write_json(status_file(), {**status(), "state": "running", "started_at": time.time()})
    try:
        if undo:
            front_state.update(organized=False)
            out, problems = _send(state, {"undo": True}), []
        else:
            job, problems = build_job(archive)
            front_state.update(organized=True)  # before the first link exists: see release()
            out = _send(state, job)
    except Exception as exc:
        front_state.write_json(status_file(), {"state": "error", "error": str(exc), "finished_at": time.time()})
        raise
    out["problems"] = problems + out["problems"]
    front_state.write_json(status_file(), {"state": "done", "finished_at": time.time(), **out})
    return out
