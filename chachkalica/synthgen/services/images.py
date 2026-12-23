"""Frame images for the console: thumbnails cached here, full images proxied.

A frame already migrated is read from its dataset folder on this box. Otherwise
it comes from the node; thumbnails are kept under ``data/synth_cache/<run>/`` so
paging through a run does not keep asking the generation box.
"""

from __future__ import annotations

import os
from pathlib import Path

from django.conf import settings

from synthgen.services import node as node_api

THUMB = 320


def cache_root() -> Path:
    return Path(settings.BASE_DIR) / "data" / "synth_cache"


def run_cache_dir(run_pk) -> Path:
    return cache_root() / str(run_pk)


def _local(frame) -> Path | None:
    if not frame.migrated_dataset or not frame.migrated_image:
        return None
    from fleet.services.paths import source_root

    path = source_root() / frame.migrated_dataset / "images" / frame.migrated_image
    return path if path.is_file() else None


def image(frame, *, thumb: bool) -> tuple[bytes | Path, str]:
    """(bytes or a local path, content type)."""
    if thumb:
        cached = run_cache_dir(frame.run_id) / f"{frame.pk}_{THUMB}.jpg"
        if cached.is_file():
            return cached, "image/jpeg"
        data, ctype = node_api.get_file(frame.run.node, frame.run.folder, frame.file, thumb=THUMB)
        if ctype.startswith("image/jpeg"):
            cached.parent.mkdir(parents=True, exist_ok=True)
            tmp = cached.with_suffix(".tmp")
            tmp.write_bytes(data)
            os.replace(tmp, cached)
        return data, ctype
    local = _local(frame)
    if local is not None:
        import mimetypes

        return local, mimetypes.guess_type(local.name)[0] or "application/octet-stream"
    return node_api.get_file(frame.run.node, frame.run.folder, frame.file)
