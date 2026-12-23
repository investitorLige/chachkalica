"""Split a cached checkpoint's oversized safetensors shards into small ones, in place.

safetensors opens a shard by memory-mapping all of it at once. With the
kernel's default overcommit heuristic (``vm.overcommit_memory=0``) a single
mapping larger than RAM + swap is refused outright — ``unable to mmap … Cannot
allocate memory`` — however little of it would ever be resident. Gemma 4 31B
ships a 49.8 GB first shard, which on this 31 GB + 8 GB-swap box cannot be
opened at all.

This rewrites the snapshot's shards as ~4 GB files (the size most repos
already use) and a new ``model.safetensors.index.json``, then drops the old
shards and their blobs. Tensors are copied byte for byte by reading ranges of
the file, never by mapping it, so it runs on the same box that cannot load the
original. The result is no longer byte-identical to the Hub snapshot — a later
``hf download`` of the same repo would fetch the big shards again.

    python manage.py reshard_vlm_weights google/gemma-4-31B-it
"""

import json
import os
import struct
from pathlib import Path

from django.core.management.base import BaseCommand, CommandError

from vlm import weights_catalog

DEFAULT_SHARD_GB = 4.0
_COPY_CHUNK = 64 * 1024 * 1024


def _read_header(path: Path) -> tuple[dict, int]:
    """``(header, offset of the data section)`` of one safetensors file."""
    with path.open("rb") as handle:
        (length,) = struct.unpack("<Q", handle.read(8))
        header = json.loads(handle.read(length))
    return header, 8 + length


def _write_shard(target: Path, entries: list[tuple[str, dict, Path, int]], metadata) -> None:
    """Write ``entries`` (name, header entry, source file, source data offset) to ``target``."""
    header, position = {}, 0
    for name, entry, _source, _base in entries:
        start, end = entry["data_offsets"]
        header[name] = {"dtype": entry["dtype"], "shape": entry["shape"],
                        "data_offsets": [position, position + (end - start)]}
        position += end - start
    if metadata:
        header["__metadata__"] = metadata
    blob = json.dumps(header, separators=(",", ":")).encode("utf-8")
    blob += b" " * (-len(blob) % 8)  # the format pads the header to 8 bytes
    partial = target.with_suffix(".partial")
    with partial.open("wb") as out:
        out.write(struct.pack("<Q", len(blob)))
        out.write(blob)
        handles = {}
        try:
            for _name, entry, source, base in entries:
                handle = handles.get(source) or handles.setdefault(source, source.open("rb"))
                start, end = entry["data_offsets"]
                handle.seek(base + start)
                remaining = end - start
                while remaining:
                    chunk = handle.read(min(_COPY_CHUNK, remaining))
                    if not chunk:
                        raise CommandError(f"{source.name} ended early")
                    out.write(chunk)
                    remaining -= len(chunk)
        finally:
            for handle in handles.values():
                handle.close()
    partial.rename(target)


class Command(BaseCommand):
    help = "Split a cached VLM checkpoint's oversized safetensors shards into small ones."

    def add_arguments(self, parser):
        parser.add_argument("repo", help="Repo id in the offline HF cache, e.g. google/gemma-4-31B-it")
        parser.add_argument("--shard-gb", type=float, default=DEFAULT_SHARD_GB)

    def handle(self, *args, repo, shard_gb, **options):
        snapshots = weights_catalog.hf_cache_root() / weights_catalog.cache_dir_name(repo) / "snapshots"
        if not snapshots.is_dir():
            raise CommandError(f"{repo} is not in the offline HF cache ({snapshots})")
        for snapshot in sorted(p for p in snapshots.iterdir() if p.is_dir()):
            self._reshard(snapshot, int(shard_gb * 1e9))

    def _reshard(self, snapshot: Path, limit: int) -> None:
        index_path = snapshot / "model.safetensors.index.json"
        if index_path.exists():
            weight_map = json.loads(index_path.read_text())["weight_map"]
            old = sorted(set(weight_map.values()))
        else:
            old = ["model.safetensors"]
        sizes = {name: (snapshot / name).stat().st_size for name in old}
        if max(sizes.values()) <= limit * 1.25:
            self.stdout.write(f"{snapshot.name}: shards already small enough, nothing to do")
            return

        # Every tensor in the original order, with where its bytes live.
        tensors, metadata = [], None
        for name in old:
            source = snapshot / name
            header, base = _read_header(source)
            metadata = metadata or header.pop("__metadata__", None)
            header.pop("__metadata__", None)
            ordered = sorted(header.items(), key=lambda item: item[1]["data_offsets"][0])
            tensors += [(key, entry, source.resolve(), base) for key, entry in ordered]

        groups, current, size = [], [], 0
        for item in tensors:
            nbytes = item[1]["data_offsets"][1] - item[1]["data_offsets"][0]
            if current and size + nbytes > limit:
                groups.append(current)
                current, size = [], 0
            current.append(item)
            size += nbytes
        if current:
            groups.append(current)

        count = len(groups)
        new_map, total = {}, 0
        for number, group in enumerate(groups, start=1):
            filename = f"resharded-{number:05d}-of-{count:05d}.safetensors"
            target = snapshot / filename
            if not target.exists():
                _write_shard(target, group, metadata)
            for name, entry, _source, _base in group:
                new_map[name] = filename
                total += entry["data_offsets"][1] - entry["data_offsets"][0]
            self.stdout.write(f"  wrote {filename}")

        new_index = {"metadata": {"total_size": total}, "weight_map": new_map}
        partial = index_path.with_suffix(".partial")
        partial.write_text(json.dumps(new_index, indent=2))
        # The index swap is the commit point: before it the old shards are
        # still what loads, after it the new ones are.
        if index_path.is_symlink():
            index_path.unlink()
        os.replace(partial, index_path)
        for name in old:
            link = snapshot / name
            blob = link.resolve()
            link.unlink()
            if blob != link and blob.exists():
                blob.unlink()
        self.stdout.write(self.style.SUCCESS(
            f"{snapshot.name}: {len(old)} shard(s) -> {count}, {total / 1e9:.1f} GB"))
