"""Where each image of a dataset originally came from.

A merge copies every source dataset's images into one new folder, and from then
on nothing but a filename prefix remembers which dataset an image was taken
from. That is the question an eval of a merged dataset most needs answered --
"which of the merged datasets is the model bad on" -- so the answer is recorded
at merge time, per image, in ``<source>/<name>/image_sources.json``::

    {"version": 1,
     "images": {"A__img01.jpg": {"origin": "A", "chain": ["A"], "manual": false},
                ...}}

``origin`` is the dataset the image first belonged to. ``chain`` is every
dataset it has passed through on the way here, origin first: an image from A
merged into AB and then into ABC is ``{"origin": "A", "chain": ["A", "AB"]}``
inside ABC. ``manual`` marks an entry an operator set by hand.

The file is the source of truth, because it travels with the images: it is
copied by merge and split, and it survives the database. The ``ImageSource``
rows mirror it so the admin can list, filter and edit references, and
:func:`rebuild_rows` restores them from the file if they go missing.

**Nothing here overwrites a reference that is already set.** A merge carries
each image's existing entry forward and only appends to its chain; a backfill
only fills images that have no entry; the one thing that changes an origin is
:func:`set_origin`, which an operator runs by hand.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from django.db import transaction

from fleet.models import Dataset, ImageSource
from fleet.reconcile import writer
from fleet.services import lsapi
from fleet.services.paths import source_root

FILENAME = "image_sources.json"
VERSION = 1

#: What a merge puts between the source dataset's name and the image's own
#: name (see ``merge._merged_image_name``).
SEPARATOR = "__"


def path_for(dataset_name: str) -> Path:
    return source_root() / dataset_name / FILENAME


def load(dataset_name: str) -> dict[str, dict]:
    """``{image filename: entry}`` for a dataset; empty when it has no file."""
    try:
        document = json.loads(path_for(dataset_name).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(document, dict) or document.get("version") != VERSION:
        return {}
    images = document.get("images")
    if not isinstance(images, dict):
        return {}
    return {str(name): _clean(entry) for name, entry in images.items()
            if isinstance(entry, dict) and entry.get("origin")}


def _clean(entry: dict) -> dict:
    origin = str(entry["origin"])
    chain = [str(step) for step in (entry.get("chain") or []) if step] or [origin]
    return {"origin": origin, "chain": chain, "manual": bool(entry.get("manual"))}


def save(dataset_name: str, entries: dict[str, dict]) -> None:
    """Write the file and mirror it into ``ImageSource`` rows, together."""
    document = {"version": VERSION,
                "images": {name: entries[name] for name in sorted(entries)}}
    writer.write_atomic(path_for(dataset_name), json.dumps(document, indent=1) + "\n")
    _write_rows(dataset_name, entries)


def _write_rows(dataset_name: str, entries: dict[str, dict]) -> None:
    with transaction.atomic():
        ImageSource.objects.filter(dataset_name=dataset_name).delete()
        ImageSource.objects.bulk_create([
            ImageSource(dataset_name=dataset_name, image=name, origin=entry["origin"],
                        chain=entry["chain"], manual=entry["manual"])
            for name, entry in entries.items()
        ], batch_size=2000)


def carried_entry(source_name: str, image_name: str, existing: dict | None) -> dict:
    """The entry an image gets in a new merged dataset built from ``source_name``.

    An image that already has an origin keeps it -- and its manual flag -- and
    only gains ``source_name`` at the end of its chain. One with none was taken
    straight from ``source_name``, which is therefore its origin.
    """
    if existing:
        chain = list(existing["chain"])
        if chain[-1] != source_name:
            chain.append(source_name)
        return {"origin": existing["origin"], "chain": chain, "manual": existing["manual"]}
    return {"origin": source_name, "chain": [source_name], "manual": False}


def copy_subset(from_dataset: str, to_dataset: str, image_names) -> int:
    """Carry entries unchanged into a dataset made of some of these images.

    For operations that copy images under the same name into a new dataset
    (split, shape split): the images did not come from a different place, so
    their references do not change.
    """
    existing = load(from_dataset)
    kept = {name: existing[name] for name in image_names if name in existing}
    if kept:
        save(to_dataset, kept)
    return len(kept)


def origin_by_image(dataset_name: str) -> dict[str, str]:
    """``{image basename: origin}`` -- what tag analytics joins on."""
    return {Path(name).name: entry["origin"] for name, entry in load(dataset_name).items()}


def chain_by_image(dataset_name: str) -> dict[str, list[str]]:
    return {Path(name).name: entry["chain"] for name, entry in load(dataset_name).items()}


# --------------------------------------------------------------------------
# Operator actions
# --------------------------------------------------------------------------


def set_origin(dataset_name: str, image_names, origin: str) -> int:
    """Set these images' origin by hand. The only way an origin is changed.

    The chain restarts at the new origin: the old one described a path the
    operator has just said is wrong.
    """
    origin = (origin or "").strip()
    if not origin:
        raise ValueError("An origin dataset name is required.")
    entries = load(dataset_name)
    changed = 0
    for name in image_names:
        entries[name] = {"origin": origin, "chain": [origin], "manual": True}
        changed += 1
    if changed:
        save(dataset_name, entries)
    return changed


def rebuild_rows(dataset_name: str) -> int:
    """Restore the ``ImageSource`` rows from the file on disk."""
    entries = load(dataset_name)
    _write_rows(dataset_name, entries)
    return len(entries)


def _known_names() -> set[str]:
    names = set(Dataset.objects.values_list("name", flat=True))
    names.update(ImageSource.objects.values_list("origin", flat=True).distinct())
    return names


def _strip_prefix(image_name: str, known: list[str], hashes: dict[str, str],
                  accept_unknown: bool) -> tuple[str | None, str]:
    """``(dataset name, rest)`` when ``image_name`` starts with a merge prefix.

    ``known`` is longest first: a dataset name may itself contain "__".
    """
    head, separator, rest = image_name.partition(SEPARATOR)
    if not separator or not head or not rest:
        return None, image_name
    for name in known:
        if image_name.startswith(name + SEPARATOR) and len(image_name) > len(name) + 2:
            return name, image_name[len(name) + 2:]
    # A name merge had to truncate: "<truncated>__<sha1[:8]>__<stem>".
    digest, separator, remainder = rest.partition(SEPARATOR)
    if separator and digest in hashes:
        return hashes[digest], remainder
    if accept_unknown:
        return head, rest
    return None, image_name


def backfill_from_filenames(dataset_name: str, *, accept_unknown: bool = False) -> dict:
    """Fill references for images that have none, from their merge prefixes.

    A merged image is named ``<source>__<image>``, and a re-merged one
    ``<outer>__<inner>__<image>``, so peeling known dataset names off the front
    recovers the chain. A prefix that is not a known dataset name is left alone
    unless ``accept_unknown`` -- an image called ``cam1__0001.jpg`` in a dataset
    that was never merged must not acquire an origin called ``cam1``.

    Never touches an image that already has an entry.
    """
    known = sorted(_known_names() - {dataset_name}, key=len, reverse=True)
    hashes = {hashlib.sha1(name.encode("utf-8")).hexdigest()[:8]: name for name in known}
    entries = load(dataset_name)
    directory = lsapi.image_source_dir(source_root() / dataset_name)
    filled, skipped, unresolved = 0, 0, []
    for image in sorted(directory.iterdir()):
        if image.suffix.lower() not in lsapi.IMAGE_EXTENSIONS:
            continue
        if image.name in entries:
            skipped += 1
            continue
        chain, rest = [], image.name
        while True:
            name, remainder = _strip_prefix(rest, known, hashes,
                                            accept_unknown and not chain)
            if name is None:
                break
            chain.append(name)
            rest = remainder
        if not chain:
            unresolved.append(image.name)
            continue
        # Peeled outermost first; the chain runs origin first.
        chain.reverse()
        entries[image.name] = {"origin": chain[0], "chain": chain, "manual": False}
        filled += 1
    if filled:
        save(dataset_name, entries)
    return {"filled": filled, "already_set": skipped, "unresolved": len(unresolved),
            "unresolved_examples": unresolved[:5]}


def missing_origins() -> list[str]:
    """Origin names some image points at that have no ``Dataset`` row."""
    names = set(Dataset.objects.values_list("name", flat=True))
    origins = set(ImageSource.objects.values_list("origin", flat=True).distinct())
    for chain in ImageSource.objects.values_list("chain", flat=True):
        origins.update(chain or [])
    return sorted(origins - names)


def restore_datasets(names) -> list[str]:
    """Recreate ``Dataset`` rows for deleted origin datasets, by name.

    The record only: the images live on in the merged datasets, not in a
    folder of their own, so the restored row has no source folder. What it
    gives back is the name as a first-class dataset again.
    """
    existing = set(Dataset.objects.values_list("name", flat=True))
    restored = []
    for name in names:
        if name in existing:
            continue
        Dataset.objects.create(name=name, storage_type=Dataset.LOCAL)
        restored.append(name)
    return restored
