"""A fingerprint of the ground truth an eval scored against, to tell when it went stale.

An eval's metrics describe the labels and images on disk *when it ran*. Labels
move afterwards -- an annotator sync, a VLM review accepted, a promote to
source, a hand edit -- and the old numbers silently stop describing the
dataset. Every way of changing them writes files, but not every one passes
through Django, so rather than invalidate at each write path the eval records a
fingerprint of what it read (``EvaluatedModelSource.labels_fingerprint``) and
the lists compare it with one of what is there now.

What counts: every label ``.txt`` by content (``classes.txt`` too), the tag
answers in ``annotation_tags.json`` (minus its timestamp and owner, which a
re-sync or a promote rewrites without changing an answer), and the image set by
name and size -- images are too big to hash and are never edited in place.

Hashing a large label set is seconds, so the content hash is memoized per
process against a cheap stat signature (name, size, mtime) of the same files:
an unchanged directory costs one ``scandir`` walk, and a sync that rewrites
identical files costs one re-hash and then still matches.
"""

from __future__ import annotations

import contextlib
import contextvars
import hashlib
import json
import os
import time
from pathlib import Path

from fleet.reconcile import tag_values
from fleet.services import lsapi
from fleet.services.paths import source_root

from training.services import config_gen

# Sidecar keys a rewrite changes without changing any answer.
_VOLATILE_SIDECAR_KEYS = {"generated_at", "annotator"}

# How long one directory's fingerprint is trusted without a re-walk: long
# enough that a changelist of a hundred evals on the same dataset walks it once.
_TTL_SECONDS = 30.0

# Whether :func:`is_stale` may look at the files. The console turns it off
# unless asked (``?_stale=1``): with the data on the data machine, checking a
# list walks every label and image folder over the network and pulls every
# label file into the front's cache.
# True: every eval; False: none; a set: only evals on those datasets (by name).
_checking: contextvars.ContextVar[bool | frozenset] = contextvars.ContextVar("label_fingerprint_checking", default=True)


@contextlib.contextmanager
def checking(enabled: bool | frozenset):
    """Within the block, :func:`is_stale` answers None ("unknown") unless
    ``enabled`` is True or a set of dataset names holding the eval's dataset."""
    token = _checking.set(enabled)
    try:
        yield
    finally:
        _checking.reset(token)


_memo: dict[str, tuple[float, str, str]] = {}  # dir -> (checked at, stat signature, hash)
_recent: dict[tuple, tuple[float, str]] = {}  # (dataset, labels dir) -> (checked at, fingerprint)


def _walk(root: Path, suffixes: tuple[str, ...]):
    """``(relative path, stat)`` of every file under ``root`` with one of ``suffixes``."""
    if root is None or not root.is_dir():
        return []
    found, stack = [], [root]
    while stack:
        current = stack.pop()
        with os.scandir(current) as entries:
            for entry in entries:
                if entry.is_dir(follow_symlinks=False):
                    stack.append(Path(entry.path))
                elif entry.name.lower().endswith(suffixes):
                    found.append((os.path.relpath(entry.path, root), entry.stat()))
    found.sort(key=lambda item: item[0])
    return found


def _sidecar_digest(path: Path) -> str:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "unreadable"
    if isinstance(document, dict):
        document = {k: v for k, v in document.items() if k not in _VOLATILE_SIDECAR_KEYS}
    return hashlib.sha1(json.dumps(document, sort_keys=True).encode()).hexdigest()


def _labels_digest(labels: Path | None) -> str:
    """Content hash of a label directory, memoized against its stat signature."""
    if labels is None:
        return "no-labels"
    key = str(labels)
    now = time.monotonic()
    cached = _memo.get(key)

    files = _walk(labels, (".txt", ".json"))
    files = [(rel, st) for rel, st in files
             if rel.endswith(".txt") or Path(rel).name == tag_values.tags_path(labels).name]
    signature = hashlib.sha1(
        "\n".join(f"{rel}\t{st.st_size}\t{st.st_mtime_ns}" for rel, st in files).encode()
    ).hexdigest()
    if cached is not None and cached[1] == signature:
        _memo[key] = (now, signature, cached[2])
        return cached[2]

    digest = hashlib.sha1()
    for rel, _st in files:
        path = labels / rel
        digest.update(rel.encode() + b"\0")
        if rel.endswith(".json"):
            digest.update(_sidecar_digest(path).encode())
        else:
            try:
                digest.update(hashlib.sha1(path.read_bytes()).digest())
            except OSError:
                digest.update(b"missing")
        digest.update(b"\n")
    value = digest.hexdigest()
    _memo[key] = (now, signature, value)
    return value


def _images_digest(images: Path) -> str:
    files = _walk(images, tuple(lsapi.IMAGE_EXTENSIONS))
    return hashlib.sha1(
        "\n".join(f"{rel}\t{st.st_size}" for rel, st in files).encode()).hexdigest()


def fingerprint(eval_obj, fresh: bool = False) -> str:
    """The fingerprint of the ground truth ``eval_obj`` reads, as it is on disk now.

    Trusted for ``_TTL_SECONDS`` per dataset and label directory unless
    ``fresh``. Raises ``ValueError`` when its label source cannot be resolved
    (an annotator eval with no annotator, an empty explicit path).
    """
    dataset = eval_obj.dataset
    labels = config_gen.resolve_label_dir(
        dataset, eval_obj.label_source, getattr(eval_obj, "annotator", None),
        getattr(eval_obj, "explicit_labels_path", ""))
    key = (dataset.name, str(labels))
    now = time.monotonic()
    recent = _recent.get(key)
    if not fresh and recent is not None and now - recent[0] < _TTL_SECONDS:
        return recent[1]
    classes = source_root() / dataset.name / "classes.txt"
    try:
        classes_digest = hashlib.sha1(classes.read_bytes()).hexdigest()
    except OSError:
        classes_digest = "no-classes"
    parts = [_labels_digest(labels), _images_digest(config_gen.images_dir(dataset)),
             classes_digest]
    value = hashlib.sha1("|".join(parts).encode()).hexdigest()
    _recent[key] = (now, value)
    return value


def record(eval_obj) -> None:
    """Stamp ``eval_obj`` with the fingerprint of what it is about to read.

    Never fails the eval: a fingerprint that cannot be taken is left blank,
    which the lists show as "unknown" rather than stale.
    """
    try:
        value = fingerprint(eval_obj, fresh=True)
    except (OSError, ValueError):
        value = ""
    eval_obj.labels_fingerprint = value
    eval_obj.save(update_fields=["labels_fingerprint"])


def is_stale(eval_obj) -> bool | None:
    """True when the ground truth changed since ``eval_obj`` ran; None when unknown."""
    stored = getattr(eval_obj, "labels_fingerprint", "")
    allowed = _checking.get()
    if not stored or not allowed:
        return None
    if allowed is not True and getattr(eval_obj.dataset, "name", None) not in allowed:
        return None
    try:
        return fingerprint(eval_obj) != stored
    except (OSError, ValueError):
        return None
