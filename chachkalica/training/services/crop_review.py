"""The review gate between a people_detect_first run's crop stage and training.

A run whose pipeline is in ``pipelines.CROP_REVIEW_PIPELINES`` trains in two
stages (see ``training.jobs.run_training``): the trainer first only builds the
person-crop cache (``run.py --crop-only``), then the run waits at
``awaiting_review`` while an operator inspects the crops in admin and approves
or rejects them. Approving queues the real training, which picks the same cache
straight back up (each dataset's ``.done`` marker) instead of re-running the
detector.

This module is the Django-side reader of that cache. Its layout is written by
``friendy_chachkalica.ml.train.precompute_person_crops`` /
``preprocess.crop_cache.build_crop_cache``::

    <output_dir>/_person_crops_cache/
        crops_ready.json                # written last: the stage finished
        <role>/<dataset name>__<hash>/  # hash of the source images+labels paths
            summary.json                # frame/crop/label counts
            manifest.jsonl              # one record per crop
            images/*.jpg  labels/*.txt  # crop-local YOLO labels
"""

import json
import shutil
from pathlib import Path

import yaml

from training import pipelines

CACHE_DIRNAME = "_person_crops_cache"  # friendy_chachkalica.ml.train._PERSON_CROPS_CACHE_DIRNAME
READY_FILENAME = "crops_ready.json"    # friendy_chachkalica.ml.train.CROPS_READY_FILENAME
SUMMARY_FILENAME = "summary.json"
MANIFEST_FILENAME = "manifest.jsonl"


def run_pipeline_name(run) -> str:
    """The pipeline ``run`` was generated with, from its own config YAML.

    Read from the YAML rather than ``run.experiment`` because the experiment can
    be edited after the run was generated; the YAML is what the trainer runs.
    Falls back to the experiment when the YAML is missing or unreadable.
    """
    try:
        data = yaml.safe_load(Path(run.config_yaml_path).read_text()) or {}
        return ((data.get("pipeline") or {}).get("name")) or ""
    except (OSError, ValueError, AttributeError, TypeError):
        return run.experiment.pipeline if run.experiment else ""


def needs_review(run) -> bool:
    """Does ``run`` go through the crop stage + review before training?"""
    return run_pipeline_name(run) in pipelines.CROP_REVIEW_PIPELINES


def cache_root(run) -> Path | None:
    return Path(run.output_dir) / CACHE_DIRNAME if run.output_dir else None


def crops_ready(run) -> bool:
    """True once the crop stage finished writing every dataset's cache."""
    root = cache_root(run)
    return bool(root and (root / READY_FILENAME).is_file())


def discard_crops(run) -> None:
    """Delete ``run``'s crop cache (before a fresh crop stage, or on reject)."""
    root = cache_root(run)
    if root is not None:
        shutil.rmtree(root, ignore_errors=True)


def _read_json(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def datasets(run) -> list[dict]:
    """One entry per cached dataset: ``{key, role, name, dir, summary}``.

    ``key`` (``"<role>/<directory name>"``) is what the review page passes back
    to pick a dataset; it is always resolved against this run's own cache root
    (see :func:`dataset_dir`), never trusted as a path. The directory name is
    ``crops_ready.json``'s ``dir_name`` — older caches without it used the bare
    dataset name.
    """
    root = cache_root(run)
    ready = _read_json(root / READY_FILENAME) if root else None
    if not isinstance(ready, dict):
        return []
    entries = []
    for item in ready.get("datasets") or []:
        role, name = str(item.get("role", "")), str(item.get("name", ""))
        key = f"{role}/{item.get('dir_name') or name}"
        directory = dataset_dir(run, key)
        if directory is None:
            continue
        entries.append({
            "key": key,
            "role": role,
            "name": name,
            "dir": directory,
            "summary": _read_json(directory / SUMMARY_FILENAME) or {},
        })
    return entries


def dataset_dir(run, key: str) -> Path | None:
    """The cache directory for ``key`` (``"<role>/<directory name>"``), if it is inside the run's cache."""
    root = cache_root(run)
    if root is None or not key:
        return None
    root = root.resolve()
    candidate = (root / key).resolve()
    if root not in candidate.parents or not candidate.is_dir():
        return None
    return candidate


def manifest(directory: Path) -> list[dict]:
    path = directory / MANIFEST_FILENAME
    try:
        with open(path) as handle:
            return [json.loads(line) for line in handle if line.strip()]
    except (OSError, ValueError):
        return []


def read_label_boxes(directory: Path, relative: str) -> list[dict]:
    """A crop's YOLO label file as ``[{cls, cx, cy, w, h}]`` (normalized)."""
    path = cache_file(directory, relative)
    if path is None:
        return []
    boxes = []
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            cls = int(float(parts[0]))
            cx, cy, w, h = (float(value) for value in parts[1:5])
        except ValueError:
            continue
        boxes.append({"cls": cls, "cx": cx, "cy": cy, "w": w, "h": h})
    return boxes


def cache_file(directory: Path, relative: str) -> Path | None:
    """``directory / relative`` if that is a file inside ``directory``, else None."""
    if not relative:
        return None
    candidate = (directory / relative).resolve()
    if directory.resolve() not in candidate.parents or not candidate.is_file():
        return None
    return candidate
