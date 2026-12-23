"""Copy a run's frames from the generation box into a dataset on this box.

What lands in ``<source>/<dataset>/``:

* ``images/<run>__<file>``: the frames, prefixed with the run folder so two
  runs' ``up_001.png`` never collide, and so tag analytics can tell them apart.
* ``labels/<stem>.txt``: starting labels for every frame that has a box. These
  are the manifest's known labels if it has any, else the detector's own boxes at
  or above its threshold. A **missed** frame gets no label file: an empty one
  would say "no gun here", the opposite of the truth. Those frames come up
  unlabelled in Label Studio, which is exactly where they need to go.
* ``image_sources.json``: each frame's origin, ``synth-<run folder>``, so
  analytics on a merged dataset can still split by run.
* ``synthetic.json``: per image, the run, frame id, bucket, score, attributes
  and metrics it came with, and the export settings when it was degraded.

With an ``export`` profile (``services/degrade.py``) each image is the camera-style
degraded version of the render (downscaled, HEVC at a low bitrate, one frame from
mid-stream), not the clean render: the ML team trains on that kind of footage.

Re-running a migration into the same dataset skips frames already there.
"""

from __future__ import annotations

import json
import re
import shutil
import tarfile
import tempfile
from pathlib import Path, PurePosixPath

from django.db import transaction
from django.utils import timezone

from fleet.models import Dataset
from fleet.reconcile import txt_format, writer
from fleet.services import datasets as datasets_svc
from fleet.services import image_sources
from fleet.services.paths import source_root
from synthgen.models import SynthFrame, SynthMigration
from synthgen.services import degrade, manifest
from synthgen.services import node as node_api

NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
SIDECAR = "synthetic.json"
DEFAULT_BUCKETS = [SynthFrame.MISSED, SynthFrame.LOW]


class MigrationError(RuntimeError):
    pass


def safe_prefix(folder: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", folder).strip("._-") or "run"


def target_name(run, frame) -> str:
    return f"{safe_prefix(run.folder)}__{PurePosixPath(frame.file).name}"


def origin_name(run) -> str:
    return f"synth-{safe_prefix(run.folder)}"


def frames_for(run, *, buckets=None, frame_ids=None):
    qs = run.frames.exclude(bucket=SynthFrame.FAILED).filter(rejected=False)
    if frame_ids:
        return qs.filter(pk__in=frame_ids)
    return qs.filter(bucket__in=buckets or DEFAULT_BUCKETS)


def prelabel_boxes(frame, meta: dict) -> list[list[float]]:
    """Normalized ``cx cy w h`` boxes to start the frame's labels from."""
    w, h = frame.width, frame.height
    if not w or not h:
        return []
    targets = manifest.target_classes(meta)
    threshold = manifest.detector_threshold(meta)
    if frame.labels:
        boxes = [b["box"] for b in frame.labels if not targets or not b.get("cls") or b["cls"] in targets]
    else:
        boxes = [d["box"] for d in frame.detections
                 if (not targets or d.get("cls") in targets) and d.get("conf", 0) >= threshold]
    out = []
    for x1, y1, x2, y2 in boxes:
        x1, x2 = max(0.0, x1 / w), min(1.0, x2 / w)
        y1, y2 = max(0.0, y1 / h), min(1.0, y2 / h)
        if x2 > x1 and y2 > y1:
            out.append([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1])
    return out


def check(dataset_name: str, new_dataset: bool, class_name: str) -> None:
    """Refuse up front what would fail halfway; the API calls this before queueing."""
    if not NAME_RE.match(dataset_name or ""):
        raise MigrationError("Dataset name: letters, digits, '.', '_', '-', no slashes.")
    folder = source_root() / dataset_name
    if new_dataset:
        if Dataset.objects.filter(name=dataset_name).exists() or folder.exists():
            raise MigrationError(f"A dataset named {dataset_name!r} already exists.")
    else:
        if not Dataset.objects.filter(name=dataset_name).exists():
            raise MigrationError(f"No dataset named {dataset_name!r}.")
        if not (folder / "images").is_dir():
            raise MigrationError(f"{folder}/images does not exist (a cloud dataset?).")
        _class_index(folder, class_name)


def _class_index(folder: Path, class_name: str) -> int:
    try:
        classes = [c.strip() for c in (folder / "classes.txt").read_text(encoding="utf-8").splitlines() if c.strip()]
    except OSError:
        raise MigrationError(f"{folder.name} has no classes.txt.")
    if class_name not in classes:
        raise MigrationError(f"{folder.name} has no class {class_name!r} (it has: {', '.join(classes)}).")
    return classes.index(class_name)


def run_migration(migration: SynthMigration) -> SynthMigration:
    migration.status = SynthMigration.RUNNING
    migration.error = ""
    migration.save(update_fields=["status", "error"])
    try:
        _migrate(migration)
    except Exception as exc:
        migration.status = SynthMigration.FAILED
        migration.error = str(exc)[:4000]
        migration.finished_at = timezone.now()
        migration.save(update_fields=["status", "error", "finished_at"])
        raise
    migration.status = SynthMigration.DONE
    migration.finished_at = timezone.now()
    migration.save(update_fields=["status", "copied", "labelled", "unlabelled", "finished_at"])
    return migration


def _migrate(m: SynthMigration) -> None:
    run = m.run
    # The API checked the request before queueing. Here only the name: a retry of
    # a "new dataset" migration finds the folder its first attempt made, and
    # carries on into it.
    if not NAME_RE.match(m.dataset_name or ""):
        raise MigrationError(f"Bad dataset name {m.dataset_name!r}.")
    folder = source_root() / m.dataset_name
    frames = list(frames_for(run, buckets=m.buckets, frame_ids=m.frame_ids))
    if not frames:
        raise MigrationError("No frames match (all rejected, or none in those buckets).")

    created_dir = False
    if not folder.exists():
        (folder / "images").mkdir(parents=True)
        created_dir = True
        writer.write_atomic(folder / "classes.txt", f"{m.class_name}\n")
    class_id = _class_index(folder, m.class_name)
    images_dir, labels_dir = folder / "images", folder / "labels"

    todo = [f for f in frames if not (images_dir / target_name(run, f)).exists()]
    export = degrade.resolve(m.export) if m.export else None
    sizes: dict[str, tuple[int, int]] = {}
    exported: dict[str, dict] = {}
    try:
        if todo:
            from synthgen.services.images import cache_root

            (cache_root() / "tmp").mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=str(cache_root() / "tmp")) as tmp:
                tar_path = Path(tmp) / "frames.tar"
                node_api.download_archive(run.node, run.folder, [f.file for f in todo], tar_path)
                wanted = {f.file: f for f in todo}
                with tarfile.open(tar_path) as tar:
                    for member in tar:
                        frame = wanted.get(member.name)
                        if frame is None or not member.isfile():
                            continue
                        src = tar.extractfile(member)
                        dest = images_dir / target_name(run, frame)
                        part = dest.with_name(f".{dest.name}.part")
                        with open(part, "wb") as fh:
                            shutil.copyfileobj(src, fh)
                        if export:  # camera-style degradation, from the clean render
                            settings = degrade.concrete(export, f"{run.folder}/{frame.key}")
                            try:
                                sizes[dest.name] = degrade.degrade(part, dest, settings)
                            finally:
                                part.unlink(missing_ok=True)
                            exported[dest.name] = settings
                        else:
                            part.replace(dest)
                        del wanted[member.name]
                if wanted:
                    raise MigrationError(f"The node's archive lacked {len(wanted)} file(s), e.g. {next(iter(wanted))}.")
    except BaseException:
        if created_dir:
            shutil.rmtree(folder, ignore_errors=True)
        raise

    labelled = unlabelled = 0
    sidecar = _load_sidecar(folder)
    for f in frames:
        name = target_name(run, f)
        boxes = prelabel_boxes(f, run.meta) if m.prelabel else []
        label_file = labels_dir / f"{Path(name).stem}.txt"
        if boxes:
            labels_dir.mkdir(exist_ok=True)
            if not label_file.exists():  # never overwrite a label someone has corrected
                objects = [{"class_id": class_id, "bbox": tuple(b), "polygon": None} for b in boxes]
                w, h = sizes.get(name) or (f.width, f.height)
                writer.write_atomic(label_file, txt_format.objects_to_text(w, h, objects))
            labelled += 1
        else:
            unlabelled += 1
        sidecar[name] = {
            "node": run.node.name, "run": run.folder, "frame": f.key, "bucket": f.bucket,
            "score": f.score, "attrs": f.attrs, "metrics": f.metrics,
            **({"export": exported[name]} if name in exported
               else {"export": (sidecar.get(name) or {}).get("export")} if (sidecar.get(name) or {}).get("export")
               else {}),
        }
    writer.write_atomic(folder / SIDECAR, json.dumps({"version": 1, "images": sidecar}, indent=1) + "\n")

    entries = image_sources.load(m.dataset_name)
    origin = origin_name(run)
    for f in frames:
        entries.setdefault(target_name(run, f), {"origin": origin, "chain": [origin], "manual": False})
    image_sources.save(m.dataset_name, entries)

    with transaction.atomic():
        dataset = Dataset.objects.filter(name=m.dataset_name).first()
        if dataset is None:
            dataset = Dataset.objects.create(name=m.dataset_name, storage_type=Dataset.LOCAL)
        datasets_svc.detect_labels(dataset)
        for f in frames:
            f.migrated_dataset = m.dataset_name
            f.migrated_image = target_name(run, f)
        SynthFrame.objects.bulk_update(frames, ["migrated_dataset", "migrated_image"])
    m.copied, m.labelled, m.unlabelled = len(frames), labelled, unlabelled


def _load_sidecar(folder: Path) -> dict:
    try:
        doc = json.loads((folder / SIDECAR).read_text(encoding="utf-8"))
        return dict(doc.get("images") or {})
    except (OSError, ValueError, AttributeError):
        return {}


def dataset_boxes(run) -> dict:
    """Normalized x1 y1 x2 y2 boxes per frame key, read off the labels of the
    datasets this run's frames were migrated to: sizes for frames the detector
    missed, once someone has labelled them."""
    out: dict[str, list[dict]] = {}
    targets = manifest.target_classes(run.meta)
    classes_of: dict[str, list[str]] = {}
    rows = run.frames.exclude(migrated_dataset="").values_list("key", "migrated_dataset", "migrated_image")
    for key, ds, image in rows:
        labels_dir = source_root() / ds / "labels"
        label_file = datasets_svc.find_label_file(labels_dir, image)
        if label_file is None:
            continue
        try:
            _w, _h, objects = txt_format.parse_label_text(label_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if ds not in classes_of:
            try:
                classes_of[ds] = [c.strip() for c in (source_root() / ds / "classes.txt")
                                  .read_text(encoding="utf-8").splitlines() if c.strip()]
            except OSError:
                classes_of[ds] = []
        names = classes_of[ds]
        boxes = []
        for o in objects:
            name = names[o["class_id"]] if 0 <= o["class_id"] < len(names) else ""
            if targets and name and name not in targets:
                continue
            cx, cy, w, h = o["bbox"]
            boxes.append({"cls": "", "box": [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]})
        if boxes:
            out[key] = boxes
    return out
