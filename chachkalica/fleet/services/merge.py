"""Merge several source datasets into one brand-new dataset.

A source dataset on disk is ``data/source/<name>/`` = images (flat or under
``images/``) + a ``classes.txt``, and *optionally* a ``labels/`` folder of YOLO
``.txt`` files (the "labeled" datasets — see ``datasets.detect_labels``). Merging
combines the images and writes a single ``classes.txt`` in one unified 0-based
index space. By default it keeps **only the class names present in every
selected dataset** (matched by name); a caller can instead pick any classes
from the union (``classes=``). A picked class that some sources lack is kept
for the sources that have it, and those other sources simply contribute no
boxes of it.

The merged dataset uses the canonical YOLO layout: images under ``images/`` and,
for any source dataset that *has* labels, its annotations are carried over into
``labels/`` with each class index remapped from that dataset's own order into the
merged order. Annotations whose class did not survive the intersection are
dropped. Unlabeled source datasets contribute images only, so a merge of mixed
inputs is partially labeled. Nothing under ``target/`` is read or written here.

Annotation tag answers come along with the labels they describe: each labeled
source's ``labels/annotation_tags.json`` is folded into the merged one under the
new image names, with every box's ``row`` renumbered for the lines the class
intersection dropped. The merged dataset is assigned the sources' tag sets that
still fit its classes.

Every merged image also gets a reference to the dataset it came from (see
``image_sources``). An image that already carries one -- because its source was
itself a merge -- keeps its origin and only gains a step in its chain.
"""

import hashlib
import json
import re
import shutil
from pathlib import Path

from fleet.models import Dataset, ImageSource
from fleet.reconcile import tag_values, writer
from fleet.reconcile.txt_format import _is_int_token
from fleet.services import datasets as datasets_svc
from fleet.services import image_sources
from fleet.services import lsapi
from fleet.services.paths import source_root

# A bare directory name: letters/digits/_/-/. with no path separators or `..`.
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")

# Most filesystems (ext4 included) cap a single filename at 255 bytes.
_MAX_FILENAME_BYTES = 255


def _merged_image_name(dataset_name: str, image_name: str) -> str:
    """Prefix ``image_name`` with its source ``dataset_name``, staying under the
    filesystem's filename length limit.

    Long dataset names combined with an already-long image name can otherwise
    push ``f"{dataset_name}__{image_name}"`` past the limit and make
    ``shutil.copy2`` fail with ``OSError: [Errno 36] File name too long``. When
    that would happen, the dataset-name portion is truncated and a short hash
    of the full name is appended so images from differently-named datasets
    can't collide after truncation.
    """
    candidate = f"{dataset_name}__{image_name}"
    if len(candidate.encode("utf-8")) <= _MAX_FILENAME_BYTES:
        return candidate

    digest = hashlib.sha1(dataset_name.encode("utf-8")).hexdigest()[:8]
    stem = Path(image_name).stem
    suffix = Path(image_name).suffix
    fixed = f"__{digest}__{stem}{suffix}".encode("utf-8")
    if len(fixed) > _MAX_FILENAME_BYTES:
        # The image name alone is (nearly) at the limit -- e.g. an image that an
        # earlier merge already truncated -- so no dataset-name budget is left.
        # Truncate the image stem too, keeping a hash of the full image name so
        # two long names sharing a prefix still map apart.
        image_digest = hashlib.sha1(image_name.encode("utf-8")).hexdigest()[:8]
        reserved = len(f"__{digest}___{image_digest}{suffix}".encode("utf-8"))
        stem_budget = max(_MAX_FILENAME_BYTES - reserved, 0)
        short_stem = stem.encode("utf-8")[:stem_budget].decode("utf-8", "ignore")
        return f"__{digest}__{short_stem}_{image_digest}{suffix}"
    budget = max(_MAX_FILENAME_BYTES - len(fixed), 0)
    truncated_name = dataset_name.encode("utf-8")[:budget].decode("utf-8", "ignore")
    return f"{truncated_name}__{digest}__{stem}{suffix}"


def _dataset_classes(src: Path, dataset: Dataset) -> tuple[list[str], list[str]]:
    """Return (class names, tool keywords) for a dataset's classes.txt."""
    classes_file = src / dataset.name / "classes.txt"
    lsapi.require_path(classes_file, kind="Classes file")
    return lsapi.parse_classes_file(classes_file)


def _tool_identity(tool: str) -> str:
    """Return the Label Studio control identity for a tool keyword."""
    spec = lsapi.LABEL_TOOLS.get(tool)
    return spec[1] if spec else tool


def compute_intersection(datasets: list[Dataset]) -> tuple[list[str], list[str], list[str]]:
    """Compute (kept_names, dropped_names, tools) across datasets.

    ``kept`` = names present in *every* dataset, ordered by their position in the
    first dataset. ``dropped`` = every other name seen (for the preview), in
    first-appearance order. ``tools`` = tool keywords present in every dataset,
    ordered by their position in the first dataset.
    """
    src = source_root()
    per_dataset_names: list[list[str]] = []
    per_dataset_tools: list[list[str]] = []
    for dataset in datasets:
        names, ds_tools = _dataset_classes(src, dataset)
        per_dataset_names.append(names)
        per_dataset_tools.append(ds_tools)

    if not per_dataset_names:
        return [], [], []

    common = set(per_dataset_names[0])
    for names in per_dataset_names[1:]:
        common &= set(names)

    kept = [name for name in per_dataset_names[0] if name in common]

    common_tool_ids = {_tool_identity(tool) for tool in per_dataset_tools[0]}
    for ds_tools in per_dataset_tools[1:]:
        common_tool_ids &= {_tool_identity(tool) for tool in ds_tools}

    seen_tool_ids: set[str] = set()
    tools = []
    for tool in per_dataset_tools[0]:
        tool_id = _tool_identity(tool)
        if tool_id in common_tool_ids and tool_id not in seen_tool_ids:
            tools.append(tool)
            seen_tool_ids.add(tool_id)

    dropped: list[str] = []
    for names in per_dataset_names:
        for name in names:
            if name not in common and name not in dropped:
                dropped.append(name)

    return kept, dropped, tools


def class_coverage(datasets: list[Dataset]) -> list[dict]:
    """Every class name across ``datasets``, with which datasets have it.

    Ordered by first appearance (datasets in the given order, each in its own
    classes.txt order): ``[{"name", "datasets": [dataset names]}]``.
    """
    src = source_root()
    out: dict[str, list[str]] = {}
    for dataset in datasets:
        names, _tools = _dataset_classes(src, dataset)
        for name in names:
            holders = out.setdefault(name, [])
            if dataset.name not in holders:
                holders.append(dataset.name)
    return [{"name": name, "datasets": holders} for name, holders in out.items()]


def resolve_classes(datasets: list[Dataset], classes: list[str] | None) -> tuple[list[str], list[str]]:
    """(kept, dropped) for a merge of ``datasets``.

    ``classes=None`` keeps the names every dataset has. Otherwise keeps the
    picked names, in union order. A name no selected dataset has is an error.
    """
    if classes is None:
        kept, dropped, _tools = compute_intersection(datasets)
        return kept, dropped
    union = [row["name"] for row in class_coverage(datasets)]
    unknown = [name for name in classes if name not in union]
    if unknown:
        raise RuntimeError("No selected dataset has the class(es): " + ", ".join(unknown))
    picked = set(classes)
    return [n for n in union if n in picked], [n for n in union if n not in picked]


def merge_datasets(datasets: list[Dataset], new_name: str, classes: list[str] | None = None) -> dict:
    """Build a new merged dataset on disk + DB row. Returns a summary dict.

    ``classes`` picks the merged class list from the union of the sources'
    classes (see :func:`resolve_classes`); None keeps the common ones.
    """
    new_name = (new_name or "").strip()
    if len(datasets) < 2:
        raise RuntimeError("Select at least two datasets to merge.")
    if not _NAME_RE.match(new_name):
        raise RuntimeError(
            f"Invalid dataset name {new_name!r}: use letters, digits, '.', '_', '-' "
            "and no path separators."
        )
    if Dataset.objects.filter(name=new_name).exists():
        raise RuntimeError(f"A dataset named {new_name!r} already exists.")

    cloud = [d.name for d in datasets if d.storage_type != Dataset.LOCAL]
    if cloud:
        raise RuntimeError(
            "Merge supports local-storage datasets only; these are cloud: "
            + ", ".join(cloud)
        )

    src = source_root()
    new_dir = src / new_name
    if new_dir.exists():
        raise RuntimeError(f"Source directory already exists: {new_dir}")

    _common, _dropped, tools = compute_intersection(datasets)
    kept, dropped = resolve_classes(datasets, classes)
    if not kept:
        if classes is None:
            raise RuntimeError("The selected datasets share no common class names.")
        raise RuntimeError("Pick at least one class to keep.")
    if not tools:
        raise RuntimeError("The selected datasets share no common labeling tools.")

    # Every source's tag document up front: the merged tag list has to be
    # settled before any image's answers can be filtered against it.
    tag_docs = {dataset.name: _load_tag_document(dataset) for dataset in datasets}
    tag_specs = _merged_tag_specs(tag_docs.values(), kept)
    tag_names = {spec["name"] for spec in tag_specs}

    new_dir.mkdir(parents=True)
    try:
        images_dir = new_dir / "images"
        labels_dir = new_dir / "labels"
        images_dir.mkdir()
        labels_dir.mkdir()

        kept_index = {name: i for i, name in enumerate(kept)}

        images = 0
        labels = 0
        sources: dict[str, dict] = {}
        tagged: dict[str, dict] = {}
        for dataset in datasets:
            carried = image_sources.load(dataset.name)
            # Map this dataset's own class indices onto the merged order; classes
            # that didn't survive the intersection are simply absent from `remap`.
            names, _ = _dataset_classes(src, dataset)
            remap = {
                old: kept_index[name]
                for old, name in enumerate(names)
                if name in kept_index
            }
            labeled = datasets_svc.detect_labels(dataset, persist=False)
            labels_src = datasets_svc.labels_source_dir(dataset) if labeled else None
            tag_images = (tag_docs[dataset.name] or {}).get("images") or {}

            image_dir = lsapi.image_source_dir(src / dataset.name)
            for img in sorted(image_dir.iterdir()):
                if img.suffix.lower() not in lsapi.IMAGE_EXTENSIONS:
                    continue
                merged_name = _merged_image_name(dataset.name, img.name)
                shutil.copy2(img, images_dir / merged_name)
                sources[merged_name] = image_sources.carried_entry(
                    dataset.name, img.name, carried.get(img.name))
                images += 1

                if labels_src is None:
                    continue
                label_file = _find_label_file(labels_src, img.name)
                rows: dict[int, int] = {}
                if label_file is not None:
                    remapped, rows = _remap_label_text(label_file.read_text(encoding="utf-8"), remap)
                    if remapped:
                        writer.write_atomic(labels_dir / f"{Path(merged_name).stem}.txt", remapped)
                        labels += 1
                # Frame-only answers exist for images with no boxes at all, so
                # this runs whether or not a label file was written.
                entry = _remap_tag_entry(tag_images.get(img.name), rows, remap, tag_names)
                if entry is not None:
                    tagged[merged_name] = entry

        header = f"# tools: {', '.join(tools)}\n" if tools else ""
        writer.write_atomic(new_dir / "classes.txt", header + "\n".join(kept) + "\n")
        image_sources.save(new_name, sources)
        if tagged:
            document = tag_values.build_document(
                dataset=new_name, annotator=None, specs=tag_specs, images=tagged)
            writer.write_atomic(tag_values.tags_path(labels_dir), json.dumps(document, indent=2))

        # A merge copies its sources on purpose, so it starts "kept as is":
        # neither it nor the sources get flagged for sharing those images.
        dataset_row = Dataset.objects.create(name=new_name, storage_type=Dataset.LOCAL,
                                             dup_keep=True)
        # Flip has_labels from the labels we just wrote (False when none carried over).
        datasets_svc.detect_labels(dataset_row)
        tag_sets, skipped_tag_sets = _assign_tag_sets(dataset_row, datasets)
    except BaseException:
        shutil.rmtree(new_dir, ignore_errors=True)
        ImageSource.objects.filter(dataset_name=new_name).delete()
        # Checked absent above, so any row by this name is the one made here.
        Dataset.objects.filter(name=new_name).delete()
        raise

    return {
        "new_name": new_name,
        "dataset_id": dataset_row.id,
        "images": images,
        "labels": labels,
        "tagged_images": len(tagged),
        "tag_sets": tag_sets,
        "skipped_tag_sets": skipped_tag_sets,
        "kept": kept,
        "dropped": dropped,
        "sources": [d.name for d in datasets],
    }


def _load_tag_document(dataset: Dataset) -> dict | None:
    """A source dataset's ``labels/annotation_tags.json``, or None without one."""
    path = tag_values.tags_path(datasets_svc.labels_source_dir(dataset))
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"{dataset.name}: unreadable tag file {path} ({exc})") from exc


def _merged_tag_specs(documents, kept: list[str]) -> list[dict]:
    """The tag definitions of the merged document, first definition of a name wins.

    A tag's class list is cut down to the classes that survived the merge, and
    a tag tied only to dropped classes goes entirely: nothing it could be asked
    of is left in the merged labels.
    """
    kept_set = set(kept)
    specs: list[dict] = []
    seen: set[str] = set()
    for document in documents:
        for spec in (document or {}).get("tags") or []:
            name = spec.get("name")
            if not name or name in seen:
                continue
            seen.add(name)
            classes = list(spec.get("classes") or [])
            surviving = [c for c in classes if c in kept_set]
            if classes and not surviving:
                continue
            specs.append({**spec, "classes": surviving})
    return specs


def _remap_tag_entry(entry: dict | None, rows: dict[int, int], remap: dict[int, int],
                     tag_names: set[str]) -> dict | None:
    """Carry one image's tag answers into the merged label file's numbering.

    ``rows`` maps the source ``.txt`` row of each surviving box to its merged
    row, so a box whose line was dropped loses its answers and every box after
    it shifts up with its line. Returns None when no answer survives, matching
    :func:`tag_values.image_entry`.
    """
    if not entry:
        return None
    frame = {name: value for name, value in (entry.get("frame") or {}).items()
             if name in tag_names}

    boxes = []
    for box in entry.get("boxes") or []:
        new_row = rows.get(box.get("row"))
        # A class_id outside the remap means the sidecar had already drifted
        # from its .txt; its answers can't be trusted onto the merged box.
        if new_row is None or box.get("class_id") not in remap:
            continue
        answers = {name: value for name, value in (box.get("tags") or {}).items()
                   if name in tag_names}
        boxes.append({"row": new_row, "class_id": remap[box["class_id"]], "tags": answers})
    boxes.sort(key=lambda box: box["row"])

    if not frame and not any(box["tags"] for box in boxes):
        return None
    out: dict = {}
    if frame:
        out["frame"] = frame
    if any(box["tags"] for box in boxes):
        out["boxes"] = boxes
    return out


def _assign_tag_sets(dataset: Dataset, sources: list[Dataset]) -> tuple[list[str], list[str]]:
    """Give the merged dataset every source tag set that still fits it.

    A set is skipped when :func:`datasets.tag_problems` objects to it -- a tag
    tied to a class the merge dropped, or a name clash with a set already
    assigned. Returns (assigned names, skipped names).
    """
    assigned: list = []
    skipped: list[str] = []
    seen: set[int] = set()
    for source in sources:
        for tag_set in source.tag_sets.order_by("name"):
            if tag_set.pk in seen:
                continue
            seen.add(tag_set.pk)
            if datasets_svc.tag_problems(dataset, assigned + [tag_set]):
                skipped.append(tag_set.name)
            else:
                assigned.append(tag_set)
    dataset.tag_sets.set(assigned)
    return [tag_set.name for tag_set in assigned], skipped


def _find_label_file(labels_dir: Path, image_filename: str) -> Path | None:
    """Locate an image's YOLO label file, mirroring ``load_predictions_for_image``.

    Tries ``<image_filename>.txt`` (the app's own convention, e.g. ``img.jpg.txt``)
    then ``<stem>.txt`` (standard YOLO, e.g. ``img.txt``). Returns None if neither.
    """
    for candidate in (
        labels_dir / f"{image_filename}.txt",
        labels_dir / f"{Path(image_filename).stem}.txt",
    ):
        try:
            if candidate.exists():
                return candidate
        except OSError:
            # "<image filename>.txt" can exceed NAME_MAX (255) for long image
            # names; pathlib only swallows ENOENT-style errors, not ENAMETOOLONG.
            continue
    return None


def _remap_label_text(text: str, remap: dict[int, int]) -> tuple[str, dict[int, int]]:
    """Rewrite a YOLO label file's class indices into the merged index space.

    Only the leading class-index token of each annotation line is changed; the
    coordinate/polygon tokens pass through verbatim. Lines whose class is not in
    ``remap`` (dropped from the intersection, or an out-of-range index) are
    removed. An optional app-format ``width height`` header (two integer tokens on
    the first non-empty line) is preserved. Returns ``""`` when no annotation
    lines survive, so the caller writes no file for that image.

    Also returns ``{old row: new row}`` for every surviving annotation line --
    the renumbering the image's tag answers need (see :mod:`tag_values`).
    """
    out: list[str] = []
    rows: dict[int, int] = {}
    row = 0
    header_checked = False
    kept_any = False
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        tokens = line.split()
        if not header_checked:
            header_checked = True
            if len(tokens) == 2 and all(_is_int_token(tok) for tok in tokens):
                out.append(line)  # width height header — keep as-is
                continue
        if len(tokens) < 5:
            continue
        old = int(float(tokens[0]))
        row += 1
        if old not in remap:
            continue
        tokens[0] = str(remap[old])
        rows[row - 1] = len(rows)
        out.append(" ".join(tokens))
        kept_any = True

    if not kept_any:
        return "", {}
    return "\n".join(out) + "\n", rows


# ── append: merge more datasets into one that already exists ─────────────────

def append_to_dataset(target: Dataset, sources: list[Dataset]) -> dict:
    """Add ``sources``' images (and labels) to the existing dataset ``target``.

    The counterpart of :func:`merge_datasets` for a dataset that already has
    evals: ``target`` keeps its row, its ``classes.txt`` and every image it
    already holds under the same name, so an eval re-run on it only has to
    predict the images this adds (see the trainer's prediction reuse). New
    images are named exactly as a fresh merge would name them
    (``<source>__<image>``) and get an ``image_sources`` entry the same way.

    Class indices are remapped by name onto ``target``'s classes; a source class
    ``target`` does not have is dropped, the same as a class a merge does not
    keep. Refused, with nothing written: a cloud dataset, appending a dataset
    to itself, an unlabeled source into a labeled target (its images would
    silently count as negatives), and any source whose images are already in
    ``target`` (a name collision means it was appended before).
    """
    sources = [s for s in sources if s.pk != target.pk]
    if not sources:
        raise RuntimeError("Pick at least one dataset other than the target to add.")
    cloud = [d.name for d in [target, *sources] if d.storage_type != Dataset.LOCAL]
    if cloud:
        raise RuntimeError("Append supports local-storage datasets only; these are cloud: "
                           + ", ".join(cloud))

    src = source_root()
    target_dir = src / target.name
    images_dir = lsapi.image_source_dir(target_dir)
    target_classes, _tools = _dataset_classes(src, target)
    target_index = {name: i for i, name in enumerate(target_classes)}
    target_labeled = datasets_svc.detect_labels(target, persist=False)
    labels_dir = datasets_svc.labels_source_dir(target)

    # Plan every copy before writing anything, so a refusal leaves no trace.
    plans = []
    existing = {p.name for p in images_dir.iterdir()} if images_dir.is_dir() else set()
    for source in sorted(sources, key=lambda d: d.name):
        labeled = datasets_svc.detect_labels(source, persist=False)
        if target_labeled and not labeled:
            raise RuntimeError(
                f"{source.name} has no source labels; adding it to labeled {target.name} "
                "would make all its images negatives. Promote its labels first.")
        names, _ = _dataset_classes(src, source)
        remap = {old: target_index[name] for old, name in enumerate(names) if name in target_index}
        dropped = [name for name in names if name not in target_index]
        image_dir = lsapi.image_source_dir(src / source.name)
        images = [img for img in sorted(image_dir.iterdir())
                  if img.suffix.lower() in lsapi.IMAGE_EXTENSIONS]
        merged = [_merged_image_name(source.name, img.name) for img in images]
        clash = [name for name in merged if name in existing]
        if clash:
            raise RuntimeError(
                f"{len(clash)} of {source.name}'s images are already in {target.name} "
                f"(e.g. {clash[0]}) — it looks appended already.")
        existing.update(merged)
        plans.append((source, labeled, remap, dropped, list(zip(images, merged))))

    target_doc = _load_tag_document(target) if target_labeled else None
    tag_names = {spec["name"] for spec in (target_doc or {}).get("tags") or []}
    target_tags = dict((target_doc or {}).get("images") or {})

    entries = image_sources.load(target.name)
    written: list[Path] = []
    summary = []
    try:
        if target_labeled:
            labels_dir.mkdir(parents=True, exist_ok=True)
        for source, labeled, remap, dropped, pairs in plans:
            carried = image_sources.load(source.name)
            labels_src = datasets_svc.labels_source_dir(source) if labeled else None
            source_doc = _load_tag_document(source) if (labeled and target_doc) else None
            source_tags = (source_doc or {}).get("images") or {}
            n_labels = 0
            for img, merged_name in pairs:
                dest = images_dir / merged_name
                shutil.copy2(img, dest)
                written.append(dest)
                entries[merged_name] = image_sources.carried_entry(
                    source.name, img.name, carried.get(img.name))
                if labels_src is None or not target_labeled:
                    continue
                label_file = _find_label_file(labels_src, img.name)
                rows: dict[int, int] = {}
                if label_file is not None:
                    remapped, rows = _remap_label_text(label_file.read_text(encoding="utf-8"), remap)
                    if remapped:
                        label_dest = labels_dir / f"{Path(merged_name).stem}.txt"
                        writer.write_atomic(label_dest, remapped)
                        written.append(label_dest)
                        n_labels += 1
                if tag_names:
                    entry = _remap_tag_entry(source_tags.get(img.name), rows, remap, tag_names)
                    if entry is not None:
                        target_tags[merged_name] = entry
            summary.append({"dataset": source.name, "images": len(pairs), "labels": n_labels,
                            "dropped_classes": dropped})
    except BaseException:
        for path in written:
            path.unlink(missing_ok=True)
        raise

    image_sources.save(target.name, entries)
    if target_doc is not None:
        document = tag_values.build_document(
            dataset=target.name, annotator=target_doc.get("annotator"),
            specs=target_doc.get("tags") or [], images=target_tags)
        writer.write_atomic(tag_values.tags_path(labels_dir), json.dumps(document, indent=2))
    datasets_svc.detect_labels(target)
    return {
        "dataset": target.name,
        "dataset_id": target.pk,
        "added": summary,
        "images": sum(s["images"] for s in summary),
        "labels": sum(s["labels"] for s in summary),
    }
