"""Dataset pages the console draws itself: the label previewer and analytics.

Both read through the same services the classic admin pages use. The
previewer's per-image endpoints (``dataset-preview/data/``, the by-name image
and thumbnail) stay on the classic ``DatasetAdmin``; this module only adds what
the classic shell rendered server-side, plus a per-image label count so the
console can draw the whole dataset as one strip.
"""

from pathlib import Path

from django.urls import reverse

from fleet.models import Annotator, Dataset
from fleet.services import analytics as analytics_svc
from fleet.services import datasets as datasets_svc
from fleet.services import lsapi
from fleet.services.paths import source_root, target_root


def _label_counts(label_dir: Path | None, images: list[Path]) -> list[int]:
    """Objects per image in ``label_dir``; -1 where the image has no label file.

    Lists the directory once instead of probing two names per image, and
    matches the same two names ``datasets.find_label_file`` tries
    (``img.jpg.txt`` first, then ``img.txt``).
    """
    if label_dir is None or not label_dir.is_dir():
        return [-1] * len(images)
    files = {p.name: p for p in label_dir.iterdir() if p.suffix == ".txt"}
    counts = []
    for image in images:
        path = files.get(f"{image.name}.txt") or files.get(f"{image.stem}.txt")
        if path is None:
            counts.append(-1)
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            counts.append(-1)
            continue
        counts.append(sum(1 for line in text.splitlines() if line.strip()))
    return counts


def default_source(dataset, annotators):
    """The classic preview form's default: source labels, else the first synced annotator."""
    from training.models import ExperimentDataset  # noqa: PLC0415

    if datasets_svc.detect_labels(dataset, persist=False):
        return ExperimentDataset.SOURCE, None
    for a in annotators:
        if any((target_root() / dataset.name / a.username).glob("*.txt")):
            return ExperimentDataset.ANNOTATOR, a
    return ExperimentDataset.SOURCE, None


def preview_context(dataset: Dataset, params) -> dict:
    """Everything the label previewer needs up front, for one label source."""
    from training.models import ExperimentDataset  # noqa: PLC0415
    from training.services import config_gen  # noqa: PLC0415

    annotators = list(Annotator.objects.filter(status=Annotator.ACTIVE).order_by("username"))
    label_source = params.get("label_source") or ""
    annotator = None
    if label_source:
        annotator = next((a for a in annotators if str(a.pk) == (params.get("annotator") or "")), None)
        if annotator is None and params.get("annotator"):
            annotator = Annotator.objects.filter(pk=params.get("annotator")).first()
    else:
        label_source, annotator = default_source(dataset, annotators)
    explicit = (params.get("explicit_labels_path") or "").strip()

    label_dir, problem = None, ""
    try:
        resolved = config_gen.resolve_label_dir(dataset, label_source, annotator, explicit)
        if resolved is not None and Path(resolved).is_dir():
            label_dir = Path(resolved)
        elif resolved is not None:
            problem = f"No labels folder at {resolved}."
    except (ValueError, FileNotFoundError) as exc:
        problem = str(exc)

    root = source_root() / dataset.name
    try:
        images = lsapi.list_dataset_images(root)
    except (FileNotFoundError, NotADirectoryError):
        images = []
    try:
        classes = config_gen.dataset_classes(dataset)
    except (FileNotFoundError, RuntimeError):
        classes = []

    synced = []
    for a in annotators:
        folder = target_root() / dataset.name / a.username
        n = sum(1 for _ in folder.glob("*.txt")) if folder.is_dir() else 0
        synced.append({"pk": a.pk, "username": a.username, "labels": n})

    return {
        "dataset": {"pk": dataset.pk, "name": dataset.name},
        "label_source": label_source,
        "annotator": annotator.pk if annotator else None,
        "explicit_labels_path": explicit,
        "sources": [{"value": v, "label": str(lbl)} for v, lbl in ExperimentDataset.LABEL_SOURCE_CHOICES
                    if v != getattr(ExperimentDataset, "NONE", None)],
        "annotators": synced,
        "has_source_labels": datasets_svc.detect_labels(dataset, persist=False),
        "has_labels": label_dir is not None,
        "label_dir": str(label_dir) if label_dir else "",
        "problem": problem,
        "classes": classes,
        "tag_sets": [t.name for t in dataset.tag_sets.all()],
        "tag_names": [t.name for t in dataset.annotation_tags()],
        "images": [p.name for p in images],
        "counts": _label_counts(label_dir, images),
        "urls": {
            "data": reverse("admin:fleet_dataset_preview_data"),
            "image": reverse("admin:fleet_dataset_overlap_image"),
            "classic": reverse("admin:fleet_dataset_preview_labels", args=[dataset.pk]),
        },
    }


def _report_json(report: dict) -> dict:
    dataset = report["dataset"]
    out = {k: v for k, v in report.items() if k not in ("dataset", "label_gradient", "image_gradient")}
    out["dataset"] = {"pk": dataset.pk, "name": dataset.name}
    return out


def analytics(datasets) -> dict:
    """``analyze_selected``'s reports as JSON, with the same skip and error rules."""
    reports, skipped, errors = [], [], []
    for dataset in sorted(datasets, key=lambda d: d.name):
        if not datasets_svc.detect_labels(dataset, persist=False):
            skipped.append(dataset.name)
            continue
        try:
            reports.append(_report_json(analytics_svc.analyze_dataset(dataset)))
        except (FileNotFoundError, RuntimeError) as exc:
            errors.append(f"{dataset.name}: {exc}")
    return {
        "reports": reports,
        "skipped": skipped,
        "errors": errors,
        "fix_url": reverse("admin:fleet_dataset_quality_fix"),
    }


def duplicates_context(dataset: Dataset, classic_base: str) -> dict:
    """The duplicates page for one dataset: the same summary the classic page reads.

    ``classic_base`` is the classic admin prefix (``/admin/`` or a section's),
    so the review/resolve viewers, which stay classic, open in the right one.
    """
    summary = dataset.dup_summary or {}
    overlaps = []
    for entry in summary.get("overlaps", ()):
        peer = Dataset.objects.filter(name=entry["name"]).order_by("pk").first()
        if peer is not None:
            overlaps.append({"name": entry["name"], "pk": peer.pk, "images": entry.get("images", 0),
                             "exact": entry.get("exact", 0), "near": entry.get("near", 0)})
    return {
        "dataset": {
            "pk": dataset.pk,
            "name": dataset.name,
            "status": dataset.dup_status or "unchecked",
            "status_display": dataset.get_dup_status_display(),
            "checked_at": dataset.dup_checked_at.isoformat() if dataset.dup_checked_at else None,
            "error": dataset.dup_error or "",
            "keep": bool(dataset.dup_keep),
            "local": dataset.storage_type == Dataset.LOCAL,
        },
        "image_count": summary.get("image_count"),
        "intra_extra": summary.get("intra_extra") or 0,
        "overlaps": overlaps,
        "kept_overlaps": [{"name": e["name"], "images": e.get("images", 0)}
                          for e in summary.get("kept_overlaps") or ()],
        # The classic page: its POST runs the review/resolve viewers, which the
        # console doesn't draw yet.
        "classic": f"{classic_base}fleet/dataset/{dataset.pk}/duplicates/",
    }
