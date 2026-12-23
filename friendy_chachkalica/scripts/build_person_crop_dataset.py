#!/usr/bin/env python3
"""Crop every detected person out of a YOLO source dataset, letterboxed to a
fixed square canvas.

Given one YOLO source dataset (``<root>/<name>/{classes.txt,images,labels}``),
this runs the frozen YOLOX person detector over every image and emits, per
detected person, one crop:

* the person box exactly as the detector found it (no padding) — cropped from
  the source frame;
* resized (up or down, aspect preserved) so its longest side is
  ``--letterbox-size``;
* letterboxed onto a ``--letterbox-size`` square canvas, padded with YOLOX's
  native gray (114): the resized crop is anchored top-left, so all the padding
  lands on the bottom and/or right edge rather than being split evenly.

Every label from the source image that survives the crop is carried over,
unchanged in class id (this walks one dataset, so there is no class merge to
do — ``classes.txt`` is copied through as-is): clipped to the person box, kept
only if at least ``--min-visible-fraction`` of its original area remains, then
remapped through the same crop-offset + letterbox-scale transform the pixels
went through, so a label box and its crop always agree.

Images with no detected person are skipped entirely — this dataset is
specifically the person crops, not a whole-frame fallback (see
``build_weapon_person_crop_dataset.py`` for that variant).

Requires the repo root on ``PYTHONPATH`` (it imports ``chachak``) and a GPU for
the TensorRT detector — i.e. the trainer image:

    docker run --rm --gpus all --shm-size=2g \\
      -v "$PWD":/repo -v "$PWD/chachkalica/data":/app/data -v "$PWD/models":/app/models:ro \\
      -e PYTHONPATH=/repo chackalica-trainer \\
      python /repo/friendy_chachkalica/scripts/build_person_crop_dataset.py \\
        --source-root /app/data/source --dataset test_dataset_0 \\
        --out-name test_dataset_people_0 \\
        --person-box-cache /app/data/_dbg/person_boxes
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader

from chachak.boxes import xywhn_preds_to_xyxy
from chachak.detector import load_detector

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
MANIFEST_FILENAME = "manifest.jsonl"
REPORT_FILENAME = "build_report.json"
LETTERBOX_PAD_VALUE = 114

Box = List[float]
Label = Tuple[int, Box]


# ───────────────────────────────── geometry ─────────────────────────────────

def read_classes_file(path: Path) -> List[str]:
    """Class names from a ``classes.txt``, ignoring blanks and ``#`` comments."""
    if not path.is_file():
        return []
    return [
        line.strip()
        for line in path.read_text().splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]


def read_yolo_labels(path: Path, width: int, height: int) -> List[Label]:
    """A YOLO ``.txt`` as ``[(class_id, [x1, y1, x2, y2])]`` in pixels."""
    if not path.is_file():
        return []
    rows: List[Label] = []
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            class_id = int(float(parts[0]))
            cx, cy, box_w, box_h = (float(value) for value in parts[1:5])
        except ValueError:
            continue
        rows.append((
            class_id,
            [
                (cx - box_w / 2) * width,
                (cy - box_h / 2) * height,
                (cx + box_w / 2) * width,
                (cy + box_h / 2) * height,
            ],
        ))
    return rows


def box_area(box: Box) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def integer_window(box: Box, width: int, height: int) -> Tuple[int, int, int, int]:
    """Snap a box to whole pixels, clamped inside the frame."""
    x1 = int(min(max(math.floor(box[0]), 0), max(width - 1, 0)))
    y1 = int(min(max(math.floor(box[1]), 0), max(height - 1, 0)))
    x2 = int(min(max(math.ceil(box[2]), x1 + 1), width))
    y2 = int(min(max(math.ceil(box[3]), y1 + 1), height))
    return x1, y1, x2, y2


def labels_in_window(
    labels: Sequence[Label],
    window: Tuple[int, int, int, int],
    min_visible_fraction: float,
) -> List[Label]:
    """Every label visible in ``window``, clipped, in window-local pixels."""
    wx1, wy1, wx2, wy2 = window
    kept: List[Label] = []
    for class_id, box in labels:
        area = box_area(box)
        if area <= 0:
            continue
        x1, y1 = max(box[0], wx1), max(box[1], wy1)
        x2, y2 = min(box[2], wx2), min(box[3], wy2)
        if x2 <= x1 or y2 <= y1:
            continue
        if ((x2 - x1) * (y2 - y1)) / area < min_visible_fraction:
            continue
        kept.append((class_id, [x1 - wx1, y1 - wy1, x2 - wx1, y2 - wy1]))
    return kept


def letterbox_labels(
    labels: Sequence[Label], scale: float,
) -> List[Label]:
    """Scale window-local labels by the letterbox resize (top-left anchored, no offset)."""
    return [
        (class_id, [x1 * scale, y1 * scale, x2 * scale, y2 * scale])
        for class_id, (x1, y1, x2, y2) in labels
    ]


def yolo_lines(labels: Sequence[Label], size: int) -> List[str]:
    lines = []
    for class_id, (x1, y1, x2, y2) in labels:
        box_w, box_h = (x2 - x1) / size, (y2 - y1) / size
        if box_w <= 0 or box_h <= 0:
            continue
        cx, cy = (x1 + x2) / 2.0 / size, (y1 + y2) / 2.0 / size
        lines.append(f"{class_id} {cx:.6f} {cy:.6f} {box_w:.6f} {box_h:.6f}")
    return lines


def letterbox_crop(
    array: np.ndarray, window: Tuple[int, int, int, int], size: int,
) -> Tuple[Image.Image, float, int, int]:
    """Crop ``window`` out of ``array``, then letterbox it onto a ``size`` square.

    Resizes (up or down) so the longest side hits ``size``, then pastes it into
    the canvas's top-left corner, leaving the padding on the bottom/right.
    Returns ``(canvas, scale, resized_w, resized_h)``.
    """
    x1, y1, x2, y2 = window
    crop = Image.fromarray(np.ascontiguousarray(array[y1:y2, x1:x2]))
    width, height = crop.size
    scale = size / max(width, height)
    resized_w = max(1, round(width * scale))
    resized_h = max(1, round(height * scale))
    resized = crop.resize((resized_w, resized_h), Image.BILINEAR)
    canvas = Image.new("RGB", (size, size), (LETTERBOX_PAD_VALUE,) * 3)
    canvas.paste(resized, (0, 0))
    return canvas, scale, resized_w, resized_h


# ─────────────────────────────── source reading ────────────────────────────

class SourceImages(torch.utils.data.Dataset):
    """Decodes one source dataset's images (and raw labels) in DataLoader workers."""

    def __init__(self, images_dir: Path, labels_dir: Path, relative_paths: Sequence[Path]) -> None:
        self.images_dir = images_dir
        self.labels_dir = labels_dir
        self.relative_paths = list(relative_paths)

    def __len__(self) -> int:
        return len(self.relative_paths)

    def __getitem__(self, index: int) -> dict:
        relative = self.relative_paths[index]
        path = self.images_dir / relative
        try:
            image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        except OSError as exc:
            return {"relative": relative, "error": str(exc)}
        array = np.asarray(image)
        height, width = array.shape[:2]
        return {
            "relative": relative,
            "array": array,
            "width": width,
            "height": height,
            "raw_labels": read_yolo_labels(
                (self.labels_dir / relative).with_suffix(".txt"), width, height
            ),
        }


def list_images(images_dir: Path) -> List[Path]:
    return sorted(
        path.relative_to(images_dir)
        for path in images_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def identity_collate(batch: List[dict]) -> List[dict]:
    return batch


# ──────────────────────────────── person boxes ──────────────────────────────

class PersonBoxCache:
    """Per-source-dataset JSON of raw (unexpanded) person boxes, in frame pixels.

    Same on-disk format as ``build_weapon_person_crop_dataset.py`` uses, so the
    two tools share detector runs over the same dataset.
    """

    def __init__(self, directory: Optional[Path], detector_key: str) -> None:
        self.directory = directory
        self.detector_key = detector_key
        self._boxes: Dict[str, List[Box]] = {}
        self._path: Optional[Path] = None
        self._dirty = False

    def open(self, dataset_name: str) -> None:
        self._boxes, self._dirty = {}, False
        if self.directory is None:
            self._path = None
            return
        self._path = self.directory / f"{dataset_name}.json"
        if not self._path.is_file():
            return
        try:
            payload = json.loads(self._path.read_text())
        except (OSError, ValueError):
            return
        if payload.get("detector_key") != self.detector_key:
            print(f"[build] person-box cache for {dataset_name} was built differently; recomputing")
            return
        self._boxes = payload.get("boxes") or {}
        print(f"[build] reusing {len(self._boxes)} cached person-box row(s) for {dataset_name}")

    def get(self, key: str) -> Optional[List[Box]]:
        return self._boxes.get(key)

    def put(self, key: str, boxes: List[Box]) -> None:
        self._boxes[key] = [[round(value, 1) for value in box] for box in boxes]
        self._dirty = True

    def flush(self) -> None:
        if self._path is None or not self._dirty:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(
            json.dumps({"detector_key": self.detector_key, "boxes": self._boxes})
        )
        self._dirty = False


def detect_person_boxes(detector, samples: Sequence[dict], device: torch.device) -> List[List[Box]]:
    """Raw person boxes per sample, in each sample's own frame pixels."""
    if not samples:
        return []
    images = [
        torch.from_numpy(np.ascontiguousarray(sample["array"])).permute(2, 0, 1).to(
            device=device, dtype=torch.float32
        ).div_(255.0)
        for sample in samples
    ]
    with torch.no_grad():
        predictions = detector.predict(images)
    return [
        xywhn_preds_to_xyxy(preds, sample["width"], sample["height"]).tolist()
        for preds, sample in zip(predictions, samples)
    ]


# ────────────────────────────────── build ───────────────────────────────────

def build_dataset(args: argparse.Namespace) -> dict:
    source_root = Path(args.source_root)
    dataset_dir = source_root / args.dataset
    images_dir, labels_dir = dataset_dir / "images", dataset_dir / "labels"
    if not images_dir.is_dir():
        raise FileNotFoundError(f"{dataset_dir} has no images/ directory")

    out_dir = Path(args.out_root or source_root) / args.out_name
    images_out, labels_out = out_dir / "images", out_dir / "labels"
    images_out.mkdir(parents=True, exist_ok=True)
    labels_out.mkdir(parents=True, exist_ok=True)

    source_classes = read_classes_file(dataset_dir / "classes.txt")
    (out_dir / "classes.txt").write_text("\n".join(source_classes) + "\n")

    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    detector = load_detector(
        args.detector,
        device,
        person_class_id=args.person_class_id,
        score_threshold=args.person_score_threshold,
        batch_size=args.detector_batch_size,
    )
    box_cache = PersonBoxCache(
        Path(args.person_box_cache) if args.person_box_cache else None,
        detector_key=f"{Path(args.detector).name}@{args.person_score_threshold}",
    )
    box_cache.open(args.dataset)

    relative_paths = list_images(images_dir)
    if args.limit:
        relative_paths = relative_paths[: args.limit]
    print(f"[build] {args.dataset}: {len(relative_paths)} image(s), classes {source_classes}")

    loader = DataLoader(
        SourceImages(images_dir, labels_dir, relative_paths),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=identity_collate,
    )

    stats = Counter()
    started = time.perf_counter()

    with open(out_dir / MANIFEST_FILENAME, "w") as manifest:
        for batch_index, batch in enumerate(loader, start=1):
            samples = []
            for sample in batch:
                if "error" in sample:
                    stats["unreadable"] += 1
                    print(f"[build] WARNING: skipping unreadable {images_dir / sample['relative']}: {sample['error']}")
                    continue
                samples.append(sample)
            stats["source_images"] += len(samples)

            needing_detection = [s for s in samples if box_cache.get(str(s["relative"])) is None]
            fresh = detect_person_boxes(detector, needing_detection, device)
            for sample, boxes in zip(needing_detection, fresh):
                box_cache.put(str(sample["relative"]), boxes)

            for sample in samples:
                key = str(sample["relative"])
                width, height = sample["width"], sample["height"]
                person_boxes = box_cache.get(key) or []
                if not person_boxes:
                    stats["images_without_person"] += 1
                    continue

                stem = str(sample["relative"].with_suffix("")).replace("/", "__").replace("\\", "__")
                for index, person_box in enumerate(person_boxes):
                    window = integer_window(person_box, width, height)
                    canvas, scale, resized_w, resized_h = letterbox_crop(
                        sample["array"], window, args.letterbox_size
                    )
                    window_labels = labels_in_window(sample["raw_labels"], window, args.min_visible_fraction)
                    letterboxed_labels = letterbox_labels(window_labels, scale)

                    crop_stem = f"{stem}__p{index}"
                    image_name = f"{crop_stem}.jpg"
                    canvas.save(images_out / image_name, quality=args.jpeg_quality)
                    lines = yolo_lines(letterboxed_labels, args.letterbox_size)
                    (labels_out / f"{crop_stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
                    manifest.write(json.dumps({
                        "image": image_name,
                        "label": f"{crop_stem}.txt",
                        "source_image": f"{args.dataset}/images/{sample['relative']}",
                        "person_box": [round(v, 1) for v in person_box],
                        "window": list(window),
                        "letterbox_scale": scale,
                        "resized_size": [resized_w, resized_h],
                        "source_frame_size": [width, height],
                        "boxes": len(lines),
                    }) + "\n")
                    stats["crops"] += 1
                    stats["boxes_written"] += len(lines)

            if batch_index % 50 == 0:
                box_cache.flush()
                print(f"[build] {args.dataset}: {stats['source_images']} image(s) -> {stats['crops']} crop(s)")

    box_cache.flush()
    report = {
        "output": str(out_dir),
        "source_dataset": args.dataset,
        "classes": source_classes,
        "letterbox_size": args.letterbox_size,
        "letterbox_pad_value": LETTERBOX_PAD_VALUE,
        "min_visible_fraction": args.min_visible_fraction,
        "person_score_threshold": args.person_score_threshold,
        "elapsed_seconds": round(time.perf_counter() - started, 1),
        **stats,
    }
    (out_dir / REPORT_FILENAME).write_text(json.dumps(report, indent=2) + "\n")
    print(
        f"[build] {out_dir}: {stats['crops']} crop(s) from {stats['source_images']} image(s) "
        f"({stats['images_without_person']} with no detected person), "
        f"{stats['boxes_written']} box(es), {stats['unreadable']} unreadable, "
        f"in {report['elapsed_seconds']}s"
    )
    return report


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--source-root", default="/app/data/source", help="Directory holding the source dataset.")
    parser.add_argument("--out-root", default=None, help="Where to write the new dataset (default: --source-root).")
    parser.add_argument("--dataset", required=True, help="Source dataset directory name to crop.")
    parser.add_argument("--out-name", required=True, help="Name of the dataset directory to create.")
    parser.add_argument("--detector", default="/app/models/people/best_ckpt.engine", help="Person detector checkpoint/engine.")
    parser.add_argument("--person-class-id", type=int, default=0, help="Detector class id that means 'person'.")
    parser.add_argument("--person-score-threshold", type=float, default=0.5, help="Minimum person-detection confidence.")
    parser.add_argument("--detector-batch-size", type=int, default=8, help="Frames per detector forward pass.")
    parser.add_argument("--letterbox-size", type=int, default=640, help="Square canvas side (longest crop side is resized to this).")
    parser.add_argument(
        "--min-visible-fraction", type=float, default=0.1,
        help="Fraction of a label's original area that must survive the crop for it to be kept.",
    )
    parser.add_argument("--jpeg-quality", type=int, default=95, help="Quality for encoded crops.")
    parser.add_argument("--batch-size", type=int, default=8, help="Images per loader batch.")
    parser.add_argument("--num-workers", type=int, default=8, help="Loader workers decoding source images.")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--person-box-cache", default=None, help="Directory for reusable per-dataset person-box JSON.")
    parser.add_argument("--limit", type=int, default=0, help="Only process the first N images (smoke test).")
    return parser.parse_args(argv)


def main() -> None:
    build_dataset(parse_args())


if __name__ == "__main__":
    main()
