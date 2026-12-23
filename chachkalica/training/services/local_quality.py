"""How visible each labelled box is: the box against its surroundings.

The frame pass (``fleet.services.measures``) describes whole frames. This one
describes the neighbourhood of every ground-truth box -- its sharpness, its
contrast against a ring of context around it, how alike the two textures are
-- because a weapon's visibility is decided there and not by the frame's mean
brightness. The formulas are :func:`fleet.services.image_quality.box_quality`;
this module walks a label set's boxes and keeps the results.

Keyed to a **label set**, like the box measures: the boxes are a label file's
rows. The positions come from a version 4 match table of any eval over that
label set, because the table's rows are numbered by the trainer's own label
reader and re-implementing that reader here is how rows drift. The sidecar
stores each box's corners beside its values, and the reader joins on
``(image, row)`` *and* checks the corners still agree, so a relabel since the
pass drops the stale values rather than handing them to whatever box now sits
on that line.

Nothing here touches the evaluated model's predictions: the measures describe
the ground truth and the frame, so they can explain a miss without being caused
by one. CPU only; no GPU, no trainer.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from fleet.reconcile import writer
from fleet.services import image_quality

SIDECAR = "auto_local_quality.json"
VERSION = 1

#: Corner disagreement (as a fraction of the frame) past which a stored box is
#: taken to be a different box than the one now on its row.
CORNER_TOLERANCE = 2e-3

#: The bucket for a box too small to measure -- an observation about the box,
#: not a gap in the pass.
TOO_SMALL = "(too few pixels)"

#: (sidecar key, label, unit, description), in page order.
MEASURES = [
    ("sharpness", "local sharpness", "variance of the Laplacian inside the box",
     "How much fine detail the box holds. Low is blurred -- or a plain object: a box "
     "on a textured wall scores high even when the weapon in it is soft, so read it "
     "beside relative sharpness."),
    ("tenengrad", "local gradient energy", "mean Sobel gradient energy inside the box (Tenengrad)",
     "A second sharpness measure, less sensitive to noise than the Laplacian."),
    ("context sharpness", "context sharpness", "variance of the Laplacian in the ring around the box",
     "How sharp the surroundings are -- motion blur and defocus affect both."),
    ("relative sharpness", "relative sharpness", "box sharpness ÷ (ring sharpness + 1)",
     "Below 1 the box is softer than its surroundings (a moving hand); above 1 sharper."),
    ("luminance", "box luminance", "mean luma inside the box, 0-255",
     "How bright the box itself is."),
    ("luminance difference", "luminance difference", "|box luma - ring luma|, 0-255",
     "Raw brightness contrast between the box and its surroundings. A box is not a "
     "mask: a thin object's box is mostly background, which pulls this towards 0."),
    ("local contrast", "local contrast", "|box luma - ring luma| ÷ (ring σ + 1)",
     "Brightness contrast against how much the surroundings vary: a black pistol on "
     "a black jacket is near 0. Same box-not-mask caveat."),
    ("edge contrast", "edge contrast", "mean gradient inside ÷ (mean gradient in the ring + 1)",
     "Whether the box holds more structure than its surroundings."),
    ("colour difference", "colour difference", "CIE76 ΔE between the box and ring mean colours",
     "Colour camouflage: under ~5 the box's mean colour is barely distinguishable from "
     "its surroundings'."),
    ("texture similarity", "texture similarity",
     "overlap of box and ring gradient-orientation histograms, 0-1",
     "1 when the box's texture runs the same way as its surroundings' -- an object "
     "blending into patterned clothing."),
    ("context edge density", "context clutter", "share of Canny edge pixels around and in the box, 0-1",
     "How cluttered the box's neighbourhood is."),
    ("context entropy", "context entropy", "luma entropy around and in the box, 0-8 bits",
     "Another clutter measure: how much tonal variety the neighbourhood holds."),
    ("dark share", "box dark share", "share of the box's pixels at luma 16 or below, 0-1",
     "Detail crushed to black inside the box."),
    ("clipped share", "box clipped share", "share of the box's pixels at luma 239 or above, 0-1",
     "Detail blown to white inside the box."),
]

#: Sizes and energies spanning orders of magnitude read on a log axis.
LOG_KEYS = {"sharpness", "tenengrad", "context sharpness"}


def tag_name(key: str) -> str:
    return f"auto:{dict((k, label) for k, label, _u, _d in MEASURES)[key]}"


def sidecar_path(labels_dir) -> Path:
    return Path(labels_dir) / SIDECAR


def load(labels_dir) -> dict | None:
    if not labels_dir:
        return None
    try:
        document = json.loads(sidecar_path(labels_dir).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(document, dict) or document.get("version") != VERSION:
        return None
    return document


def measure_table(table, dataset_name: str, labels_dir, *, run=None) -> dict:
    """Measure every positioned ground-truth box of ``table`` and write the sidecar.

    Images already in the sidecar but not in this table (another eval's class
    map kept different boxes, or a different subset) are kept, so the file only
    ever grows towards the whole label set.
    """
    from training.services import tag_images

    if not table.has_gt_boxes:
        raise ValueError("this eval's match table records no box positions -- run "
                         "'Build tag analytics data' on it first (match table version 4)")

    existing = load(labels_dir) or {}
    entries: dict = dict(existing.get("images") or {})
    skipped: dict = {}
    order = np.argsort(table.gt_image, kind="stable")
    bounds = np.searchsorted(table.gt_image[order], np.arange(table.num_images + 1))
    images_with_boxes = [i for i in range(table.num_images) if bounds[i + 1] > bounds[i]]

    if run is not None:
        run.images_total = len(images_with_boxes)
        run.save(update_fields=["images_total"])

    boxes_done = 0
    for done, image in enumerate(images_with_boxes, start=1):
        name = table.images[image]
        rows = order[bounds[image]:bounds[image + 1]]
        try:
            path, _images_dir = tag_images.image_path(dataset_name, name)
        except FileNotFoundError as exc:
            skipped[name] = str(exc)
            continue
        colour = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if colour is None or colour.size == 0:
            skipped[name] = "could not be decoded"
            continue
        gray = cv2.cvtColor(colour, cv2.COLOR_BGR2GRAY)
        lab = cv2.cvtColor(colour, cv2.COLOR_BGR2LAB)
        height, width = gray.shape[:2]
        measured = []
        for position in rows:
            corners = table.gt_box[position]
            if corners[0] < 0:
                continue
            box = corners * np.array([width, height, width, height])
            values = image_quality.box_quality(gray, lab, box)
            reliable = bool(values.pop("reliable", False))
            measured.append({
                "row": int(table.gt_row[position]),
                "box": [round(float(value), 5) for value in corners],
                "reliable": reliable,
                "values": values if reliable else {},
            })
            boxes_done += 1
        entries[name] = {"boxes": measured}
        if run is not None and (done % 100 == 0 or done == len(images_with_boxes)):
            run.images_processed = done
            run.images_failed = len(skipped)
            run.boxes_measured = boxes_done
            run.save(update_fields=["images_processed", "images_failed", "boxes_measured"])

    document = {
        "version": VERSION,
        "kind": "local_quality",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "labels_dir": str(labels_dir),
        "dataset": dataset_name,
        "quality_version": image_quality.VERSION,
        "parameters": image_quality.PARAMETERS,
        "source_match_table": str(table.path),
        "measures": [key for key, _label, _unit, _detail in MEASURES],
        "images": entries,
        "skipped": skipped,
    }
    path = sidecar_path(labels_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    writer.write_atomic(path, json.dumps(document))
    return {"path": str(path), "images": len(images_with_boxes), "boxes": boxes_done,
            "skipped": len(skipped)}


def join(table, document: dict) -> dict:
    """Per sidecar key, ``(values, valid)`` aligned with ``table``'s ground truth,
    plus the ``too_small`` and ``drifted`` masks.

    Joined on ``(image, row)``, accepted only where the stored corners agree
    with the table's to :data:`CORNER_TOLERANCE`.
    """
    n = table.num_gt
    columns = {key: (np.zeros(n), np.zeros(n, dtype=bool)) for key, *_rest in MEASURES}
    too_small = np.zeros(n, dtype=bool)
    drifted = 0
    if not table.has_gt_boxes:
        return {"columns": columns, "too_small": too_small, "drifted": 0, "measured": 0}
    position_of = {(int(image), int(row)): position
                   for position, (image, row) in enumerate(zip(table.gt_image, table.gt_row))}
    image_index = {name: index for index, name in enumerate(table.images)}
    measured = 0
    for name, entry in (document.get("images") or {}).items():
        index = image_index.get(name)
        if index is None or not isinstance(entry, dict):
            continue
        for box in entry.get("boxes") or []:
            position = position_of.get((index, int(box.get("row", -1))))
            if position is None:
                continue
            stored = np.asarray(box.get("box") or [], dtype=np.float64)
            if stored.shape != (4,) or np.abs(stored - table.gt_box[position]).max() > CORNER_TOLERANCE:
                drifted += 1
                continue
            measured += 1
            if not box.get("reliable"):
                too_small[position] = True
                continue
            values = box.get("values") or {}
            for key, (column, valid) in columns.items():
                value = values.get(key)
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    column[position] = float(value)
                    valid[position] = True
    return {"columns": columns, "too_small": too_small, "drifted": drifted, "measured": measured}
