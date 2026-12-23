"""The pictures behind a tag-analytics bin: crops of its boxes, frames with every box drawn.

A match table names its frames by basename only (``metrics.match_table``
stores ``Path(name).name``), so a frame is found again by looking that name up
in the eval dataset's own image tree -- the same join, with the same refusal of
a basename that occurs twice, that the measures sidecar gets
(``tag_analytics._measures_by_basename``). Ground-truth boxes are read back
from the label file by the row the table recorded, which is the same row
number the trainer's loader gave them.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from fleet.services import datasets as datasets_svc
from fleet.services import measures as measures_svc

#: Tile width of a crop on the page, in pixels. A crop smaller than this is
#: scaled up: a 12 px box is what the reader came to see, and at 12 px they
#: cannot.
CROP_WIDTH = 220
#: How much frame shows around a box, as a multiple of its longer side, and
#: the least, so a tiny box still comes with enough scene to read it by.
CROP_CONTEXT = 2.0
CROP_MIN_PX = 96
#: Longest side of a full annotated frame.
FULL_MAX_PX = 1600

#: BGR. Found / missed for a labelled box, and the model's own boxes.
FOUND = (80, 175, 60)
MISSED = (50, 50, 230)
PREDICTED = (215, 140, 40)
FALSE_POSITIVE = (0, 150, 255)
#: BGR. Labels a VLM wrote over the annotator's, after the eval was scored.
VLM_LABEL = (230, 60, 200)

#: dataset name -> (basename -> path, images dir, collided basenames).
_lookups: dict[str, tuple[dict, Path, set]] = {}


def _build_lookup(dataset_name: str) -> tuple[dict, Path, set]:
    images_dir, images = measures_svc.dataset_images(dataset_name)
    by_name, collisions = {}, set()
    for path in images:
        if path.name in by_name:
            collisions.add(path.name)
        by_name[path.name] = path
    for name in collisions:
        by_name.pop(name, None)
    return by_name, images_dir, collisions


def image_path(dataset_name: str, name: str) -> tuple[Path, Path]:
    """``(image path, images dir)`` for one match-table frame name.

    The dataset tree is walked once and kept; a name it does not know triggers
    one re-walk, since frames added since then are the likely reason. Raises
    ``FileNotFoundError`` for a name that is missing or ambiguous.
    """
    cached = _lookups.get(dataset_name)
    if cached is None or (name not in cached[0] and name not in cached[2]):
        cached = _lookups[dataset_name] = _build_lookup(dataset_name)
    by_name, images_dir, collisions = cached
    if name in collisions:
        raise FileNotFoundError(f"{name} occurs more than once under {images_dir}")
    path = by_name.get(name)
    if path is None or not path.is_file():
        raise FileNotFoundError(f"{name} not found under {images_dir}")
    return path, images_dir


def label_boxes(labels_dir: Path | None, image: Path, images_dir: Path) -> list[list[float]]:
    """Every labelled box of one frame as normalized xyxy, in label-file row order.

    The label file sits at the image's own relative path under ``labels_dir``
    in a nested dataset, and flat in the rest.
    """
    if labels_dir is None:
        return []
    labels_dir = Path(labels_dir)
    try:
        relative = image.parent.relative_to(images_dir)
    except ValueError:
        relative = Path()
    for directory in dict.fromkeys((labels_dir / relative, labels_dir)):
        if datasets_svc.find_label_file(directory, image.name) is not None:
            shapes = datasets_svc.label_shapes(directory, image.name, [])
            return [[s["bbox"]["cx"] - s["bbox"]["w"] / 2, s["bbox"]["cy"] - s["bbox"]["h"] / 2,
                     s["bbox"]["cx"] + s["bbox"]["w"] / 2, s["bbox"]["cy"] + s["bbox"]["h"] / 2]
                    for s in shapes]
    return []


def _read(path: Path) -> np.ndarray:
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"unreadable image {path.name}")
    return image


def _encode(image: np.ndarray) -> bytes:
    ok, buffer = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        raise ValueError("could not encode the image")
    return buffer.tobytes()


def _pixels(box, width: int, height: int) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = (float(v) for v in box)
    return (int(round(min(x0, x1) * width)), int(round(min(y0, y1) * height)),
            int(round(max(x0, x1) * width)), int(round(max(y0, y1) * height)))


def crop(path: Path, box, color) -> bytes:
    """One box with its surroundings, outlined, scaled to a tile."""
    image = _read(path)
    height, width = image.shape[:2]
    x0, y0, x1, y1 = _pixels(box, width, height)
    side = max(CROP_MIN_PX, int(max(x1 - x0, y1 - y0) * CROP_CONTEXT))
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    left = min(max(0, cx - side // 2), max(0, width - side))
    top = min(max(0, cy - side // 2), max(0, height - side))
    right, bottom = min(width, left + side), min(height, top + side)
    tile = image[top:bottom, left:right]
    scale = CROP_WIDTH / max(1, tile.shape[1])
    tile = cv2.resize(tile, (CROP_WIDTH, max(1, round(tile.shape[0] * scale))),
                      interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    # Drawn after scaling so the outline is two pixels whatever the zoom.
    corner = (int((x0 - left) * scale), int((y0 - top) * scale))
    far = (int((x1 - left) * scale), int((y1 - top) * scale))
    cv2.rectangle(tile, corner, far, color, 2, cv2.LINE_AA)
    return _encode(tile)


def annotated(path: Path, boxes: list[tuple], focus=None) -> bytes:
    """The whole frame with ``(xyxy, color, dashed)`` boxes drawn, and ``focus`` ringed."""
    image = _read(path)
    height, width = image.shape[:2]
    scale = min(1.0, FULL_MAX_PX / max(width, height))
    if scale < 1:
        image = cv2.resize(image, (round(width * scale), round(height * scale)),
                           interpolation=cv2.INTER_AREA)
    height, width = image.shape[:2]
    thickness = max(2, round(max(width, height) / 600))
    for box, color, thin in boxes:
        x0, y0, x1, y1 = _pixels(box, width, height)
        cv2.rectangle(image, (x0, y0), (x1, y1), color, 1 if thin else thickness, cv2.LINE_AA)
    if focus is not None:
        x0, y0, x1, y1 = _pixels(focus, width, height)
        pad = thickness * 3
        cv2.rectangle(image, (x0 - pad, y0 - pad), (x1 + pad, y1 + pad),
                      (255, 255, 255), thickness, cv2.LINE_AA)
    return _encode(image)
