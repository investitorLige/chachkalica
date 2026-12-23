"""Person-region geometry for the two-stage DeepStream pipelines, in numpy.

A chachak person pipeline runs a person detector on the frame, turns its boxes
into regions, runs the trained model on each region and lifts the answers back
into the frame. On DeepStream the two models are two ``nvinferserver``
elements (the second in ``PROCESS_MODE_CLIP_OBJECTS``); the region arithmetic
between them happens in the runner's probes, and is this module. It mirrors
chachak (``chachak/pipeline.py`` and ``chachak/boxes.py``) step for step, so a
DeepStream run crops the same pixels the trainer path crops:

* ``people_detect_first`` (:func:`person_regions`): drop people whose raw box
  area is under ``min_person_box_area``, pad each box by ``expand_ratio``, grow
  a side shorter than ``min_box_size`` using real neighbouring pixels, and round
  to whole pixels inside the frame (``Pipeline.crop_regions``). The crop upscale
  chachak applies to a region still short of ``min_box_size`` (a frame smaller
  than the floor) has no counterpart: nvinferserver scales every region to the
  model's input anyway.
* ``people_gate_full`` (:func:`gate_region`): the whole frame as one region when
  any person survives the area floor, else none (``_PeopleGatePipeline.gate``).

The model's boxes come back per region and are merged per frame with chachak's
class-aware NMS, which also drops near-contained duplicates
(:func:`merge`, ``boxes._class_aware_overlap_nms``).

Kept free of DeepStream imports so it is tested against chachak directly.
"""

from __future__ import annotations

import numpy as np

#: The pipelines the DeepStream runner runs as detector -> regions -> model.
CROPS = "people_detect_first"
GATE = "people_gate_full"
PIPELINES = (CROPS, GATE)

#: Class id the region objects carry between the two stages: outside any
#: model's class range, so the second stage operates on regions only and the
#: record probe never mistakes one for a detection.
REGION_CLASS = 9999


def drop_small(boxes: np.ndarray, min_area: float) -> np.ndarray:
    """``(N, 4)`` frame-pixel xyxy boxes with area ≥ ``min_area`` (sides clamped at 0)."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    if min_area <= 0 or not len(boxes):
        return boxes
    w = np.clip(boxes[:, 2] - boxes[:, 0], 0, None)
    h = np.clip(boxes[:, 3] - boxes[:, 1], 0, None)
    return boxes[w * h >= min_area]


def expand(box, ratio: float, frame_w: int, frame_h: int) -> list[float]:
    """``boxes.expand_box``: pad by ``ratio`` of each side (half per side), clip."""
    x1, y1, x2, y2 = (float(v) for v in box)
    if ratio > 0:
        dw = (x2 - x1) * ratio / 2.0
        dh = (y2 - y1) * ratio / 2.0
        x1, y1, x2, y2 = x1 - dw, y1 - dh, x2 + dw, y2 + dh
    return [max(0.0, x1), max(0.0, y1), min(float(frame_w), x2), min(float(frame_h), y2)]


def _grow(lo: float, hi: float, total: float, min_size: float) -> tuple[float, float]:
    if hi - lo >= min_size:
        return lo, hi
    center = (lo + hi) / 2.0
    half = min(min_size, float(total)) / 2.0
    lo, hi = center - half, center + half
    if lo < 0:
        hi -= lo
        lo = 0.0
    if hi > total:
        lo -= hi - total
        hi = float(total)
    return max(0.0, lo), hi


def grow(box, min_size: float, frame_w: int, frame_h: int) -> list[float]:
    """``boxes.grow_box_to_min_size``: widen a short side around its centre with
    real frame pixels, shifted back inside the frame."""
    x1, y1, x2, y2 = (float(v) for v in box)
    x1, x2 = _grow(x1, x2, frame_w, min_size)
    y1, y2 = _grow(y1, y2, frame_h, min_size)
    return [x1, y1, x2, y2]


def to_pixels(box, frame_w: int, frame_h: int) -> tuple[int, int, int, int]:
    """``boxes.crop_image``'s integer bounds as ``(left, top, width, height)``."""
    x1, y1, x2, y2 = (float(v) for v in box)
    ix1 = int(max(0, min(round(x1), frame_w - 1)))
    iy1 = int(max(0, min(round(y1), frame_h - 1)))
    ix2 = int(max(ix1 + 1, min(round(x2), frame_w)))
    iy2 = int(max(iy1 + 1, min(round(y2), frame_h)))
    return ix1, iy1, ix2 - ix1, iy2 - iy1


def person_regions(boxes, frame_w: int, frame_h: int, *, expand_ratio: float = 0.0,
                   min_box_size: float = 0.0, min_person_box_area: float = 0.0) -> list:
    """The crops ``people_detect_first`` feeds the model, ``(left, top, w, h)``
    in frame pixels, one per surviving person box (frame-pixel xyxy)."""
    out = []
    for box in drop_small(boxes, min_person_box_area):
        region = expand(box, expand_ratio, frame_w, frame_h)
        if min_box_size > 0:
            region = grow(region, min_box_size, frame_w, frame_h)
        left, top, w, h = to_pixels(region, frame_w, frame_h)
        if w < 1 or h < 1:
            continue
        out.append((left, top, w, h))
    return out


def gate_region(boxes, frame_w: int, frame_h: int, *, min_person_box_area: float = 0.0) -> list:
    """``people_gate_full``: the whole frame when a person survives the floor."""
    if len(drop_small(boxes, min_person_box_area)):
        return [(0, 0, int(frame_w), int(frame_h))]
    return []


def regions_for(pipeline: str, boxes, frame_w: int, frame_h: int, cfg: dict) -> list:
    if pipeline == CROPS:
        return person_regions(boxes, frame_w, frame_h,
                              expand_ratio=float(cfg.get("expand_ratio") or 0.0),
                              min_box_size=float(cfg.get("min_box_size") or 0.0),
                              min_person_box_area=float(cfg.get("min_person_box_area") or 0.0))
    if pipeline == GATE:
        return gate_region(boxes, frame_w, frame_h,
                           min_person_box_area=float(cfg.get("min_person_box_area") or 0.0))
    raise ValueError(f"not a region pipeline: {pipeline!r}")


def overlap_nms(boxes: np.ndarray, scores: np.ndarray, classes: np.ndarray,
                threshold: float) -> list[int]:
    """``boxes._class_aware_overlap_nms``: greedy by score; a same-class box is a
    duplicate when its IoU *or* its overlap over the smaller box reaches
    ``threshold``. Returns the kept indices in score order."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    if not len(boxes):
        return []
    scores = np.asarray(scores, dtype=np.float64)
    classes = np.asarray(classes)
    eps = np.finfo(np.float64).eps
    order = np.argsort(-scores, kind="stable")
    areas = np.clip(boxes[:, 2] - boxes[:, 0], 0, None) * np.clip(boxes[:, 3] - boxes[:, 1], 0, None)
    keep = []
    while len(order):
        cur = int(order[0])
        keep.append(cur)
        rest = order[1:]
        if not len(rest):
            break
        same = classes[rest] == classes[cur]
        xx1 = np.maximum(boxes[cur, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[cur, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[cur, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[cur, 3], boxes[rest, 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        iou = inter / np.maximum(areas[cur] + areas[rest] - inter, eps)
        contained = inter / np.maximum(np.minimum(areas[cur], areas[rest]), eps)
        dup = same & ((iou >= threshold) | (contained >= threshold))
        order = rest[~dup]
    return keep


def merge(boxes: list, frame_w: int, frame_h: int, nms_iou: float) -> list:
    """De-duplicate one frame's region answers: ``boxes`` are the runner's rows
    ``[class, conf, cx, cy, w, h, class_id]`` normalized to the frame; NMS runs
    in frame pixels as chachak's ``merge_predictions`` does. Rows keep their
    order of descending confidence."""
    if not boxes:
        return []
    arr = np.asarray([b[2:6] for b in boxes], dtype=np.float64)
    xyxy = np.stack([(arr[:, 0] - arr[:, 2] / 2) * frame_w, (arr[:, 1] - arr[:, 3] / 2) * frame_h,
                     (arr[:, 0] + arr[:, 2] / 2) * frame_w, (arr[:, 1] + arr[:, 3] / 2) * frame_h],
                    axis=1)
    keep = overlap_nms(xyxy, [b[1] for b in boxes], [b[6] for b in boxes], nms_iou)
    return [boxes[i] for i in keep]
