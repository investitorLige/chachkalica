"""Opt-in val metrics for best-checkpoint selection: recall at a fixed false
alarm rate.

mAP rewards box precision; for an alarm product the question is "how many guns
do we find at an acceptable number of false alarms?". With
``training.selection`` set, each val epoch also reports:

* ``recall_at_fppi``: recall over all val GT boxes,
* ``site_recall_at_fppi``: recall over the GT boxes of the images whose
  filename starts with one of ``selection.positive_prefixes`` (our own cameras),
* ``fppi_threshold``: the score threshold both are read at,

where the threshold is the lowest one that keeps the detections on gun-free
val images (no GT box) at or below ``selection.fp_per_image`` per image. Any
detection on a gun-free image is a false alarm.

Class-agnostic: every predicted and GT box counts, which matches the
single-class gun models it was written for. Without ``training.selection``
nothing here runs and training behaves as before.
"""
from __future__ import annotations

import math
import os
from typing import Any, Dict, List, Optional, Sequence

import torch

try:
    from ..metrics import _apply_operating_nms, _prepare_prediction, _prepare_target, box_iou
except ImportError:  # flat import layout, as in train.py
    from metrics import _apply_operating_nms, _prepare_prediction, _prepare_target, box_iou

SELECTION_METRICS = ("recall_at_fppi", "site_recall_at_fppi")


def _matched_gt_scores(boxes, scores, gt_boxes, iou_threshold: float) -> torch.Tensor:
    """Score at which each GT box is matched (greedy, by descending score), or
    -inf when no prediction matches it. Greedy matching in score order means
    the matches made above any threshold t are exactly those of the full list,
    so recall(t) = share of GT whose matched score is >= t."""
    matched = torch.full((gt_boxes.shape[0],), float("-inf"))
    if gt_boxes.numel() == 0 or boxes.numel() == 0:
        return matched
    ious = box_iou(boxes, gt_boxes)
    taken = torch.zeros(gt_boxes.shape[0], dtype=torch.bool)
    for i in torch.argsort(scores, descending=True, stable=True).tolist():
        row = ious[i].clone()
        row[taken] = -1.0
        j = int(torch.argmax(row))
        if row[j] >= iou_threshold:
            taken[j] = True
            matched[j] = float(scores[i])
    return matched


def compute_selection_metrics(
    predictions: Sequence[Optional[torch.Tensor]],
    targets: Sequence[Dict[str, Any]],
    image_paths: Sequence[Optional[str]],
    selection: Dict[str, Any],
    score_floor: float = 0.001,
    operating_nms_threshold: Optional[float] = None,
) -> Dict[str, Any]:
    fp_per_image = float(selection.get("fp_per_image", 0.05))
    iou_threshold = float(selection.get("iou_threshold", 0.5))
    prefixes = tuple(str(p) for p in (selection.get("positive_prefixes") or []))

    negative_scores: List[float] = []
    negative_images = 0
    all_matched: List[torch.Tensor] = []
    site_matched: List[torch.Tensor] = []
    for prediction, target, path in zip(predictions, targets, image_paths):
        prepared_target = _prepare_target(target)
        prepared = _prepare_prediction(prediction, prepared_target, score_floor)
        if operating_nms_threshold is not None:
            prepared = _apply_operating_nms(prepared, float(operating_nms_threshold))
        gt = prepared_target["boxes"]
        if gt.shape[0] == 0:
            negative_images += 1
            negative_scores.extend(prepared["scores"].tolist())
            continue
        matched = _matched_gt_scores(prepared["boxes"], prepared["scores"], gt, iou_threshold)
        all_matched.append(matched)
        if prefixes and os.path.basename(str(path or "")).startswith(prefixes):
            site_matched.append(matched)

    # Threshold: keep at most K = floor(fp_per_image * negatives) detections on
    # gun-free images, i.e. detections must score strictly above the (K+1)-th
    # highest negative score.
    allowed = math.floor(fp_per_image * negative_images)
    negative_scores.sort(reverse=True)
    if len(negative_scores) > allowed:
        threshold = negative_scores[allowed]
        strict = True
    else:
        threshold = score_floor
        strict = False

    def recall(chunks: List[torch.Tensor]) -> Optional[float]:
        if not chunks:
            return None
        scores = torch.cat(chunks)
        if scores.numel() == 0:
            return None
        hits = scores > threshold if strict else scores >= threshold
        return float(hits.float().mean())

    return {
        "recall_at_fppi": recall(all_matched),
        "site_recall_at_fppi": recall(site_matched),
        "fppi_threshold": float(threshold),
        "fppi_target": fp_per_image,
        "fppi_negative_images": negative_images,
        "site_num_targets": int(sum(m.numel() for m in site_matched)),
    }
