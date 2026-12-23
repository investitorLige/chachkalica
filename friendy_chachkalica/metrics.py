from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Sequence

import torch

try:
    from .postprocess import class_aware_nms_keep
except ImportError:
    from postprocess import class_aware_nms_keep


DEFAULT_IOU_THRESHOLDS = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]


def apply_class_map(
    classes,
    class_map: Optional[Dict[str, Optional[str]]],
) -> tuple[Dict[int, str], Dict[int, str]]:
    """Translate a dataset's class space through an operator's class map.

    Returns ``(target_classes, eval_classes)`` as :func:`evaluate_detection`
    wants them: ``target_classes`` names every *dataset* class id the way the
    model names it, and ``eval_classes`` is the deduplicated space those names
    live in.

    ``class_map`` is ``{dataset_class_name: model_class_name}``. A name mapped
    to ``None`` or ``""`` is dropped from the eval entirely — neither scored nor
    counted as a miss — and a dataset class the map does not mention passes
    through unchanged. An empty or absent map is therefore an exact identity:
    the dataset's own space, scored the way it is scored without one.

    Collapsing is the point. Mapping ``handgun``, ``rifle`` and ``knife`` all
    onto a single-class model's ``gun`` merges three dataset classes into one
    eval class, which is what makes a fine-grained test set scorable against a
    coarse model at all; without it the two taxonomies share no name and the
    run scores nothing (see :func:`_effective_eval_classes`).
    """
    if isinstance(classes, dict):
        source = {int(key): str(value) for key, value in classes.items()}
    else:
        source = {index: str(name) for index, name in enumerate(classes)}

    mapping = {str(key): value for key, value in (class_map or {}).items()}

    target_classes: Dict[int, str] = {}
    eval_classes: Dict[int, str] = {}
    eval_ids: Dict[str, int] = {}
    for class_id, name in sorted(source.items()):
        mapped = mapping.get(name, name)
        if mapped is None or str(mapped) == "":
            continue
        mapped = str(mapped)
        if mapped not in eval_ids:
            eval_ids[mapped] = len(eval_ids)
            eval_classes[eval_ids[mapped]] = mapped
        target_classes[class_id] = mapped
    return target_classes, eval_classes


def _effective_eval_classes(
    eval_classes: Optional[Dict[int, str]],
    prediction_classes: Optional[Dict[int, str]],
    *,
    strict: bool = False,
) -> Optional[Dict[int, str]]:
    """``eval_classes`` restricted to what the model can actually predict.

    A class the model was never trained on scores a hard AP of 0 and drags the
    mean down with it, so evaluation is confined to the intersection *by name*.

    When ``strict`` and that intersection comes out empty, this raises rather
    than returning an empty space. Two disjoint class spaces are a taxonomy
    mismatch, not a result: the remap that follows drops every prediction and
    every ground-truth box, and the run then reports 0.0 for mAP, precision and
    recall over zero classes — indistinguishable from a model that genuinely
    detects nothing, which is the reading it invites. ``strict`` is off for the
    after-the-fact artifact writers, which must not sink an eval that already
    has its metrics.
    """
    if eval_classes is None or prediction_classes is None:
        return eval_classes

    prediction_names = {str(name) for name in prediction_classes.values()}
    effective = {
        class_id: name
        for class_id, name in eval_classes.items()
        if str(name) in prediction_names
    }
    if strict and eval_classes and not effective:
        raise ValueError(
            "The model's class space and the eval dataset's have no class name in "
            "common, so every prediction and every ground-truth box would be "
            "dropped and the run would report 0.0 for every metric.\n"
            f"  model predicts: {sorted(prediction_names)}\n"
            f"  dataset labels: {sorted(str(name) for name in eval_classes.values())}\n"
            "Map the dataset's classes onto the model's — or drop the ones it "
            "cannot predict — with the eval's class map, or score against a "
            "dataset labelled in the model's own taxonomy."
        )
    return effective



def evaluate_detection(
    predictions: Sequence[torch.Tensor],
    targets: Sequence[Dict[str, Any]],
    iou_thresholds: Optional[Iterable[float]] = None,
    score_threshold: float = 0.001,
    map_score_threshold: Optional[float] = None,
    num_classes: Optional[int] = None,
    prediction_classes: Optional[Dict[int, str]] = None,
    target_classes: Optional[Dict[int, str]] = None,
    eval_classes: Optional[Dict[int, str]] = None,
    operating_nms_threshold: Optional[float] = None,
) -> Dict[str, Any]:
    """Evaluate Friendy-format detection predictions against target dicts.

    When eval_classes is provided, predictions and targets are remapped by class
    name into that evaluation class space. Classes absent from eval_classes are
    ignored, which lets a model trained on extra classes be compared on only the
    classes present in the validation or test dataset.

    ``operating_nms_threshold`` applies class-aware NMS to the predictions used
    for the operating-point metrics only (micro and per-class precision/recall/
    F1, prediction counts, confusion matrix) — mirroring deployed inference,
    which thresholds then NMS-es. AP/mAP always use the raw NMS-free set, so
    NMS-free architectures (DETRs) keep their standard mAP. Suppression flows
    strictly downward in confidence, so applying NMS before a score cut equals
    cutting first and NMS-ing the survivors.
    """
    thresholds = [float(value) for value in (iou_thresholds or DEFAULT_IOU_THRESHOLDS)]
    if not thresholds:
        raise ValueError('iou_thresholds must contain at least one threshold')

    operating_threshold = float(score_threshold)
    ap_score_threshold = operating_threshold if map_score_threshold is None else float(map_score_threshold)

    prepared_targets = [_prepare_target(target) for target in targets]
    prepared_predictions = [
        _prepare_prediction(prediction, target, ap_score_threshold)
        for prediction, target in zip(predictions, prepared_targets)
    ]

    # Restricted to the intersection by name, so classes the model was never
    # trained on don't count as AP=0 in the average — and refused outright when
    # that intersection is empty, which is a taxonomy mismatch rather than a
    # score of zero.
    effective_eval_classes = _effective_eval_classes(
        eval_classes, prediction_classes, strict=True)

    class_ids = _resolve_class_ids(
        prepared_predictions,
        prepared_targets,
        num_classes,
        eval_classes=effective_eval_classes,
    )
    if effective_eval_classes is not None:
        prepared_predictions, prepared_targets = _remap_to_eval_classes(
            prepared_predictions,
            prepared_targets,
            prediction_classes=prediction_classes,
            target_classes=target_classes,
            eval_classes=effective_eval_classes,
        )

    # The operating-point metrics see the NMS-suppressed set when configured;
    # AP/mAP below always use the raw prepared_predictions. With no operating
    # NMS both sets are the same objects, keeping the single-pass behavior.
    if operating_nms_threshold is not None:
        operating_predictions = [
            _apply_operating_nms(prediction, operating_nms_threshold)
            for prediction in prepared_predictions
        ]
    else:
        operating_predictions = prepared_predictions

    ap_by_threshold = {}
    precision_by_class = {}
    recall_by_class = {}
    f1_by_class = {}
    gt_count_by_class = {}
    pred_count_by_class = {}

    for threshold in thresholds:
        ap_by_threshold[threshold] = {}

    operating_prediction_count = 0
    operating_pred_count_by_class = {class_id: 0 for class_id in class_ids}
    for prediction in operating_predictions:
        keep = prediction['scores'] >= operating_threshold
        operating_prediction_count += int(keep.sum())
        for class_id in class_ids:
            operating_pred_count_by_class[class_id] += int(
                (keep & (prediction['labels'] == class_id)).sum()
            )

    # AP/mAP integrates the ranked detections down to ap_score_threshold.
    # Precision/recall/F1 and the confusion matrix are single operating-point
    # metrics, so they use score_threshold instead.
    micro = _micro_stats(
        operating_predictions,
        prepared_targets,
        iou_threshold=0.5,
        score_cut=operating_threshold,
    )

    # box_iou between each prediction and its image's ground truth does not depend
    # on the IoU threshold, so precompute the best match per prediction once per
    # class and reuse it across every threshold.
    for class_id in class_ids:
        precomputed = _precompute_class_matching(
            prepared_predictions,
            prepared_targets,
            class_id=class_id,
        )
        gt_count_by_class[class_id] = precomputed['gt_count']
        pred_count_by_class[class_id] = operating_pred_count_by_class.get(class_id, 0)
        # Per-class P/R/F1 are operating-point metrics: when operating NMS is
        # on they need their own matching pass over the suppressed set. AP
        # always comes from the raw-set `precomputed`.
        if operating_predictions is prepared_predictions:
            operating_precomputed = precomputed
        else:
            operating_precomputed = _precompute_class_matching(
                operating_predictions,
                prepared_targets,
                class_id=class_id,
            )
        for threshold in thresholds:
            stats = _class_stats_at_iou(
                precomputed,
                iou_threshold=threshold,
                score_cut=operating_threshold,
            )
            ap_by_threshold[threshold][class_id] = stats['ap']
            if threshold == 0.5:
                if operating_precomputed is precomputed:
                    operating_stats = stats
                else:
                    operating_stats = _class_stats_at_iou(
                        operating_precomputed,
                        iou_threshold=threshold,
                        score_cut=operating_threshold,
                    )
                precision_by_class[class_id] = operating_stats['precision']
                recall_by_class[class_id] = operating_stats['recall']
                f1_by_class[class_id] = _f1(
                    operating_stats['precision'], operating_stats['recall']
                )

    ap50_by_class = ap_by_threshold.get(0.5, {})
    ap5095_by_class = {
        class_id: _mean([ap_by_threshold[threshold][class_id] for threshold in thresholds])
        for class_id in class_ids
    }

    # A class declared in the eval space but absent from the ground truth has a
    # hard AP of 0, so averaging over it silently deflates mAP (a perfect
    # detector on a dataset whose classes.txt lists unused classes scores < 1).
    # The mAP means therefore only average classes with ground-truth instances;
    # the rest stay visible in per_class with ground_truth_count=0.
    classes_with_gt = [
        class_id for class_id in class_ids if gt_count_by_class.get(class_id, 0) > 0
    ]

    confusion_iou = 0.5 if 0.5 in thresholds else thresholds[0]
    # Build the confusion matrix from a compact event histogram computed down to a
    # low confidence floor, so the analytics page can re-threshold it interactively
    # without re-running the eval. Greedy score-descending matching means matching at
    # the floor and cutting at any higher threshold reproduces matching at that
    # threshold exactly, so the derived matrix at operating_threshold equals a direct
    # computation. The floor is capped at operating_threshold so that point is always
    # representable in the stored data.
    confusion_floor = min(0.01, operating_threshold)
    floor_predictions = [
        _prepare_prediction(prediction, target, confusion_floor)
        for prediction, target in zip(predictions, prepared_targets)
    ]
    if effective_eval_classes is not None:
        eval_name_to_id = {str(name): int(class_id) for class_id, name in effective_eval_classes.items()}
        prediction_id_to_name = _normalize_class_map(prediction_classes)
        if prediction_id_to_name is not None:
            floor_predictions = [
                _remap_prediction(prediction, prediction_id_to_name, eval_name_to_id)
                for prediction in floor_predictions
            ]
    # The confusion matrix is an operating-point view, so it gets the same NMS.
    # Applying it at the floor keeps the interactive re-thresholding exact: a
    # suppressor always outscores its victim, so NMS-at-floor + cut-at-T equals
    # cut-at-T + NMS for every T >= floor.
    if operating_nms_threshold is not None:
        floor_predictions = [
            _apply_operating_nms(prediction, operating_nms_threshold)
            for prediction in floor_predictions
        ]
    confusion_data = _confusion_matrix_data(
        floor_predictions,
        prepared_targets,
        class_ids,
        effective_eval_classes,
        iou_threshold=confusion_iou,
        floor=confusion_floor,
    )
    confusion = _matrix_from_confusion_data(confusion_data, operating_threshold)

    return {
        'map50': _mean([ap50_by_class[class_id] for class_id in classes_with_gt if class_id in ap50_by_class]),
        'map50_95': _mean([ap5095_by_class[class_id] for class_id in classes_with_gt]),
        'precision': micro['precision'],
        'recall': micro['recall'],
        'f1': micro['f1'],
        'f1_confidence': micro['f1_confidence'],
        'operating_nms_threshold': operating_nms_threshold,
        'num_eval_classes': len(class_ids),
        'num_eval_classes_with_gt': len(classes_with_gt),
        'num_images': len(targets),
        'num_predictions': operating_prediction_count,
        'num_targets': int(sum(len(target['labels']) for target in prepared_targets)),
        'iou_thresholds': thresholds,
        'confusion_matrix': confusion,
        'confusion_matrix_data': confusion_data,
        'per_class': {
            int(class_id): {
                'class_name': _class_name(effective_eval_classes, class_id),
                'ap50': ap50_by_class.get(class_id, 0.0),
                'ap50_95': ap5095_by_class.get(class_id, 0.0),
                'precision': precision_by_class.get(class_id, 0.0),
                'recall': recall_by_class.get(class_id, 0.0),
                'f1': f1_by_class.get(class_id, 0.0),
                'ground_truth_count': gt_count_by_class.get(class_id, 0),
                'prediction_count': pred_count_by_class.get(class_id, 0),
            }
            for class_id in class_ids
        },
    }


HARD_IMAGE_METRIC = "per_image_f1_localization_error"
HARD_IMAGE_METRIC_DESCRIPTION = (
    "difficulty = (1 - per-image class-aware F1) + 0.25 × mean normalized "
    "localization error; absolute detection errors break ties; higher = worse"
)


EVAL_HARD_IMAGES_FRACTION = 0.10
"""Share of images kept as "hardest" by every standalone eval surface (base
checkpoint eval, combined-checkpoint eval, chachak pipeline eval — everything
under the admin's "eval tab", as opposed to training's fixed top-50 per-epoch
val viewer, which keeps its own fixed count)."""


def hard_images_top_k(
    num_images: int,
    *,
    top_k: Optional[int] = None,
    fraction: float = 0.10,
    minimum: int = 1,
) -> int:
    """Resolve how many images a hard-images artifact should keep.

    An explicit ``top_k`` always wins (a fixed-count viewer, e.g. training's
    per-epoch "hardest val images"); otherwise ``fraction`` of ``num_images`` is
    used (e.g. a standalone eval's "worst 10%"), floored at ``minimum`` so a tiny
    eval set still surfaces at least one image.
    """
    if top_k is not None:
        return max(minimum, int(top_k))
    return max(minimum, round(fraction * num_images))


def select_hard_images(
    predictions: Sequence[torch.Tensor],
    targets: Sequence[Dict[str, Any]],
    image_infos: Sequence[Dict[str, Any]],
    *,
    top_k: int = 50,
    iou_threshold: float = 0.5,
    score_threshold: float = 0.25,
    prediction_classes: Optional[Dict[int, str]] = None,
    target_classes: Optional[Dict[int, str]] = None,
    eval_classes: Optional[Dict[int, str]] = None,
    max_display_predictions: Optional[int] = 20,
) -> list[Dict[str, Any]]:
    """Rank images by a per-image detection-error score and return the worst ``top_k``.

    The score is :data:`HARD_IMAGE_METRIC_DESCRIPTION`. Predictions and ground truth are
    prepared and remapped into the eval class space exactly like :func:`evaluate_detection`,
    so the boxes returned (normalized center-xywh, with resolved class names) match the score.
    Each entry is self-contained for a viewer: image path/name, difficulty + component
    breakdown, and prediction/ground-truth boxes. Displayed predictions are capped by
    confidence so low-threshold artifacts stay readable in the browser.
    """
    if len(predictions) != len(targets) or len(targets) != len(image_infos):
        raise ValueError(
            "hard-image inputs must have equal lengths: "
            f"predictions={len(predictions)} targets={len(targets)} "
            f"image_infos={len(image_infos)}"
        )

    prepared_targets = [_prepare_target(target) for target in targets]
    prepared_predictions = [
        _prepare_prediction(prediction, target, float(score_threshold))
        for prediction, target in zip(predictions, prepared_targets)
    ]

    # Mirror evaluate_detection's eval-class remap so class ids/names match the
    # metrics. Not strict: this runs after the metrics are already computed, and
    # an artifact writer must never sink an eval that succeeded.
    effective_eval_classes = _effective_eval_classes(eval_classes, prediction_classes)
    if effective_eval_classes is not None:
        prepared_predictions, prepared_targets = _remap_to_eval_classes(
            prepared_predictions,
            prepared_targets,
            prediction_classes=prediction_classes,
            target_classes=target_classes,
            eval_classes=effective_eval_classes,
        )

    name_lookup = (
        _normalize_class_map(effective_eval_classes)
        if effective_eval_classes is not None
        else None
    )

    scored = []
    for index, (prediction, target) in enumerate(zip(prepared_predictions, prepared_targets)):
        match = _match_image_class_aware(prediction, target, float(iou_threshold))
        correct_matches = match['matches']
        loc_error = sum(1.0 - pair['iou'] for pair in correct_matches)

        # Diagnose wrong-class detections only among the class-aware FP/FN residuals.
        # This keeps the component breakdown exclusive while F1 still sees a
        # confusion as one FP plus one FN, exactly like class-wise evaluation.
        residual_prediction = {
            'boxes': prediction['boxes'][match['false_positives']],
            'scores': prediction['scores'][match['false_positives']],
            'labels': prediction['labels'][match['false_positives']],
        }
        residual_target = {
            'boxes': target['boxes'][match['misses']],
            'labels': target['labels'][match['misses']],
        }
        residual_match = match_image(
            residual_prediction,
            residual_target,
            float(iou_threshold),
        )
        wrong_class = sum(
            1 for pair in residual_match['matches'] if not pair['class_correct']
        )
        missed = len(match['misses']) - wrong_class
        false_positives = len(match['false_positives']) - wrong_class

        # Building per-image P/R/F1 from class-aware counts aligns the ranking
        # with operating metrics while removing the crowded-image bias of raw sums.
        true_positives = len(correct_matches)
        effective_false_positives = len(match['false_positives'])
        effective_false_negatives = len(match['misses'])
        precision_denominator = true_positives + effective_false_positives
        recall_denominator = true_positives + effective_false_negatives
        precision = (
            true_positives / precision_denominator
            if precision_denominator
            else (1.0 if recall_denominator == 0 else 0.0)
        )
        recall = true_positives / recall_denominator if recall_denominator else 1.0
        f1 = _f1(precision, recall)

        # Correct matches can have IoU in [threshold, 1]. Normalize their mean
        # slack onto [0, 1], then keep it secondary to classification/detection
        # failures so a merely loose box does not outrank a complete miss.
        max_localization_slack = max(1.0 - float(iou_threshold), 1e-12)
        localization_penalty = (
            min(1.0, (loc_error / len(correct_matches)) / max_localization_slack)
            if correct_matches
            else 0.0
        )
        difficulty = (1.0 - f1) + 0.25 * localization_penalty
        total_errors = effective_false_positives + effective_false_negatives

        info = image_infos[index] if index < len(image_infos) and isinstance(image_infos[index], dict) else {}
        image_path = info.get('image_path')
        height, width = [int(value) for value in target['orig_size']]
        scored.append({
            'image_path': str(image_path) if image_path else None,
            'image_name': Path(str(image_path)).name if image_path else f'image_{index}',
            'difficulty': round(float(difficulty), 4),
            'precision': round(float(precision), 4),
            'recall': round(float(recall), 4),
            'f1': round(float(f1), 4),
            'missed': missed,
            'false_positives': false_positives,
            'wrong_class': wrong_class,
            'loc_error': round(float(loc_error), 4),
            'localization_penalty': round(float(localization_penalty), 4),
            'total_errors': int(total_errors),
            'num_predictions': int(prediction['labels'].numel()),
            'num_ground_truth': int(target['labels'].numel()),
            'predictions': _boxes_for_display(
                _limit_predictions_for_display(prediction, max_display_predictions),
                width,
                height,
                name_lookup,
                with_score=True,
            ),
            'ground_truth': _boxes_for_display(target, width, height, name_lookup, with_score=False),
        })

    scored.sort(
        key=lambda entry: (
            entry['difficulty'],
            entry['total_errors'],
            entry['missed'],
            entry['false_positives'],
        ),
        reverse=True,
    )
    return scored[:int(top_k)]


def _limit_predictions_for_display(detection, max_predictions: Optional[int]):
    if max_predictions is None or int(max_predictions) <= 0:
        return detection
    if detection['scores'].numel() <= int(max_predictions):
        return detection
    keep = torch.argsort(detection['scores'], descending=True, stable=True)[: int(max_predictions)]
    return {
        'boxes': detection['boxes'][keep],
        'scores': detection['scores'][keep],
        'labels': detection['labels'][keep],
    }


def _boxes_for_display(detection, image_width, image_height, name_lookup, with_score):
    """Convert an xyxy-pixel detection dict to normalized center-xywh box dicts for a viewer."""
    boxes = detection['boxes']
    labels = detection['labels']
    scores = detection.get('scores')
    if boxes.numel() == 0:
        return []
    width = max(int(image_width), 1)
    height = max(int(image_height), 1)
    result = []
    for row in range(boxes.shape[0]):
        x1, y1, x2, y2 = (float(value) for value in boxes[row])
        class_id = int(labels[row])
        name = (name_lookup.get(class_id) if name_lookup else None) or str(class_id)
        box = {
            'cx': ((x1 + x2) / 2) / width,
            'cy': ((y1 + y2) / 2) / height,
            'w': (x2 - x1) / width,
            'h': (y2 - y1) / height,
            'class_id': class_id,
            'class_name': name,
        }
        if with_score and scores is not None:
            box['confidence'] = round(float(scores[row]), 4)
        result.append(box)
    return result


def _prepare_target(target: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    boxes = target.get('boxes', torch.empty((0, 4)))
    labels = target.get('labels', torch.empty((0,), dtype=torch.long))
    orig_size = target.get('orig_size')
    if orig_size is None:
        if boxes.numel() == 0:
            height, width = 1, 1
        else:
            width = int(torch.max(boxes[:, 2]).item())
            height = int(torch.max(boxes[:, 3]).item())
    elif torch.is_tensor(orig_size):
        height, width = [int(value) for value in orig_size.detach().cpu().flatten()[:2]]
    else:
        height, width = [int(value) for value in orig_size[:2]]

    return {
        'boxes': boxes.detach().cpu().float().reshape(-1, 4),
        'labels': labels.detach().cpu().long().reshape(-1),
        'orig_size': torch.tensor([height, width], dtype=torch.long),
    }


def _prepare_prediction(
    prediction: torch.Tensor,
    target: Dict[str, torch.Tensor],
    score_threshold: float,
) -> Dict[str, torch.Tensor]:
    if prediction is None or prediction.numel() == 0:
        return _empty_prediction()

    prediction = prediction.detach().cpu().float().reshape(-1, 6)
    prediction = prediction[prediction[:, 4] >= float(score_threshold)]
    if prediction.numel() == 0:
        return _empty_prediction()

    height, width = [int(value) for value in target['orig_size']]
    boxes = _xywhn_to_xyxy_tensor(prediction[:, :4], image_width=width, image_height=height)
    return {
        'boxes': boxes,
        'scores': prediction[:, 4],
        'labels': prediction[:, 5].long(),
    }


def _empty_prediction() -> Dict[str, torch.Tensor]:
    return {
        'boxes': torch.empty((0, 4), dtype=torch.float32),
        'scores': torch.empty((0,), dtype=torch.float32),
        'labels': torch.empty((0,), dtype=torch.long),
    }


def _apply_operating_nms(
    prediction: Dict[str, torch.Tensor],
    iou_threshold: float,
) -> Dict[str, torch.Tensor]:
    """Class-aware NMS on one prepared prediction dict, preserving order."""
    if prediction['scores'].numel() == 0:
        return prediction
    keep = class_aware_nms_keep(
        prediction['boxes'],
        prediction['scores'],
        prediction['labels'],
        iou_threshold,
    )
    return {
        'boxes': prediction['boxes'][keep],
        'scores': prediction['scores'][keep],
        'labels': prediction['labels'][keep],
    }


def _resolve_class_ids(
    predictions,
    targets,
    num_classes: Optional[int],
    eval_classes: Optional[Dict[int, str]] = None,
) -> list[int]:
    if eval_classes is not None:
        return sorted(int(class_id) for class_id in eval_classes)
    if num_classes is not None:
        return list(range(int(num_classes)))

    class_ids = set()
    for target in targets:
        class_ids.update(int(value) for value in target['labels'].tolist())
    for prediction in predictions:
        class_ids.update(int(value) for value in prediction['labels'].tolist())
    return sorted(class_ids)


def _remap_to_eval_classes(
    predictions,
    targets,
    prediction_classes: Optional[Dict[int, str]],
    target_classes: Optional[Dict[int, str]],
    eval_classes: Dict[int, str],
):
    eval_name_to_id = {str(name): int(class_id) for class_id, name in eval_classes.items()}
    prediction_id_to_name = _normalize_class_map(prediction_classes)
    target_id_to_name = _normalize_class_map(target_classes)

    remapped_predictions = [
        _remap_prediction(prediction, prediction_id_to_name, eval_name_to_id)
        for prediction in predictions
    ]
    remapped_targets = [
        _remap_target(target, target_id_to_name, eval_name_to_id)
        for target in targets
    ]
    return remapped_predictions, remapped_targets


def _normalize_class_map(class_map: Optional[Dict[int, str]]) -> Optional[Dict[int, str]]:
    if class_map is None:
        return None
    return {int(class_id): str(name) for class_id, name in class_map.items()}


def remap_raw_predictions_to_eval_classes(
    predictions: torch.Tensor,
    prediction_classes: Dict[int, str],
    eval_classes: Dict[int, str],
) -> torch.Tensor:
    """Remap one image's raw ``(N, 6)`` predictions onto the eval class space.

    Rows are ``[x_center, y_center, width, height, confidence, class_id]`` (the
    Friendy prediction format — see ``formats.py``), with ``class_id`` in *this
    model's own* space (``prediction_classes``). Returns a same-shape tensor
    restricted to rows whose class name exists in ``eval_classes``, with column
    5 rewritten to the matching eval class id.

    This is the raw-tensor analog of :func:`_remap_prediction` (which operates
    on the prepared ``{boxes, scores, labels}`` dict used by ``evaluate_detection``
    internally): combining N models' predictions into one eval requires
    remapping each model's tensor *before* concatenating them, since two models
    can use different class-id orderings for the same names.
    """
    if predictions.numel() == 0:
        return predictions.new_zeros((0, 6))

    id_to_name = _normalize_class_map(prediction_classes) or {}
    eval_name_to_id = {str(name): int(class_id) for class_id, name in eval_classes.items()}

    kept_rows = []
    for row in predictions:
        name = id_to_name.get(int(row[5].item()))
        mapped_id = eval_name_to_id.get(name)
        if mapped_id is None:
            continue
        new_row = row.clone()
        new_row[5] = mapped_id
        kept_rows.append(new_row)

    if not kept_rows:
        return predictions.new_zeros((0, 6))
    return torch.stack(kept_rows)


def _map_labels(labels, id_to_name, eval_name_to_id):
    """Vectorized label remap: returns (keep_mask, mapped_labels).

    Replaces a per-row Python loop that iterated tensors element by element —
    with millions of low-score predictions per val pass (map_score_threshold
    0.001) that loop was very slow and segfaulted inside torch unbind.
    """
    labels = torch.as_tensor(labels).reshape(-1).long()
    mapped = torch.full_like(labels, -1)
    for source_id, name in id_to_name.items():
        target_id = eval_name_to_id.get(name)
        if target_id is not None:
            mapped[labels == int(source_id)] = int(target_id)
    keep = mapped >= 0
    return keep, mapped[keep]


def _remap_prediction(prediction, id_to_name, eval_name_to_id):
    if id_to_name is None:
        return prediction

    keep, labels = _map_labels(prediction['labels'], id_to_name, eval_name_to_id)
    if not bool(keep.any()):
        return _empty_prediction()
    return {
        'boxes': prediction['boxes'][keep],
        'scores': prediction['scores'][keep].float(),
        'labels': labels,
    }


def _remap_target(target, id_to_name, eval_name_to_id):
    if id_to_name is None:
        return target

    keep, labels = _map_labels(target['labels'], id_to_name, eval_name_to_id)
    boxes = target['boxes'][keep] if bool(keep.any()) else target['boxes'].new_zeros((0, 4))
    return {
        'boxes': boxes,
        'labels': labels,
        'orig_size': target['orig_size'],
    }


def _build_remapped_detection(reference, boxes, scores, labels):
    if not boxes:
        return _empty_prediction()
    return {
        'boxes': torch.stack(boxes),
        'scores': torch.stack(scores).float(),
        'labels': torch.tensor(labels, dtype=torch.long),
    }


def _class_name(eval_classes: Optional[Dict[int, str]], class_id: int) -> Optional[str]:
    if eval_classes is None:
        return None
    class_name = eval_classes.get(int(class_id))
    if class_name is None:
        return None
    return str(class_name)


def _precompute_class_matching(predictions, targets, class_id: int) -> Dict[str, Any]:
    """Precompute the threshold-independent best ground-truth match per prediction.

    Predictions of ``class_id`` are gathered across all images and sorted by score
    descending (stable, to reproduce the original list.sort(reverse=True) tie order).
    For each prediction we compute, with a single batched box_iou per image, the
    best-overlapping ground-truth box in its own image and that overlap value. The
    IoU-threshold comparison and the greedy one-gt-per-prediction matching are then
    applied per threshold in ``_class_stats_at_iou``.
    """
    gt_by_image = []
    scores_parts = []
    boxes_parts = []
    image_parts = []
    for image_index, (prediction, target) in enumerate(zip(predictions, targets)):
        gt_by_image.append(target['boxes'][target['labels'] == class_id])

        mask = prediction['labels'] == class_id
        count = int(mask.sum())
        if count == 0:
            continue
        scores_parts.append(prediction['scores'][mask])
        boxes_parts.append(prediction['boxes'][mask])
        image_parts.append(torch.full((count,), image_index, dtype=torch.long))

    gt_count = int(sum(len(boxes) for boxes in gt_by_image))
    if not scores_parts:
        return {'pred_count': 0, 'gt_count': gt_count}

    scores = torch.cat(scores_parts)
    boxes = torch.cat(boxes_parts)
    image_index_per_pred = torch.cat(image_parts)

    order = torch.argsort(scores, descending=True, stable=True)
    scores = scores[order]
    boxes = boxes[order]
    image_index_per_pred = image_index_per_pred[order]
    pred_count = int(scores.numel())

    best_iou = torch.zeros((pred_count,), dtype=torch.float32)
    best_gt = torch.zeros((pred_count,), dtype=torch.long)
    has_gt = torch.zeros((pred_count,), dtype=torch.bool)

    for image_index in torch.unique(image_index_per_pred).tolist():
        gt_boxes = gt_by_image[image_index]
        if len(gt_boxes) == 0:
            continue
        select = (image_index_per_pred == image_index).nonzero(as_tuple=False).flatten()
        ious = box_iou(boxes[select], gt_boxes)
        per_best_iou, per_best_gt = torch.max(ious, dim=1)
        best_iou[select] = per_best_iou
        best_gt[select] = per_best_gt
        has_gt[select] = True

    # Encode (image, matched gt) into a single key so a ground-truth box can only
    # be claimed once. Stride guarantees keys never collide across images.
    max_gt_per_image = max((len(boxes_i) for boxes_i in gt_by_image), default=0)
    keys = image_index_per_pred * (max_gt_per_image + 1) + best_gt

    return {
        'pred_count': pred_count,
        'gt_count': gt_count,
        'scores': scores,
        'best_iou': best_iou,
        'has_gt': has_gt,
        'keys': keys,
    }


def _class_stats_at_iou(
    precomputed: Dict[str, Any],
    iou_threshold: float,
    score_cut: Optional[float] = None,
) -> Dict[str, Any]:
    gt_count = precomputed['gt_count']
    pred_count = precomputed['pred_count']
    if pred_count == 0:
        return {'ap': 0.0, 'precision': 0.0, 'recall': 0.0, 'gt_count': gt_count, 'pred_count': 0}

    # A prediction is a true positive when its best gt overlaps at >= threshold and
    # it is the highest-scoring prediction claiming that gt; later collisions and
    # below-threshold predictions are false positives. Predictions are already in
    # descending-score order, so the lowest index per key wins the match.
    valid = precomputed['has_gt'] & (precomputed['best_iou'] >= iou_threshold)
    true_positives = torch.zeros((pred_count,), dtype=torch.float32)
    if bool(valid.any()):
        valid_index = valid.nonzero(as_tuple=False).flatten()
        first_local = _first_occurrence_mask(precomputed['keys'][valid_index])
        true_positives[valid_index[first_local]] = 1.0

    false_positives = 1.0 - true_positives
    tp_cumsum = torch.cumsum(true_positives, dim=0)
    fp_cumsum = torch.cumsum(false_positives, dim=0)
    precision_curve = tp_cumsum / torch.clamp(tp_cumsum + fp_cumsum, min=1e-12)
    recall_curve = tp_cumsum / max(gt_count, 1)

    # Precision/recall are reported at the operating confidence (score_cut);
    # AP always integrates the full curve. Matching is greedy in descending
    # score order, so truncating low-confidence predictions cannot change which
    # higher-scored prediction won each ground-truth box.
    if score_cut is None:
        cut = pred_count
    else:
        cut = int((precomputed['scores'] >= float(score_cut)).sum())

    if cut == 0:
        precision = 0.0
        recall = 0.0
    else:
        precision = float(precision_curve[cut - 1].item())
        recall = float(recall_curve[cut - 1].item()) if gt_count > 0 else 0.0

    return {
        'ap': _average_precision(recall_curve, precision_curve) if gt_count > 0 else 0.0,
        'precision': precision,
        'recall': recall,
        'gt_count': gt_count,
        'pred_count': pred_count,
    }


def _first_occurrence_mask(keys: torch.Tensor) -> torch.Tensor:
    """Boolean mask marking the first occurrence of each value, preserving input order.

    The input is in ascending-rank (descending-score) order, so the first occurrence
    of a key is its highest-scoring prediction. A stable sort by key groups equal
    keys while keeping their input order, so the leading element of each group is the
    winner.
    """
    if keys.numel() == 0:
        return torch.zeros((0,), dtype=torch.bool)
    sorted_keys, sort_index = torch.sort(keys, stable=True)
    is_first_sorted = torch.ones((sorted_keys.numel(),), dtype=torch.bool)
    is_first_sorted[1:] = sorted_keys[1:] != sorted_keys[:-1]
    mask = torch.zeros((keys.numel(),), dtype=torch.bool)
    mask[sort_index[is_first_sorted]] = True
    return mask


def _micro_stats(
    predictions,
    targets,
    iou_threshold: float,
    score_cut: Optional[float] = None,
) -> Dict[str, Any]:
    """Micro precision/recall/F1 at one confidence operating point.

    Every prediction gets a TP/FP verdict by greedy same-label matching in
    descending-score order (mismatched labels are masked to -1 IoU so they can
    never match). Because matching is greedy by score, a prediction's verdict
    does not depend on where a confidence cut lands.
    """
    gt_total = int(sum(len(target['labels']) for target in targets))
    scores_parts = []
    tp_parts = []

    for prediction, target in zip(predictions, targets):
        num_predictions = int(prediction['labels'].numel())
        if num_predictions == 0:
            continue

        order = torch.argsort(prediction['scores'], descending=True, stable=True)
        scores_sorted = prediction['scores'][order]
        tp_flags = torch.zeros((num_predictions,), dtype=torch.bool)

        if target['labels'].numel() > 0:
            pred_labels = prediction['labels'][order]
            pred_boxes = prediction['boxes'][order]
            ious = box_iou(pred_boxes, target['boxes'])
            label_match = pred_labels[:, None] == target['labels'][None, :]
            masked = torch.where(label_match, ious, ious.new_full((), -1.0))
            best_iou, best_gt = torch.max(masked, dim=1)

            valid = best_iou >= iou_threshold
            if bool(valid.any()):
                valid_index = valid.nonzero(as_tuple=False).flatten()
                first_local = _first_occurrence_mask(best_gt[valid_index])
                tp_flags[valid_index[first_local]] = True

        scores_parts.append(scores_sorted)
        tp_parts.append(tp_flags)

    if not scores_parts:
        return {'precision': 0.0, 'recall': 0.0, 'f1': 0.0, 'f1_confidence': score_cut}

    scores = torch.cat(scores_parts)
    tp_flags = torch.cat(tp_parts)
    order = torch.argsort(scores, descending=True, stable=True)
    scores = scores[order]
    tp_sorted = tp_flags[order].float()
    if score_cut is None:
        cut = scores.numel()
    else:
        cut = int((scores >= float(score_cut)).sum())

    if cut == 0:
        precision = 0.0
        recall = 0.0
    else:
        tp = float(tp_sorted[:cut].sum().item())
        precision = tp / max(cut, 1)
        recall = tp / max(gt_total, 1)

    return {
        'precision': float(precision),
        'recall': float(recall),
        'f1': _f1(float(precision), float(recall)),
        'f1_confidence': score_cut,
    }


def _match_image_class_aware(prediction, target, iou_threshold: float) -> Dict[str, Any]:
    """Greedy score-ordered matching that only allows equal-class pairs."""
    pred_boxes = prediction['boxes']
    pred_scores = prediction['scores']
    pred_labels = prediction['labels']
    gt_boxes = target['boxes']
    gt_labels = target['labels']
    num_pred = int(pred_labels.numel())
    num_gt = int(gt_labels.numel())

    gt_claimed = [False] * num_gt
    pred_matched = [False] * num_pred
    matches = []
    if num_pred and num_gt:
        ious = box_iou(pred_boxes, gt_boxes)
        for pred_index in torch.argsort(pred_scores, descending=True, stable=True).tolist():
            available = [
                gt_index
                for gt_index in range(num_gt)
                if not gt_claimed[gt_index]
                and int(gt_labels[gt_index]) == int(pred_labels[pred_index])
            ]
            if not available:
                continue
            overlaps = ious[pred_index]
            best_gt = max(available, key=lambda gt_index: float(overlaps[gt_index]))
            iou = float(overlaps[best_gt])
            if iou < iou_threshold:
                continue
            gt_claimed[best_gt] = True
            pred_matched[pred_index] = True
            matches.append({
                'pred_index': pred_index,
                'gt_index': best_gt,
                'iou': iou,
                'class_correct': True,
            })

    return {
        'matches': matches,
        'false_positives': [index for index in range(num_pred) if not pred_matched[index]],
        'misses': [index for index in range(num_gt) if not gt_claimed[index]],
    }


def match_image(prediction, target, iou_threshold: float) -> Dict[str, Any]:
    """Greedily match one image's predictions to its ground truth by IoU (class-agnostic).

    Mirrors the one-gt-per-prediction accounting used by :func:`_confusion_matrix` and the AP
    matching: predictions are claimed in descending score order, each taking its highest-IoU
    still-unclaimed ground-truth box, and a match requires IoU >= ``iou_threshold``. Matching
    ignores class so a located-but-mislabelled box counts as a match with ``class_correct``
    False rather than as both a miss and a false positive.

    Returns ``{'matches': [{'pred_index','gt_index','iou','class_correct'}...],
    'false_positives': [pred_index...], 'misses': [gt_index...]}`` with indices into the
    passed ``prediction``/``target`` arrays.
    """
    pred_boxes = prediction['boxes']
    pred_scores = prediction['scores']
    pred_labels = prediction['labels']
    gt_boxes = target['boxes']
    gt_labels = target['labels']
    num_pred = int(pred_labels.numel())
    num_gt = int(gt_labels.numel())

    gt_claimed = [False] * num_gt
    pred_matched = [False] * num_pred
    matches = []

    if num_pred and num_gt:
        ious = box_iou(pred_boxes, gt_boxes)
        for pred_index in torch.argsort(pred_scores, descending=True, stable=True).tolist():
            available = [gt for gt in range(num_gt) if not gt_claimed[gt]]
            if not available:
                break
            overlaps = ious[pred_index]
            best_gt = max(available, key=lambda gt: float(overlaps[gt]))
            iou = float(overlaps[best_gt])
            if iou < iou_threshold:
                continue
            gt_claimed[best_gt] = True
            pred_matched[pred_index] = True
            matches.append({
                'pred_index': pred_index,
                'gt_index': best_gt,
                'iou': iou,
                'class_correct': int(pred_labels[pred_index]) == int(gt_labels[best_gt]),
            })

    return {
        'matches': matches,
        'false_positives': [index for index in range(num_pred) if not pred_matched[index]],
        'misses': [index for index in range(num_gt) if not gt_claimed[index]],
    }


def _confusion_matrix(
    predictions,
    targets,
    class_ids,
    eval_classes: Optional[Dict[int, str]],
    iou_threshold: float,
    conf_threshold: float,
) -> Dict[str, Any]:
    """Build a class-including confusion matrix at one IoU + confidence threshold.

    Rows are ground-truth classes, columns are predicted classes, with a trailing
    "background" row and column. ``matrix[i][j]`` counts detections whose matched
    ground truth is class ``i`` and whose predicted class is ``j``; the diagonal is
    correct detections and off-diagonal cells are class confusions (a box found but
    mislabelled). The background *row* (index ``len(class_ids)``) counts predictions
    that matched no ground truth — false positives — and the background *column*
    counts ground truths no prediction claimed — misses.

    Each prediction (score >= ``conf_threshold``) is matched greedily by descending
    score to its highest-IoU still-unclaimed ground truth in the same image,
    regardless of class; a match requires IoU >= ``iou_threshold``. This mirrors the
    one-gt-per-prediction accounting used for AP but scores class agreement rather
    than only presence, so a wrong label lands off the diagonal instead of counting
    as both a miss and a false positive.
    """
    index_of = {int(class_id): position for position, class_id in enumerate(class_ids)}
    background = len(class_ids)
    size = background + 1
    matrix = [[0] * size for _ in range(size)]

    for prediction, target in zip(predictions, targets):
        keep = prediction['scores'] >= float(conf_threshold)
        kept = {
            'boxes': prediction['boxes'][keep],
            'scores': prediction['scores'][keep],
            'labels': prediction['labels'][keep],
        }
        gt_labels = target['labels']
        result = match_image(kept, target, iou_threshold)

        for pair in result['matches']:
            truth = index_of.get(int(gt_labels[pair['gt_index']]))
            predicted = index_of.get(int(kept['labels'][pair['pred_index']]))
            if truth is not None and predicted is not None:
                matrix[truth][predicted] += 1

        for pred_index in result['false_positives']:
            predicted = index_of.get(int(kept['labels'][pred_index]))
            if predicted is not None:
                matrix[background][predicted] += 1

        for gt_index in result['misses']:
            truth = index_of.get(int(gt_labels[gt_index]))
            if truth is not None:
                matrix[truth][background] += 1

    return {
        'labels': [_class_name(eval_classes, class_id) or str(class_id) for class_id in class_ids],
        'background_index': background,
        'iou_threshold': float(iou_threshold),
        'conf_threshold': float(conf_threshold),
        'matrix': matrix,
    }


def _score_bucket(score: float) -> int:
    """Quantise a confidence score to an integer 0-100 bucket (0.01 granularity)."""
    return max(0, min(100, int(round(float(score) * 100))))


def _confusion_matrix_data(
    predictions,
    targets,
    class_ids,
    eval_classes: Optional[Dict[int, str]],
    iou_threshold: float,
    floor: float,
) -> Dict[str, Any]:
    """Build a re-thresholdable confusion-matrix event histogram at one IoU threshold.

    Predictions are matched greedily by descending score (class-agnostic, one gt per
    prediction) exactly as :func:`_confusion_matrix` does, but over predictions kept
    down to ``floor`` rather than a fixed operating point. Each match/false-positive is
    recorded with its confidence quantised to a 0-100 bucket, and never-claimed ground
    truths are tallied per class. Because raising the confidence threshold only drops
    the lowest-scoring predictions — which greedy matching processes last — a matrix at
    any threshold ``T >= floor`` can be rebuilt from these events by
    :func:`_matrix_from_confusion_data`: a match whose score falls below ``T`` turns its
    ground truth into a miss, and a false positive below ``T`` disappears.

    Returns a compact dict (bounded by ``(len(class_ids)+1)^2 * 100`` regardless of the
    number of detections) suitable for storing in the metrics JSON and re-thresholding
    client-side.
    """
    index_of = {int(class_id): position for position, class_id in enumerate(class_ids)}
    matched: Dict[tuple, int] = {}
    false_positives: Dict[tuple, int] = {}
    misses = [0] * len(class_ids)

    for prediction, target in zip(predictions, targets):
        gt_labels = target['labels']
        result = match_image(prediction, target, iou_threshold)

        for pair in result['matches']:
            truth = index_of.get(int(gt_labels[pair['gt_index']]))
            predicted = index_of.get(int(prediction['labels'][pair['pred_index']]))
            if truth is None or predicted is None:
                continue
            bucket = _score_bucket(float(prediction['scores'][pair['pred_index']]))
            key = (truth, predicted, bucket)
            matched[key] = matched.get(key, 0) + 1

        for pred_index in result['false_positives']:
            predicted = index_of.get(int(prediction['labels'][pred_index]))
            if predicted is None:
                continue
            bucket = _score_bucket(float(prediction['scores'][pred_index]))
            key = (predicted, bucket)
            false_positives[key] = false_positives.get(key, 0) + 1

        for gt_index in result['misses']:
            truth = index_of.get(int(gt_labels[gt_index]))
            if truth is not None:
                misses[truth] += 1

    return {
        'labels': [_class_name(eval_classes, class_id) or str(class_id) for class_id in class_ids],
        'background_index': len(class_ids),
        'iou_threshold': float(iou_threshold),
        'floor': float(floor),
        'matched': [[truth, predicted, bucket, count] for (truth, predicted, bucket), count in sorted(matched.items())],
        'false_positives': [[predicted, bucket, count] for (predicted, bucket), count in sorted(false_positives.items())],
        'misses': misses,
    }


def _matrix_from_confusion_data(data: Dict[str, Any], conf_threshold: float) -> Dict[str, Any]:
    """Reconstruct a confusion matrix at ``conf_threshold`` from an event histogram.

    Mirrors the client-side re-thresholding: matches at or above the threshold land on
    ``matrix[truth][pred]``, matches below it become misses (``matrix[truth][background]``),
    false positives above it land on ``matrix[background][pred]`` and below it vanish, and
    never-claimed ground truths are always misses. See :func:`_confusion_matrix_data`.
    """
    background = int(data['background_index'])
    size = background + 1
    matrix = [[0] * size for _ in range(size)]
    cut = _score_bucket(conf_threshold)

    for truth, predicted, bucket, count in data['matched']:
        if bucket >= cut:
            matrix[truth][predicted] += count
        else:
            matrix[truth][background] += count

    for predicted, bucket, count in data['false_positives']:
        if bucket >= cut:
            matrix[background][predicted] += count

    for truth, count in enumerate(data['misses']):
        matrix[truth][background] += count

    return {
        'labels': list(data['labels']),
        'background_index': background,
        'iou_threshold': float(data['iou_threshold']),
        'conf_threshold': float(conf_threshold),
        'matrix': matrix,
    }


def _micro_precision(predictions, targets, iou_threshold: float) -> float:
    tp, fp, _ = _micro_counts(predictions, targets, iou_threshold)
    return float(tp / max(tp + fp, 1))


def _micro_recall(predictions, targets, iou_threshold: float) -> float:
    tp, _, gt = _micro_counts(predictions, targets, iou_threshold)
    return float(tp / max(gt, 1))


def _micro_counts(predictions, targets, iou_threshold: float) -> tuple[int, int, int]:
    gt_total = int(sum(len(target['labels']) for target in targets))
    total_predictions = 0
    tp = 0

    for prediction, target in zip(predictions, targets):
        num_predictions = int(prediction['labels'].numel())
        total_predictions += num_predictions
        if num_predictions == 0 or target['labels'].numel() == 0:
            continue

        order = torch.argsort(prediction['scores'], descending=True, stable=True)
        pred_labels = prediction['labels'][order]
        pred_boxes = prediction['boxes'][order]

        # For each prediction pick the best same-label ground-truth box. Masking
        # mismatched labels to -1 keeps them below any positive IoU threshold, so
        # they can never be selected as a match.
        ious = box_iou(pred_boxes, target['boxes'])
        label_match = pred_labels[:, None] == target['labels'][None, :]
        masked = torch.where(label_match, ious, ious.new_full((), -1.0))
        best_iou, best_gt = torch.max(masked, dim=1)

        valid = best_iou >= iou_threshold
        if bool(valid.any()):
            valid_index = valid.nonzero(as_tuple=False).flatten()
            first_local = _first_occurrence_mask(best_gt[valid_index])
            tp += int(first_local.sum())

    fp = total_predictions - tp
    return tp, fp, gt_total


def box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    if boxes1.numel() == 0 or boxes2.numel() == 0:
        return boxes1.new_zeros((boxes1.shape[0], boxes2.shape[0]))

    area1 = torch.clamp(boxes1[:, 2] - boxes1[:, 0], min=0) * torch.clamp(boxes1[:, 3] - boxes1[:, 1], min=0)
    area2 = torch.clamp(boxes2[:, 2] - boxes2[:, 0], min=0) * torch.clamp(boxes2[:, 3] - boxes2[:, 1], min=0)
    top_left = torch.maximum(boxes1[:, None, :2], boxes2[:, :2])
    bottom_right = torch.minimum(boxes1[:, None, 2:], boxes2[:, 2:])
    wh = torch.clamp(bottom_right - top_left, min=0)
    intersection = wh[:, :, 0] * wh[:, :, 1]
    union = area1[:, None] + area2 - intersection
    return intersection / torch.clamp(union, min=1e-12)


def _xywhn_to_xyxy_tensor(boxes: torch.Tensor, image_width: int, image_height: int) -> torch.Tensor:
    if boxes.numel() == 0:
        return boxes.reshape(-1, 4)

    x_center, y_center, width, height = boxes.unbind(dim=1)
    x1 = (x_center - width / 2) * image_width
    y1 = (y_center - height / 2) * image_height
    x2 = (x_center + width / 2) * image_width
    y2 = (y_center + height / 2) * image_height
    return torch.stack([x1, y1, x2, y2], dim=1)


def _average_precision(recall: torch.Tensor, precision: torch.Tensor) -> float:
    if recall.numel() == 0:
        return 0.0

    mrec = torch.cat([recall.new_tensor([0.0]), recall, recall.new_tensor([1.0])])
    mpre = torch.cat([precision.new_tensor([0.0]), precision, precision.new_tensor([0.0])])
    for index in range(mpre.numel() - 1, 0, -1):
        mpre[index - 1] = torch.maximum(mpre[index - 1], mpre[index])
    changing_points = torch.nonzero(mrec[1:] != mrec[:-1], as_tuple=False).flatten()
    ap = torch.sum((mrec[changing_points + 1] - mrec[changing_points]) * mpre[changing_points + 1])
    return float(ap.item())


def _mean(values: Iterable[float]) -> float:
    values = list(values)
    if not values:
        return 0.0
    return float(sum(float(value) for value in values) / len(values))


def _f1(precision: float, recall: float) -> float:
    denominator = precision + recall
    if denominator <= 0:
        return 0.0
    return float(2 * precision * recall / denominator)


# --------------------------------------------------------------------------
# Match table — the per-detection outcome dump that per-tag / per-slice
# analytics are computed from outside this process.
# --------------------------------------------------------------------------

#: Version 2 added ``gt.w``/``gt.h`` — each ground-truth box's extent as a
#: fraction of its frame — so a consumer can slice an eval by object size
#: without re-reading the label files (whose row semantics are this module's,
#: not theirs). A version 1 table is still perfectly readable; it simply has
#: no geometry, and a reader should say so rather than guess.
#:
#: Version 4 adds what an error *taxonomy* and per-box geometry need:
#:
#: * ``gt.x0``/``y0``/``x1``/``y1`` -- each ground-truth box's corners as
#:   fractions of its frame, so edge distance, overlap with other boxes and
#:   position on a person can be measured off the table;
#: * ``pred.iou_other``/``pred.gt_other`` -- each prediction's best overlap with
#:   a ground-truth box of a *different* class, which is what tells a wrong-class
#:   detection from a box on empty background;
#: * ``frames.views`` -- per image, the regions the model was run on and the
#:   scale it saw each at (see ``input_geometry``), so "how many pixels did the
#:   model get for this object" is answerable. ``null`` where the eval could not
#:   describe its preprocessing.
MATCH_TABLE_VERSION = 4


def _remap_target_rows(target, id_to_name, eval_name_to_id):
    """:func:`_remap_target`, but also returning which source rows survived.

    A target box whose class name is absent from the eval space is dropped, so
    after a remap a box's position no longer tells you which line of the label
    file it came from. The match table joins per-box annotation tags on exactly
    that line number, so it has to keep the original index rather than infer it.
    """
    if id_to_name is None:
        return target, list(range(int(target['labels'].numel())))

    kept_boxes = []
    kept_labels = []
    kept_rows = []
    for row, (box, label) in enumerate(zip(target['boxes'], target['labels'])):
        class_name = id_to_name.get(int(label))
        if class_name not in eval_name_to_id:
            continue
        kept_boxes.append(box)
        kept_labels.append(eval_name_to_id[class_name])
        kept_rows.append(row)

    boxes = torch.stack(kept_boxes) if kept_boxes else target['boxes'].new_zeros((0, 4))
    return {
        'boxes': boxes,
        'labels': torch.tensor(kept_labels, dtype=torch.long),
        'orig_size': target['orig_size'],
    }, kept_rows


def _best_same_class_gt(prediction, target) -> tuple[torch.Tensor, torch.Tensor]:
    """Per prediction: its highest-IoU ground-truth box *of its own class*.

    Returns ``(best_iou, best_gt)`` with ``best_iou = -1`` and ``best_gt = -1``
    for a prediction whose image holds no ground truth of its class. This is
    the one threshold-independent quantity every metric in this module is built
    on: :func:`_precompute_class_matching` computes it per class and
    :func:`_micro_stats` computes it with a class mask, and they agree, because
    restricting the argmax to one class is the same as masking the others out.
    Computing it once here is what lets an arbitrary subset be re-scored later
    without re-running the eval.
    """
    num_pred = int(prediction['labels'].numel())
    if num_pred == 0:
        return torch.empty((0,)), torch.empty((0,), dtype=torch.long)
    if int(target['labels'].numel()) == 0:
        return (torch.full((num_pred,), -1.0), torch.full((num_pred,), -1, dtype=torch.long))

    ious = box_iou(prediction['boxes'], target['boxes'])
    label_match = prediction['labels'][:, None] == target['labels'][None, :]
    masked = torch.where(label_match, ious, ious.new_full((), -1.0))
    best_iou, best_gt = torch.max(masked, dim=1)
    # A prediction with no same-class ground truth has best_iou == -1; its
    # best_gt index is then meaningless, so blank it rather than let a consumer
    # join on it.
    has_gt = best_iou >= 0
    return best_iou, torch.where(has_gt, best_gt, torch.full_like(best_gt, -1))


def _best_other_class_gt(prediction, target) -> tuple[torch.Tensor, torch.Tensor]:
    """Per prediction: its highest-IoU ground-truth box of *another* class.

    The counterpart of :func:`_best_same_class_gt`, with the same ``-1`` blanks.
    Never used for a verdict -- matching is same-class only -- but it is the one
    fact that separates a classification error (a box on a real object, called
    the wrong thing) from a background false positive.
    """
    num_pred = int(prediction['labels'].numel())
    if num_pred == 0:
        return torch.empty((0,)), torch.empty((0,), dtype=torch.long)
    if int(target['labels'].numel()) == 0:
        return (torch.full((num_pred,), -1.0), torch.full((num_pred,), -1, dtype=torch.long))

    ious = box_iou(prediction['boxes'], target['boxes'])
    other = prediction['labels'][:, None] != target['labels'][None, :]
    masked = torch.where(other, ious, ious.new_full((), -1.0))
    best_iou, best_gt = torch.max(masked, dim=1)
    has_gt = best_iou >= 0
    return best_iou, torch.where(has_gt, best_gt, torch.full_like(best_gt, -1))


def _prediction_block(predictions, targets, gt_offsets, *, geometry_cut=None) -> dict:
    """Columnar per-prediction rows: image, class, score, iou, matched gt row.

    ``geometry_cut`` adds a sparse ``geom`` sub-block carrying each prediction's
    normalized box — but only for rows scoring at or above the cut. Sparse
    because it has to be: the rows here run down to the AP score floor (0.001),
    and four more full-length float columns roughly triple a table that is
    already tens of megabytes. What geometry is *for* is attributing a
    prediction to the person it landed on, which is a question asked at the
    operating point, so the operating point is what gets carried.
    """
    images: list[int] = []
    classes: list[int] = []
    scores: list[float] = []
    ious: list[float] = []
    gts: list[int] = []
    other_ious: list[float] = []
    other_gts: list[int] = []
    geom_index: list[int] = []
    geom_boxes: list[list[float]] = [[], [], [], []]

    for image_index, (prediction, target) in enumerate(zip(predictions, targets)):
        count = int(prediction['labels'].numel())
        if count == 0:
            continue
        base = len(images)
        best_iou, best_gt = _best_same_class_gt(prediction, target)
        offset = gt_offsets[image_index]
        row_scores = [round(float(value), 6) for value in prediction['scores'].tolist()]
        images.extend([image_index] * count)
        classes.extend(int(value) for value in prediction['labels'].tolist())
        scores.extend(row_scores)
        # Six decimals, not fewer: an IoU is compared against the thresholds, so
        # a coarser rounding lets a 0.4999996 overlap cross 0.5 and flip one
        # prediction's verdict. The consumer cross-checks itself against the
        # eval's stored mAP, and rounding noise is what would show up there.
        ious.extend(round(float(value), 6) for value in best_iou.tolist())
        gts.extend(
            (offset + int(value)) if int(value) >= 0 else -1
            for value in best_gt.tolist()
        )
        other_iou, other_gt = _best_other_class_gt(prediction, target)
        other_ious.extend(round(float(value), 6) for value in other_iou.tolist())
        other_gts.extend(
            (offset + int(value)) if int(value) >= 0 else -1
            for value in other_gt.tolist()
        )

        if geometry_cut is None:
            continue
        height, width = [int(value) for value in target['orig_size'].tolist()[:2]]
        if width <= 0 or height <= 0:
            # No frame size to normalize against, so this image's predictions
            # simply have no geometry. They stay in the rows above and out of
            # the sparse block, which is what "index" being sparse is for --
            # a fabricated ratio would place a box on a person by accident.
            continue
        for row, box in enumerate(prediction['boxes'].tolist()):
            if row_scores[row] < geometry_cut:
                continue
            geom_index.append(base + row)
            for column, value in enumerate(
                    (box[0] / width, box[1] / height, box[2] / width, box[3] / height)):
                geom_boxes[column].append(round(float(value), 6))

    block = {"image": images, "class": classes, "score": scores, "iou": ious, "gt": gts,
             "iou_other": other_ious, "gt_other": other_gts}
    if geometry_cut is not None:
        block["geom"] = {
            "cut": float(geometry_cut), "index": geom_index,
            "x0": geom_boxes[0], "y0": geom_boxes[1],
            "x1": geom_boxes[2], "y1": geom_boxes[3],
        }
    return block


def _views_block(image_views, count: int):
    """``frames.views``: one entry per image, or ``None`` when no image has any.

    An image's entry is its list of ``[x0, y0, x1, y1, sx, sy]`` views (see
    ``input_geometry``) or ``None`` where it was not described. A list of the
    wrong length cannot be attributed to images at all, so it is dropped whole.
    """
    if image_views is None or len(image_views) != count:
        return None
    if all(views is None for views in image_views):
        return None
    block = []
    for views in image_views:
        if views is None:
            block.append(None)
            continue
        block.append([[round(float(value), 6) for value in view[:6]]
                      for view in views if view is not None and len(view) >= 6])
    return block


def match_table(
    predictions: Sequence[torch.Tensor],
    targets: Sequence[Dict[str, Any]],
    iou_thresholds: Optional[Iterable[float]] = None,
    score_threshold: float = 0.001,
    map_score_threshold: Optional[float] = None,
    num_classes: Optional[int] = None,
    prediction_classes: Optional[Dict[int, str]] = None,
    target_classes: Optional[Dict[int, str]] = None,
    eval_classes: Optional[Dict[int, str]] = None,
    operating_nms_threshold: Optional[float] = None,
    image_names: Optional[Sequence[Optional[str]]] = None,
    image_views: Optional[Sequence[Optional[list]]] = None,
) -> Dict[str, Any]:
    """Dump every prediction's and ground-truth box's match outcome.

    ``evaluate_detection`` answers "how good is this model on this dataset";
    this answers "which box did what", once, so that *any* later slice of the
    dataset — frames tagged rainy, boxes tagged occluded, an arbitrary
    intersection of both — can be scored without a second inference pass. The
    arguments mirror ``evaluate_detection``'s so a caller hands both the same
    thing and cannot accidentally describe a different evaluation.

    What makes one dump enough for every subset: matching is **per image** and
    threshold-independent up to the stored ``iou``. A prediction's verdict at
    IoU *t* is "its best same-class ground-truth box overlaps at >= t, and no
    higher-scoring prediction already claimed that box" — and both halves only
    ever involve boxes inside the same image. Dropping images from the set
    therefore cannot change any surviving prediction's verdict, and raising the
    confidence cut cannot either, because matching runs in descending score
    order. So a consumer re-sorting these rows by score and walking them
    reproduces ``_class_stats_at_iou`` and ``_micro_stats`` exactly, for the
    whole set or for any part of it.

    Rows are emitted in image order, with each image's predictions in their
    original order, which is the order ``_precompute_class_matching``
    concatenates them in before its stable sort — so a consumer's stable sort
    lands on the same tie order too.

    Shape (outcomes, plus geometry only where something needs it)::

        {"version": 3,
         "iou_thresholds": [0.5, ...],
         "score_threshold": 0.25,          # the headline operating point
         "score_floor": 0.001,             # lowest score present in the rows
         "operating_nms_threshold": null,
         "classes": {"0": "person", ...},
         "images": ["img01.jpg", ...],
         "frames": {"w": [...], "h": [...],
                    "views": [[[x0, y0, x1, y1, sx, sy], ...] | null, ...] | null},
         "gt":   {"image": [...], "class": [...], "row": [...],
                  "w": [...], "h": [...],
                  "x0": [...], "y0": [...], "x1": [...], "y1": [...]},
         "pred": {"image": [...], "class": [...], "score": [...],
                  "iou": [...], "gt": [...],
                  "iou_other": [...], "gt_other": [...],
                  "geom": {"cut": 0.25, "index": [...],
                           "x0": [...], "y0": [...],
                           "x1": [...], "y1": [...]}},
         "pred_operating": {...} | null}

    ``pred.gt`` indexes the ``gt`` arrays (or -1 for a prediction with no
    same-class ground truth in its image), so the two tables join directly.
    ``gt.row`` is the box's line in its label file, which is what the annotation
    tag sidecar keys per-box answers on. ``gt.w``/``gt.h`` are the box's width
    and height as fractions of its own frame, carried here so "how does this
    model do on small objects" needs neither the label files nor the images.
    ``frames`` is each image's own width and height in pixels (``-1`` where the
    record never stored one), so a reader can turn those fractions back into
    pixels. Optional: a table written before it simply lacks the key.

    ``pred`` holds the AP set: raw, NMS-free, collected down to the AP score
    floor. ``pred_operating`` is only present when the run used an operating
    NMS threshold, in which case the operating-point metrics (precision,
    recall, F1, prediction counts) are computed from that suppressed set
    instead — the same split ``evaluate_detection`` makes internally. When it
    is absent the two sets are identical and the one table serves both.

    ``geom`` (version 3) carries prediction boxes as fractions of their frame,
    on whichever block is the operating set, for rows scoring at or above
    ``cut`` — ``index`` gives each one's position in that block's own arrays.
    It exists so a reader can ask which *person* a prediction landed on, which
    needs a box and cannot be answered from a match outcome. Sparse, and only
    at the operating point, because the full set down to the score floor would
    triple the file for rows no such question is ever asked of; a consumer
    can therefore raise the confidence cut on a per-person view but not lower
    it below ``cut``, the same shape of limit ``score_floor`` already sets.
    """
    thresholds = [float(value) for value in (iou_thresholds or DEFAULT_IOU_THRESHOLDS)]
    if not thresholds:
        raise ValueError('iou_thresholds must contain at least one threshold')

    operating_threshold = float(score_threshold)
    ap_score_threshold = operating_threshold if map_score_threshold is None else float(map_score_threshold)

    prepared_targets = [_prepare_target(target) for target in targets]
    prepared_predictions = [
        _prepare_prediction(prediction, target, ap_score_threshold)
        for prediction, target in zip(predictions, prepared_targets)
    ]

    effective_eval_classes = eval_classes
    if eval_classes is not None and prediction_classes is not None:
        prediction_names = {str(name) for name in prediction_classes.values()}
        effective_eval_classes = {
            class_id: name
            for class_id, name in eval_classes.items()
            if str(name) in prediction_names
        }

    class_ids = _resolve_class_ids(
        prepared_predictions, prepared_targets, num_classes,
        eval_classes=effective_eval_classes,
    )

    gt_rows_per_image: list[list[int]] = [
        list(range(int(target['labels'].numel()))) for target in prepared_targets
    ]
    if effective_eval_classes is not None:
        eval_name_to_id = {str(name): int(class_id) for class_id, name in effective_eval_classes.items()}
        prediction_id_to_name = _normalize_class_map(prediction_classes)
        target_id_to_name = _normalize_class_map(target_classes)
        prepared_predictions = [
            _remap_prediction(prediction, prediction_id_to_name, eval_name_to_id)
            for prediction in prepared_predictions
        ]
        remapped_targets = []
        gt_rows_per_image = []
        for target in prepared_targets:
            remapped, kept_rows = _remap_target_rows(target, target_id_to_name, eval_name_to_id)
            remapped_targets.append(remapped)
            gt_rows_per_image.append(kept_rows)
        prepared_targets = remapped_targets

    gt_image: list[int] = []
    gt_class: list[int] = []
    gt_row: list[int] = []
    gt_width: list[float] = []
    gt_height: list[float] = []
    gt_corners: list[list[float]] = [[], [], [], []]
    gt_offsets: list[int] = []
    frame_width: list[int] = []
    frame_height: list[int] = []
    for image_index, target in enumerate(prepared_targets):
        gt_offsets.append(len(gt_image))
        labels = [int(value) for value in target['labels'].tolist()]
        gt_image.extend([image_index] * len(labels))
        gt_class.extend(labels)
        gt_row.extend(gt_rows_per_image[image_index])
        # Extent as a fraction of the frame. Taken from the same target the
        # labels above came from, so these line up with gt_row for free:
        # _remap_target_rows returns the surviving boxes and their source rows
        # in step, and a box that was dropped by the eval-class remap is absent
        # from both. Rounded like the prediction block's floats -- six decimals
        # is finer than any box is measured to, and keeps the file small.
        height, width = [int(value) for value in target['orig_size'].tolist()[:2]]
        frame_width.append(width if width > 0 and height > 0 else -1)
        frame_height.append(height if width > 0 and height > 0 else -1)
        for box in target['boxes'].tolist():
            if width > 0 and height > 0:
                gt_width.append(round((box[2] - box[0]) / width, 6))
                gt_height.append(round((box[3] - box[1]) / height, 6))
                for column, value in enumerate(
                        (box[0] / width, box[1] / height, box[2] / width, box[3] / height)):
                    gt_corners[column].append(round(float(value), 6))
            else:
                # No frame size to divide by (a backfilled record that never
                # recorded one). A fabricated ratio would look like data, so
                # say "unknown" and let the reader disable the tag instead.
                gt_width.append(-1.0)
                gt_height.append(-1.0)
                for column in gt_corners:
                    column.append(-1.0)

    # Geometry rides on whichever block *is* the operating set, because that is
    # the one whose rows a per-person question is asked of. With no operating
    # NMS the two sets are the same object and ``pred`` carries it.
    pred_block = _prediction_block(
        prepared_predictions, prepared_targets, gt_offsets,
        geometry_cut=None if operating_nms_threshold is not None else operating_threshold,
    )

    operating_block = None
    if operating_nms_threshold is not None:
        operating_predictions = [
            _apply_operating_nms(prediction, operating_nms_threshold)
            for prediction in prepared_predictions
        ]
        operating_block = _prediction_block(
            operating_predictions, prepared_targets, gt_offsets,
            geometry_cut=operating_threshold,
        )

    if image_names is None:
        image_names = [None] * len(prepared_targets)
    names = [
        Path(str(name)).name if name else f"#{index}"
        for index, name in enumerate(image_names)
    ]

    return {
        "version": MATCH_TABLE_VERSION,
        "iou_thresholds": thresholds,
        "score_threshold": operating_threshold,
        "score_floor": ap_score_threshold,
        "operating_nms_threshold": operating_nms_threshold,
        "classes": {
            str(class_id): _class_name(effective_eval_classes, class_id)
            for class_id in class_ids
        },
        "images": names,
        "frames": {"w": frame_width, "h": frame_height,
                   "views": _views_block(image_views, len(prepared_targets))},
        "gt": {"image": gt_image, "class": gt_class, "row": gt_row,
               "w": gt_width, "h": gt_height,
               "x0": gt_corners[0], "y0": gt_corners[1],
               "x1": gt_corners[2], "y1": gt_corners[3]},
        "pred": pred_block,
        "pred_operating": operating_block,
    }
