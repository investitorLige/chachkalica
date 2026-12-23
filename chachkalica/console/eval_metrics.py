"""The metric set the console shows for dataset and video evals, beyond mAP.

One vocabulary for both kinds, so the dataset and video matrices (and the
tables on a model's / dataset's / test set's page) offer the same picker:

- ``map50``, ``map50_95``; ``precision`` / ``recall`` / ``f1`` at the best-F1
  confidence (``f1_conf``);
- points of the precision-recall curve that decide whether a model can ship:
  ``p_at_r90`` / ``p_at_r95`` (best precision while recall stays at or above
  the target) and ``r_at_p90`` / ``r_at_p95``, each with the confidence it
  needs (``*_conf``); ``r_at_p100``, the best recall with zero false
  positives; ``max_recall``, the most the model finds, with the highest
  confidence that still reaches it;
- ``worst_ap50`` (the weakest class) and ``fppi`` (false positives per image at
  the operating confidence).

A dataset eval's curve is rebuilt from its stored confidence histogram
(``confusion_matrix_data``), so no eval is re-run. A video eval's frame
metrics come from its match table against the first labelling annotator
(:mod:`videos.services.video_matches`, the table Tag analytics scores), and
its alert metrics from :func:`videos.services.video_analytics.search_rules`:
the best ``k of n`` rule with **zero** false alarms (``silent_*``), the best
catch rate at no more than 1 false alarm an hour (``catch_1fah``), with at most
5% / 10% of the raised alerts false (``catch_fa5`` / ``catch_fa10``) and with
any number (``best_catch``).

Endpoints:

- ``related-metrics/<by>/<pk>`` — rows for a model's / dataset's / test set's
  page (video rows without their metrics, which come per run from:)
- ``video-evals/<pk>/metrics`` — one video eval's metric set, cached.
- ``video-evals/<pk>/at-iou?iou=`` — the same with its frame metrics matched
  at another IoU (scored once per IoU by the metrics worker); the video
  matrix's IoU slider.
- ``video-evals/<pk>/at-rule?k=&n=`` — its alerts under that one k-of-n rule
  at each swept confidence (``?max_n=``: the best rule with n up to that, at
  each); the matrix's rule picker.
- ``video-evals/<pk>/at-fa-rate?per_hour=`` — the k of n and confidence that
  catch the most incidents at no more than that many false alarms an hour; the
  matrix's false-alarm budget. Both take ``?count=tracks`` to count k of n
  per tracked object (DeepStream runs only); the matrix's count toggle.
- ``video-evals/<pk>/parts`` — one video eval split by the Videos-tab folder
  its clips are in, every folder read at the whole set's own rule / confidence;
  ``?split=1`` on ``at-rule`` and ``at-fa-rate`` adds the same per folder.
- ``dataset-evals/<pk>/buckets?dim=&part=`` — one dataset eval re-scored on
  each fixed bucket of a slice (box size, image resolution, boxes per image,
  brightness, colour mode); the matrix's Slice / Bucket pickers.
- ``dataset-evals/<pk>/at-iou?iou=`` — one dataset eval's whole test set
  scored at another match IoU; the matrix's IoU slider (``?iou=`` also works
  on ``parts`` and ``buckets``).
- ``dataset-evals/<pk>/bucket-images?dim=&bucket=`` — the images in one of
  those buckets, by the dataset they came from; the matrix's image list and
  the label previewer's ``cut`` filter.
- ``dataset-evals/<pk>/frame?name=`` — what the eval's model did on one
  image (found / missed boxes, right / false predictions); the previewer's overlay.
"""

import json
import logging
import os
from pathlib import Path

import numpy as np
from django.core.cache import cache
from django.http import JsonResponse
from django.urls import path
from django.utils import timezone
from django.views.decorators.http import require_GET

from console.api import _model_admin, api_view

logger = logging.getLogger(__name__)
from console.serialize import jsonable

TARGETS = (0.90, 0.95)


def _num(v):
    try:
        return float(v) if v is not None and not isinstance(v, bool) else None
    except (TypeError, ValueError):
        return None


def _r(v, digits=4):
    return round(float(v), digits) if v is not None else None


# ── precision-recall curve points ───────────────────────────────────────────


def curve_points(conf, precision, recall) -> dict:
    """The decision points of one PR curve given as parallel arrays (any order)."""
    conf, precision, recall = (np.asarray(a, dtype=float) for a in (conf, precision, recall))
    out = {"max_recall": None, "max_recall_conf": None, "r_at_p100": None, "r_at_p100_conf": None}
    if recall.size:
        # Highest recall; among ties the highest confidence that still reaches it.
        top = np.flatnonzero(recall >= recall.max() - 1e-12)
        i = int(top[np.argmax(conf[top])])
        out["max_recall"], out["max_recall_conf"] = _r(recall[i]), _r(conf[i], 3)
        # Zero false positives: best recall while precision stays exactly 1.
        ok = precision >= 1 - 1e-12
        if ok.any():
            i = int(np.flatnonzero(ok)[np.argmax(recall[ok])])
            out["r_at_p100"], out["r_at_p100_conf"] = _r(recall[i]), _r(conf[i], 3)
    for t in TARGETS:
        tag = int(round(t * 100))
        ok = recall >= t - 1e-12
        i = int(np.flatnonzero(ok)[np.argmax(precision[ok])]) if ok.any() else None
        out[f"p_at_r{tag}"] = _r(precision[i]) if i is not None else None
        out[f"p_at_r{tag}_conf"] = _r(conf[i], 3) if i is not None else None
        ok = precision >= t - 1e-12
        i = int(np.flatnonzero(ok)[np.argmax(recall[ok])]) if ok.any() else None
        out[f"r_at_p{tag}"] = _r(recall[i]) if i is not None else None
        out[f"r_at_p{tag}_conf"] = _r(conf[i], 3) if i is not None else None
    return out


def _histogram(data):
    """``(tp, fp, truths, floor)`` per 0.01 bucket of a dataset eval's stored
    confusion histogram (a wrong class counts as a false positive too), or
    None when it holds none."""
    if not isinstance(data, dict):
        return None
    labels, matched = data.get("labels"), data.get("matched")
    fps, misses = data.get("false_positives"), data.get("misses")
    if not all(isinstance(x, list) for x in (labels, matched, fps, misses)):
        return None
    tp, fp = [0] * 101, [0] * 101
    try:
        truths = sum(int(n) for n in misses)
        for t, p, b, n in matched:
            b = max(0, min(100, int(b)))
            truths += int(n)
            if int(t) == int(p):
                tp[b] += int(n)
            else:
                fp[b] += int(n)
        for _p, b, n in fps:
            fp[max(0, min(100, int(b)))] += int(n)
    except (TypeError, ValueError):
        return None
    floor = max(0, min(100, int(round((_num(data.get("floor")) or 0.0) * 100))))
    return tp, fp, truths, floor


def pr_curve(data) -> list[dict]:
    """``[{conf, precision, recall}]`` at every confidence bucket a dataset
    eval's stored histogram holds, highest confidence first.

    Same rebuild as the eval page's confusion slider (``EvalPanel.atThreshold``
    / friendy ``_matrix_from_confusion_data``): a match at or above the cut is
    on matrix[truth][pred], below it the truth is a miss; a false positive below
    it vanishes. TP is the diagonal, a wrong class counts as both a miss and a
    false positive."""
    h = _histogram(data)
    if h is None or not h[2]:
        return []
    tp, fp, truths, lowest = h
    out, cum_tp, cum_fp = [], 0, 0
    for b in range(100, lowest - 1, -1):
        cum_tp += tp[b]
        cum_fp += fp[b]
        claimed = cum_tp + cum_fp
        if claimed:
            out.append({"conf": b / 100, "precision": cum_tp / claimed, "recall": cum_tp / truths})
    return out



# ── confidence sweep: the counts behind every at-a-confidence metric ───────


def _rev_cumsum(counts, floor: int) -> list[int]:
    """``out[i]`` = how many fall in bucket ``floor + i`` or above."""
    return [int(x) for x in np.cumsum(np.asarray(counts)[::-1])[::-1][floor:]]


def sweep_counts(tp, fp, gt: int, images: int, floor: int, fa=None) -> dict:
    """Cumulative true / false positives per 0.01 confidence bucket, from
    ``floor`` (the lowest stored confidence, in hundredths) up to 1.00:
    ``tp[i]`` / ``fp[i]`` are counted at a cut of ``(floor + i) / 100``.
    Precision, recall, F1 and false positives per image at any cut the stored
    predictions reach follow from these, so the matrix's confidence slider
    re-reads every cell without a request. ``fa`` (optional, same shape) is the
    images with any detection at the cut."""
    floor = max(0, min(100, int(floor)))
    out = {"floor": floor, "gt": int(gt), "images": int(images),
           "tp": _rev_cumsum(tp, floor), "fp": _rev_cumsum(fp, floor)}
    if fa is not None:
        out["fa"] = _rev_cumsum(fa, floor)
    return out


def _bucket(scores) -> np.ndarray:
    """Each score's 0.01 confidence bucket, rounded like the eval's own histogram
    (friendy ``metrics._score_bucket``): at a cut of ``b / 100`` it is kept iff
    its bucket ≥ b."""
    return np.clip(np.rint(np.asarray(scores, dtype=float) * 100), 0, 100).astype(int)


# ── dataset evals ───────────────────────────────────────────────────────────


def dataset_metrics(m) -> dict:
    """The full metric set of one dataset eval's ``metrics`` JSON."""
    m = m if isinstance(m, dict) else {}
    out = {k: _num(m.get(k)) for k in ("map50", "map50_95", "precision", "recall", "f1")}
    out["f1_conf"] = _num(m.get("f1_confidence"))
    out["images"] = _num(m.get("num_images"))
    out["targets"] = _num(m.get("num_targets"))
    curve = pr_curve(m.get("confusion_matrix_data"))
    out.update(curve_points([p["conf"] for p in curve], [p["precision"] for p in curve],
                            [p["recall"] for p in curve]))
    per_class = m.get("per_class") if isinstance(m.get("per_class"), dict) else {}
    aps = [_num(c.get("ap50")) for c in per_class.values()
           if isinstance(c, dict) and (_num(c.get("ground_truth_count")) or 0) > 0]
    aps = [a for a in aps if a is not None]
    out["worst_ap50"] = min(aps) if aps else None
    cm = m.get("confusion_matrix") if isinstance(m.get("confusion_matrix"), dict) else {}
    try:
        bg = int(cm.get("background_index", len(cm.get("labels") or [])))
        fp = sum(int(v) for v in cm["matrix"][bg])
        out["fppi"] = _r(fp / out["images"]) if out["images"] else None
    except (KeyError, IndexError, TypeError, ValueError):
        out["fppi"] = None
    h = _histogram(m.get("confusion_matrix_data"))
    if h is not None and h[2] and out["images"]:
        out["sweep"] = sweep_counts(h[0], h[1], h[2], int(out["images"]), h[3])
    return out


# ── video evals ─────────────────────────────────────────────────────────────


def _frame_metrics(run, username) -> dict:
    """mAP / PR-curve metrics over every scored frame, from the run's match
    table against ``username``'s tracked boxes (built or refreshed if stale)."""
    from training.services import tag_analytics as ta  # noqa: PLC0415
    from videos.services import video_matches  # noqa: PLC0415

    table = ta.load_table(video_matches.ensure(run, username))
    if run.model_source == run.VLM:
        return frame_classification_metrics(table, run.score_threshold)
    out = table_metrics(table, np.ones(table.num_images, dtype=bool))
    out["frames"] = out.pop("images")
    return out


def _average_precision(scores, truth) -> float | None:
    """AP of one ranking (all-point interpolation) over its reachable cuts
    (score > 0); None with no positives."""
    pos = int(truth.sum())
    if not pos:
        return None
    order = np.argsort(-scores, kind="stable")
    t, s = truth[order].astype(float), scores[order]
    ctp = np.cumsum(t)
    precision = ctp / np.arange(1, t.size + 1)
    # A score of 0 is "never claimed": no threshold reaches it, so it adds no point.
    last = np.r_[s[1:] != s[:-1], True] & (s > 0)
    p, r = precision[last], ctp[last] / pos
    # Precision envelope, then the area under the step curve.
    p = np.maximum.accumulate(p[::-1])[::-1]
    return float(np.sum(np.diff(np.r_[0.0, r]) * p))


def frame_classification_metrics(table, op_conf: float, read_at: float | None = None) -> dict:
    """A VLM video eval scored per frame, not per box.

    A VLM does not locate: its "boxes" cover the whole frame, so the IoU match
    the detector metrics need never succeeds. Here every (frame, class) pair is
    one decision, the same way the alert rule reads frames: the truth is
    whether the annotator tracked a box of that class on the frame, the score
    is the class's full-frame confidence (P(yes) on a scored run, 1.0 for a
    named class on a free-text one, 0 when it was not claimed or fell below
    the run's floor). ``map50`` is the mean per-class AP of that ranking,
    P/R/F1 are read at the best-F1 confidence (at ``read_at`` when given), and
    ``fppi`` is false alarms (frame, class) per frame at ``op_conf``."""
    n, ids = table.num_images, sorted(table.classes)
    col = {c: j for j, c in enumerate(ids)}
    truth = np.zeros((n, len(ids)), dtype=bool)
    # A labelled class the model does not predict is not scored (the table's
    # own contract), so ids outside its class space are dropped.
    gi, gc = np.asarray(table.gt_image, dtype=int), np.asarray(table.gt_class, dtype=int)
    keep = np.isin(gc, ids)
    truth[gi[keep], [col[int(c)] for c in gc[keep]]] = True
    score = np.zeros((n, len(ids)))
    pi, pc = np.asarray(table.pred_image, dtype=int), np.asarray(table.pred_class, dtype=int)
    keep = np.isin(pc, ids)
    np.maximum.at(score, (pi[keep], np.asarray([col[int(c)] for c in pc[keep]], dtype=int)),
                  np.asarray(table.pred_score, dtype=float)[keep])
    out = {"frames": n, "targets": int(truth.sum()), "map50_95": None, "per_frame": True}
    aps = [_average_precision(score[:, j], truth[:, j]) for j in range(len(ids))]
    aps = [a for a in aps if a is not None]
    out["map50"] = _r(float(np.mean(aps))) if aps else None
    out["worst_ap50"] = _r(min(aps)) if aps else None
    s, t = score.ravel(), truth.ravel()
    pos = int(t.sum())
    out["fppi"] = _r(int(np.count_nonzero((s >= op_conf) & ~t)) / max(n, 1))
    if not pos:
        out.update(precision=None, recall=None, f1=None, f1_conf=None,
                   **{k: None for k in curve_points([], [], [])})
        return out
    order = np.argsort(-s, kind="stable")
    s, t = s[order], t[order].astype(float)
    ctp, cfp = np.cumsum(t), np.cumsum(1.0 - t)
    precision, recall = ctp / np.maximum(ctp + cfp, 1e-12), ctp / pos
    last = np.r_[s[1:] != s[:-1], True]
    # A score of 0 is "never claimed": no threshold reaches it.
    last &= s > 0
    sc, p, r = s[last], precision[last], recall[last]
    out.update(curve_points(sc, p, r))
    if sc.size:
        # P/R/F1 at the best-F1 confidence, as the detector rows read them.
        f1 = np.where(p + r > 0, 2 * p * r / np.maximum(p + r, 1e-12), 0.0)
        i = int(np.argmax(f1))
        if read_at is not None:
            above = np.flatnonzero(sc >= read_at - 1e-9)
            i = int(above[-1]) if above.size else None
        if i is None:
            out.update(precision=None, recall=0.0, f1=None, f1_conf=_r(read_at, 3))
        else:
            out.update(precision=_r(p[i]), recall=_r(r[i]), f1=_r(f1[i]),
                       f1_conf=_r(sc[i] if read_at is None else read_at, 3))
    else:
        out.update(precision=None, recall=0.0, f1=None, f1_conf=None)
    return out


def _neg_confs(own: dict, op_conf: float) -> dict:
    """``{point: confidence}`` of every curve point in ``own``, the whole set's
    metrics: where a negatives-only part of it reads its false alarms. Numbers
    only: a video eval's ``alert_by_conf`` is a list, not a confidence."""
    out = {k[:-5]: v for k, v in own.items() if k.endswith("_conf") and _num(v) is not None}
    return {**out, "f1": op_conf, "op": op_conf}


def table_metrics(table, mask, op_conf: float | None = None, neg_confs: dict | None = None) -> dict:
    """The matrix's metric vocabulary over the images ``mask`` keeps of one
    match table: mAP from :func:`tag_analytics.image_slice_metrics`, the PR
    curve points from the micro curve of the served predictions on those
    images, and precision/recall/F1 at ``op_conf`` (the best-F1 confidence
    when None).

    Images with no ground truth at all have no curve; instead ``neg`` holds
    ``{point: {conf, fppi, fa_images}}`` -- how often the model fires on them
    at each confidence in ``neg_confs`` (``{point: conf}``)."""
    from training.services import tag_analytics as ta  # noqa: PLC0415

    full = ta.image_slice_metrics(table, mask)
    if not full["gt"]:
        # Negatives only: no box to find, so every curve metric is undefined
        # (not 0) and what is left to say is how often it fires anyway.
        keep = np.asarray(mask)[np.asarray(table.op_image)]
        fp = int(np.count_nonzero(np.asarray(table.op_score, dtype=float)[keep] >= table.score_threshold))
        hit = np.zeros(table.num_images, dtype=bool)
        op_image = np.asarray(table.op_image)[keep]
        hit[op_image[np.asarray(table.op_score, dtype=float)[keep] >= table.score_threshold]] = True
        n = max(full["images"], 1)
        scores = np.asarray(table.op_score, dtype=float)[keep]
        # Each image's highest served score: it raises a false alarm at any cut at or below it.
        top = np.full(table.num_images, -1.0)
        np.maximum.at(top, op_image, scores)
        top = top[np.asarray(mask)]

        def at(conf):
            return {"conf": _r(conf, 3), "fppi": _r(int(np.count_nonzero(scores >= conf)) / n),
                    "fa_images": _r(int(np.count_nonzero(top >= conf)) / n)}
        floor = int(_bucket([table.score_floor])[0])
        seen = top >= 0
        return {"images": full["images"], "targets": 0, "negative": True,
                "fppi": _r(fp / n), "false_alarm_images": _r(int(hit.sum()) / n),
                "neg": {k: at(c) for k, c in (neg_confs or {}).items() if c is not None},
                "sweep": sweep_counts(np.zeros(101, int), np.bincount(_bucket(scores), minlength=101),
                                      0, full["images"], floor,
                                      fa=np.bincount(_bucket(top[seen]), minlength=101))}
    out = {"map50": _r(full["map50"]), "map50_95": _r(full["map50_95"]),
           "images": full["images"], "targets": full["gt"]}
    per = [c["ap50"] for c in full["per_class"] if c["gt"] > 0]
    out["worst_ap50"] = _r(min(per)) if per else None
    # Micro curve: one verdict per served prediction, highest score first.
    keep = np.asarray(mask)[np.asarray(table.op_image)]
    scores = np.asarray(table.op_score, dtype=float)[keep]
    order = np.argsort(-scores, kind="stable")
    tp = ta._true_positives(np.asarray(table.op_iou)[keep][order], np.asarray(table.op_gt)[keep][order],
                            table.primary_iou)
    scores = scores[order]
    gt = max(int(full["gt"]), 1)
    ctp, cfp = np.cumsum(tp), np.cumsum(1.0 - tp)
    precision = ctp / np.maximum(ctp + cfp, 1e-12)
    recall = ctp / gt
    # Only the last prediction at each score is a reachable cut.
    last = np.r_[scores[1:] != scores[:-1], True] if scores.size else np.zeros(0, bool)
    s, p, r = scores[last], precision[last], recall[last]
    out.update(curve_points(s, p, r))
    if s.size:
        f1 = np.where(p + r > 0, 2 * p * r / np.maximum(p + r, 1e-12), 0.0)
        if op_conf is None:
            i = int(np.argmax(f1))
            out.update(precision=_r(p[i]), recall=_r(r[i]), f1=_r(f1[i]), f1_conf=_r(s[i], 3))
        else:
            # Read at a fixed confidence: the last reachable cut at or above it.
            above = np.flatnonzero(s >= op_conf - 1e-9)
            if above.size:
                i = int(above[-1])
                out.update(precision=_r(p[i]), recall=_r(r[i]), f1=_r(f1[i]))
            else:
                out.update(precision=None, recall=0.0, f1=None)
            out["f1_conf"] = _r(op_conf, 3)
        op = int(np.count_nonzero(scores >= table.score_threshold))
        out["fppi"] = _r(cfp[op - 1] / max(full["images"], 1)) if op else 0.0
    else:
        out.update(precision=None, recall=None, f1=None, f1_conf=None, fppi=None)
    b = _bucket(scores)
    out["sweep"] = sweep_counts(np.bincount(b, weights=tp, minlength=101),
                                np.bincount(b, weights=1.0 - tp, minlength=101),
                                int(full["gt"]), full["images"], int(_bucket([table.score_floor])[0]))
    return out


# ── another match IoU ───────────────────────────────────────────────────────


def _own_metrics(eval_obj, table, iou) -> dict:
    """The eval's own row, which its parts and buckets are read next to: its
    stored metrics at its own IoU, else its whole match table re-scored at
    ``iou`` (so P/R/F1 sit at the best-F1 confidence *at that IoU*)."""
    if iou is None:
        return dataset_metrics(eval_obj.metrics)
    return table_metrics(table, np.ones(table.num_images, dtype=bool))


def whole_at_iou(eval_obj, iou: float) -> dict:
    """``{"metrics": ...}`` -- one eval's whole test set scored at match IoU
    ``iou``: the matrix's IoU slider. Nothing is re-run: every stored
    prediction keeps its best same-class IoU, so this is the same greedy match
    at another threshold (:func:`tag_analytics.at_iou`). ``mAP50`` is then
    mAP at ``iou``; mAP50–95 does not move."""
    from training.services import tag_analytics as ta  # noqa: PLC0415

    artifact = ta.match_table_artifact(getattr(eval_obj, "output_dir", ""))
    if artifact is None:
        return {"error": "this eval kept no match table to re-score at another IoU"}
    key = f"console-iou1:{eval_obj.pk}:{iou}:{artifact}:{_mtime(artifact)}"
    hit = cache.get(key)
    if hit is not None:
        return hit
    table = ta.at_iou(ta.load_table(artifact), iou)
    out = jsonable({"metrics": table_metrics(table, np.ones(table.num_images, dtype=bool)),
                    "iou": table.primary_iou})
    cache.set(key, out, 24 * 3600)
    return out


def _iou_param(request) -> float | None:
    """``?iou=`` as a match IoU (clamped like Tag analytics), None for the eval's own."""
    from training.services import tag_analytics as ta  # noqa: PLC0415

    try:
        v = float(request.GET.get("iou", ""))
    except ValueError:
        return None
    if not np.isfinite(v):
        return None
    return round(min(max(v, ta.MIN_MATCH_IOU), ta.MAX_MATCH_IOU), 2)


# ── merged datasets, split by source ────────────────────────────────────────


def _mtime(path) -> int:
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return 0


def merged_split(eval_obj, iou: float | None = None) -> dict:
    """``{"parts": {dataset: metrics}}`` -- one eval of a merged dataset scored
    again on the images of every dataset it was merged from (any step of an
    image's merge chain, so nested merges split too). Nothing is re-run: it is
    the eval's own match table, filtered per part. ``{"error": ...}`` when the
    eval kept no match table or the dataset records no image sources.
    ``iou``: score every match at that IoU instead of the eval's own."""
    from fleet.services import image_sources  # noqa: PLC0415
    from training.services import tag_analytics as ta  # noqa: PLC0415

    name = eval_obj.dataset.name if eval_obj.dataset_id else None
    artifact = ta.match_table_artifact(getattr(eval_obj, "output_dir", ""))
    if not name or artifact is None:
        return {"parts": {}, "error": "this eval kept no match table to split"}
    sources_path = image_sources.path_for(name)
    key = f"console-split3:{eval_obj.pk}:{iou}:{artifact}:{_mtime(artifact)}:{_mtime(sources_path)}"
    hit = cache.get(key)
    if hit is not None:
        return hit
    chains = image_sources.chain_by_image(name)
    if not chains:
        return {"parts": {}, "error": "this dataset records no image sources"}
    table = ta.at_iou(ta.load_table(artifact), iou)
    members: dict[str, list[int]] = {}
    for i, image in enumerate(table.images):
        for step in chains.get(image) or chains.get(Path(image).name) or []:
            if step != name:
                members.setdefault(step, []).append(i)
    # Read every part at the confidences the merged eval's own row uses, so a
    # part sits next to its parent: P/R/F1 at its operating confidence, and a
    # negatives-only part's false alarms at each curve point's confidence.
    own = _own_metrics(eval_obj, table, iou)
    op_conf = own.get("f1_conf") or table.score_threshold
    neg_confs = _neg_confs(own, op_conf)
    parts = {}
    for part, rows in members.items():
        mask = np.zeros(table.num_images, dtype=bool)
        mask[rows] = True
        parts[part] = table_metrics(table, mask, op_conf=op_conf, neg_confs=neg_confs)
    out = jsonable({"parts": parts, "dataset": name, "images": table.num_images})
    cache.set(key, out, 24 * 3600)
    return out


# ── fixed buckets: one eval re-scored on a slice of its boxes or frames ────

#: Cut points are fixed, not per-eval terciles, so a bucket means the same
#: thing on every row of the matrix ("under 16 px" on any test set). Each
#: entry: ``(key, label, low, high)`` for ``low <= value < high``.
SLICE_DIMS = {
    "box_size": {
        "label": "Box size", "scope": "box",
        "unit": "√(width × height) of the box, in pixels",
        "buckets": [("lt16", "< 16 px", 0, 16), ("16_32", "16–32 px", 16, 32),
                    ("32_64", "32–64 px", 32, 64), ("64_128", "64–128 px", 64, 128),
                    ("128_256", "128–256 px", 128, 256), ("ge256", "≥ 256 px", 256, np.inf)],
    },
    "image_res": {
        "label": "Image resolution", "scope": "frame",
        "unit": "the frame's short side, in pixels",
        "buckets": [("lt480", "< 480p", 0, 480), ("480_720", "480–719p", 480, 720),
                    ("720_1080", "720–1079p", 720, 1080), ("1080_1440", "1080–1439p", 1080, 1440),
                    ("ge1440", "≥ 1440p", 1440, np.inf)],
    },
    "crowding": {
        "label": "Boxes per image", "scope": "frame",
        "unit": "labelled boxes on the frame",
        "buckets": [("0", "0 (negatives)", 0, 1), ("1", "1 box", 1, 2), ("2_3", "2–3 boxes", 2, 4),
                    ("4_7", "4–7 boxes", 4, 8), ("ge8", "8+ boxes", 8, np.inf)],
    },
    "brightness": {
        "label": "Brightness", "scope": "frame", "measure": "brightness",
        "unit": "mean luma of the frame, 0–255",
        "buckets": [("dark", "dark (< 50)", 0, 50), ("dim", "dim (50–100)", 50, 100),
                    ("normal", "normal (100–160)", 100, 160), ("bright", "bright (≥ 160)", 160, np.inf)],
    },
    "colour_mode": {
        "label": "Colour mode", "scope": "frame", "measure": "colourfulness",
        "unit": "colourfulness (IR / monochrome under 3)",
        "buckets": [("mono", "monochrome / IR", 0, 3.0), ("colour", "colour", 3.0, np.inf)],
    },
}

#: A prediction overlapping a box by at least this much belongs to that box's
#: size bucket, found or not (a badly placed box is still about that object).
BUCKET_ATTRIBUTION_IOU = 0.1


def _bucket_of(values, valid, buckets) -> np.ndarray:
    """Index into ``buckets`` per value, ``-1`` where unknown or outside every bucket."""
    values = np.asarray(values, dtype=float)
    out = np.full(values.size, -1, dtype=np.int64)
    for i, (_key, _label, low, high) in enumerate(buckets):
        out[np.asarray(valid, dtype=bool) & (values >= low) & (values < high)] = i
    return out


def _box_bucket_table(table, keep_gt, keep_pred, keep_op):
    """``table`` with only some ground-truth boxes and predictions left, every
    image kept. Predictions keep their stored best-box IoU; one whose box went
    loses it (gt ``-1``), so it can only count as a false positive -- which is
    why only predictions attributed to a kept box, or to no box, are kept."""
    from dataclasses import replace  # noqa: PLC0415

    gt_map = np.full(table.num_gt, -1, dtype=np.int64)
    gt_map[keep_gt] = np.arange(int(np.count_nonzero(keep_gt)))

    def remap(gt):
        return np.where(gt >= 0, gt_map[np.clip(gt, 0, None)], -1) if gt.size else gt

    pred = dict(pred_image=table.pred_image[keep_pred], pred_class=table.pred_class[keep_pred],
                pred_score=table.pred_score[keep_pred], pred_iou=table.pred_iou[keep_pred],
                pred_gt=remap(table.pred_gt[keep_pred]))
    if table.operating_is_ap:
        op = dict(op_image=pred["pred_image"], op_class=pred["pred_class"], op_score=pred["pred_score"],
                  op_iou=pred["pred_iou"], op_gt=pred["pred_gt"])
    else:
        op = dict(op_image=table.op_image[keep_op], op_class=table.op_class[keep_op],
                  op_score=table.op_score[keep_op], op_iou=table.op_iou[keep_op],
                  op_gt=remap(table.op_gt[keep_op]))
    return replace(
        table, gt_image=table.gt_image[keep_gt], gt_class=table.gt_class[keep_gt],
        gt_row=table.gt_row[keep_gt], gt_w=table.gt_w[keep_gt], gt_h=table.gt_h[keep_gt],
        gt_box=table.gt_box[keep_gt] if table.gt_box.shape[0] == table.num_gt else np.zeros((0, 4)),
        **pred, **op,
        op_geom_row=np.zeros(0, dtype=np.int64), op_geom_box=np.zeros((0, 4)),
        pred_iou_other=np.zeros(0), pred_gt_other=np.zeros(0, dtype=np.int64),
        op_iou_other=np.zeros(0), op_gt_other=np.zeros(0, dtype=np.int64),
        claims={}, cache={})


def _prediction_buckets(table, gt_bucket, frame_w, frame_h, buckets):
    """``(ap_set, op_set)`` bucket per prediction, ``-1`` = ignored everywhere.

    COCO's area-range rule, in this table's terms: a prediction on a box
    (IoU >= BUCKET_ATTRIBUTION_IOU) goes where that box goes; one on no box goes
    by its own size where the table recorded its box (operating-set rows at or
    above the operating confidence); the rest -- low-confidence strays with no
    box on record -- are ignored, as COCO ignores a stray outside the range."""
    def by_box(iou, gt):
        out = np.full(iou.size, -1, dtype=np.int64)
        on = (gt >= 0) & (iou >= BUCKET_ATTRIBUTION_IOU)
        out[on] = gt_bucket[gt[on]]
        return out, on

    op_b, op_on = by_box(table.op_iou, table.op_gt)
    if table.op_geom_row.size:
        rows = table.op_geom_row
        box = table.op_geom_box
        image = table.op_image[rows]
        fw, fh = frame_w[image], frame_h[image]
        size = np.sqrt(np.clip(box[:, 2] - box[:, 0], 0, None) * fw
                       * np.clip(box[:, 3] - box[:, 1], 0, None) * fh)
        own = _bucket_of(size, (fw > 0) & (fh > 0), buckets)
        free = ~op_on[rows]
        op_b[rows[free]] = own[free]
    if table.operating_is_ap:
        return op_b, op_b
    ap_b, _ = by_box(table.pred_iou, table.pred_gt)
    return ap_b, op_b


def _frame_bucket(table, dim, spec, measures, frame_w, frame_h):
    """``(bucket index per image, error)`` for a frame-scope slice; ``-1`` = in no bucket."""
    from training.services import tag_analytics as ta  # noqa: PLC0415

    if dim == "image_res":
        values = np.minimum(frame_w, frame_h)
        valid = (frame_w > 0) & (frame_h > 0)
    elif dim == "crowding":
        values = np.bincount(table.gt_image.astype(np.int64), minlength=table.num_images)[:table.num_images]
        valid = np.ones(table.num_images, dtype=bool)
    else:
        if measures is None:
            return None, ("this dataset's images have not been measured "
                          "(run 'Measure image statistics' on it)")
        by_name, _collisions = ta._measures_by_basename(measures)
        values = np.zeros(table.num_images)
        valid = np.zeros(table.num_images, dtype=bool)
        for i, image in enumerate(table.images):
            v = (by_name.get(image) or {}).get(spec["measure"])
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                values[i], valid[i] = float(v), True
        if not valid.any():
            return None, (f"no image of this eval has a {spec['measure']} measure "
                          "(re-run 'Measure image statistics')")
    return _bucket_of(values, valid, spec["buckets"]), ""


def _table_buckets(table, dim, own, measures, frame_w, frame_h):
    """``(bucket rows, note, error)``: ``table`` re-scored on each bucket of
    ``dim``, read at the confidences of ``own`` (the whole set's metrics). See
    :func:`bucket_split`."""
    from training.services import tag_analytics as ta  # noqa: PLC0415

    spec = SLICE_DIMS[dim]
    op_conf = own.get("f1_conf") or table.score_threshold
    neg_confs = _neg_confs(own, op_conf)
    buckets = spec["buckets"]
    everything = np.ones(table.num_images, dtype=bool)
    out_rows = []
    note = ""

    if dim == "box_size":
        if not table.has_geometry:
            return [], "", ("this eval's match table records no box sizes "
                            "(run 'Build tag analytics data' on it)")
        w, h, valid, in_px = ta.box_pixels(table, frame_w, frame_h)
        if not in_px:
            return [], "", ("this eval's frames have no recorded pixel size "
                            "(run 'Measure image statistics' on the dataset)")
        gt_bucket = _bucket_of(np.sqrt(w * h), valid, buckets)
        ap_b, op_b = _prediction_buckets(table, gt_bucket, frame_w, frame_h, buckets)
        for i, (bkey, label, _lo, _hi) in enumerate(buckets):
            keep_gt = gt_bucket == i
            sub = _box_bucket_table(table, keep_gt, ap_b == i, op_b == i)
            m = table_metrics(sub, everything, op_conf=op_conf, neg_confs=neg_confs)
            m["boxes"] = int(np.count_nonzero(keep_gt))
            out_rows.append({"key": bkey, "label": label, "metrics": m})
        unsized = int(np.count_nonzero(gt_bucket < 0))
        if unsized:
            note = f"{unsized} box(es) with no known size are in no bucket"
    else:
        image_bucket, err = _frame_bucket(table, dim, spec, measures, frame_w, frame_h)
        if err:
            return [], "", err
        for i, (bkey, label, _lo, _hi) in enumerate(buckets):
            mask = image_bucket == i
            m = (table_metrics(table, mask, op_conf=op_conf, neg_confs=neg_confs) if mask.any()
                 else {"images": 0, "empty": True})
            out_rows.append({"key": bkey, "label": label, "metrics": m})
        unknown = int(np.count_nonzero(image_bucket < 0))
        if unknown:
            note = f"{unknown} image(s) with no known value are in no bucket"
    return out_rows, note, ""


def bucket_split(eval_obj, dim: str, part: str = "", iou: float | None = None) -> dict:
    """``{"buckets": [{key, label, metrics}]}`` -- one eval re-scored on each
    fixed bucket of ``dim`` (see SLICE_DIMS), optionally only over the images
    of ``part`` (a dataset it was merged from). Nothing is re-run: it is the
    eval's own match table, filtered.

    A frame bucket keeps whole images, so it is exact. A box bucket keeps the
    boxes of that size and the predictions about them (see
    :func:`_prediction_buckets`), so mAP and precision there are COCO-style
    area-range numbers rather than the eval's own."""
    from fleet.services import image_sources  # noqa: PLC0415
    from fleet.services import measures as measures_svc  # noqa: PLC0415
    from training.services import tag_analytics as ta  # noqa: PLC0415

    spec = SLICE_DIMS.get(dim)
    if spec is None:
        return {"buckets": [], "error": f"unknown slice {dim!r}"}
    name = eval_obj.dataset.name if eval_obj.dataset_id else None
    artifact = ta.match_table_artifact(getattr(eval_obj, "output_dir", ""))
    if not name or artifact is None:
        return {"buckets": [], "error": "this eval kept no match table to slice"}
    measures_file = measures_svc.measures_path(name)
    key = (f"console-bucket2:{eval_obj.pk}:{dim}:{part}:{iou}:{artifact}:{_mtime(artifact)}:"
           f"{_mtime(measures_file)}:{_mtime(image_sources.path_for(name)) if part else 0}")
    hit = cache.get(key)
    if hit is not None:
        return hit
    table = ta.at_iou(ta.load_table(artifact), iou)
    whole = table
    if part:
        chains = image_sources.chain_by_image(name)
        keep = np.array([part in (chains.get(i) or chains.get(Path(i).name) or []) for i in table.images],
                        dtype=bool)
        if not keep.any():
            return {"buckets": [], "error": f"no image of this eval came from {part}"}
        table = ta.subset_table(table, keep)

    measures = None
    frame_w, frame_h = ta.frame_pixels(table)
    if spec.get("measure") or (dim in ("box_size", "image_res") and np.any(frame_w <= 0)):
        measures = measures_svc.load(name)
        if measures is not None:
            frame_w, frame_h = ta.frame_pixels(table, measures)

    own = _own_metrics(eval_obj, whole, iou)
    out_rows, note, err = _table_buckets(table, dim, own, measures, frame_w, frame_h)
    if err:
        return {"buckets": [], "error": err}
    out = jsonable({"dim": dim, "label": spec["label"], "unit": spec["unit"], "scope": spec["scope"],
                    "part": part, "buckets": out_rows, "note": note, "images": table.num_images})
    cache.set(key, out, 24 * 3600)
    return out


def bucket_images(eval_obj, dim: str = "", bucket: str = "") -> dict:
    """The images of one eval's test set that fall in one bucket of a slice
    (every image when ``dim`` is empty), grouped by the dataset each came from.

    A frame bucket is the images whose value is in it; a box bucket is the
    images holding at least one labelled box of that size. Grouped by the
    image's source chain: ``sources`` is one row per dataset the test set was
    merged from (the last step before it), each with the origins under it when
    that step was itself a merge. ``images`` are basenames, as the previewer
    matches them."""
    from fleet.services import image_sources  # noqa: PLC0415
    from fleet.services import measures as measures_svc  # noqa: PLC0415
    from training.services import tag_analytics as ta  # noqa: PLC0415

    spec = SLICE_DIMS.get(dim) if dim else None
    if dim and spec is None:
        return {"error": f"unknown slice {dim!r}"}
    name = eval_obj.dataset.name if eval_obj.dataset_id else None
    artifact = ta.match_table_artifact(getattr(eval_obj, "output_dir", ""))
    if not name or artifact is None:
        return {"error": "this eval kept no match table to read its images from"}
    measures_file = measures_svc.measures_path(name)
    key = (f"console-bucketimg1:{eval_obj.pk}:{dim}:{bucket}:{artifact}:{_mtime(artifact)}:"
           f"{_mtime(measures_file)}:{_mtime(image_sources.path_for(name))}")
    hit = cache.get(key)
    if hit is not None:
        return hit
    table = ta.load_table(artifact)
    label = "whole test set"
    keep = np.ones(table.num_images, dtype=bool)
    if spec:
        index = next((i for i, b in enumerate(spec["buckets"]) if b[0] == bucket), None)
        if index is None:
            return {"error": f"unknown bucket {bucket!r}"}
        label = f"{spec['label'].lower()} {spec['buckets'][index][1]}"
        measures = None
        frame_w, frame_h = ta.frame_pixels(table)
        if spec.get("measure") or (dim in ("box_size", "image_res") and np.any(frame_w <= 0)):
            measures = measures_svc.load(name)
            if measures is not None:
                frame_w, frame_h = ta.frame_pixels(table, measures)
        if dim == "box_size":
            if not table.has_geometry:
                return {"error": "this eval's match table records no box sizes"}
            w, h, valid, in_px = ta.box_pixels(table, frame_w, frame_h)
            if not in_px:
                return {"error": "this eval's frames have no recorded pixel size"}
            gt_bucket = _bucket_of(np.sqrt(w * h), valid, spec["buckets"])
            hit_images = table.gt_image[gt_bucket == index].astype(np.int64)
            keep = np.zeros(table.num_images, dtype=bool)
            keep[hit_images] = True
        else:
            image_bucket, err = _frame_bucket(table, dim, spec, measures, frame_w, frame_h)
            if err:
                return {"error": err}
            keep = image_bucket == index

    chains = image_sources.chain_by_image(name)
    groups: dict[str, dict] = {}
    for i in np.flatnonzero(keep):
        image = Path(table.images[int(i)]).name
        chain = [step for step in (chains.get(image) or []) if step != name]
        parent = chain[-1] if chain else ""
        g = groups.setdefault(parent, {"dataset": parent, "images": [], "origins": {}})
        g["images"].append(image)
        if len(chain) > 1:
            g["origins"].setdefault(chain[0], []).append(image)
    sources = sorted(groups.values(), key=lambda g: (not g["dataset"], -len(g["images"]), g["dataset"]))
    for g in sources:
        g["origins"] = sorted(({"dataset": o, "images": ims} for o, ims in g["origins"].items()),
                              key=lambda o: (-len(o["images"]), o["dataset"]))
    out = jsonable({
        "dataset": {"pk": eval_obj.dataset_id, "name": name},
        "dim": dim, "bucket": bucket, "label": label,
        "count": int(np.count_nonzero(keep)), "of": table.num_images,
        "has_sources": bool(chains), "sources": sources,
    })
    cache.set(key, out, 24 * 3600)
    return out


def frame_verdicts(eval_obj, image: str) -> dict:
    """What one eval's model did on one image, from its match table: every
    labelled box with the score of the prediction that found it (``claim``,
    ``-1`` if none ever did), and every prediction the table placed on the frame
    (those at or above ``geom_cut``) with whether it was right. Found / missed
    at a confidence *c* is ``claim >= c``; a prediction is shown when
    ``score >= c``. Boxes are normalized xyxy; a labelled box with no stored
    box carries its ``row`` in the label file instead."""
    from training.services import tag_analytics as ta  # noqa: PLC0415
    from training.services import tag_curves  # noqa: PLC0415

    artifact = ta.match_table_artifact(getattr(eval_obj, "output_dir", ""))
    if artifact is None:
        return {"error": "this eval kept no match table"}
    table = ta.load_table(artifact)
    names = table.cache.get("console-basenames")
    if names is None:
        names = {Path(n).name: i for i, n in enumerate(table.images)}
        table.cache["console-basenames"] = names
    frame = names.get(Path(image).name)
    meta = {"model": eval_obj.model_label(), "score_threshold": _r(table.score_threshold, 3),
            "geom_cut": _r(max(table.geom_cut, table.score_floor), 3), "iou": table.primary_iou,
            "classes": {int(k): v for k, v in table.classes.items()},
            "has_predictions": table.has_prediction_geometry}
    if frame is None:
        return {**meta, "in_eval": False, "gt": [], "predictions": []}
    claim, claim_iou = ta.gt_claims(table, table.primary_iou)
    has_box = table.has_gt_boxes
    gt = []
    for pos in np.flatnonzero(table.gt_image == frame):
        box = table.gt_box[pos].tolist() if has_box and table.gt_box[pos][0] >= 0 else None
        gt.append({"row": int(table.gt_row[pos]), "class_id": int(table.gt_class[pos]), "box": box,
                   "claim": _r(claim[pos], 4), "iou": _r(claim_iou[pos], 3)})
    preds = []
    if table.has_prediction_geometry:
        verdicts = tag_curves._op_verdicts(table)
        rows = table.op_geom_row
        keep = table.op_image[rows] == frame
        for row, box in zip(rows[keep], table.op_geom_box[keep]):
            preds.append({"box": box.tolist(), "score": _r(table.op_score[row], 4),
                          "class_id": int(table.op_class[row]), "correct": bool(verdicts[row])})
    return jsonable({**meta, "in_eval": True, "gt": gt, "predictions": preds})


def vlm_merged_split(run) -> dict:
    """``{"parts": {dataset: metrics}}`` -- one graded VLM dataset run of a
    merged dataset, re-graded on the images of every dataset it was merged from
    (any step of an image's chain). Nothing is asked again: it is the run's own
    stored answers, aggregated per part, in the matrix's VLM vocabulary."""
    from console.summary import vlm_metrics  # noqa: PLC0415
    from fleet.services import image_sources  # noqa: PLC0415
    from vlm.services import grading  # noqa: PLC0415

    name = run.dataset_name_snapshot
    if not name or not run.grade:
        return {"parts": {}, "error": "this run was not graded"}
    sources_path = image_sources.path_for(name)
    key = (f"console-vlmsplit2:{run.pk}:{run.finished_at and run.finished_at.timestamp()}:"
           f"{hash(repr(run.metrics))}:{_mtime(sources_path)}")
    hit = cache.get(key)
    if hit is not None:
        return hit
    chains = image_sources.chain_by_image(name)
    if not chains:
        return {"parts": {}, "error": "this dataset records no image sources"}
    members: dict[str, list] = {}
    for row in run.results.filter(error=""):
        for step in chains.get(Path(row.image_filename).name) or []:
            if step != name:
                members.setdefault(step, []).append(row)
    classes = run.classes_snapshot or []
    parts = {}
    for part, rows in members.items():
        m = grading.metrics(rows, classes, unlabeled_as_negative=run.unlabeled_as_negative)
        if run.scored:
            m["confidence"] = grading.confidence_metrics(
                rows, classes, run.score_threshold,
                unlabeled_as_negative=run.unlabeled_as_negative)
        # A negatives-only part has nothing to find: only false alarms mean anything there.
        parts[part] = {**vlm_metrics(m), "images": len(rows),
                       "negative": not any(r.gt_classes for r in rows)}
    out = jsonable({"parts": parts, "dataset": name})
    cache.set(key, out, 24 * 3600)
    return out


def _clip_rates(run, video_ids=None) -> dict:
    """Frame hit rate on positive clips and frame alarm rate on negative ones,
    at the operating confidence, from the per-clip summary (no files read).
    ``video_ids``: over those clips only."""
    pos = neg = pos_hit = neg_hit = 0
    for video_id, clip in (run.results or {}).items():
        if video_ids is not None and int(video_id) not in video_ids:
            continue
        frames = clip.get("frames_scored") or 0
        hit = clip.get("frames_with_detection") or 0
        if clip.get("negative"):
            neg, neg_hit = neg + frames, neg_hit + hit
        else:
            pos, pos_hit = pos + frames, pos_hit + hit
    return {"pos_frame_hit": _r(pos_hit / pos) if pos else None,
            "neg_frame_alarm": _r(neg_hit / neg) if neg else None}


def _alert_metrics(run, gt) -> tuple[dict, dict | None]:
    """``(matrix alert fields, every k of n at every confidence)``."""
    from videos.services import video_analytics as va  # noqa: PLC0415

    found = va.search_rules(run, va.Rule(conf=run.score_threshold), gt=gt, top=1, grid=True)
    return _alert_fields(found), found.get("grid")


def _alert_fields(found) -> dict:
    """The matrix's alert metrics from one :func:`video_analytics.search_rules` answer."""
    from videos.services import video_analytics as va  # noqa: PLC0415

    silent = found["best"][0] if found["best"] else None
    fewest = found["fewest"][0] if found["fewest"] else None
    under = (found["goals"].get("under_rate") or [None])[0]
    return {
        "incidents": found["incidents"], "quiet_hours": found["quiet_hours"],
        "silent_found": found["silent_found"],
        "silent_rule": silent and {k: silent[k] for k in ("k", "n", "conf", "window_s", "caught")},
        "silent_recall": silent["event_recall"] if silent else None,
        "silent_latency": silent["median_latency"] if silent else None,
        "fewest_rule": fewest and {k: fewest[k] for k in ("k", "n", "conf", "false_alarms", "per_hour")},
        "catch_1fah": under["event_recall"] if under else None,
        "catch_1fah_rule": under and {k: under[k] for k in ("k", "n", "conf", "per_hour")},
        "best_catch": found["best_recall"],
        **{key: v for share in va.SEARCH_FALSE_SHARES for key, v in _share_goal(found, share).items()},
        "alert_by_conf": _alert_by_conf(found),
    }


def _alert_by_conf(found) -> list[dict]:
    """The best rule at each swept confidence on its own (``search_rules``'
    ``by_conf``), trimmed to what the matrix's confidence slider reads: the
    silent best (catch, detect time) and the best at ≤ 1 false alarm an hour."""
    keep = ("k", "n", "conf", "event_recall", "median_latency", "per_hour")

    def trim(r):
        return r and {k: r.get(k) for k in keep}

    return [{"conf": e["conf"], "silent": trim(e.get("silent")), "under": trim(e.get("under_rate"))}
            for e in found.get("by_conf") or []]


def _share_goal(found, share) -> dict:
    """``catch_fa<pct>`` (+ ``_rule``): most incidents caught by a k-of-n rule
    whose alerts are at most ``share`` false."""
    tag = int(round(share * 100))
    best = (found["goals"].get(f"false_share_{tag}") or [None])[0]
    return {f"catch_fa{tag}": best["event_recall"] if best else None,
            f"catch_fa{tag}_rule": best and {k: best[k] for k in
                                             ("k", "n", "conf", "alerts", "false_alarms", "alert_precision")}}


def _fingerprint(run, annotator) -> int:
    from videos.services import video_matches  # noqa: PLC0415

    try:
        # Whole seconds: the data machine's mount has no finer file times
        # (see video_arrays.whole_second_ns).
        return max((p.stat().st_mtime_ns // 10**9 * 10**9 for p in video_matches.sources(run, annotator)
                    if p.exists()), default=0) if annotator else 0
    except OSError:
        return 0


#: The RQ queue that scores video evals. It has exactly one worker
#: (``metrics-worker`` in docker-compose.yml): scoring a big test set loads
#: every prediction of the run and peaks above 12 GB, so two at once — let
#: alone one per matrix cell inside gunicorn — can take the whole host down.
METRICS_QUEUE = "metrics"
#: Where a run's scored metrics are kept, beside its prediction files.
METRICS_FILE = ".console-metrics.json"


def _video_metrics_key(run):
    """``(key, gt, choices, annotator)``: the key changes whenever the run's
    predictions or labels do. Cheap: file stats only."""
    from videos import admin as vadmin  # noqa: PLC0415
    from videos.services import video_matches  # noqa: PLC0415

    choices = vadmin._gt_choices(run)
    gt = choices[0][0] if choices else None
    annotator = video_matches.scoring_annotator(run)
    key = (f"console-vem6:{run.pk}:{run.finished_at and run.finished_at.timestamp()}:"
           f"{gt}:{annotator}:{_fingerprint(run, annotator)}")
    return key, gt, choices, annotator


def _metrics_path(run) -> Path:
    from videos.services import video_eval  # noqa: PLC0415

    return video_eval.run_dir(run) / METRICS_FILE


def stored_video_metrics(run) -> dict | None:
    """The run's metrics if they were scored for its current predictions and
    labels, else None. Never scores anything."""
    key = _video_metrics_key(run)[0]
    hit = cache.get(key)
    if hit is not None:
        return hit
    try:
        stored = json.loads(_metrics_path(run).read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(stored, dict) or stored.get("key") != key:
        return None
    cache.set(key, stored["metrics"], 24 * 3600)
    return stored["metrics"]


def queue_video_metrics(run) -> None:
    """Have the metrics worker score ``run``, unless it is already queued or
    scoring (one job id per run)."""
    _queue(run, "video-metrics", "console.eval_metrics.score_video_eval")


def _job_active(run, prefix: str, suffix: str = "") -> bool:
    """Whether the metrics worker has ``prefix``'s job for ``run`` queued or running."""
    import django_rq  # noqa: PLC0415
    from rq.exceptions import NoSuchJobError  # noqa: PLC0415
    from rq.job import Job  # noqa: PLC0415

    try:
        job = Job.fetch(f"{prefix}-{run.pk}{suffix}", connection=django_rq.get_queue(METRICS_QUEUE).connection)
    except NoSuchJobError:
        return False
    return job.get_status(refresh=True) in ("queued", "started", "deferred", "scheduled")


def _queue(run, prefix: str, func: str, *args, suffix: str = "", at_front: bool = False) -> None:
    import django_rq  # noqa: PLC0415
    from rq.exceptions import NoSuchJobError  # noqa: PLC0415
    from rq.job import Job  # noqa: PLC0415

    queue = django_rq.get_queue(METRICS_QUEUE)
    job_id = f"{prefix}-{run.pk}{suffix}"
    try:
        job = Job.fetch(job_id, connection=queue.connection)
        if job.get_status(refresh=True) in ("queued", "started", "deferred", "scheduled"):
            return
        job.delete()
    except NoSuchJobError:
        pass
    queue.enqueue(func, run.pk, *args, job_id=job_id, at_front=at_front,
                  job_timeout=3 * 3600, result_ttl=600, failure_ttl=3600)


def score_video_eval(run_id: int) -> None:
    """RQ job (``metrics`` queue): score one finished video eval and store it."""
    from videos.models import VideoEvalRun  # noqa: PLC0415

    run = VideoEvalRun.objects.filter(pk=run_id, status=VideoEvalRun.OK).first()
    if run is not None and run.results:
        video_metrics(run)
        # Behind every whole-set score already waiting, so a slice is ready
        # before anyone picks it without holding up the matrix's own numbers.
        if stored_video_slices(run) is None:
            queue_video_slices(run)
        if len(run_folders(run)) > 1:
            for variant in ("alerts", "frame"):
                if stored_video_folders(run, variant) is None:
                    queue_video_folders(run, variant)


def video_metrics(run) -> dict:
    """The full metric set of one finished video eval, stored beside its
    predictions until they or its labels change. Heavy on a big test set
    (see :data:`METRICS_QUEUE`): only the metrics worker should call this."""
    stored = stored_video_metrics(run)
    if stored is not None:
        return stored
    key, gt, choices, annotator = _video_metrics_key(run)
    out = {"gt": gt, "gt_label": dict(choices).get(gt) if gt else None,
           "annotator": annotator, "clips": len(run.results or {}), "errors": []}
    out.update(_clip_rates(run))
    if annotator:
        try:
            out.update(_frame_metrics(run, annotator))
        except (ValueError, OSError) as exc:
            out["errors"].append(f"frame metrics: {exc}")
    grid = None
    try:
        fields, grid = _alert_metrics(run, gt)
        out.update(fields)
    except (ValueError, OSError) as exc:
        out["errors"].append(f"alerts: {exc}")
    out = jsonable(out)
    _store_metrics(run, key, out)
    if grid is not None:
        _store_alert_grid(run, key, grid)
    return out


def _store_metrics(run, key: str, out: dict) -> None:
    path = _metrics_path(run)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"key": key, "metrics": out}))
        os.replace(tmp, path)
    except OSError:
        pass  # still answered; it is scored again next time
    cache.set(key, out, 24 * 3600)


# ── video evals, at a confidence and at an IoU ─────────────────────────────
#
# Neither invalidates the stored metrics: a big test set takes minutes to
# score, and the matrix should keep its numbers while these fill in.


def needs_alert_by_conf(stored: dict) -> bool:
    """Scored before the per-confidence alert rules were kept: the matrix's
    confidence slider has nothing to read its alert metrics at."""
    return "incidents" in stored and "alert_by_conf" not in stored


def queue_video_alert_conf(run) -> None:
    _queue(run, "video-alertconf", "console.eval_metrics.score_video_alert_conf")


def score_video_alert_conf(run_id: int) -> None:
    """RQ job (``metrics`` queue): add ``alert_by_conf`` to a run's stored
    metrics, keeping everything else (and its key) as scored."""
    from videos.models import VideoEvalRun  # noqa: PLC0415
    from videos.services import video_analytics as va  # noqa: PLC0415

    run = VideoEvalRun.objects.filter(pk=run_id, status=VideoEvalRun.OK).first()
    if run is None:
        return
    stored = stored_video_metrics(run)
    if stored is None or not needs_alert_by_conf(stored):
        return
    key, gt, _choices, _annotator = _video_metrics_key(run)
    found = va.search_rules(run, va.Rule(conf=run.score_threshold), gt=gt, top=1, grid=True)
    _store_metrics(run, key, {**stored, "alert_by_conf": jsonable(_alert_by_conf(found))})
    if found.get("grid") is not None:
        _store_alert_grid(run, key, found["grid"])


# ── video evals, under one chosen k-of-n rule ──────────────────────────────
#
# The matrix's alert metrics are the best rule's; with a k/n picked there it
# reads that rule instead, at each swept confidence. Every setting is scored
# by the same search anyway, so it is kept (``.console-alert-grid.json``) and
# a rule is answered from it without searching again.

ALERT_GRID_FILE = ".console-alert-grid.json"
# The same grid with k of n counted per tracked object (``Rule.per_track``):
# DeepStream runs only, scored the first time the matrix asks for it.
TRACK_GRID_FILE = ".console-alert-grid-tracks.json"


def _grid_file(tracks: bool) -> str:
    return TRACK_GRID_FILE if tracks else ALERT_GRID_FILE


def _store_alert_grid(run, key: str, grid: dict, tracks: bool = False) -> None:
    path = _metrics_path(run).with_name(_grid_file(tracks))
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp-grid")
        tmp.write_text(json.dumps({"key": key, "grid": jsonable(grid)}))
        os.replace(tmp, path)
    except OSError:
        return
    cache.set(f"{key}:alert-grid{'-tracks' if tracks else ''}", grid, 3600)


def stored_alert_grid(run, tracks: bool = False) -> dict | None:
    """Every k of n at every confidence (per tracked object with ``tracks``),
    if scored for the run's current predictions and labels, else None. Never
    scores anything."""
    key = _video_metrics_key(run)[0]
    ckey = f"{key}:alert-grid{'-tracks' if tracks else ''}"
    hit = cache.get(ckey)
    if hit is not None:
        return hit
    try:
        stored = json.loads(_metrics_path(run).with_name(_grid_file(tracks)).read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(stored, dict) or stored.get("key") != key:
        return None
    cache.set(ckey, stored["grid"], 3600)
    return stored["grid"]


def queue_video_alert_grid(run, tracks: bool = False) -> None:
    # A second or two per run: ahead of the long whole-run and IoU scores, so
    # a rule picked on the matrix doesn't wait behind them.
    if tracks:
        _queue(run, "video-alertgrid", "console.eval_metrics.score_video_alert_grid", True,
               suffix="-tracks", at_front=True)
    else:
        _queue(run, "video-alertgrid", "console.eval_metrics.score_video_alert_grid", at_front=True)


def score_video_alert_grid(run_id: int, tracks: bool = False) -> None:
    """RQ job (``metrics`` queue): search every k of n again for a run scored
    before the grid was kept, and keep it (with ``alert_by_conf``, if missing).
    ``tracks`` searches it per tracked object instead and keeps that grid
    apart; the run's own (per-frame) metrics are left alone."""
    from videos.models import VideoEvalRun  # noqa: PLC0415
    from videos.services import video_analytics as va  # noqa: PLC0415

    run = VideoEvalRun.objects.filter(pk=run_id, status=VideoEvalRun.OK).first()
    if run is None or stored_alert_grid(run, tracks) is not None:
        return
    stored = stored_video_metrics(run)
    if stored is None or "incidents" not in stored:
        return
    key, gt, _choices, _annotator = _video_metrics_key(run)
    if tracks:
        rule = va.Rule(conf=run.score_threshold, per_track=True)
        if va.track_problem(run, rule):
            return
        found = va.search_rules(run, rule, gt=gt, top=1, grid=True)
        if found.get("grid") is not None:
            _store_alert_grid(run, key, found["grid"], tracks=True)
        return
    found = va.search_rules(run, va.Rule(conf=run.score_threshold), gt=gt, top=1, grid=True)
    if needs_alert_by_conf(stored):
        _store_metrics(run, key, {**stored, "alert_by_conf": jsonable(_alert_by_conf(found))})
    if found.get("grid") is not None:
        _store_alert_grid(run, key, found["grid"])


def _grid_entry(grid: dict, row) -> dict:
    """One scored grid row (``conf, k, n, false, caught, median, false_s,
    alerts``) as the rule endpoints answer it."""
    hours = grid.get("quiet_hours") or 0
    total = grid.get("incidents") or 0
    c, k, n, false_n, caught_n, median, false_s, alerts_n = row
    return {"k": k, "n": n, "conf": c, "false_alarms": false_n,
            "per_hour": round(false_n / hours, 2) if hours else None,
            "false_alert_s": round(false_s, 2), "caught": caught_n, "alerts": alerts_n,
            "alert_precision": round((alerts_n - false_n) / alerts_n, 4) if alerts_n else None,
            "event_recall": round(caught_n / total, 4) if total else None,
            "median_latency": median}


def rule_by_conf(grid: dict, k: int, n: int) -> list[dict]:
    """One ``k of n`` at each swept confidence, scored like
    :func:`video_analytics.search_rules`' settings."""
    out = [_grid_entry(grid, r) for r in grid["rows"] if r[1] == k and r[2] == n]
    out.sort(key=lambda e: e["conf"])
    return out


def best_rule_by_conf(grid: dict, max_n: int) -> list[dict]:
    """At each swept confidence, the best ``k of n`` with ``n ≤ max_n``:
    fewest false alarms (none, when any rule manages that), then most
    incidents caught, then fastest median detection, then the shorter window
    and the smaller k."""
    inf = float("inf")
    best: dict[float, tuple] = {}
    for r in grid["rows"]:
        if r[2] > max_n:
            continue
        rank = (r[3], -r[4], r[5] if r[5] is not None else inf, r[2], r[1])
        if r[0] not in best or rank < best[r[0]][0]:
            best[r[0]] = (rank, r)
    return [_grid_entry(grid, best[c][1]) for c in sorted(best)]


def best_under_share(grid: dict, share: float, rule: tuple[int, int] | None = None,
                     max_n: int | None = None) -> dict | None:
    """The ``k of n`` and confidence catching the most incidents while at most
    ``share`` of the alerts they raise are false -- ``catch_fa5`` /
    ``catch_fa10`` read from a stored grid, ranked like
    :func:`video_analytics.search_rules`' ``false_share`` goals: most caught,
    then fastest, then fewer false alarms, then the lower confidence, the
    shorter window, the smaller k. ``rule`` pins k and n; ``max_n`` searches
    only windows up to that. A rule raising nothing is no answer."""
    if not grid.get("incidents"):
        return None
    inf = float("inf")
    rows = [r for r in grid["rows"] if r[7] and r[3] <= share * r[7] + 1e-9
            and (rule is None or (r[1], r[2]) == tuple(rule))
            and (max_n is None or r[2] <= max_n)]
    if not rows:
        return None
    row = min(rows, key=lambda r: (-r[4], r[5] if r[5] is not None else inf, r[3], r[0], r[2], r[1]))
    return _grid_entry(grid, row)


def nearest_conf(grid: dict, conf: float) -> float | None:
    """The swept confidence nearest ``conf`` (the lower one on a tie)."""
    confs = sorted({r[0] for r in grid["rows"]})
    return min(confs, key=lambda c: (abs(c - conf), c)) if confs else None


def best_under_rate(grid: dict, per_hour: float, rule: tuple[int, int] | None = None,
                    conf: float | None = None, max_n: int | None = None) -> dict | None:
    """The ``k of n`` and confidence catching the most incidents with at most
    ``per_hour`` false alarms per quiet hour, ranked like
    :func:`video_analytics.search_rules`' ``under_rate`` goal: most caught,
    then fastest median detection, then fewer false alarms, then the lower
    confidence, the shorter window. None when nothing fits or nothing to judge.

    ``rule`` (k, n) and ``conf`` (read at the nearest swept step) pin that
    part of the setting and search only the rest. With both pinned there is
    nothing left to search: that one setting comes back even over the rate,
    with ``over`` set. ``max_n`` (instead of ``rule``) searches only windows
    of at most that many frames."""
    hours = grid.get("quiet_hours") or 0
    total = grid.get("incidents") or 0
    if not hours or not total:
        return None
    rows = grid["rows"]
    if rule is not None:
        rows = [r for r in rows if r[1] == rule[0] and r[2] == rule[1]]
    elif max_n is not None:
        rows = [r for r in rows if r[2] <= max_n]
    if conf is not None:
        at = nearest_conf(grid, conf)
        rows = [r for r in rows if r[0] == at]
    cap = per_hour * hours + 1e-9
    inf = float("inf")
    fits = [r for r in rows if r[3] <= cap]
    if not fits and not (rule is not None and conf is not None and rows):
        return None
    row = min(fits or rows, key=lambda r: (-r[4], r[5] if r[5] is not None else inf, r[3], r[0], r[2], r[1]))
    return {**_grid_entry(grid, row), "over": not fits}


IOU_FILE = ".console-iou.json"


def _iou_tag(iou: float) -> str:
    return f"{iou:.2f}"


def _read_iou_store(run, key: str) -> dict:
    try:
        stored = json.loads(_metrics_path(run).with_name(IOU_FILE).read_text())
    except (OSError, ValueError):
        return {}
    if not isinstance(stored, dict) or stored.get("key") != key:
        return {}
    return stored.get("by_iou") or {}


def stored_video_at_iou(run, iou: float) -> dict | None:
    """The frame metrics re-scored at ``iou``, if scored for the run's current
    predictions and labels, else None."""
    key = _video_metrics_key(run)[0]
    ck = f"{key}:iou:{_iou_tag(iou)}"
    hit = cache.get(ck)
    if hit is not None:
        return hit
    found = _read_iou_store(run, key).get(_iou_tag(iou))
    if found is not None:
        cache.set(ck, found, 24 * 3600)
    return found


def queue_video_at_iou(run, iou: float) -> None:
    _queue(run, "video-iou", "console.eval_metrics.score_video_at_iou", iou,
           suffix=f"-{_iou_tag(iou).replace('.', '_')}")


def score_video_at_iou(run_id: int, iou: float) -> None:
    """RQ job (``metrics`` queue): one run's frame metrics with boxes matched
    at ``iou``, from its match table (nothing is re-run), stored beside its
    other metrics. Loads the whole table, so only the worker does it."""
    from training.services import tag_analytics as ta  # noqa: PLC0415
    from videos.models import VideoEvalRun  # noqa: PLC0415
    from videos.services import video_matches  # noqa: PLC0415

    run = VideoEvalRun.objects.filter(pk=run_id, status=VideoEvalRun.OK).first()
    if run is None or not run.results or stored_video_at_iou(run, iou) is not None:
        return
    key, _gt, _choices, annotator = _video_metrics_key(run)
    if not annotator:
        return
    table = ta.at_iou(ta.load_table(video_matches.ensure(run, annotator)), iou)
    frame = table_metrics(table, np.ones(table.num_images, dtype=bool))
    frame["frames"] = frame.pop("images")
    # Only frame metrics: alerts are matched to incidents in time, not space
    # (``video_analytics.Rule.iou``), so the stored ones stand at any IoU.
    frame = jsonable(frame)
    by_iou = {**_read_iou_store(run, key), _iou_tag(iou): frame}
    path = _metrics_path(run).with_name(IOU_FILE)
    try:
        tmp = path.with_suffix(".tmp-iou")
        tmp.write_text(json.dumps({"key": key, "by_iou": by_iou}))
        os.replace(tmp, path)
    except OSError:
        pass
    cache.set(f"{key}:iou:{_iou_tag(iou)}", frame, 24 * 3600)


# ── video evals, sliced ─────────────────────────────────────────────────────

#: The slices a video eval is scored on, beside its whole-set metrics.
VIDEO_SLICE_DIMS = ("box_size", "image_res", "crowding")
#: What a bucket means for an alert, where the frame-level one does not say.
VIDEO_SLICE_UNITS = {
    "box_size": "√(width × height) of the box, in pixels; an incident goes by its median box",
    "image_res": "the clip's short side, in pixels; alerts are scored on those clips only",
    "crowding": "labelled boxes on the frame; an incident goes by its most crowded frame",
}
SLICES_FILE = ".console-slices.json"
#: Samples of each track's box an incident's size is the median of.
INCIDENT_SIZE_SAMPLES = 12


def _incident_measures(A, judged, labels_at, classes):
    """Per incident (in :class:`video_analytics._Incidents` order): its median
    labelled box size in pixels and the most boxes on screen at once; NaN
    where the truth has no boxes (hand-marked segments)."""
    from videos.services import video_analytics as va  # noqa: PLC0415
    from videos.services import video_labels  # noqa: PLC0415

    size, crowd = [], []
    for c in sorted(judged):
        spans = judged[c]
        labels = labels_at.get(c)
        header = A.headers[c]
        fps, width, height = header.get("fps") or 0, header.get("width") or 0, header.get("height") or 0
        if not spans:
            continue
        if not labels or not fps:
            size += [np.nan] * len(spans)
            crowd += [np.nan] * len(spans)
            continue
        count = labels.get("frames_count") or 0
        tracks = [(t, va.visible_spans(t, count)) for t in labels["tracks"]
                  if classes is None or t["label"] in classes]
        for inc in spans:
            first, last = int(np.floor(inc["start"] * fps)), int(np.ceil(inc["end"] * fps)) - 1
            sides, edges = [], []
            for track, visible in tracks:
                for a, b in visible:
                    a, b = max(a, first), min(b, last)
                    if a > b:
                        continue
                    edges += [(a, 1), (b + 1, -1)]
                    if width and height:
                        for f in np.unique(np.linspace(a, b, INCIDENT_SIZE_SAMPLES).round().astype(int)):
                            box = video_labels.box_at(track, int(f), count)
                            if box:
                                sides.append(float(np.sqrt(box[2] * width * box[3] * height)))
            size.append(float(np.median(sides)) if sides else np.nan)
            on = most = 0
            for _f, d in sorted(edges):
                on += d
                most = max(most, on)
            crowd.append(float(most) if edges else np.nan)
    return np.asarray(size), np.asarray(crowd)


def _alert_slices(run, gt) -> dict:
    """``{dim: [alert metrics per bucket]}``. Frame resolution splits the
    clips, so each bucket is its own search over those clips. Box size and
    boxes on screen split the incidents: each bucket asks which of *its*
    incidents a rule catches, while the false alarms stay the whole run's --
    a quiet rule has to be quiet everywhere."""
    from videos.services import video_analytics as va  # noqa: PLC0415

    base = va.Rule(conf=run.score_threshold)
    out = {}
    measured = {}
    for dim in ("box_size", "crowding"):
        buckets = SLICE_DIMS[dim]["buckets"]

        def groups(A, judged, labels_at, _segments, dim=dim, buckets=buckets):
            # Both searches judge the same incidents: measure them once.
            if not measured:
                measured["size"], measured["crowd"] = _incident_measures(
                    A, judged, labels_at, va.fit_rule(run, base).classes)
            values = measured["size"] if dim == "box_size" else measured["crowd"]
            return _bucket_of(np.nan_to_num(values, nan=-1), ~np.isnan(values), buckets), len(buckets)

        found = va.search_rules(run, base, gt=gt, top=1, incident_groups=groups)
        out[dim] = [_alert_fields(g) for g in found.get("by_group", [])]
    A = va._arrays(run)
    short = np.asarray([min(h.get("width") or 0, h.get("height") or 0) for h in A.headers], dtype=float)
    clip_bucket = _bucket_of(short, short > 0, SLICE_DIMS["image_res"]["buckets"])
    rows = []
    for i in range(len(SLICE_DIMS["image_res"]["buckets"])):
        ids = {A.video_ids[c] for c in np.flatnonzero(clip_bucket == i)}
        if not ids:
            rows.append({"clips": 0})
            continue
        fields = _alert_fields(va.search_rules(run, base, gt=gt, video_ids=ids, top=1))
        fields["clips"] = len(ids)
        rows.append(fields)
    out["image_res"] = rows
    return out


def video_slices(run) -> dict:
    """``{dim: {label, unit, scope, buckets: [{key, label, metrics}], note}}``
    for :data:`VIDEO_SLICE_DIMS`: frame metrics from the run's match table
    (as a dataset eval's buckets) and alert metrics per bucket
    (:func:`_alert_slices`). Stored beside the run like its whole-set metrics;
    heavy, so only the metrics worker calls this."""
    from training.services import tag_analytics as ta  # noqa: PLC0415
    from videos.services import video_matches  # noqa: PLC0415

    stored = stored_video_slices(run)
    if stored is not None:
        return stored
    key, gt, _choices, annotator = _video_metrics_key(run)
    whole = video_metrics(run)
    frame_rows, notes, errors = {}, {}, {}
    if annotator and run.model_source != run.VLM:
        try:
            table = ta.load_table(video_matches.ensure(run, annotator))
            frame_w, frame_h = ta.frame_pixels(table)
            for dim in VIDEO_SLICE_DIMS:
                rows, notes[dim], err = _table_buckets(table, dim, whole, None, frame_w, frame_h)
                if err:
                    errors[dim] = err
                frame_rows[dim] = {r["key"]: r["metrics"] for r in rows}
            del table
        except (ValueError, OSError) as exc:
            errors = {dim: f"frame metrics: {exc}" for dim in VIDEO_SLICE_DIMS}
    try:
        alerts = _alert_slices(run, gt)
    except (ValueError, OSError) as exc:
        alerts = {}
        for dim in VIDEO_SLICE_DIMS:
            errors[dim] = f"{errors[dim]}; " if dim in errors else ""
            errors[dim] += f"alerts: {exc}"
    out = {}
    for dim in VIDEO_SLICE_DIMS:
        spec = SLICE_DIMS[dim]
        buckets = []
        for i, (bkey, label, _lo, _hi) in enumerate(spec["buckets"]):
            frame = {k: v for k, v in (frame_rows.get(dim, {}).get(bkey) or {}).items() if k != "empty"}
            alert = (alerts.get(dim) or [])[i] if i < len(alerts.get(dim) or []) else {}
            metrics = {**frame, **alert}
            if not frame.get("images") and not alert.get("incidents") and not alert.get("clips"):
                metrics["empty"] = True
            buckets.append({"key": bkey, "label": label, "metrics": metrics})
        note = "; ".join(x for x in (notes.get(dim), errors.get(dim)) if x)
        out[dim] = {"dim": dim, "label": spec["label"], "unit": VIDEO_SLICE_UNITS[dim],
                    "scope": spec["scope"], "buckets": buckets, "note": note}
        if not frame_rows.get(dim) and not alerts.get(dim):
            out[dim]["error"] = errors.get(dim) or "nothing to slice"
    out = jsonable(out)
    path = _metrics_path(run).with_name(SLICES_FILE)
    try:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"key": key, "slices": out}))
        os.replace(tmp, path)
    except OSError:
        pass
    cache.set(f"{key}:slices", out, 24 * 3600)
    return out


def stored_video_slices(run) -> dict | None:
    """The run's slices if scored for its current predictions and labels, else None."""
    key = _video_metrics_key(run)[0]
    hit = cache.get(f"{key}:slices")
    if hit is not None:
        return hit
    try:
        stored = json.loads(_metrics_path(run).with_name(SLICES_FILE).read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(stored, dict) or stored.get("key") != key:
        return None
    cache.set(f"{key}:slices", stored["slices"], 24 * 3600)
    return stored["slices"]


def queue_video_slices(run) -> None:
    _queue(run, "video-slices", "console.eval_metrics.score_video_slices")


def score_video_slices(run_id: int) -> None:
    """RQ job (``metrics`` queue): slice one finished video eval and store it."""
    from videos.models import VideoEvalRun  # noqa: PLC0415

    run = VideoEvalRun.objects.filter(pk=run_id, status=VideoEvalRun.OK).first()
    if run is not None and run.results:
        video_slices(run)
        warm_video_tag_analysis(run)


def warm_video_tag_analysis(run) -> None:
    """Build the Tag analytics page's analysis for ``run`` here, once, so
    the page reads it from disk instead of building it inside a web request:
    on a long run that is minutes and most of the web container's memory."""
    from videos.services import video_tag_analysis  # noqa: PLC0415

    _key, _gt, _choices, annotator = _video_metrics_key(run)
    if not annotator:
        return
    try:
        video_tag_analysis.load(video_tag_analysis.VideoTagTarget(run, annotator))
    except Exception:  # a warm-up; the page builds it itself if this fails
        logger.warning("could not pre-build tag analytics for video eval %s", run.pk,
                       exc_info=True)


# ── video evals, split by folder ────────────────────────────────────────────
#
# The video twin of :func:`merged_split`: a test set's clips sit in folders on
# the Videos tab, and each folder is scored from the whole set's eval on its
# own clips (nothing is re-run). Every folder is read at the setting the whole
# set uses -- the same alert rule and confidence, the same best-F1 confidence
# -- so a row says what its folder adds to the row above it: how many of its
# incidents that rule catches, how many of the false alarms it raises. A
# folder's own best rule would answer another question (a folder of positives
# has next to no quiet footage, so nearly any rule is "silent" on it).

NO_FOLDER = "(no folder)"


def group_by_folder(video_ids) -> dict[str, set[int]]:
    """``{folder path: video ids}``; clips in no folder go under NO_FOLDER.
    Empty when none of them is in a folder."""
    from videos.services import video_matches  # noqa: PLC0415

    ids = {int(v) for v in video_ids}
    folders = video_matches.video_folders(ids)
    out: dict[str, set[int]] = {}
    for v in ids if folders else ():
        out.setdefault(folders.get(v, NO_FOLDER), set()).add(v)
    return out


def run_folders(run) -> dict[str, set[int]]:
    return group_by_folder(run.results or {})


def _folders_key(run, groups) -> str:
    """Changes with the run's predictions and labels, or when a clip moves folder."""
    import hashlib  # noqa: PLC0415

    members = json.dumps(sorted((name, sorted(ids)) for name, ids in groups.items()))
    return f"folders1:{_video_metrics_key(run)[0]}:{hashlib.md5(members.encode()).hexdigest()}"


def _iou_variant(iou: float | None) -> str:
    return "frame" if iou is None else f"iou{_iou_tag(iou)}"


def _folders_path(run, variant: str) -> Path:
    return _metrics_path(run).with_name(f".console-folders-{variant}.json")


def stored_video_folders(run, variant: str) -> dict | None:
    """``{folder: scores}`` of one ``variant``, if scored for the run's current
    predictions, labels and folders, else None. Never scores anything.

    - ``alerts`` / ``tracks``: ``{"grid": every k of n at every confidence}``
      on the folder's clips, counted per frame / per tracked object;
    - ``frame`` / ``iou0.30``: frame metrics at the run's own / another IoU."""
    key = _folders_key(run, run_folders(run))
    hit = cache.get(f"{key}:{variant}")
    if hit is not None:
        return hit
    try:
        stored = json.loads(_folders_path(run, variant).read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(stored, dict) or stored.get("key") != key:
        return None
    cache.set(f"{key}:{variant}", stored["folders"], 3600)
    return stored["folders"]


def queue_video_folders(run, variant: str, at_front: bool = False) -> None:
    _queue(run, "video-folders", "console.eval_metrics.score_video_folders", variant,
           suffix=f"-{variant.replace('.', '_')}", at_front=at_front)


def score_video_folders(run_id: int, variant: str) -> None:
    """RQ job (``metrics`` queue): score one finished video eval on each folder
    its clips are in and store it beside its other metrics."""
    from videos.models import VideoEvalRun  # noqa: PLC0415

    run = VideoEvalRun.objects.filter(pk=run_id, status=VideoEvalRun.OK).first()
    if run is None or not run.results or stored_video_folders(run, variant) is not None:
        return
    main = stored_video_metrics(run)
    groups = run_folders(run)
    if main is None or not groups:
        return
    key = _folders_key(run, groups)
    score = _folder_grids if variant in ("alerts", "tracks") else _folder_frames
    try:
        folders = score(run, groups, main, variant)
    except (ValueError, OSError) as exc:
        # Kept, so the page says why instead of queueing it for ever.
        folders = {name: {"error": str(exc)} for name in groups}
    folders = jsonable(folders)
    path = _folders_path(run, variant)
    try:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"key": key, "folders": folders}))
        os.replace(tmp, path)
    except OSError:
        pass
    cache.set(f"{key}:{variant}", folders, 3600)


def _folder_grids(run, groups, main, variant) -> dict:
    from videos.services import video_analytics as va  # noqa: PLC0415

    gt = _video_metrics_key(run)[1]
    rule = va.Rule(conf=run.score_threshold, per_track=variant == "tracks")
    return {name: {"grid": va.search_rules(run, rule, gt=gt, video_ids=ids, top=1, grid=True).get("grid")}
            for name, ids in groups.items()}


def _folder_frames(run, groups, main, variant) -> dict:
    from training.services import tag_analytics as ta  # noqa: PLC0415
    from videos.services import video_matches  # noqa: PLC0415

    annotator = _video_metrics_key(run)[3]
    if not annotator:
        return {name: {} for name in groups}
    table = ta.load_table(video_matches.ensure(run, annotator))
    own = main
    if variant != "frame":
        iou = float(variant.removeprefix("iou"))
        table = ta.at_iou(table, iou)
        own = stored_video_at_iou(run, iou) or table_metrics(table, np.ones(table.num_images, dtype=bool))
    op_conf = own.get("f1_conf") or table.score_threshold
    neg_confs = _neg_confs(own, op_conf)
    names = sorted(groups)
    code_of = {v: i for i, name in enumerate(names) for v in groups[name]}
    codes = np.fromiter((code_of.get((video_matches.parse_frame_name(image) or (None,))[0], -1)
                         for image in table.images), dtype=np.int64, count=table.num_images)
    out = {}
    for i, name in enumerate(names):
        mask = codes == i
        if not mask.any():
            out[name] = {}
            continue
        if run.model_source == run.VLM:
            m = frame_classification_metrics(ta.subset_table(table, mask), run.score_threshold, read_at=op_conf)
            m["negative"] = not m["targets"]
        else:
            m = table_metrics(table, mask, op_conf=op_conf, neg_confs=neg_confs)
            m["frames"] = m.pop("images")
        out[name] = m
    return out


def _grid_reader(grid: dict | None):
    """``read(setting)``: what ``grid`` scored at that setting's k, n and
    confidence (None for no setting, or one it never scored)."""
    rows = {(r[0], r[1], r[2]): r for r in (grid or {}).get("rows") or []}

    def read(setting):
        row = setting and rows.get((setting["conf"], setting["k"], setting["n"]))
        return _grid_entry(grid, row) if row else None
    return read


def _folder_alerts(main: dict, grid: dict | None) -> dict:
    """The matrix's alert metrics for one folder: its own incidents and false
    alarms under each of the rules the whole set's metrics ``main`` picked."""
    if not grid:
        return {}
    read = _grid_reader(grid)
    silent = read(main.get("silent_rule"))
    total = grid.get("incidents") or 0
    out = {
        "incidents": total, "quiet_hours": grid.get("quiet_hours"),
        "silent_rule": silent, "silent_recall": silent and silent["event_recall"],
        "silent_latency": silent and silent["median_latency"],
        "fewest_rule": read(main.get("fewest_rule")),
        "best_catch": _r(max((r[4] for r in grid["rows"]), default=0) / total) if total else None,
        "alert_by_conf": [{"conf": e["conf"], "silent": read(e.get("silent")), "under": read(e.get("under"))}
                          for e in main.get("alert_by_conf") or []],
    }
    for name in ("catch_1fah", "catch_fa5", "catch_fa10"):
        rule = out[f"{name}_rule"] = read(main.get(f"{name}_rule"))
        out[name] = rule and rule["event_recall"]
    return out


# ── endpoints ───────────────────────────────────────────────────────────────


def _dataset_rows(request, by, pk):
    _model, ma = _model_admin(request, "eval_pipelines", "combinedeval")
    if ma is None:
        return []
    qs = ma.get_queryset(request).filter(
        **{"trained_model_id" if by == "model" else "dataset_id": pk}, status="ok",
    ).exclude(metrics=None).select_related("trained_model", "dataset")
    seen, rows = set(), []
    for obj in sorted(qs, key=lambda o: o.finished_at or o.created_at or timezone.now(), reverse=True):
        key = (obj.model_label(), obj.dataset_id, obj.pipeline)
        if key in seen:
            continue
        seen.add(key)
        rows.append({"pk": obj.pk, "model": obj.model_label(),
                     "dataset": obj.dataset.name if obj.dataset else "—",
                     "pipeline": obj.pipeline, "finished_at": obj.finished_at,
                     **dataset_metrics(obj.metrics)})
    rows.sort(key=lambda r: (r["map50"] is None, -(r["map50"] or 0)))
    return rows


def _video_rows(request, by, pk):
    _model, ma = _model_admin(request, "videos", "videoevalrun")
    field = {"model": "trained_model_id", "testset": "test_set_id"}.get(by)
    if ma is None or field is None:
        return []
    seen, rows = set(), []
    for run in ma.get_queryset(request).filter(**{field: pk}, status="ok").order_by("-finished_at", "-pk"):
        key = (run.model_label(), run.test_set_id, run.test_set_name_snapshot, run.pipeline)
        if key in seen:
            continue
        seen.add(key)
        rows.append({"pk": run.pk, "model": run.model_label(),
                     "test_set": run.test_set_name_snapshot or "videos", "pipeline": run.pipeline,
                     "clips": len(run.results or {}), "finished_at": run.finished_at})
    return rows


@api_view
@require_GET
def related_metrics(request, by, pk):
    if by not in ("model", "dataset", "testset"):
        return JsonResponse({"error": "unknown relation"}, status=404)
    return JsonResponse(jsonable({
        "datasets": _dataset_rows(request, by, pk) if by != "testset" else [],
        "videos": _video_rows(request, by, pk) if by != "dataset" else [],
    }))


@api_view
@require_GET
def video_eval_metrics(request, pk):
    _model, ma = _model_admin(request, "videos", "videoevalrun")
    if ma is None:
        return JsonResponse({"error": "unknown resource"}, status=404)
    run = ma.get_queryset(request).filter(pk=pk).first()
    if run is None:
        return JsonResponse({"error": "unknown video eval"}, status=404)
    if not run.results:
        return JsonResponse({"error": "this video eval has no results"}, status=400)
    # Never scored here: one big run needs >12 GB, and the matrix asks for
    # every cell at once. Hand it to the metrics worker; the page polls.
    stored = stored_video_metrics(run)
    if stored is not None:
        if needs_alert_by_conf(stored):
            queue_video_alert_conf(run)
            return JsonResponse({**stored, "alert_by_conf_pending": True})
        return JsonResponse(stored)
    if run.status != run.OK:
        return JsonResponse({"pending": True, "reason": "still running"}, status=202)
    # Scoring reads every prediction file of the run off the data machine:
    # the matrix asks for it with a button (``?score=1``), a run's own page
    # asks by default. Already queued or scoring: say so, so the page polls.
    if request.GET.get("score", "1") != "1" and not _job_active(run, "video-metrics"):
        return JsonResponse({"unscored": True})
    queue_video_metrics(run)
    return JsonResponse({"pending": True}, status=202)


@api_view
@require_GET
def video_eval_at_iou(request, pk):
    """``{metrics, iou}``: the run's metrics with its frame metrics matched at
    ``?iou=`` (alerts do not depend on IoU); ``{pending: true}`` (202) while the
    metrics worker re-scores it."""
    _model, ma = _model_admin(request, "videos", "videoevalrun")
    if ma is None:
        return JsonResponse({"error": "unknown resource"}, status=404)
    run = ma.get_queryset(request).filter(pk=pk).first()
    if run is None:
        return JsonResponse({"error": "unknown video eval"}, status=404)
    iou = _iou_param(request)
    if iou is None:
        return JsonResponse({"error": "give ?iou="}, status=400)
    if not run.results or run.status != run.OK:
        return JsonResponse({"error": "this video eval has no results"})
    main = stored_video_metrics(run)
    if main is None:
        queue_video_metrics(run)
        return JsonResponse({"pending": True}, status=202)
    # A VLM answers per frame, and a run with no labels has no boxes to match.
    if main.get("per_frame") or not main.get("annotator"):
        return JsonResponse({"metrics": main, "iou": iou})
    frame = stored_video_at_iou(run, iou)
    if frame is None:
        queue_video_at_iou(run, iou)
        return JsonResponse({"pending": True}, status=202)
    return JsonResponse({"metrics": {**main, **frame}, "iou": iou})


def _video_run(request, pk):
    """``(run, None)`` or ``(None, error response)``."""
    _model, ma = _model_admin(request, "videos", "videoevalrun")
    if ma is None:
        return None, JsonResponse({"error": "unknown resource"}, status=404)
    run = ma.get_queryset(request).filter(pk=pk).first()
    if run is None:
        return None, JsonResponse({"error": "unknown video eval"}, status=404)
    return run, None


def _alert_grid_or_response(run, tracks: bool = False):
    """``(grid, None)``, or ``(None, response)``: an error, or ``{pending: true}``
    (202) with the metrics worker queued to score what the grid is read from."""
    if not run.results or run.status != run.OK:
        return None, JsonResponse({"error": "this video eval has no results"})
    main = stored_video_metrics(run)
    if main is None:
        queue_video_metrics(run)
        return None, JsonResponse({"pending": True}, status=202)
    if "incidents" not in main:
        return None, JsonResponse({"error": "this run has no alert metrics"})
    if tracks:
        from videos.services import video_analytics as va  # noqa: PLC0415

        problem = va.track_problem(run, va.Rule(per_track=True))
        if problem:
            return None, JsonResponse({"error": problem, "untracked": True})
    grid = stored_alert_grid(run, tracks)
    if grid is None:
        queue_video_alert_grid(run, tracks)
        return None, JsonResponse({"pending": True}, status=202)
    return grid, None


def _split_grids(request, run, tracks: bool):
    """``({folder: grid}, None)`` for ``?split=1`` (None without it), or
    ``(None, 202 response)`` with the metrics worker queued to score them."""
    if request.GET.get("split") != "1" or not run_folders(run):
        return None, None
    variant = "tracks" if tracks else "alerts"
    folders = stored_video_folders(run, variant)
    if folders is None:
        queue_video_folders(run, variant, at_front=True)
        return None, JsonResponse({"pending": True}, status=202)
    return {name: f.get("grid") for name, f in folders.items()}, None


@api_view
@require_GET
def video_eval_parts(request, pk):
    """``{"parts": {folder: metrics}}``: one video eval on the clips of each
    Videos-tab folder, read at the whole set's own rules and confidence
    (``?iou=``: frame metrics matched at that IoU). Alerts are scored first
    and take seconds; until the frame metrics follow, ``frame_pending`` is
    set. ``{pending: true}`` (202) while there is nothing to show yet."""
    run, err = _video_run(request, pk)
    if err:
        return err
    if not run.results or run.status != run.OK:
        return JsonResponse({"parts": {}, "error": "this video eval has no results"})
    groups = run_folders(run)
    if not groups:
        return JsonResponse({"parts": {}, "error": "this test set's clips are in no folder"})
    main = stored_video_metrics(run)
    if main is None:
        queue_video_metrics(run)
        return JsonResponse({"pending": True}, status=202)
    alerts = {}
    if "incidents" in main:
        alerts = stored_video_folders(run, "alerts")
    # A VLM answers per frame: no boxes to match at another IoU.
    variant = _iou_variant(None if main.get("per_frame") else _iou_param(request))
    frames = stored_video_folders(run, variant)
    if alerts is None:
        queue_video_folders(run, "alerts", at_front=True)
    if frames is None:
        queue_video_folders(run, variant)
    if alerts is None:
        return JsonResponse({"pending": True}, status=202)
    parts = {}
    for name, ids in groups.items():
        frame = dict((frames or {}).get(name) or {})
        alert = alerts.get(name) or {}
        errors = [e for e in (frame.pop("error", None), alert.get("error")) if e]
        parts[name] = {"clips": len(ids), **_clip_rates(run, ids), **frame,
                       **_folder_alerts(main, alert.get("grid")), "errors": errors}
    return JsonResponse(jsonable({"parts": parts, "frame_pending": frames is None}))


@api_view
@require_GET
def video_eval_at_rule(request, pk):
    """``{k, n, own_conf, by_conf}``: the run's alerts under ``?k=&n=`` at each
    swept confidence (merge gap 0, every class, any box size, like the matrix's
    best-rule search); ``{pending: true}`` (202) while the metrics worker
    scores what it is read from.

    ``?max_n=`` instead of ``?k=&n=``: at each swept confidence the best rule
    with ``n`` up to that (:func:`best_rule_by_conf`; each entry names its own
    ``k`` and ``n``); ``k`` comes back null and ``n`` as the cap used, which is
    the grid's ``max_n`` when asked for more.

    ``?count=tracks`` counts k of n per tracked object (DeepStream runs only;
    any other run answers ``{error, untracked: true}``). ``at_share`` (``{"5",
    "10"}``) is the most caught under the rule with at most that percent of
    its alerts false, any confidence (:func:`best_under_share`)."""
    run, err = _video_run(request, pk)
    if err:
        return err
    cap = request.GET.get("max_n")
    try:
        if cap:
            k, n = None, int(cap)
        else:
            k, n = int(request.GET.get("k", "")), int(request.GET.get("n", ""))
    except ValueError:
        return JsonResponse({"error": "give ?k=&n= or ?max_n="}, status=400)
    if n < 1 or (k is not None and not 1 <= k <= n):
        return JsonResponse({"error": "a rule needs 1 ≤ k ≤ n"}, status=400)
    tracks = request.GET.get("count") == "tracks"
    grid, err = _alert_grid_or_response(run, tracks)
    if err:
        return err
    if k is None:
        n = min(n, grid["max_n"])
        by_conf = best_rule_by_conf(grid, n)
    elif n > grid["max_n"]:
        return JsonResponse({"error": (f"scored up to n = {grid['max_n']}" if grid["max_n"] > 1
                                       else "single-frame run: only 1/1")})
    else:
        by_conf = rule_by_conf(grid, k, n)
    # The share goals (catch with at most 5% / 10% of the alerts false) under
    # this rule, any swept confidence: the matrix's catch_fa5 / catch_fa10
    # rows, which the stored metrics only hold per frame and for any rule.
    at_share = {str(int(round(s * 100))): best_under_share(
        grid, s, rule=(k, n) if k is not None else None, max_n=n if k is None else None)
        for s in (0.05, 0.10)}
    out = {"k": k, "n": n, "own_conf": run.score_threshold, "max_n": grid["max_n"],
           "gap": grid.get("gap"), "per_track": tracks, "by_conf": by_conf, "at_share": at_share}
    grids, err = _split_grids(request, run, tracks)
    if err:
        return err
    if grids is not None:
        # Each folder under the settings picked above on the whole set.
        out["parts"] = {}
        for name, g in grids.items():
            read = _grid_reader(g)
            out["parts"][name] = {"by_conf": [e for e in map(read, by_conf) if e],
                                  "at_share": {s: read(e) for s, e in at_share.items()}}
    return JsonResponse(jsonable(out))


@api_view
@require_GET
def video_eval_at_fa_rate(request, pk):
    """``{per_hour, quiet_hours, incidents, best}``: the k of n and confidence
    (any swept step, n up to the grid's) that catch the most incidents with at
    most ``?per_hour=`` false alarms per quiet hour; ``best`` is None when no
    setting stays under it. ``?k=&n=`` pins the rule and ``?conf=`` the
    confidence (see :func:`best_under_rate`); ``?max_n=`` instead of
    ``?k=&n=`` searches only rules with ``n`` up to that. ``{pending: true}``
    (202) while the metrics worker scores what it is read from.
    ``?count=tracks`` searches the per-tracked-object grid, like ``at-rule``."""
    run, err = _video_run(request, pk)
    if err:
        return err
    try:
        per_hour = float(request.GET.get("per_hour", ""))
    except ValueError:
        return JsonResponse({"error": "give ?per_hour="}, status=400)
    if not 0 <= per_hour < 1e6:
        return JsonResponse({"error": "per_hour must be 0 or more"}, status=400)
    rule = conf = max_n = None
    try:
        if request.GET.get("max_n"):
            max_n = int(request.GET["max_n"])
        elif request.GET.get("k") or request.GET.get("n"):
            rule = (int(request.GET.get("k", "")), int(request.GET.get("n", "")))
        if request.GET.get("conf"):
            conf = float(request.GET["conf"])
    except ValueError:
        return JsonResponse({"error": "give ?k=&n= / ?max_n= as whole numbers and ?conf= as a number"}, status=400)
    if max_n is not None and max_n < 1:
        return JsonResponse({"error": "max_n must be 1 or more"}, status=400)
    if rule is not None and not 1 <= rule[0] <= rule[1]:
        return JsonResponse({"error": "a rule needs 1 ≤ k ≤ n"}, status=400)
    if conf is not None and not 0 <= conf <= 1:
        return JsonResponse({"error": "conf must be between 0 and 1"}, status=400)
    tracks = request.GET.get("count") == "tracks"
    grid, err = _alert_grid_or_response(run, tracks)
    if err:
        return err
    if rule is not None and rule[1] > grid["max_n"]:
        return JsonResponse({"error": (f"scored up to n = {grid['max_n']}" if grid["max_n"] > 1
                                       else "single-frame run: only 1/1")})
    if max_n is not None:
        max_n = min(max_n, grid["max_n"])
    if not grid.get("quiet_hours"):
        return JsonResponse({"error": "no quiet footage to count false alarms on"})
    if not grid.get("incidents"):
        return JsonResponse({"error": "no incidents to catch"})
    best = best_under_rate(grid, per_hour, rule, conf, max_n)
    out = {"per_hour": per_hour, "quiet_hours": grid["quiet_hours"],
           "incidents": grid["incidents"], "max_n": grid["max_n"],
           "rule": ({"k": rule[0], "n": rule[1]} if rule
                    else {"k": None, "n": max_n} if max_n else None),
           "conf": conf, "per_track": tracks, "best": best}
    grids, err = _split_grids(request, run, tracks)
    if err:
        return err
    if grids is not None:
        # The budget is the whole set's: each folder under the setting it picked.
        out["parts"] = {}
        for name, g in grids.items():
            e = _grid_reader(g)(best)
            out["parts"][name] = {"quiet_hours": (g or {}).get("quiet_hours"),
                                  "incidents": (g or {}).get("incidents"),
                                  "best": e and {**e, "over": best["over"]}}
    return JsonResponse(jsonable(out))


@api_view
@require_GET
def video_eval_buckets(request, pk):
    """One video eval on each bucket of ``?dim=`` (:data:`VIDEO_SLICE_DIMS`);
    ``{pending: true}`` (202) while the metrics worker slices it."""
    _model, ma = _model_admin(request, "videos", "videoevalrun")
    if ma is None:
        return JsonResponse({"error": "unknown resource"}, status=404)
    run = ma.get_queryset(request).filter(pk=pk).first()
    if run is None:
        return JsonResponse({"error": "unknown video eval"}, status=404)
    dim = request.GET.get("dim", "")
    if dim not in VIDEO_SLICE_DIMS:
        return JsonResponse({"buckets": [], "error": f"unknown slice {dim!r}"})
    if not run.results or run.status != run.OK:
        return JsonResponse({"buckets": [], "error": "this video eval has no results"})
    stored = stored_video_slices(run)
    if stored is not None:
        return JsonResponse(stored[dim])
    queue_video_slices(run)
    return JsonResponse({"pending": True}, status=202)


@api_view
@require_GET
def dataset_eval_parts(request, pk):
    _model, ma = _model_admin(request, "eval_pipelines", "combinedeval")
    if ma is None:
        return JsonResponse({"error": "unknown resource"}, status=404)
    obj = ma.get_queryset(request).select_related("dataset").filter(pk=pk).first()
    if obj is None:
        return JsonResponse({"error": "unknown eval"}, status=404)
    try:
        return JsonResponse(merged_split(obj, _iou_param(request)))
    except (OSError, ValueError) as exc:
        return JsonResponse({"parts": {}, "error": f"could not split: {exc}"})


@api_view
@require_GET
def dataset_eval_buckets(request, pk):
    _model, ma = _model_admin(request, "eval_pipelines", "combinedeval")
    if ma is None:
        return JsonResponse({"error": "unknown resource"}, status=404)
    obj = ma.get_queryset(request).select_related("dataset").filter(pk=pk).first()
    if obj is None:
        return JsonResponse({"error": "unknown eval"}, status=404)
    try:
        return JsonResponse(bucket_split(obj, request.GET.get("dim", ""), request.GET.get("part", ""), _iou_param(request)))
    except (OSError, ValueError) as exc:
        return JsonResponse({"buckets": [], "error": f"could not slice: {exc}"})


@api_view
@require_GET
def dataset_eval_at_iou(request, pk):
    _model, ma = _model_admin(request, "eval_pipelines", "combinedeval")
    if ma is None:
        return JsonResponse({"error": "unknown resource"}, status=404)
    obj = ma.get_queryset(request).select_related("dataset").filter(pk=pk).first()
    if obj is None:
        return JsonResponse({"error": "unknown eval"}, status=404)
    iou = _iou_param(request)
    if iou is None:
        return JsonResponse({"error": "give ?iou="}, status=400)
    try:
        return JsonResponse(whole_at_iou(obj, iou))
    except (OSError, ValueError) as exc:
        return JsonResponse({"error": f"could not re-score: {exc}"})


@api_view
@require_GET
def dataset_eval_bucket_images(request, pk):
    _model, ma = _model_admin(request, "eval_pipelines", "combinedeval")
    if ma is None:
        return JsonResponse({"error": "unknown resource"}, status=404)
    obj = ma.get_queryset(request).select_related("dataset").filter(pk=pk).first()
    if obj is None:
        return JsonResponse({"error": "unknown eval"}, status=404)
    try:
        return JsonResponse(bucket_images(obj, request.GET.get("dim", ""), request.GET.get("bucket", "")))
    except (OSError, ValueError) as exc:
        return JsonResponse({"error": f"could not list images: {exc}"})


@api_view
@require_GET
def dataset_eval_frame(request, pk):
    _model, ma = _model_admin(request, "eval_pipelines", "combinedeval")
    if ma is None:
        return JsonResponse({"error": "unknown resource"}, status=404)
    obj = ma.get_queryset(request).select_related("dataset", "trained_model").filter(pk=pk).first()
    if obj is None:
        return JsonResponse({"error": "unknown eval"}, status=404)
    try:
        return JsonResponse(frame_verdicts(obj, request.GET.get("name", "")))
    except (OSError, ValueError) as exc:
        return JsonResponse({"error": f"could not read the eval: {exc}"})


@api_view
@require_GET
def vlm_run_parts(request, pk):
    _model, ma = _model_admin(request, "vlm", "vlmdatasetrun")
    if ma is None:
        return JsonResponse({"error": "unknown resource"}, status=404)
    run = ma.get_queryset(request).filter(pk=pk).first()
    if run is None:
        return JsonResponse({"error": "unknown run"}, status=404)
    try:
        return JsonResponse(vlm_merged_split(run))
    except (OSError, ValueError) as exc:
        return JsonResponse({"parts": {}, "error": f"could not split: {exc}"})


urlpatterns = [
    path("dataset-evals/<str:pk>/parts", dataset_eval_parts),
    path("dataset-evals/<str:pk>/buckets", dataset_eval_buckets),
    path("dataset-evals/<str:pk>/at-iou", dataset_eval_at_iou),
    path("dataset-evals/<str:pk>/bucket-images", dataset_eval_bucket_images),
    path("dataset-evals/<str:pk>/frame", dataset_eval_frame),
    path("vlm-dataset-runs/<int:pk>/parts", vlm_run_parts),
    path("related-metrics/<str:by>/<int:pk>", related_metrics),
    path("video-evals/<int:pk>/metrics", video_eval_metrics),
    path("video-evals/<int:pk>/parts", video_eval_parts),
    path("video-evals/<int:pk>/buckets", video_eval_buckets),
    path("video-evals/<int:pk>/at-iou", video_eval_at_iou),
    path("video-evals/<int:pk>/at-rule", video_eval_at_rule),
    path("video-evals/<int:pk>/at-fa-rate", video_eval_at_fa_rate),
]
