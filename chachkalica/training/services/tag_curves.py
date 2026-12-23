"""Tag analytics as curves rather than buckets.

:mod:`training.services.tag_analytics` answers "how good is the model on this
slice" for slices that are named values: an annotator's answer, or a measured
tag cut into low/medium/high. Terciles are honest but coarse -- three points
cannot show *where* recall falls off as boxes shrink, or whether "dark" is a
cliff or a slope -- and the cut points are the eval's own, so "high" on one
dataset is not "high" on another.

This module draws the same metrics as continuous functions instead:

* **over a measure's raw value** -- recall against box size, mAP50 against
  brightness, F1 against person size -- by cutting the sorted measure into
  separate bins of equal population, as many as the data affords. Every point
  is scored over the same number of frames, boxes or people, so no point is
  noisier than its neighbours; a small eval gets fewer, wider bins rather than
  a curve made of near-identical overlapping ones. Each proportion carries a
  Wilson 95% interval so a reader can see where the curve is data and where it
  is a guess. A measure with only a handful of distinct values (crowding,
  usually) gets one point per value instead: a bin would straddle two integers
  and invent a value between them.
* **over confidence** -- precision, recall and F1 at every threshold, the
  per-class precision-recall curves AP integrates, and the score and IoU
  distributions behind them. The match table already holds every prediction
  down to its score floor, so the whole sweep is a cumulative sum.

The one property everything here leans on is the one ``tag_analytics`` leans
on: matching is per image, so a prediction's verdict at a given IoU does not
depend on which *other* images are in the slice. Verdicts are therefore
computed once per table and cached; a bin or a threshold is a mask and a
``cumsum`` over them, not a re-match.
"""

from __future__ import annotations

import math

import numpy as np

from training.services import box_geometry, local_quality
from training.services import tag_analytics as ta

#: Most points per measure curve. Enough to read a shape on a large eval.
CURVE_POINTS = 32

#: Fewest entries a bin is scored over. A smaller eval gets fewer, wider bins
#: rather than thinner ones: a point scored over three boxes is a coin flip
#: with a decimal point on it, and its interval band will say so anyway.
MIN_BIN = 10

#: At or below this many distinct values a measure is drawn one point per value.
DISCRETE_MAX = 12

#: Confidence sweep resolution, and a coarser one for people, where every
#: point is a full per-person scoring rather than a lookup into a cumsum.
THRESHOLD_POINTS = 81
PERSON_THRESHOLD_POINTS = 21

HIST_BINS = 36
#: Precision-recall curves are downsampled to this many vertices per class; a
#: raw curve over a million predictions would be a megabyte of JSON per line.
PR_POINTS = 240

#: Most values of one tag drawn on a single threshold chart. Past eight the
#: categorical palette runs out, and a ninth colour would be a guess.
MAX_OVERLAY_VALUES = 8

#: Measures that span orders of magnitude, drawn on a log axis: a 10 px box
#: and a 20 px one are as different as 100 px and 200 px.
LOG_SCALE_TAGS = {*ta.BOX_SHAPE_TAGS, ta.PERSON_SIZE_TAG}
# Sizes in model-input pixels span orders of magnitude just as frame pixels do.
LOG_SCALE_TAGS |= set(box_geometry.LOG_KEYS)
LOG_SCALE_TAGS |= {local_quality.tag_name(key) for key in local_quality.LOG_KEYS}

#: Most boxes drawn on the width x height scatter. Past this the dots are a
#: solid smear and the page a megabyte heavier; a fixed sample keeps the shape.
SHAPE_POINTS = 4000

#: What a measure curve can plot, per population -- the same honesty rules as
#: the tables: a box population has no precision, so it is not offered here.
CURVE_METRICS = {
    "frame": [("map50", "mAP50"), ("recall", "recall"),
              ("precision", "precision"), ("f1", "F1")],
    "box": [("recall", "recall"), ("mean_iou", "mean IoU of found boxes"),
            ("mean_score", "mean confidence of found boxes")],
    "person": [("f1", "F1"), ("recall", "recall"), ("precision", "precision"),
               ("specificity", "specificity")],
}


def _curve_metrics(kind: str, table: ta.MatchTable) -> list:
    """CURVE_METRICS for ``kind``, mAP labelled for the IoU it is scored at."""
    return [(key, ta.iou_label(table) if key == "map50" else label)
            for key, label in CURVE_METRICS[kind]]


class UnknownCurve(ValueError):
    """The named tag has no raw measure to draw a curve of."""


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------


def _num(value) -> float | None:
    """A JSON-safe float: None for undefined, rounded so payloads stay small."""
    if value is None:
        return None
    value = float(value)
    return round(value, 5) if math.isfinite(value) else None


def _nums(values) -> list:
    return [_num(value) for value in np.asarray(values, dtype=np.float64)]


def wilson(hits: float, n: float, z: float = 1.96) -> tuple[float | None, float | None]:
    """Wilson score interval for a proportion -- well behaved at 0, 1 and small n.

    The normal approximation (p +- z*sqrt(p(1-p)/n)) collapses to zero width at
    a recall of exactly 1.0 over five boxes, which is the point that most needs
    a wide band.
    """
    if n <= 0:
        return None, None
    p = hits / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def _rate(hits, n) -> dict:
    low, high = wilson(hits, n)
    return {"value": _num(hits / n) if n else None, "low": _num(low), "high": _num(high)}


def _primary(table: ta.MatchTable) -> float:
    return table.primary_iou


def _op_verdicts(table: ta.MatchTable) -> np.ndarray:
    """1.0 per operating-set row that is a true positive at the primary IoU."""
    key = ("op_tp", _primary(table))
    if key not in table.cache:
        table.cache[key] = ta._true_positives(table.op_iou, table.op_gt, _primary(table))
    return table.cache[key]


def _ap_verdicts(table: ta.MatchTable) -> np.ndarray:
    """The same over the AP set. ``pred_gt`` only ever names a same-class box,
    so one pass over every class at once gives each class's own verdicts."""
    key = ("ap_tp", _primary(table))
    if key not in table.cache:
        table.cache[key] = ta._true_positives(table.pred_iou, table.pred_gt, _primary(table))
    return table.cache[key]


def _class_rows(table: ta.MatchTable) -> dict[int, np.ndarray]:
    """AP-set row positions per class, in descending-score order."""
    key = ("class_rows",)
    if key not in table.cache:
        table.cache[key] = {class_id: np.nonzero(table.pred_class == class_id)[0]
                            for class_id in sorted(table.classes)}
    return table.cache[key]


# --------------------------------------------------------------------------
# One point: a population scored the cheap way
# --------------------------------------------------------------------------


def _frame_point(table: ta.MatchTable, image_mask: np.ndarray, cut: float) -> dict:
    """mAP50 and micro precision/recall/F1 for a set of images.

    The same numbers :func:`ta.image_slice_metrics` reports (it checks itself
    against the trainer), minus mAP50-95: ten IoU thresholds per point per
    class is the difference between a curve that loads and one that does not.
    """
    keep_gt = image_mask[table.gt_image]
    gt_classes = table.gt_class[keep_gt]
    gt_total = int(np.count_nonzero(keep_gt))

    op_keep = image_mask[table.op_image]
    above = table.op_score[op_keep] >= cut
    predictions = int(np.count_nonzero(above))
    hits = float(_op_verdicts(table)[op_keep][above].sum())

    ap_tp = _ap_verdicts(table)
    aps = []
    for class_id, rows in _class_rows(table).items():
        class_gt = int(np.count_nonzero(gt_classes == class_id))
        if not class_gt:
            continue
        verdicts = ap_tp[rows[image_mask[table.pred_image[rows]]]]
        cumulative = np.cumsum(verdicts)
        precision_curve = cumulative / np.arange(1, cumulative.size + 1)
        aps.append(ta._average_precision(cumulative / class_gt, precision_curve))

    precision = _rate(hits, predictions)
    recall = _rate(hits, gt_total)
    f1 = (ta._f1(precision["value"], recall["value"])
          if precision["value"] is not None and recall["value"] is not None else None)
    return {
        "images": int(np.count_nonzero(image_mask)), "gt": gt_total,
        "predictions": predictions,
        "map50": {"value": _num(np.mean(aps)) if aps else None, "low": None, "high": None},
        "precision": precision, "recall": recall,
        "f1": {"value": _num(f1), "low": None, "high": None},
    }


def _box_point(table: ta.MatchTable, members: np.ndarray, cut: float) -> dict:
    """Recall, and how well the found boxes were found, for a set of gt rows."""
    score, iou = ta.gt_claims(table, _primary(table))
    found = score[members] >= cut
    hits = int(np.count_nonzero(found))
    return {
        "gt": int(members.size), "found": hits,
        "recall": _rate(hits, members.size),
        "mean_iou": {"value": _num(iou[members][found].mean()) if hits else None,
                     "low": None, "high": None},
        "mean_score": {"value": _num(score[members][found].mean()) if hits else None,
                       "low": None, "high": None},
    }


def _person_point(table: ta.MatchTable, persons, person_mask: np.ndarray, cut: float) -> dict:
    metrics = ta.person_slice_metrics(table, persons, person_mask, cut)
    hit, miss = metrics["hit"], metrics["miss"]
    false_alarm, reject = metrics["false_alarm"], metrics["correct_reject"]
    f1 = metrics["f1"] if metrics["has_positives"] else None
    return {
        "persons": metrics["persons"],
        "precision": _rate(hit, hit + false_alarm),
        "recall": _rate(hit, hit + miss),
        "specificity": _rate(reject, reject + false_alarm),
        "f1": {"value": _num(f1), "low": None, "high": None},
    }


# --------------------------------------------------------------------------
# Measure curves
# --------------------------------------------------------------------------


def _bins(values: np.ndarray, valid: np.ndarray):
    """``(mode, [(x, lo, hi, member indices)])`` along a sorted measure.

    ``discrete``: one group per distinct value. ``bins``: the sorted values cut
    into separate, equal-population bins -- as many as hold ``MIN_BIN`` each, up
    to ``CURVE_POINTS`` -- each placed at its median, so the curve's x is a real
    measured value and never an interpolated one. Separate rather than sliding
    windows: on a small eval a sliding window has to hold most of the data, so
    every point is nearly the same population and the curve collapses to a
    stub at the median.
    """
    indices = np.nonzero(valid)[0]
    if not indices.size:
        return "empty", []
    order = indices[np.argsort(values[indices], kind="mergesort")]
    sorted_values = values[order]
    distinct = np.unique(sorted_values)

    if distinct.size <= DISCRETE_MAX:
        groups = []
        for value in distinct:
            members = order[sorted_values == value]
            groups.append((float(value), float(value), float(value), members))
        return "discrete", groups

    count = order.size
    bins = max(1, min(CURVE_POINTS, count // MIN_BIN))
    groups = []
    for members, bin_values in zip(np.array_split(order, bins),
                                   np.array_split(sorted_values, bins)):
        groups.append((float(np.median(bin_values)), float(bin_values[0]),
                       float(bin_values[-1]), members))
    return "bins", groups


def _hist_edges(values: np.ndarray, log: bool) -> np.ndarray:
    """Bin edges for a continuous measure's distribution; empty if none can be drawn.

    On a log axis the edges cover only the positive values -- a zero has no
    place on it, and the caller counts those as excluded.
    """
    if log:
        values = values[values > 0]
    if not values.size:
        return np.zeros(0)
    low, high = float(values.min()), float(values.max())
    if high > low:
        return np.geomspace(low, high, HIST_BINS + 1) if log else np.linspace(low, high, HIST_BINS + 1)
    return np.array([low * 0.9, low * 1.1]) if log else np.array([low - 0.5, low + 0.5])


def _histogram(values: np.ndarray, log: bool, discrete: bool) -> dict:
    """The measure's own distribution, on the same axis as its curve."""
    if not values.size:
        return {"edges": [], "counts": [], "excluded": 0}
    if discrete:
        distinct, counts = np.unique(values, return_counts=True)
        return {"values": _nums(distinct), "counts": counts.tolist(), "excluded": 0}
    excluded = int(np.count_nonzero(values <= 0)) if log else 0
    edges = _hist_edges(values, log)
    if not edges.size:
        return {"edges": [], "counts": [], "excluded": excluded}
    counts, edges = np.histogram(values[values > 0] if log else values, bins=edges)
    return {"edges": _nums(edges), "counts": counts.tolist(), "excluded": excluded}


def _x_format(definition: ta.TagDefinition) -> str:
    """How a measure's x reads on the page: ``px``, ``fraction`` or plain."""
    if definition.x_format:
        return definition.x_format
    return "fraction" if definition.name in LOG_SCALE_TAGS else ""


def curve_tags(index: ta.TagIndex) -> list[dict]:
    """Every usable tag that carries a raw measure, i.e. can be drawn as a curve."""
    return [{
        "name": definition.name, "label": definition.display, "kind": definition.kind,
        "unit": definition.unit,
        "scale": "log" if definition.name in LOG_SCALE_TAGS else "linear",
        "x_format": _x_format(definition),
        "metrics": CURVE_METRICS[definition.kind],
    } for definition in index.tags
        if definition.usable and definition.raw is not None]


def _score_members(table, index, kind, members, cut) -> dict:
    if kind == "frame":
        mask = np.zeros(table.num_images, dtype=bool)
        mask[members] = True
        return _frame_point(table, mask, cut)
    if kind == "box":
        return _box_point(table, members, cut)
    mask = np.zeros(index.persons.count, dtype=bool)
    mask[members] = True
    return _person_point(table, index.persons, mask, cut)


def measure_curve(table: ta.MatchTable, index: ta.TagIndex, name: str,
                  score_cut: float | None = None) -> dict:
    """One measured tag's metrics as a function of the measure itself."""
    definition = index.tag(name)
    if definition is None or definition.raw is None or not definition.usable:
        raise UnknownCurve(f"{name} has no measured values to draw")

    kind = definition.kind
    cut = ta.resolve_score_cut(table, score_cut)
    values, valid = definition.raw, definition.raw_valid
    log = name in LOG_SCALE_TAGS
    mode, groups = _bins(values, valid)

    # A box-shape point also says what its boxes typically look like: a size
    # alone cannot tell a thin box from a square one.
    sides = None
    if name in ta.BOX_SHAPE_TAGS:
        width, height = index.tag(ta.BOX_WIDTH_TAG), index.tag(ta.BOX_HEIGHT_TAG)
        if width is not None and height is not None and width.raw is not None:
            sides = (width.raw, height.raw)

    points = []
    for x, low, high, members in groups:
        point = {"x": _num(x), "lo": _num(low), "hi": _num(high),
                 "n": int(members.size),
                 **_score_members(table, index, kind, members, cut)}
        if sides is not None and members.size:
            point["w"] = _num(np.median(sides[0][members]))
            point["h"] = _num(np.median(sides[1][members]))
        points.append(point)

    # The whole population, measured or not, as the reference every point is
    # read against -- the same "vs all" the tables use.
    population = {"frame": table.num_images, "box": table.num_gt,
                  "person": index.persons.count if index.persons else 0}[kind]
    overall = _score_members(table, index, kind, np.arange(population), cut)

    result = {
        "name": name, "label": definition.display, "kind": kind,
        "unit": definition.unit, "scale": "log" if log else "linear",
        "mode": mode, "x_format": _x_format(definition),
        "bins": len(groups) if mode == "bins" else None,
        "bin_size": int(groups[0][3].size) if mode == "bins" else None,
        "points": points, "overall": overall,
        "distribution": _histogram(values[valid], log, mode == "discrete"),
        "cuts": [{**cut_row, "min": _num(cut_row["min"]), "max": _num(cut_row["max"])}
                 for cut_row in definition.cuts],
        "metrics": _curve_metrics(kind, table),
        "measured": int(np.count_nonzero(valid)), "total": int(definition.total),
        "score_cut": cut, "caution": definition.caution,
        "companion": None,
    }
    if name == ta.BOX_SIZE_TAG:
        pixels = (index.frame_w, index.frame_h) if result["x_format"] == "px" else None
        result["companion"] = _prediction_size_precision(table, cut, pixels)
    return result


# --------------------------------------------------------------------------
# What sits in one bin
# --------------------------------------------------------------------------


def _hist_members(values: np.ndarray, valid: np.ndarray, log: bool, discrete: bool,
                  bar: int) -> tuple[np.ndarray, float, float]:
    """Entries under one bar of :func:`_histogram`, with the bar's own bounds.

    Recomputed from the same edges rather than taken from the page's rounded
    copy, so a bar holds exactly the entries it counted: ``np.histogram`` bins
    are half open except the last, and a range sent back from JavaScript would
    double-count every value sitting on an edge.
    """
    indices = np.nonzero(valid)[0]
    measured = values[indices]
    if discrete:
        distinct = np.unique(measured)
        if not 0 <= bar < distinct.size:
            raise UnknownCurve(f"no bar {bar}")
        value = float(distinct[bar])
        return indices[measured == value], value, value
    edges = _hist_edges(measured, log)
    if not 0 <= bar < edges.size - 1:
        raise UnknownCurve(f"no bar {bar}")
    low, high = float(edges[bar]), float(edges[bar + 1])
    inside = (measured >= low) & ((measured < high) if bar < edges.size - 2 else (measured <= high))
    return indices[inside], low, high


def _frame_items(table: ta.MatchTable, members: np.ndarray, cut: float) -> list[dict]:
    score, _iou = ta.gt_claims(table, _primary(table))
    missed = np.bincount(table.gt_image[score < cut], minlength=table.num_images)
    boxes = np.bincount(table.gt_image, minlength=table.num_images)
    false_alarm = (table.op_score >= cut) & (_op_verdicts(table) == 0)
    false_positives = np.bincount(table.op_image[false_alarm], minlength=table.num_images)
    return [{
        "image": table.images[image], "gt": int(boxes[image]),
        "missed": int(missed[image]), "false_positives": int(false_positives[image]),
        "errors": int(missed[image] + false_positives[image]),
    } for image in members.tolist()]


def _box_items(table: ta.MatchTable, members: np.ndarray, cut: float) -> list[dict]:
    score, _iou = ta.gt_claims(table, _primary(table))
    items = []
    for row in members.tolist():
        found = bool(score[row] >= cut)
        class_id = int(table.gt_class[row])
        items.append({
            "image": table.images[int(table.gt_image[row])], "gt_row": int(table.gt_row[row]),
            "class": table.classes.get(class_id, str(class_id)),
            "found": found, "errors": 0 if found else 1,
        })
    return items


def _prediction_items(table: ta.MatchTable, members: np.ndarray, cut: float) -> list[dict]:
    """One entry per operating prediction; ``box`` is its normalized xyxy where
    the table recorded one, else the tile falls back to the whole frame."""
    verdicts = _op_verdicts(table)
    position = np.full(table.op_score.size, -1, dtype=np.int64)
    position[table.op_geom_row] = np.arange(table.op_geom_row.size)
    items = []
    for row in members.tolist():
        class_id = int(table.op_class[row])
        where = int(position[row])
        right = bool(verdicts[row])
        items.append({
            "image": table.images[int(table.op_image[row])],
            "box": _nums(table.op_geom_box[where]) if where >= 0 else None,
            "class": table.classes.get(class_id, str(class_id)),
            "score": _num(table.op_score[row]),
            "found": right, "errors": 0 if right else 1,
        })
    return items


def _person_items(table: ta.MatchTable, persons, members: np.ndarray, cut: float) -> list[dict]:
    """One entry per person, with how many of their per-class decisions went wrong."""
    missed = np.zeros(persons.count, dtype=np.int64)
    false_alarms = np.zeros(persons.count, dtype=np.int64)
    for class_id in ta.scored_class_ids(table, persons):
        gt_has = ta._presence(table, persons, class_id, "gt")
        pred_has = ta._presence(table, persons, class_id, "pred", cut)
        missed += gt_has & ~pred_has
        false_alarms += ~gt_has & pred_has
    return [{
        "image": table.images[int(persons.image[person])],
        "box": _nums(persons.box[person]),
        "missed": int(missed[person]), "false_alarms": int(false_alarms[person]),
        "errors": int(missed[person] + false_alarms[person]),
    } for person in members.tolist()]


#: Entries per page of a bin's members. A bin on a large eval holds thousands;
#: the page asks for more as it is scrolled through.
MEMBERS_PAGE = 60


def _members_page(table: ta.MatchTable, index: ta.TagIndex, kind: str, members: np.ndarray,
                  values: np.ndarray | None, cut: float, errors_only: bool,
                  offset: int, limit: int) -> dict:
    """One page of a population's entries, worst first.

    Worst first because those are what a dip is made of; within a tie in the
    order of the measure (when there is one) and otherwise of the frame name.
    Each entry carries ``ref`` -- its position in the population the masks
    index -- so :func:`member_tags` can say what else is known about it.
    """
    if kind == "frame":
        items = _frame_items(table, members, cut)
    elif kind == "box":
        items = _box_items(table, members, cut)
    elif kind == "prediction":
        items = _prediction_items(table, members, cut)
    else:
        items = _person_items(table, index.persons, members, cut)
    for item, member in zip(items, members.tolist()):
        item["ref"] = int(member)
        item["value"] = _num(values[member]) if values is not None else None
    items.sort(key=lambda item: (-item["errors"],
                                 item["value"] if item["value"] is not None else 0.0,
                                 item["image"]))

    with_errors = sum(1 for item in items if item["errors"])
    if errors_only:
        items = [item for item in items if item["errors"]]
    offset = max(0, int(offset))
    return {
        "kind": kind, "score_cut": cut,
        "total": int(members.size), "errors": with_errors, "matching": len(items),
        "offset": offset, "items": items[offset:offset + max(1, int(limit))],
    }


def measure_members(table: ta.MatchTable, index: ta.TagIndex, name: str, *,
                    point: int | None = None, bar: int | None = None,
                    errors_only: bool = False, offset: int = 0,
                    limit: int = MEMBERS_PAGE, score_cut: float | None = None) -> dict:
    """The frames, boxes or people behind one curve point or one histogram bar.

    ``point`` indexes :func:`measure_curve`'s points and ``bar`` its
    distribution, so either one names exactly the population that was counted
    or scored there.
    """
    definition = index.tag(name)
    if definition is None or definition.raw is None or not definition.usable:
        raise UnknownCurve(f"{name} has no measured values to look inside")
    values, valid = definition.raw, definition.raw_valid
    mode, groups = _bins(values, valid)
    if point is not None:
        if not 0 <= point < len(groups):
            raise UnknownCurve(f"no point {point}")
        _x, low, high, members = groups[point]
    elif bar is not None:
        members, low, high = _hist_members(values, valid, name in LOG_SCALE_TAGS,
                                           mode == "discrete", bar)
    else:
        raise UnknownCurve("name a point or a bar to look inside")

    page = _members_page(table, index, definition.kind, members, values,
                         ta.resolve_score_cut(table, score_cut), errors_only, offset, limit)
    page.update({
        "name": name, "label": definition.display, "x_format": _x_format(definition),
        "scale": "log" if name in LOG_SCALE_TAGS else "linear", "mode": mode,
        "lo": _num(low), "hi": _num(high),
    })
    return page


def slice_members(table: ta.MatchTable, index: ta.TagIndex, clauses, *,
                  errors_only: bool = False, offset: int = 0,
                  limit: int = MEMBERS_PAGE, score_cut: float | None = None) -> dict:
    """The entries behind one table row or cell: the same clauses it was scored on.

    Resolved by :func:`ta.resolve_clauses`, so a row of a breakdown, a cell of a
    cross-tab and a hand-built slice all show exactly the population their
    numbers came from.
    """
    image_mask, gt_mask, person_mask, kind = ta.resolve_clauses(table, index, clauses)
    mask = {"frame": image_mask, "box": gt_mask, "person": person_mask}[kind]
    # A single measured clause still has its number: worth sorting by.
    values, measured = None, None
    if len(clauses) == 1:
        definition = index.tag(clauses[0][0])
        if definition is not None and definition.raw is not None and definition.kind == kind:
            values, measured = definition.raw, definition
    page = _members_page(table, index, kind, np.nonzero(mask)[0], values,
                         ta.resolve_score_cut(table, score_cut), errors_only, offset, limit)
    page["clauses"] = [list(clause) for clause in clauses]
    if measured is not None:
        page.update({"x_format": _x_format(measured),
                     "scale": "log" if measured.name in LOG_SCALE_TAGS else "linear"})
    return page


#: The per-person confusion cells, plus "labelled" (the labels say yes,
#: whatever the model said) -- what each People table cell counts.
PERSON_OUTCOMES = ("hit", "miss", "false_alarm", "correct_reject", "labelled")

#: The Boxes-on-nobody columns: every box of the class, those on nobody (and
#: of those, found and missed), and those in frames the pass never measured.
ORPHAN_GROUPS = ("gt", "on_nobody", "found", "missed", "unmeasured")


def _class_list(table: ta.MatchTable, persons, class_id: int | None) -> list[int]:
    scored = ta.scored_class_ids(table, persons)
    if class_id is None:
        return scored
    if class_id not in scored:
        raise UnknownCurve(f"class {class_id} is not scored per person")
    return [class_id]


def person_outcome_members(table: ta.MatchTable, index: ta.TagIndex, outcome: str,
                           class_id: int | None = None, *, errors_only: bool = False,
                           offset: int = 0, limit: int = MEMBERS_PAGE,
                           score_cut: float | None = None) -> dict:
    """The people behind one cell of the per-person confusion, overall or per class.

    The confusion counts person-class decisions, so with no class a person is
    listed once if *any* scored class landed them in that cell -- the count
    above the cell can be larger than the people listed.
    """
    persons = index.persons
    if persons is None or not persons.count:
        raise UnknownCurve("this eval has no people to look inside")
    if outcome not in PERSON_OUTCOMES:
        raise UnknownCurve(f"unknown outcome {outcome!r}")
    cut = ta.resolve_score_cut(table, score_cut)
    mask = np.zeros(persons.count, dtype=bool)
    for each in _class_list(table, persons, class_id):
        gt_has = ta._presence(table, persons, each, "gt")
        pred_has = ta._presence(table, persons, each, "pred", cut)
        mask |= {"hit": gt_has & pred_has, "miss": gt_has & ~pred_has,
                 "false_alarm": ~gt_has & pred_has, "correct_reject": ~gt_has & ~pred_has,
                 "labelled": gt_has}[outcome]
    page = _members_page(table, index, "person", np.nonzero(mask)[0], None, cut,
                         errors_only, offset, limit)
    page.update({"outcome": outcome, "class_id": class_id})
    return page


def orphan_members(table: ta.MatchTable, index: ta.TagIndex, group: str,
                   class_id: int | None = None, *, errors_only: bool = False,
                   offset: int = 0, limit: int = MEMBERS_PAGE) -> dict:
    """The boxes behind one cell of Boxes on nobody, split exactly as
    :func:`ta.person_orphans` splits them -- at the eval's own confidence,
    which is the one that table is printed at."""
    persons = index.persons
    if persons is None:
        raise UnknownCurve("this eval has no people, so no box is on nobody")
    if group not in ORPHAN_GROUPS:
        raise UnknownCurve(f"unknown group {group!r}")
    measured = persons.measured_mask[table.gt_image]
    score, _iou = ta.gt_claims(table, _primary(table))
    found = score >= table.score_threshold
    on_nobody = (persons.gt_person < 0) & measured
    mask = {"gt": np.ones(table.num_gt, dtype=bool), "on_nobody": on_nobody,
            "found": on_nobody & found, "missed": on_nobody & ~found,
            "unmeasured": (persons.gt_person < 0) & ~measured}[group]
    mask = mask & np.isin(table.gt_class, _class_list(table, persons, class_id))
    page = _members_page(table, index, "box", np.nonzero(mask)[0], None,
                         table.score_threshold, errors_only, offset, limit)
    page.update({"group": group, "class_id": class_id})
    return page


def _held(masks, key, ref: int) -> bool:
    """Whether row ``ref`` carries ``key``, read without making the whole mask."""
    if ref < 0:
        return False
    try:
        return bool(ta.mask_rows(masks, key, ref))
    except IndexError:
        return False


def _values_at(index: ta.TagIndex, kind: str, ref: int) -> list[dict]:
    masks = {"frame": index.image_masks, "box": index.gt_masks,
             "person": index.person_masks}[kind]
    out = []
    for definition in index.tags:
        if definition.kind != kind or not definition.usable:
            continue
        held = [value for value in definition.values
                if (definition.name, value) in masks
                and _held(masks, (definition.name, value), ref)]
        if held:
            out.append({"tag": definition.display, "value": ", ".join(held), "scope": kind,
                        "name": definition.name, "source": definition.source,
                        "widget": definition.widget})
    return out


def member_tags(table: ta.MatchTable, index: ta.TagIndex, kind: str, ref: int) -> list[dict]:
    """``[{"tag", "value", "scope"}]`` -- every value one frame, box or person carries.

    Box entries also carry ``row`` and ``class``: the box they describe.

    Read off the same masks the tables slice by, so what the preview says an
    entry is and the row it was counted in can never disagree. A box or a
    person also lists its frame's tags after its own: the frame is part of
    what the box is.
    """
    population = {"frame": table.num_images, "box": table.num_gt,
                  "person": index.persons.count if index.persons else 0,
                  "prediction": table.op_score.size}.get(kind)
    if population is None or not 0 <= ref < population:
        raise UnknownCurve(f"no {kind} {ref}")
    if kind == "prediction":
        # A prediction carries no tags of its own; what it sits in does.
        return _values_at(index, "frame", int(table.op_image[ref]))
    own = _values_at(index, kind, ref)
    if kind == "box":
        for entry in own:
            entry.update(_box_ref(table, ref))
    if kind == "frame":
        # A frame lists its boxes' tags too, each tied to the box it is about,
        # so a frame view shows everything the VLM was asked about it.
        for box in np.nonzero(table.gt_image == ref)[0].tolist():
            where = _box_ref(table, box)
            own += [{**entry, **where} for entry in _values_at(index, "box", box)]
        return own
    image = int(table.gt_image[ref] if kind == "box" else index.persons.image[ref])
    return own + _values_at(index, "frame", image)


def _box_ref(table: ta.MatchTable, box: int) -> dict:
    """Which box a box tag belongs to: its label-file row and class."""
    class_id = int(table.gt_class[box])
    return {"row": int(table.gt_row[box]), "class": table.classes.get(class_id, str(class_id))}


def box_shape(table: ta.MatchTable, index: ta.TagIndex, score_cut: float | None = None) -> dict:
    """Every labelled box at its width and height, found or missed.

    The view a size curve cannot give: whether misses cluster at small boxes,
    at thin ones, at wide ones. Found means claimed at the eval's IoU at or
    above the confidence cut -- the same rule as recall everywhere else.
    """
    width, height = index.tag(ta.BOX_WIDTH_TAG), index.tag(ta.BOX_HEIGHT_TAG)
    if width is None or width.raw is None or not width.usable:
        raise UnknownCurve("box width and height are not available on this eval")
    cut = ta.resolve_score_cut(table, score_cut)
    primary = _primary(table)
    claim_score, _iou = ta.gt_claims(table, primary)
    found = claim_score >= cut
    valid = width.raw_valid & (width.raw > 0) & (height.raw > 0)
    rows = np.nonzero(valid)[0]
    total = int(rows.size)
    if total > SHAPE_POINTS:
        # Fixed seed: the same eval draws the same dots on every visit.
        rows = np.sort(np.random.default_rng(0).choice(rows, SHAPE_POINTS, replace=False))
    names = table.classes
    return {
        "x_format": width.x_format, "iou": primary, "score_cut": cut,
        "total": total, "shown": int(rows.size),
        "found": int(np.count_nonzero(found[valid])),
        "boxes": [{"w": _num(width.raw[row]), "h": _num(height.raw[row]),
                   "found": bool(found[row]),
                   "class": names.get(int(table.gt_class[row]), str(int(table.gt_class[row])))}
                  for row in rows],
    }


def _prediction_size_precision(table: ta.MatchTable, cut: float,
                               pixels: tuple | None = None) -> dict | None:
    """Precision against the *predicted* box's own size.

    The other half of the box-size story. A false positive carries no tags, so
    it can never be put in a ground-truth size bucket -- but it does have a
    size of its own, and "the model's tiny boxes are mostly wrong" is a real
    finding the recall curve cannot show. Needs prediction geometry (match
    table v3), which is only written at and above the operating confidence.

    ``pixels`` is each image's ``(width, height)`` when the recall curve it sits
    beside is in pixels; a prediction on a frame of unknown size is then left
    out rather than drawn on the wrong axis.
    """
    if not table.has_prediction_geometry:
        return {"available": False,
                "detail": "This eval's match table records no prediction boxes "
                          "(it predates version 3)."}
    if cut + 1e-9 < table.geom_cut:
        return {"available": False,
                "detail": f"Prediction boxes were only stored at confidence "
                          f"≥ {table.geom_cut:g}; raise the threshold to see this."}

    rows = table.op_geom_row
    boxes = table.op_geom_box
    keep = table.op_score[rows] >= cut
    widths = np.clip(boxes[:, 2] - boxes[:, 0], 0, None)
    heights = np.clip(boxes[:, 3] - boxes[:, 1], 0, None)
    if pixels is not None:
        frame_w, frame_h = pixels
        images = table.op_image[rows]
        widths = widths * frame_w[images]
        heights = heights * frame_h[images]
        keep = keep & (frame_w[images] > 0) & (frame_h[images] > 0)
        sizes = np.round(np.sqrt(widths * heights))
    else:
        sizes = np.sqrt(widths * heights)
    verdicts = _op_verdicts(table)[rows]
    valid = keep & (sizes > 0)

    mode, groups = _bins(sizes, valid)
    points = []
    for x, low, high, members in groups:
        hits = float(verdicts[members].sum())
        points.append({"x": _num(x), "lo": _num(low), "hi": _num(high),
                       "n": int(members.size), "precision": _rate(hits, members.size)})
    return {"available": bool(points), "points": points,
            "predictions": int(np.count_nonzero(valid)),
            "detail": "" if points else "No predictions above this confidence."}


# --------------------------------------------------------------------------
# Partial detections
# --------------------------------------------------------------------------

#: Share of a prediction that must lie inside its labelled box for it to be a
#: piece of that box -- and, the other way round, the share of the labelled
#: box a prediction must cover to be drawn around it. High on purpose: a box
#: that is merely shifted overlaps a little both ways and should be neither.
PART_INSIDE = 0.8

#: Why a labelled box was missed, in the order it is tested: the first cause
#: any prediction on it shows wins, so "partial" means *some* prediction was a
#: piece of it, whatever else was also there.
MISS_CAUSES = ("partial", "oversized", "shifted", "unseen")

#: What a false positive is, against its best same-class labelled box.
#: ``duplicate`` overlaps enough to match but the box was already taken.
FALSE_POSITIVE_CAUSES = ("part_of_missed", "part_of_found", "duplicate",
                         "oversized", "shifted", "background")

#: Predicted area over labelled area, binned on a log axis: 1/64 to 8, four
#: bins per doubling. Ratios outside land in the end bins.
RATIO_EDGES = np.logspace(-6, 3, 37, base=2)


def _overlaps(table: ta.MatchTable, cut: float) -> dict:
    """Every boxed operating prediction at or above ``cut``, against its best
    same-class labelled box: how much of it lies inside that box (``inside``),
    how much of the box it covers (``cover``) and their area ratio.

    The match table keeps a labelled box's extent but not where it sits, so the
    intersection is not measured but solved for: IoU = I / (Ap + Ag - I) gives
    I = IoU (Ap + Ag) / (1 + IoU), exact for the IoU the trainer computed.
    ``valid`` is false where any of that is unknown -- no same-class box, no
    overlap at all, or a box from a record with no frame size.
    """
    rows = table.op_geom_row
    boxes = table.op_geom_box
    keep = table.op_score[rows] >= cut
    rows, boxes = rows[keep], boxes[keep]
    pred_area = (np.clip(boxes[:, 2] - boxes[:, 0], 0, None)
                 * np.clip(boxes[:, 3] - boxes[:, 1], 0, None))
    gt = table.op_gt[rows]
    iou = table.op_iou[rows]
    safe = np.where(gt >= 0, gt, 0)
    has_extent = (table.gt_w[safe] > 0) & (table.gt_h[safe] > 0) if table.num_gt else gt >= 0
    gt_area = table.gt_w[safe] * table.gt_h[safe] if table.num_gt else np.zeros(gt.size)
    valid = (gt >= 0) & (iou > 0) & (pred_area > 0) & has_extent
    with np.errstate(invalid="ignore", divide="ignore"):
        inter = iou * (pred_area + gt_area) / (1 + iou)
        inside = np.where(valid, np.clip(inter / pred_area, 0, 1), 0.0)
        cover = np.where(valid, np.clip(inter / gt_area, 0, 1), 0.0)
        ratio = np.where(valid, pred_area / np.where(valid, gt_area, 1.0), np.nan)
    return {"rows": rows, "gt": gt, "iou": iou, "valid": valid,
            "inside": inside, "cover": cover, "ratio": ratio}


def _cached_overlaps(table: ta.MatchTable, cut: float) -> dict:
    key = ("overlaps", round(float(cut), 6))
    if key not in table.cache:
        table.cache[key] = _overlaps(table, cut)
    return table.cache[key]


def _partial_verdicts(table: ta.MatchTable, cut: float, iou: float | None = None,
                      remember: bool = True) -> dict:
    """Each labelled box's miss cause and each false positive's cause, at ``cut``
    and match IoU ``iou`` (the eval's primary when not given). ``remember=False``
    skips the table cache, for grid sweeps that would otherwise fill it.

    ``gt_cause`` is -1 for a found box, else an index into MISS_CAUSES;
    ``fp_cause`` an index into FALSE_POSITIVE_CAUSES per row of ``fp_rows``
    (operating-set positions). False positives with no stored box are counted
    in ``fp_unplaced`` and nowhere else: there is nothing to say about them.
    """
    primary = _primary(table)
    threshold = primary if iou is None else float(iou)
    key = ("partials", round(float(cut), 6), round(threshold, 6))
    if key in table.cache:
        return table.cache[key]
    claim_score, _iou = ta.gt_claims(table, threshold)
    found = claim_score >= cut
    over = _cached_overlaps(table, cut)
    # Rows run in descending score, so the predictions at or above the cut are
    # a prefix -- and greedy matching of a prefix never looks past it.
    head = table.op_score.size - int(np.searchsorted(table.op_score[::-1], cut, side="left"))
    all_verdicts = (_op_verdicts(table)[:head] if threshold == primary
                    else ta._true_positives(table.op_iou[:head], table.op_gt[:head], threshold))
    verdict = all_verdicts[over["rows"]] > 0
    valid, inside, cover, ratio = over["valid"], over["inside"], over["cover"], over["ratio"]
    # Below the match IoU only: above it a box is a match or a duplicate of one.
    loose = valid & (over["iou"] < threshold)
    piece = loose & (inside >= PART_INSIDE) & (ratio < 1)
    around = loose & (cover >= PART_INSIDE) & (ratio > 1)

    # A missed box takes the most telling cause any prediction on it shows.
    unmatched = valid & ~verdict
    code = np.where(piece, 0, np.where(around, 1, 2))
    best = np.full(table.num_gt, len(MISS_CAUSES) - 1)
    np.minimum.at(best, over["gt"][unmatched], code[unmatched])
    gt_cause = np.where(found, -1, best)

    fp = ~verdict
    safe = np.where(over["gt"] >= 0, over["gt"], 0)
    gt_found = found[safe] if table.num_gt else np.zeros(safe.size, dtype=bool)
    fp_code = np.select(
        [~valid, over["iou"] >= threshold, piece & ~gt_found, piece, around],
        [5, 2, 0, 1, 3], default=4)
    false_positives = all_verdicts == 0
    all_fp = int(np.count_nonzero(false_positives))
    result = {
        "found": found, "gt_cause": gt_cause,
        "match_rows": np.nonzero(all_verdicts > 0)[0],
        "unplaced_rows": _unplaced(false_positives, over["rows"][~verdict]),
        "fp_rows": over["rows"][fp], "fp_cause": fp_code[fp],
        "fp_unplaced": all_fp - int(np.count_nonzero(fp)),
        "tp_rows": over["rows"][verdict & valid], "tp_ratio": ratio[verdict & valid],
        "piece_rows": over["rows"][fp & piece], "piece_ratio": ratio[fp & piece],
    }
    if remember:
        table.cache[key] = result
    return result


def _unplaced(false_positives: np.ndarray, placed_rows: np.ndarray) -> np.ndarray:
    """Operating rows of the false positives (a mask over a prefix of the
    operating set) that carry no stored box."""
    mask = false_positives.copy()
    mask[placed_rows] = False
    return np.nonzero(mask)[0]


#: Match IoUs the detections breakdown is scored at, for the page's slider.
IOU_GRID = np.round(np.arange(0.05, 0.951, 0.05), 2)

#: Confidences it is scored at, for the second slider; only those at or above
#: where prediction boxes were stored are kept.
CONFIDENCE_GRID = np.round(np.arange(0.05, 0.951, 0.05), 2)

#: What a prediction above the cut is, at one match IoU: a match, or one of
#: the false-positive causes.
DETECTION_CAUSES = ("match", *FALSE_POSITIVE_CAUSES)


def _detections_by_iou(table: ta.MatchTable, cut: float) -> dict:
    """Every prediction above each confidence on CONFIDENCE_GRID (plus ``cut``),
    by what it is, at each IoU on IOU_GRID. ``counts[cause]``, ``unplaced`` and
    ``recall`` are ``[confidence step][IoU step]``.

    Below the eval's own IoU this is a "what if": the trainer only ever matches
    at its thresholds. It is the same greedy matching, though -- best
    same-class box, highest score first -- so a piece that becomes a match at
    0.3 is exactly the prediction that would have been counted there.
    """
    floor = max(table.geom_cut, table.score_floor)
    cuts = sorted({float(cut), *(float(c) for c in CONFIDENCE_GRID if c + 1e-9 >= floor)})
    thresholds = sorted({*IOU_GRID.tolist(), _primary(table)})
    class_ids = [int(c) for c in sorted(table.classes)]
    counts = {class_id: {cause: [] for cause in DETECTION_CAUSES} for class_id in class_ids}
    unplaced = {class_id: [] for class_id in class_ids}
    recall = {class_id: [] for class_id in class_ids}
    gt_per_class = {class_id: int(np.count_nonzero(table.gt_class == class_id))
                    for class_id in class_ids}
    for score_cut in cuts:
        for class_id in class_ids:
            for cause in DETECTION_CAUSES:
                counts[class_id][cause].append([])
            unplaced[class_id].append([])
            recall[class_id].append([])
        for threshold in thresholds:
            verdicts = _partial_verdicts(table, score_cut, threshold,
                                         remember=score_cut == cut)
            match_class = table.op_class[verdicts["match_rows"]]
            fp_class = table.op_class[verdicts["fp_rows"]]
            unplaced_class = table.op_class[verdicts["unplaced_rows"]]
            found_class = table.gt_class[verdicts["found"]]
            for class_id in class_ids:
                counts[class_id]["match"][-1].append(int(np.count_nonzero(match_class == class_id)))
                in_class = fp_class == class_id
                for position, cause in enumerate(FALSE_POSITIVE_CAUSES):
                    counts[class_id][cause][-1].append(
                        int(np.count_nonzero(in_class & (verdicts["fp_cause"] == position))))
                unplaced[class_id][-1].append(int(np.count_nonzero(unplaced_class == class_id)))
                hits = int(np.count_nonzero(found_class == class_id))
                recall[class_id][-1].append(_num(hits / gt_per_class[class_id])
                                            if gt_per_class[class_id] else None)
    return {
        "thresholds": [_num(t) for t in thresholds], "primary": _primary(table),
        "cuts": [_num(c) for c in cuts], "cut": _num(cut),
        "causes": list(DETECTION_CAUSES),
        "per_class": [{"class_id": class_id,
                       "class_name": table.classes.get(class_id, str(class_id)),
                       "gt": gt_per_class[class_id], "counts": counts[class_id],
                       "unplaced": unplaced[class_id], "recall": recall[class_id]}
                      for class_id in class_ids],
    }


def _ratio_hist(ratios: np.ndarray) -> dict:
    ratios = ratios[np.isfinite(ratios) & (ratios > 0)]
    clipped = np.clip(ratios, RATIO_EDGES[0], RATIO_EDGES[-1])
    counts, _edges = np.histogram(clipped, bins=RATIO_EDGES)
    return {"counts": counts.tolist(), "n": int(ratios.size),
            "median": _num(np.median(ratios)) if ratios.size else None}


def partial_detections(table: ta.MatchTable, index: ta.TagIndex,
                       score_cut: float | None = None) -> dict:
    """Misses that were really boxes around part of the object, and the rest.

    A prediction covering only the slide of a pistol has IoU well under 0.5
    with the labelled pistol, so the eval books it twice -- a missed box and an
    invented one -- and neither the IoU histogram (true positives only) nor
    recall says the two were the same object. This puts them back together:
    every missed box gets a cause (a piece of it was predicted, a box around it,
    a shifted one, nothing) and every false positive the matching one, per
    class, plus the size ratio of predicted to labelled box for the boxes that
    were found and for the pieces, and the partial rate along box size.
    """
    if not table.has_prediction_geometry:
        return {"available": False,
                "detail": "This eval's match table records no prediction boxes (it "
                          "predates version 3); run Build tag analytics data to rewrite it."}
    if not table.has_geometry:
        return {"available": False,
                "detail": "This eval's match table records no labelled box sizes."}
    cut = ta.resolve_score_cut(table, score_cut)
    if cut + 1e-9 < table.geom_cut:
        return {"available": False,
                "detail": f"Prediction boxes were only stored at confidence "
                          f"≥ {table.geom_cut:g}; raise the threshold to see this."}

    verdicts = _partial_verdicts(table, cut)
    found, gt_cause = verdicts["found"], verdicts["gt_cause"]
    fp_class = table.op_class[verdicts["fp_rows"]]
    tp_class = table.op_class[verdicts["tp_rows"]]
    piece_class = table.op_class[verdicts["piece_rows"]]
    unplaced = verdicts["unplaced_rows"]

    size = index.tag(ta.BOX_SIZE_TAG)
    sized = size is not None and size.raw is not None and size.usable

    def summarize(gt_mask, fp_mask, tp_mask, piece_mask, unplaced_rows):
        gt = int(np.count_nonzero(gt_mask))
        hits = int(np.count_nonzero(found & gt_mask))
        misses = {cause: int(np.count_nonzero(gt_mask & (gt_cause == position)))
                  for position, cause in enumerate(MISS_CAUSES)}
        entry = {
            "gt": gt, "found": hits, "missed": misses,
            "false_positives": {cause: int(np.count_nonzero(fp_mask & (verdicts["fp_cause"] == position)))
                                for position, cause in enumerate(FALSE_POSITIVE_CAUSES)},
            "fp_unplaced": int(unplaced_rows.size),
            "recall": _rate(hits, gt),
            "recall_with_partial": _rate(hits + misses["partial"], gt),
            "ratio": {"found": _ratio_hist(verdicts["tp_ratio"][tp_mask]),
                      "pieces": _ratio_hist(verdicts["piece_ratio"][piece_mask])},
            "by_size": None,
        }
        if sized:
            valid = size.raw_valid & gt_mask
            mode, groups = _bins(size.raw, valid)
            entry["by_size"] = {"mode": mode, "points": [{
                "x": _num(x), "lo": _num(low), "hi": _num(high), "n": int(members.size),
                "partial": _rate(int(np.count_nonzero(gt_cause[members] == 0)), members.size),
                "recall": _rate(int(np.count_nonzero(found[members])), members.size),
                "recall_with_partial": _rate(
                    int(np.count_nonzero(found[members] | (gt_cause[members] == 0))), members.size),
            } for x, low, high, members in groups]}
        return entry

    everything = np.ones(table.num_gt, dtype=bool)
    overall = summarize(everything, np.ones(fp_class.size, dtype=bool),
                        np.ones(tp_class.size, dtype=bool), np.ones(piece_class.size, dtype=bool),
                        unplaced)
    per_class = []
    for class_id in sorted(table.classes):
        gt_mask = table.gt_class == class_id
        fp_mask = fp_class == class_id
        if not np.any(gt_mask) and not np.any(fp_mask):
            continue
        entry = summarize(gt_mask, fp_mask, tp_class == class_id, piece_class == class_id,
                          unplaced[table.op_class[unplaced] == class_id])
        entry.update({"class_id": int(class_id),
                      "class_name": table.classes.get(class_id, str(class_id))})
        per_class.append(entry)

    return {
        "available": True, "score_cut": cut, "iou": _primary(table),
        "part_inside": PART_INSIDE,
        "miss_causes": list(MISS_CAUSES), "fp_causes": list(FALSE_POSITIVE_CAUSES),
        "ratio_edges": _nums(RATIO_EDGES),
        "size": ({"label": size.display, "unit": size.unit, "x_format": _x_format(size),
                  "scale": "log"} if sized else None),
        "overall": overall, "per_class": per_class,
        "by_iou": _detections_by_iou(table, cut),
    }


#: ``miss:<cause>`` and ``found`` name labelled boxes; ``fp:<cause>`` the
#: frames holding a false positive of that cause, ``fp:match`` those holding a
#: match.
PARTIAL_GROUPS = ("found", *(f"miss:{cause}" for cause in MISS_CAUSES),
                  *(f"fp:{cause}" for cause in DETECTION_CAUSES))


def partial_members(table: ta.MatchTable, index: ta.TagIndex, group: str,
                    class_id: int | None = None, *, errors_only: bool = False,
                    offset: int = 0, limit: int = MEMBERS_PAGE,
                    score_cut: float | None = None, iou: float | None = None) -> dict:
    """The boxes (or, for a prediction cause, frames) behind one segment of
    :func:`partial_detections`, classified by the very same verdicts -- at
    match IoU ``iou`` for the detections chart's slider."""
    if group not in PARTIAL_GROUPS:
        raise UnknownCurve(f"unknown group {group!r}")
    if not table.has_prediction_geometry or not table.has_geometry:
        raise UnknownCurve("this eval cannot place predictions against labelled boxes")
    cut = ta.resolve_score_cut(table, score_cut)
    if iou is not None and not 0 < iou <= 1:
        raise UnknownCurve(f"IoU {iou} is not in (0, 1]")
    verdicts = _partial_verdicts(table, cut, iou)
    side, _, cause = group.partition(":")
    if side == "fp":
        rows = (verdicts["match_rows"] if cause == "match" else
                verdicts["fp_rows"][verdicts["fp_cause"] == FALSE_POSITIVE_CAUSES.index(cause)])
        if class_id is not None:
            rows = rows[table.op_class[rows] == class_id]
        page = _members_page(table, index, "frame", np.unique(table.op_image[rows]), None,
                             cut, errors_only, offset, limit)
    else:
        mask = (verdicts["found"] if side == "found"
                else verdicts["gt_cause"] == MISS_CAUSES.index(cause))
        if class_id is not None:
            mask = mask & (table.gt_class == class_id)
        page = _members_page(table, index, "box", np.nonzero(mask)[0], None,
                             cut, errors_only, offset, limit)
    page.update({"group": group, "class_id": class_id})
    return page


# --------------------------------------------------------------------------
# Confidence curves
# --------------------------------------------------------------------------


def threshold_grid(table: ta.MatchTable, points: int = THRESHOLD_POINTS,
                   floor: float | None = None) -> np.ndarray:
    return np.linspace(table.score_floor if floor is None else floor, 1.0, points)


def _sweep(scores: np.ndarray, verdicts: np.ndarray, gt_total: int,
           grid: np.ndarray) -> dict:
    """Precision, recall and F1 at every grid confidence, from one cumsum.

    ``scores`` is descending (every table column is), so "predictions at or
    above t" is a prefix and its length a searchsorted.
    """
    cumulative = np.concatenate(([0.0], np.cumsum(verdicts)))
    kept = np.searchsorted(-scores, -grid, side="right")
    hits = cumulative[kept]
    with np.errstate(invalid="ignore", divide="ignore"):
        precision = np.where(kept > 0, hits / np.maximum(kept, 1), np.nan)
        recall = hits / gt_total if gt_total else np.full(grid.size, np.nan)
        f1 = np.where((precision + recall) > 0,
                      2 * precision * recall / (precision + recall), 0.0)
    f1 = np.where(np.isnan(precision) | np.isnan(recall), np.nan, f1)
    return {"precision": precision, "recall": recall, "f1": f1, "kept": kept}


def _best(grid, swept) -> dict | None:
    f1 = swept["f1"]
    if not np.any(np.isfinite(f1)):
        return None
    position = int(np.nanargmax(f1))
    return {"threshold": _num(grid[position]), "f1": _num(f1[position]),
            "precision": _num(swept["precision"][position]),
            "recall": _num(swept["recall"][position])}


def _pr_vertices(verdicts: np.ndarray) -> np.ndarray:
    """Rows to draw a precision-recall curve through.

    One vertex per recall step -- each true positive, where the sawtooth
    peaks -- thinned to PR_POINTS, plus the last row so the tail down to the
    score floor is drawn. Sampling rows uniformly instead would put almost
    every vertex in the low-confidence junk and skip the high-precision head
    of the curve entirely, which is the part that matters.
    """
    steps = np.nonzero(verdicts)[0]
    if steps.size > PR_POINTS:
        steps = steps[np.unique(np.linspace(0, steps.size - 1, PR_POINTS).round().astype(np.int64))]
    if verdicts.size and (not steps.size or steps[-1] != verdicts.size - 1):
        steps = np.append(steps, verdicts.size - 1)
    return steps


def confidence_curves(table: ta.MatchTable, image_mask: np.ndarray | None = None) -> dict:
    """Everything that varies with confidence, for the whole eval or a frame slice."""
    if image_mask is None:
        image_mask = np.ones(table.num_images, dtype=bool)
    grid = threshold_grid(table)
    primary = _primary(table)

    op_keep = image_mask[table.op_image]
    scores = table.op_score[op_keep]
    verdicts = _op_verdicts(table)[op_keep]
    classes = table.op_class[op_keep]
    gt_mask = image_mask[table.gt_image]
    gt_classes = table.gt_class[gt_mask]
    gt_total = int(np.count_nonzero(gt_mask))

    overall = _sweep(scores, verdicts, gt_total, grid)

    per_class = []
    ap_tp = _ap_verdicts(table)
    cut = table.score_threshold
    for class_id, rows in _class_rows(table).items():
        name = table.classes.get(class_id, str(class_id))
        class_gt = int(np.count_nonzero(gt_classes == class_id))
        in_class = classes == class_id
        swept = _sweep(scores[in_class], verdicts[in_class], class_gt, grid)

        # The curve AP integrates: the raw AP set, every prediction to the floor.
        selected = rows[image_mask[table.pred_image[rows]]]
        verdicts_ap = ap_tp[selected]
        cumulative = np.cumsum(verdicts_ap)
        precision_curve = cumulative / np.arange(1, cumulative.size + 1)
        recall_curve = cumulative / class_gt if class_gt else np.zeros(cumulative.size)
        sample = _pr_vertices(verdicts_ap)
        operating = int(np.count_nonzero(table.pred_score[selected] >= cut))
        per_class.append({
            "class_id": class_id, "class_name": name, "gt": class_gt,
            "ap50": _num(ta._average_precision(recall_curve, precision_curve))
                    if class_gt else None,
            "precision": _nums(swept["precision"]), "recall": _nums(swept["recall"]),
            "f1": _nums(swept["f1"]), "best": _best(grid, swept),
            "pr": {"recall": _nums(recall_curve[sample]),
                   "precision": _nums(precision_curve[sample])},
            "operating": ({"recall": _num(recall_curve[operating - 1]),
                           "precision": _num(precision_curve[operating - 1])}
                          if operating and class_gt else None),
        })

    # Score distribution of the operating set, split by verdict. Counts span
    # orders of magnitude (the floor is full of junk), so the page draws them
    # on a log axis.
    edges = np.linspace(table.score_floor, 1.0, 41)
    true_counts, _ = np.histogram(scores[verdicts > 0], bins=edges)
    false_counts, _ = np.histogram(scores[verdicts == 0], bins=edges)

    # How tight the found boxes are: IoU of every true positive at the cut.
    found = (verdicts > 0) & (scores >= cut)
    iou_edges = np.linspace(primary, 1.0, 26)
    iou_counts, _ = np.histogram(table.op_iou[op_keep][found], bins=iou_edges)

    return {
        "thresholds": _nums(grid),
        "score_threshold": table.score_threshold, "score_floor": table.score_floor,
        "iou": primary, "gt": gt_total, "ap_label": ta.iou_label(table, "AP"),
        "operating_is_ap": table.operating_is_ap,
        "overall": {"precision": _nums(overall["precision"]),
                    "recall": _nums(overall["recall"]),
                    "f1": _nums(overall["f1"]),
                    "predictions": overall["kept"].tolist()},
        "best": _best(grid, overall),
        "per_class": per_class,
        "score_hist": {"edges": _nums(edges), "true": true_counts.tolist(),
                       "false": false_counts.tolist()},
        "iou_hist": {"edges": _nums(iou_edges), "counts": iou_counts.tolist(),
                     "mean": _num(table.op_iou[op_keep][found].mean())
                             if np.any(found) else None},
    }


def tag_value_curves(table: ta.MatchTable, index: ta.TagIndex, name: str) -> dict:
    """Each value of one tag swept over confidence -- night vs day, at every cut.

    A tag's table answers at one confidence; this shows whether a slice's gap
    is a constant offset (the model is worse there) or a crossing (it only
    looks worse at this threshold), which is a different fix.
    """
    definition = index.tag(name)
    if definition is None or not definition.usable:
        raise ta.UnknownClause(f"{name} cannot slice this eval")
    kind = definition.kind
    if kind == "person":
        # A prediction can only be put on a person where the table stored its
        # box, which is at and above the operating confidence. Below that every
        # person would read as "the model said nothing", a flat line that looks
        # like a finding -- so the person sweep starts where the data does.
        grid = threshold_grid(table, PERSON_THRESHOLD_POINTS,
                              floor=max(table.score_floor, table.geom_cut))
    else:
        grid = threshold_grid(table)

    values = [value for value in definition.values if definition.counts.get(value)]
    truncated = len(values) > MAX_OVERLAY_VALUES
    if truncated:
        # Keep the biggest populations, but in the tag's own order, so a value
        # keeps its colour slot whether or not a smaller one was dropped.
        keep = set(sorted(values, key=lambda v: -definition.counts.get(v, 0))
                   [:MAX_OVERLAY_VALUES])
        values = [value for value in values if value in keep]

    def series_for(clauses):
        image_mask, gt_mask, person_mask, _kind = ta.resolve_clauses(table, index, clauses)
        if kind == "frame":
            op_keep = image_mask[table.op_image]
            swept = _sweep(table.op_score[op_keep], _op_verdicts(table)[op_keep],
                           int(np.count_nonzero(image_mask[table.gt_image])), grid)
            return int(np.count_nonzero(image_mask)), {
                key: _nums(swept[key]) for key in ("precision", "recall", "f1")}
        if kind == "box":
            score, _iou = ta.gt_claims(table, _primary(table))
            claimed = np.sort(score[gt_mask])
            count = claimed.size
            found = count - np.searchsorted(claimed, grid, side="left")
            return count, {"recall": _nums(found / count) if count
                           else [None] * grid.size}
        lines = {"precision": [], "recall": [], "f1": [], "specificity": []}
        for cut in grid:
            point = _person_point(table, index.persons, person_mask, float(cut))
            for key in lines:
                lines[key].append(point[key]["value"])
        return int(np.count_nonzero(person_mask)), lines

    series = []
    for value in values:
        population, lines = series_for([(name, value)])
        series.append({"value": value, "population": population, "lines": lines})
    population, lines = series_for([])

    metrics = {"frame": [("f1", "F1"), ("precision", "precision"), ("recall", "recall")],
               "box": [("recall", "recall")],
               "person": [("f1", "F1"), ("precision", "precision"), ("recall", "recall"),
                          ("specificity", "specificity")]}[kind]
    return {
        "name": name, "label": definition.display, "kind": kind,
        "thresholds": _nums(grid), "score_threshold": table.score_threshold,
        "series": series, "overall": {"population": population, "lines": lines},
        "metrics": metrics, "truncated": truncated,
        "population_label": ta.POPULATION_BY_KIND[kind],
    }


# --------------------------------------------------------------------------
# Several evals at once (the compare page)
# --------------------------------------------------------------------------


def compare_confidence(columns) -> dict:
    """Each compared eval's precision/recall/F1 sweep and micro PR curve."""
    series = []
    for column in columns:
        table = column["table"]
        grid = threshold_grid(table)
        swept = _sweep(table.op_score, _op_verdicts(table), table.num_gt, grid)
        operating = _sweep(table.op_score, _op_verdicts(table), table.num_gt,
                           np.array([table.score_threshold]))
        series.append({
            "label": column["label"], "dataset": column.get("dataset", ""),
            "thresholds": _nums(grid),
            "precision": _nums(swept["precision"]), "recall": _nums(swept["recall"]),
            "f1": _nums(swept["f1"]), "best": _best(grid, swept),
            "score_threshold": table.score_threshold,
            "operating": {"precision": _num(operating["precision"][0]),
                          "recall": _num(operating["recall"][0]),
                          "f1": _num(operating["f1"][0])},
        })
    return {"series": series}


def compare_measure(columns, name: str, metric: str) -> dict:
    """One measured tag's curve per compared eval, on the measure's own axis.

    Where the per-tag *table* comparison has to warn that terciles were cut
    per dataset ("high" means something different in each column), a curve
    does not: the x axis is the raw measure, the same scale for every eval.
    """
    series, kind, label, unit, x_format = [], None, name, "", ""
    first = next((column["index"].tag(name) for column in columns
                  if column["index"].tag(name) is not None
                  and column["index"].tag(name).raw is not None), None)
    if first is not None:
        allowed = dict(CURVE_METRICS[first.kind])
        if metric not in allowed:
            metric = CURVE_METRICS[first.kind][0][0]
    for column in columns:
        definition = column["index"].tag(name)
        if definition is None or definition.raw is None or not definition.usable:
            series.append({"label": column["label"], "absent": True, "points": []})
            continue
        curve = measure_curve(column["table"], column["index"], name)
        if kind is None:
            kind, label, unit = curve["kind"], curve["label"], curve["unit"]
            x_format = curve["x_format"]
        if curve["kind"] != kind:
            series.append({"label": column["label"], "absent": True, "points": [],
                           "detail": "scored over a different population here"})
            continue
        if curve["x_format"] != x_format:
            # Pixels on one eval and frame fractions on another cannot share an axis.
            series.append({"label": column["label"], "absent": True, "points": [],
                           "detail": "measured in different units here"})
            continue
        series.append({"label": column["label"], "absent": False,
                       "overall": curve["overall"].get(metric, {}).get("value")
                       if isinstance(curve["overall"].get(metric), dict) else None,
                       "points": [{"x": point["x"], "n": point["n"],
                                   **(point.get(metric) or {"value": None})}
                                  for point in curve["points"]]})
    if kind is None:
        raise UnknownCurve(f"none of the compared evals measure {name}")
    allowed = dict(CURVE_METRICS[kind])
    return {"name": name, "label": label, "unit": unit, "kind": kind,
            "metric": metric, "metric_label": allowed.get(metric, metric),
            "scale": "log" if name in LOG_SCALE_TAGS else "linear",
            "x_format": x_format, "metrics": CURVE_METRICS[kind], "series": series}


# --------------------------------------------------------------------------
# Named-value tags as bars
# --------------------------------------------------------------------------

#: The counts a bar's interval is computed from, carried per row so the page
#: can put a Wilson whisker on any proportion it is asked to plot.
_BAR_COUNTS = ("gt", "predictions", "found", "hit", "miss", "false_alarm",
               "correct_reject", "recall", "precision")


def breakdown_bars(breakdowns: list[dict]) -> list[dict]:
    """The per-tag breakdowns, slimmed to what a bar chart of them needs.

    Undefined cells stay undefined: a frame bucket with no ground truth has
    no mAP or recall, so those bars are absent rather than drawn at zero.
    """
    bars = []
    for breakdown in breakdowns:
        kind = breakdown["kind"]
        rows = []
        for row in breakdown["rows"]:
            no_gt = bool(row.get("no_ground_truth"))
            undefined = row["empty"]
            rows.append({
                "value": row["value"], "empty": bool(row["empty"]), "no_gt": no_gt,
                "population": int(row[ta.POPULATION_KEY[kind]]),
                "small": bool(row.get("small")) or (
                    kind == "frame" and row.get("gt", 0) < ta.SMALL_SLICE_BOXES),
                **{key: row.get(key) for key in _BAR_COUNTS},
                "metrics": {
                    key: (None if undefined or (no_gt and key != "precision") else row.get(key))
                    for key, _label in breakdown["metrics"]
                },
            })
        bars.append({
            "name": breakdown["name"], "label": breakdown["label"], "kind": kind,
            "population": ta.POPULATION_BY_KIND[kind],
            "metrics": breakdown["metrics"], "headline": breakdown["headline_metric"],
            "overall": {key: breakdown["overall"].get(key)
                        for key, _label in breakdown["metrics"]},
            "rows": rows,
        })
    return bars
