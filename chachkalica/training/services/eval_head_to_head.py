"""Two evals of the same dataset, put head to head.

"Analyze / compare" lines up any number of evals one column each. This is the
two-eval case, where more can be said: both models scored the *same* ground
truth, so besides "B's mAP is 3 points higher" we can ask which boxes and
which images changed hands, and whether the difference is more than noise.

Everything here is read-only and reuses what the evals already stored — the
ingested ``metrics`` dict for the overview, and each eval's match table for
the paired breakdown. Nothing re-runs a model.

A is the baseline and B the challenger: every delta is ``B − A``.
"""

from __future__ import annotations

import math

import numpy as np

from training.services import tag_analytics
from training.services.eval_analytics import _METRICS, _metric_value, _num

#: Metrics quoted in the verdict sentence, and the smallest move (in
#: percentage points) that is worth a mention there.
_VERDICT_METRICS = ("map50", "map50_95", "precision", "recall", "f1")
_VERDICT_MIN_POINTS = 0.5

#: How many images each "who did better" list carries onto the page.
DEFAULT_IMAGE_LIMIT = 24

#: Ratio metrics are shown and diffed in percentage points.
_RATIO_KEYS = {"map50", "map50_95", "precision", "recall", "f1"}


# --------------------------------------------------------------- comparable?
def _label_source(eval_obj) -> tuple:
    return (getattr(eval_obj, "label_source", ""),
            getattr(eval_obj, "annotator_id", None),
            getattr(eval_obj, "explicit_labels_path", "") or "")


def comparability(a, b) -> tuple[list[str], list[str]]:
    """``(problems, warnings)`` for putting evals ``a`` and ``b`` head to head.

    A problem refuses the comparison: the two numbers would not be about the
    same ground truth. A warning is shown on the page: the comparison stands,
    but one of its numbers needs a caveat.
    """
    problems, warnings = [], []
    if type(a) is type(b) and a.pk == b.pk:
        problems.append("The same eval was picked twice.")
        return problems, warnings
    if a.dataset_id != b.dataset_id:
        problems.append(
            f"The evals ran on different datasets ({a.dataset.name} and {b.dataset.name}). "
            "A head-to-head only means something on the same images and labels — use "
            "“Analyze / compare” to put evals of different datasets side by side.")
    for label, obj in (("A", a), ("B", b)):
        if not (isinstance(obj.metrics, dict) and obj.metrics):
            problems.append(f"Eval {label} (#{obj.pk}) has no ingested metrics yet.")
    if problems:
        return problems, warnings

    fp_a, fp_b = a.labels_fingerprint, b.labels_fingerprint
    if fp_a and fp_b:
        if fp_a != fp_b:
            problems.append(
                "The ground truth changed between the two evals (their label fingerprints "
                "differ), so they were not scored against the same labels. Re-run the older "
                "eval on the current labels first.")
    else:
        if _label_source(a) != _label_source(b):
            problems.append(
                "The evals read their labels from different places (label source, annotator "
                "or labels path differ), so they were not scored against the same ground truth.")
        else:
            warnings.append(
                "At least one eval predates label fingerprints, so it cannot be confirmed that "
                "the labels were unchanged between the two runs.")

    if (a.class_map or {}) != (b.class_map or {}):
        warnings.append(
            "The evals translated the dataset's classes differently (class maps differ), so "
            "per-class numbers may cover different boxes.")
    if _num(a.score_threshold) != _num(b.score_threshold):
        warnings.append(
            f"Precision, recall and F1 are read at each eval's own confidence "
            f"(A {a.score_threshold}, B {b.score_threshold}). mAP and the curves cover every "
            "threshold and are not affected.")
    return problems, warnings


# ----------------------------------------------------------------- overview
def _format(key: str, value, *, delta: bool = False) -> str:
    """A metric as the page prints it: ratios in percent (deltas in points),
    times in seconds or milliseconds, counts as whole numbers."""
    if value is None:
        return "—"
    sign = "+" if delta and value > 0 else ""
    if key in _RATIO_KEYS:
        return f"{sign}{value * 100:.1f}{' pp' if delta else '%'}"
    if key == "eval_seconds_per_frame":
        return f"{sign}{value * 1000:.1f} ms"
    if key == "eval_seconds":
        return f"{sign}{value:.1f} s"
    return f"{sign}{value:,.0f}"


def _delta(a, b):
    return None if a is None or b is None else b - a


def _better(delta, higher_is_better):
    if delta is None or higher_is_better is None or delta == 0:
        return None
    return "b" if (delta > 0) == higher_is_better else "a"


def overview(col_a: dict, col_b: dict) -> dict:
    """Every headline metric for A and B with its delta, and a one-line verdict."""
    rows = []
    for key, label, higher_is_better in _METRICS:
        va = _metric_value(col_a["metrics"], key)
        vb = _metric_value(col_b["metrics"], key)
        delta = _delta(va, vb)
        rows.append({
            "key": key, "label": label, "a": va, "b": vb, "delta": delta,
            "a_text": _format(key, va), "b_text": _format(key, vb),
            "delta_text": _format(key, delta, delta=True),
            "ratio": key in _RATIO_KEYS,
            "delta_points": delta * 100 if delta is not None and key in _RATIO_KEYS else None,
            "better": _better(delta, higher_is_better),
        })
    return {"rows": rows, "verdict": _verdict(rows)}


def _verdict(rows) -> str:
    gains, losses = [], []
    for row in rows:
        if row["key"] not in _VERDICT_METRICS or row["delta_points"] is None:
            continue
        if abs(row["delta_points"]) < _VERDICT_MIN_POINTS:
            continue
        text = f"{row['label']} {row['delta_points']:+.1f}"
        (gains if row["delta_points"] > 0 else losses).append(text)
    if not gains and not losses:
        return (f"No meaningful difference: every headline metric is within "
                f"{_VERDICT_MIN_POINTS} points.")
    parts = []
    if gains:
        parts.append("B is ahead on " + ", ".join(gains))
    if losses:
        parts.append(("and behind on " if gains else "B is behind on ") + ", ".join(losses))
    return " ".join(parts) + " (percentage points)."


def class_deltas(col_a: dict, col_b: dict) -> list[dict]:
    """Per-class A/B rows, biggest AP@50 move first."""
    pa = col_a["metrics"].get("per_class") or {}
    pb = col_b["metrics"].get("per_class") or {}
    # Joined by name, not id: two models trained separately can number the same
    # class differently, and the name is what a reader means by "the class".
    by_name: dict[str, list] = {}
    for side, per_class in ((0, pa), (1, pb)):
        for class_id, stats in per_class.items():
            stats = stats or {}
            name = stats.get("class_name") or str(class_id)
            by_name.setdefault(name, [None, None])[side] = stats

    rows = []
    for name, (sa, sb) in by_name.items():
        row = {"class_name": name, "gt": None}
        for key in ("ap50", "ap50_95", "precision", "recall"):
            va = _num((sa or {}).get(key))
            vb = _num((sb or {}).get(key))
            delta = _delta(va, vb)
            row[key] = {"a": va, "b": vb, "delta": delta,
                        "a_text": _format("map50", va), "b_text": _format("map50", vb),
                        "delta_text": _format("map50", delta, delta=True),
                        "delta_points": delta * 100 if delta is not None else None,
                        "better": _better(delta, True)}
        row["gt"] = (sa or {}).get("ground_truth_count") or (sb or {}).get("ground_truth_count")
        rows.append(row)
    rows.sort(key=lambda r: (r["ap50"]["delta"] is None, -abs(r["ap50"]["delta"] or 0),
                             r["class_name"]))
    return rows


# ------------------------------------------------------------- sign test
def chance_note(only_a: int, only_b: int) -> str:
    """One sentence on whether a split of one-sided finds is beyond chance."""
    p = sign_test(only_a, only_b)
    if p is None:
        return "No box was found by only one of the two models."
    leader = "B" if only_b > only_a else "A"
    if only_a == only_b:
        return f"An even split (p = {p:.2f}): neither model finds more boxes."
    verdict = ("unlikely to be chance" if p < 0.01 else
               "probably not chance" if p < 0.05 else
               "could easily be chance")
    return f"{leader} finds more boxes the other misses; the split is {verdict} (sign test p = {p:.3g})."


def sign_test(wins_a: int, wins_b: int) -> float | None:
    """Two-sided exact sign test on the discordant pairs (McNemar's test).

    Of the boxes exactly one model found, how surprising is this split if
    either model were equally likely to be the one? ``None`` with no
    discordant pairs at all.
    """
    n = wins_a + wins_b
    if n == 0:
        return None
    k = min(wins_a, wins_b)
    # P(X <= k) for X ~ Binomial(n, 1/2), in log space so n in the tens of
    # thousands does not overflow.
    log_half_n = -n * math.log(2)
    total = 0.0
    for i in range(k + 1):
        log_term = (math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
                    + log_half_n)
        total += math.exp(log_term)
    return min(1.0, 2 * total)


# ------------------------------------------------------------ paired detail
def _primary_iou(table) -> float:
    return table.primary_iou


def _outcomes(table):
    """Per GT box: found at the eval's own operating confidence. Per image:
    false positives at that confidence."""
    threshold = _primary_iou(table)
    claim_score, _claim_iou = tag_analytics.gt_claims(table, threshold)
    found = claim_score >= table.score_threshold
    true_positive = tag_analytics._true_positives(table.op_iou, table.op_gt, threshold)
    false_positive = (table.op_score >= table.score_threshold) & (true_positive == 0)
    fp_per_image = np.bincount(table.op_image[false_positive],
                               minlength=table.num_images)
    return found, fp_per_image


def paired(table_a, table_b, limit: int = DEFAULT_IMAGE_LIMIT) -> dict:
    """Box-by-box and image-by-image: what changed hands between A and B.

    Ground-truth boxes are joined on ``(image, label-file row)`` — the same
    labels give the same rows. A box counts as found when the eval's own
    operating set claims it at the primary IoU and the eval's own confidence,
    which is what its recall counts.
    """
    found_a, fp_a = _outcomes(table_a)
    found_b, fp_b = _outcomes(table_b)

    image_b = {name: i for i, name in enumerate(table_b.images)}
    key_b = {(table_b.images[img], int(row)): i
             for i, (img, row) in enumerate(zip(table_b.gt_image, table_b.gt_row))}

    classes = table_a.classes
    box_counts = {"both": 0, "only_a": 0, "only_b": 0, "neither": 0}
    per_class: dict[str, dict] = {}
    unpaired = 0
    # Per image of A that B also scored: [gt, found by A, found by B, only A, only B].
    per_image: dict[int, list] = {}
    for i in range(table_a.num_gt):
        img = int(table_a.gt_image[i])
        name = table_a.images[img]
        if name not in image_b:
            continue
        j = key_b.get((name, int(table_a.gt_row[i])))
        if j is None:
            unpaired += 1
            continue
        a_hit, b_hit = bool(found_a[i]), bool(found_b[j])
        bucket = ("both" if a_hit and b_hit else "only_a" if a_hit
                  else "only_b" if b_hit else "neither")
        box_counts[bucket] += 1
        cls = classes.get(int(table_a.gt_class[i]), str(int(table_a.gt_class[i])))
        per_class.setdefault(cls, {"both": 0, "only_a": 0, "only_b": 0, "neither": 0})[bucket] += 1
        entry = per_image.setdefault(img, [0, 0, 0, 0, 0])
        entry[0] += 1
        entry[1] += a_hit
        entry[2] += b_hit
        entry[3] += bucket == "only_a"
        entry[4] += bucket == "only_b"

    images = []
    shared = 0
    for img, name in enumerate(table_a.images):
        jb = image_b.get(name)
        if jb is None:
            continue
        shared += 1
        gt, hit_a, hit_b, only_a, only_b = per_image.get(img, [0, 0, 0, 0, 0])
        err_a = (gt - hit_a) + int(fp_a[img])
        err_b = (gt - hit_b) + int(fp_b[jb])
        images.append({
            "image": name, "gt": gt,
            "found_a": hit_a, "found_b": hit_b,
            "fp_a": int(fp_a[img]), "fp_b": int(fp_b[jb]),
            "only_a": only_a, "only_b": only_b,
            "errors_a": err_a, "errors_b": err_b,
            # Positive: B made fewer mistakes on this image.
            "gain": err_a - err_b,
        })

    b_better = sorted((r for r in images if r["gain"] > 0),
                      key=lambda r: (-r["gain"], r["image"]))
    a_better = sorted((r for r in images if r["gain"] < 0),
                      key=lambda r: (r["gain"], r["image"]))
    tied_wrong = sum(1 for r in images if r["gain"] == 0 and r["errors_a"])
    clean = sum(1 for r in images if r["gain"] == 0 and not r["errors_a"])

    class_rows = [
        {"class_name": name, **counts,
         "net": counts["only_b"] - counts["only_a"],
         "p_value": sign_test(counts["only_a"], counts["only_b"])}
        for name, counts in per_class.items()
    ]
    class_rows.sort(key=lambda r: (-abs(r["net"]), r["class_name"]))

    paired_total = sum(box_counts.values())
    return {
        "iou": _primary_iou(table_a),
        "score_threshold_a": table_a.score_threshold,
        "score_threshold_b": table_b.score_threshold,
        "boxes": {**box_counts, "total": paired_total,
                  "net": box_counts["only_b"] - box_counts["only_a"],
                  "p_value": sign_test(box_counts["only_a"], box_counts["only_b"]),
                  "chance_note": chance_note(box_counts["only_a"], box_counts["only_b"])},
        "false_positives": {"a": int(fp_a.sum()), "b": int(fp_b.sum())},
        "class_rows": class_rows,
        "images": {
            "shared": shared,
            "only_in_a": table_a.num_images - shared,
            "only_in_b": table_b.num_images - shared,
            "b_better": len(b_better), "a_better": len(a_better),
            "tied_wrong": tied_wrong, "clean": clean,
        },
        "b_better": b_better[:limit],
        "a_better": a_better[:limit],
        "unpaired_boxes": unpaired,
        "limit": limit,
    }


def load_paired(eval_a, eval_b, limit: int = DEFAULT_IMAGE_LIMIT) -> tuple[dict | None, str | None]:
    """:func:`paired` from the two evals' match tables, or ``(None, why not)``."""
    tables = []
    for label, eval_obj in (("A", eval_a), ("B", eval_b)):
        artifact = tag_analytics.match_table_artifact(getattr(eval_obj, "output_dir", ""))
        if artifact is None:
            return None, (f"Eval {label} (#{eval_obj.pk}) has no match table, so boxes cannot be "
                          "paired. Run “Build tag analytics data” on it — it rebuilds the table "
                          "from the saved predictions, without re-running the model.")
        try:
            tables.append(tag_analytics.load_table(artifact))
        except (OSError, ValueError) as exc:
            return None, f"Could not read eval {label}'s match table: {exc}"
    return paired(tables[0], tables[1], limit=limit), None
