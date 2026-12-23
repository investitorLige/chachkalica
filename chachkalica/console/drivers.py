"""Images behind any number on the What-drives-errors page.

The classic page can list the boxes behind one of its rule slices
(``rule=<leaf>``). The console also lets a reader click a trend bin, an
effect-curve point, a forest-plot row or a heatmap cell, which are slices by
*measure range* rather than by rule. This selects those rows from the very
same cached design table the drivers report was fitted on, and pages them
with the same members helper the rule slices use, so the boxes shown are
exactly the rows the chart counted.
"""

import json
import math

import numpy as np

from training.services import tag_curves, tag_drivers


def _mask(feature, cond):
    n = len(feature.raw) if feature.raw is not None else len(feature.codes)
    if feature.kind == "categorical":
        level = cond.get("level")
        if level not in feature.levels:
            raise ValueError(f"{feature.label} has no value {level!r}")
        return feature.codes == feature.levels.index(level)
    valid = feature.valid if feature.valid is not None else np.ones(n, dtype=bool)
    if cond.get("missing"):
        return ~valid
    raw = feature.raw
    keep = valid.copy()
    lo, hi = cond.get("lo"), cond.get("hi")
    # Quantile bounds (the forest plot's 25th / 75th percentile, the
    # correlation map's "high on both"), over the measured rows only.
    if cond.get("q_lo") is not None or cond.get("q_hi") is not None:
        measured = raw[valid]
        if measured.size == 0:
            return np.zeros(n, dtype=bool)
        if cond.get("q_lo") is not None:
            lo = float(np.quantile(measured, float(cond["q_lo"])))
        if cond.get("q_hi") is not None:
            hi = float(np.quantile(measured, float(cond["q_hi"])))
            cond = {**cond, "closed": True}
    if lo is not None:
        keep &= raw >= float(lo)
    if hi is not None:
        # Inclusive top edge only for the last bin, which the caller marks.
        keep &= (raw <= float(hi)) if cond.get("closed") else (raw < float(hi))
    return keep


def describe(feature, cond):
    def fmt(v):
        v = float(v)
        if feature.x_format == "px":
            return f"{v:.0f} px"
        if feature.x_format == "fraction":
            return f"{v * 100:.0f}%"
        return f"{v:.3g}" if abs(v) < 1000 else f"{v:,.0f}"

    if feature.kind == "categorical":
        return f"{feature.label} = {cond.get('level')}"
    if cond.get("q_lo") is not None and cond.get("q_hi") is None:
        return f"{feature.label} in its top {round((1 - float(cond['q_lo'])) * 100)}%"
    if cond.get("q_hi") is not None and cond.get("q_lo") is None:
        return f"{feature.label} in its bottom {round(float(cond['q_hi']) * 100)}%"
    if cond.get("missing"):
        return f"{feature.label} {feature.missing_label}"
    lo, hi = cond.get("lo"), cond.get("hi")
    if lo is not None and hi is not None:
        return f"{fmt(lo)} ≤ {feature.label} {'≤' if cond.get('closed') else '<'} {fmt(hi)}"
    if lo is not None:
        return f"{feature.label} ≥ {fmt(lo)}"
    if hi is not None:
        return f"{feature.label} < {fmt(hi)}"
    return feature.label


def members(table, index, population, class_id, where, *, errors_only=False, offset=0):
    """``where``: ``[{"feature", "lo"?, "hi"?, "closed"?, "level"?, "missing"?}]``, ANDed."""
    store = tag_drivers._stored(table, index, population, class_id)
    design = store["design"]
    if design.table_rows is None:
        raise ValueError("this table has no row positions to show")
    mask = np.ones(len(design.y), dtype=bool)
    conditions = []
    for cond in where:
        feature = design.feature(cond.get("feature", ""))
        if feature is None:
            raise ValueError(f"unknown measure {cond.get('feature')!r}")
        for key in ("lo", "hi", "q_lo", "q_hi"):
            if cond.get(key) is not None and not math.isfinite(float(cond[key])):
                raise ValueError("bad range")
        mask &= _mask(feature, cond)
        conditions.append(describe(feature, cond))
    rows = design.table_rows[mask]
    kind = "box" if population == "miss" else "prediction"
    page = tag_curves._members_page(table, index, kind, rows, None,
                                    float(table.score_threshold), errors_only, offset,
                                    tag_curves.MEMBERS_PAGE)
    page["conditions"] = conditions
    page["sampled"] = bool(design.sampled)
    return page


def parse_where(raw):
    try:
        where = json.loads(raw or "[]")
    except ValueError as exc:
        raise ValueError("where must be JSON") from exc
    if not isinstance(where, list) or not all(isinstance(c, dict) for c in where):
        raise ValueError("where must be a list of conditions")
    return where
