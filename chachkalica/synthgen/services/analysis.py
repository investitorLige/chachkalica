"""Slice a run's frames: where the misses sit.

Every slice is one way of cutting the frames into rows (weapon, aim, scene, gun
size, target height…), each row counting missed / low / known. The rows also say
which frames are theirs, so the console can filter the grid by clicking one.

Where the cuts come from:

* **attributes** in the manifest: a string attribute gives one row per value; a
  number with few values one row per value, otherwise quantile bins.
* **metrics** in the manifest: always numbers, binned the same way.
* **gun size**, measured from the frame's box: the manifest's known labels if it
  has them, else the dataset labels once the frame was migrated and annotated,
  else the detector's box. A missed frame without labels has no size until it
  is labelled, and lands in "size unknown".
* **the band**, when the run declares one (e.g. target height 20–45 %): inside,
  below, above.
"""

from __future__ import annotations

import statistics
from collections import OrderedDict

#: Gun width as a share of frame width, in percent. The same bands the gun-model
#: brief reports detection by, so a synthetic run reads against the video tests.
WIDTH_BANDS = [(0, 2), (2, 3), (3, 4), (4, 6), (6, 10), (10, None)]
#: Box area as a share of the frame, in percent.
AREA_BANDS = [(0, 0.05), (0.05, 0.1), (0.1, 0.25), (0.25, 0.5), (0.5, 1), (1, None)]
MAX_VALUES = 24
QUANTILE_BINS = 5
UNKNOWN = "size unknown"


def _band_label(lo, hi, unit="%") -> str:
    fmt = lambda v: f"{v:g}"  # noqa: E731
    if hi is None:
        return f"{fmt(lo)}{unit} and up"
    if lo == 0:
        return f"under {fmt(hi)}{unit}"
    return f"{fmt(lo)}–{fmt(hi)}{unit}"


def _in_band(v, bands):
    for lo, hi in bands:
        if v >= lo and (hi is None or v < hi):
            return _band_label(lo, hi)
    return None


def target_box(frame: dict, targets: set[str], dataset_boxes: dict | None = None):
    """(normalized x1 y1 x2 y2 of the largest target box, source) or (None, None).

    ``dataset_boxes`` maps frame key -> normalized boxes read off the dataset's
    labels, for frames migrated and labelled since.
    """
    w, h = frame.get("width"), frame.get("height")

    def best(boxes, normalized=False):
        picked = None
        for b in boxes:
            if targets and b.get("cls") and str(b["cls"]) not in targets:
                continue
            x1, y1, x2, y2 = b["box"]
            if not normalized:
                if not w or not h:
                    return None
                x1, x2, y1, y2 = x1 / w, x2 / w, y1 / h, y2 / h
            area = (x2 - x1) * (y2 - y1)
            if picked is None or area > picked[0]:
                picked = (area, [x1, y1, x2, y2])
        return picked[1] if picked else None

    if frame.get("labels"):
        box = best(frame["labels"])
        if box:
            return box, "label"
    if dataset_boxes and frame.get("key") in dataset_boxes:
        box = best(dataset_boxes[frame["key"]], normalized=True)
        if box:
            return box, "dataset"
    box = best(frame.get("detections") or [])
    if box:
        return box, "detection"
    return None, None


def _quantile_bins(values: list[float]):
    qs = statistics.quantiles(values, n=QUANTILE_BINS, method="inclusive")
    edges = sorted(set([min(values)] + [round(q, 2) for q in qs] + [max(values)]))
    return edges


def _numeric_labeller(values: list[float]):
    distinct = sorted(set(values))
    if len(distinct) <= 8:
        return (lambda v: f"{v:g}"), [f"{v:g}" for v in distinct]
    edges = _quantile_bins(values)
    labels = [f"{edges[i]:g}–{edges[i + 1]:g}" for i in range(len(edges) - 1)]

    def label(v):
        for i in range(len(edges) - 1):
            if v < edges[i + 1] or i == len(edges) - 2:
                return labels[i]
        return labels[-1]

    return label, labels


def slices(frames: list[dict], meta: dict, targets: set[str], dataset_boxes: dict | None = None):
    """Every cut of the frames, each ``{key, label, kind, rows: [...]}``, plus a
    per-frame map ``{frame key: {slice key: row key}}`` and per-frame box info."""
    scored = [f for f in frames if f["bucket"] not in ("failed", "unscored")]
    member: dict[str, dict[str, str]] = {f["key"]: {} for f in frames}
    size: dict[str, dict] = {}
    cuts: list[tuple[str, str, str, dict]] = []  # (key, label, kind, {frame key: row})

    # Attributes, in the run's declared order first.
    declared = [d for d in meta.get("dimensions") or [] if isinstance(d, str)]
    attr_keys = list(OrderedDict.fromkeys(declared + sorted({k for f in scored for k in f["attrs"]})))
    for name in attr_keys:
        vals = {f["key"]: f["attrs"].get(name) for f in scored if f["attrs"].get(name) not in (None, "")}
        if not vals:
            continue
        if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals.values()):
            label, _ = _numeric_labeller([float(v) for v in vals.values()])
            cuts.append((f"attr:{name}", name.replace("_", " "), "number",
                         {k: label(float(v)) for k, v in vals.items()}))
        else:
            as_str = {k: str(v) for k, v in vals.items()}
            if len(set(as_str.values())) > MAX_VALUES:
                continue
            cuts.append((f"attr:{name}", name.replace("_", " "), "category", as_str))

    # Gun size from the box.
    widths, areas = {}, {}
    for f in scored:
        box, src = target_box(f, targets, dataset_boxes)
        if box is None:
            continue
        bw, bh = box[2] - box[0], box[3] - box[1]
        widths[f["key"]] = 100 * bw
        areas[f["key"]] = 100 * bw * bh
        size[f["key"]] = {"box": [round(v, 5) for v in box], "source": src,
                          "width_pct": round(100 * bw, 2), "area_pct": round(100 * bw * bh, 3)}
    if widths:
        unknown = {f["key"]: UNKNOWN for f in scored if f["key"] not in widths}
        cuts.append(("size:width", "gun width (share of frame width)", "size",
                     {**{k: _in_band(v, WIDTH_BANDS) for k, v in widths.items()}, **unknown}))
        cuts.append(("size:area", "gun box area (share of frame)", "size",
                     {**{k: _in_band(v, AREA_BANDS) for k, v in areas.items()}, **unknown}))

    # Metrics.
    band = meta.get("band") or {}
    for name in sorted({k for f in scored for k in f["metrics"]}):
        vals = {}
        for f in scored:
            try:
                vals[f["key"]] = float(f["metrics"][name])
            except (KeyError, TypeError, ValueError):
                continue
        if not vals:
            continue
        label, _ = _numeric_labeller(list(vals.values()))
        pretty = band.get("label") if band.get("metric") == name and band.get("label") else name.replace("_", " ")
        cuts.append((f"metric:{name}", pretty, "number", {k: label(v) for k, v in vals.items()}))
        if band.get("metric") == name and band.get("min") is not None and band.get("max") is not None:
            lo, hi = float(band["min"]), float(band["max"])
            unit = band.get("unit", "")

            def side(v, lo=lo, hi=hi, unit=unit):
                if v < lo:
                    return f"below {lo:g}{unit}"
                if v > hi:
                    return f"above {hi:g}{unit}"
                return f"inside {lo:g}–{hi:g}{unit}"

            cuts.append((f"band:{name}", f"{pretty}: the {lo:g}–{hi:g}{unit} band", "band",
                         {k: side(v) for k, v in vals.items()}))

    by_key = {f["key"]: f for f in scored}
    out = []
    for key, label, kind, assign in cuts:
        rows: dict[str, dict] = {}
        for fkey, row in assign.items():
            if row is None:
                continue
            member[fkey][key] = row
            r = rows.setdefault(row, {"key": row, "n": 0, "missed": 0, "low": 0, "known": 0, "_scores": []})
            r["n"] += 1
            r[by_key[fkey]["bucket"]] += 1
            r["_scores"].append(by_key[fkey]["score"] or 0.0)
        ordered = list(rows.values())
        if kind in ("category",):
            ordered.sort(key=lambda r: (-r["missed"] / r["n"], -r["n"]))
        else:
            ordered.sort(key=lambda r: _order_key(r["key"]))
        for r in ordered:
            scores = r.pop("_scores")
            r["miss_pct"] = round(100 * r["missed"] / r["n"], 1)
            r["signal_pct"] = round(100 * (r["missed"] + r["low"]) / r["n"], 1)
            r["mean_score"] = round(sum(scores) / len(scores), 3)
        out.append({"key": key, "label": label, "kind": kind, "rows": ordered,
                    "spread": _spread(ordered)})
    out.sort(key=lambda s: -s["spread"] if s["kind"] != "band" else 1)
    return out, member, size


def _order_key(label: str):
    if label == UNKNOWN:
        return (2, 0.0)
    for token in label.replace("–", " ").split():
        try:
            return (0 if not label.startswith("above") else 1, float(token.rstrip("%")))
        except ValueError:
            continue
    return (1, 0.0)


def _spread(rows: list[dict]) -> float:
    """How much the miss rate moves across a slice's rows with at least 5 frames:
    the slices that explain the misses come first."""
    rates = [r["miss_pct"] for r in rows if r["n"] >= 5 and r["key"] != UNKNOWN]
    return round(max(rates) - min(rates), 1) if len(rates) >= 2 else 0.0


def band_summary(frames: list[dict], meta: dict) -> dict | None:
    band = meta.get("band") or {}
    name = band.get("metric")
    if not name:
        return None
    vals = []
    for f in frames:
        try:
            vals.append(float(f["metrics"][name]))
        except (KeyError, TypeError, ValueError):
            continue
    if not vals:
        return None
    lo, hi = band.get("min"), band.get("max")
    outside = sum(1 for v in vals if (lo is not None and v < lo) or (hi is not None and v > hi))
    return {
        "metric": name, "label": band.get("label") or name, "unit": band.get("unit", ""),
        "min": lo, "max": hi, "n": len(vals), "outside": outside,
        "lo": round(min(vals), 2), "hi": round(max(vals), 2), "median": round(statistics.median(vals), 2),
    }


def score_histogram(frames: list[dict], known_at: float, bins: int = 20) -> list[dict]:
    out = [{"lo": i / bins, "hi": (i + 1) / bins, "n": 0} for i in range(bins)]
    for f in frames:
        if f["bucket"] in ("failed", "missed", "unscored"):
            continue
        i = min(bins - 1, int((f["score"] or 0) * bins))
        out[i]["n"] += 1
    return out
