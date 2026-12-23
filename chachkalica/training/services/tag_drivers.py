"""What drives errors: tag analytics turned into a regression problem.

:mod:`training.services.tag_curves` draws one measure at a time against one
metric. That answers "how does recall move with brightness" and nothing else,
and two things make those charts read as noise:

* every box is a 0/1 outcome, so a trend only exists as an average over many
  of them, and an average over forty boxes swings by chance alone;
* the measures are tangled -- small boxes sit in crowded frames, dark frames
  come from one camera -- so a raw "misses vs brightness" curve is partly a
  curve of something else, and two such curves can seem to contradict.

This module treats one eval as a table: one row per ground-truth box (did the
model miss it?) or per prediction kept at the operating confidence (was it a
false alarm?), one column per measured tag, annotator tag and class. Then it
asks that table five questions, each answered with the uncertainty attached:

1. **trends** -- each measure alone, binned and smoothed, with a band that
   says how much of the wiggle is real;
2. **regression** -- every measure at once (logistic), so each effect is
   reported with the others held fixed, next to the same effect seen alone;
3. **model** -- a small gradient-boosted tree model for the curved and
   interacting effects a straight line misses: permutation importance,
   partial dependence, and a two-measure heatmap;
4. **rules** -- one shallow decision tree, read as plain slices ("box size
   under 20 px and dark frame: 58% missed");
5. **correlation** -- which measures move together, i.e. which effects the
   regression cannot fully tell apart.

Everything is numpy: the populations are tens of thousands of rows and a
dozen columns, small enough that IRLS and histogram trees cost a second, and
the web image carries no scikit-learn.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from training.services import tag_analytics as ta
from training.services import tag_curves

POPULATIONS = {
    "miss": "missed ground-truth boxes",
    "false_alarm": "false alarms among kept predictions",
}

#: Most rows any analysis runs over. Past this a fixed random sample keeps the
#: page responsive; the bands widen a hair, the trends do not move.
MAX_ROWS = 150_000

#: Fewest rows in which a feature must be measured to enter the joint models.
#: Below half, imputing the rest would make it mostly a guess.
MIN_COVERAGE = 0.5

#: Categorical tags with more levels than this are left out of the models:
#: each level is a column, and twenty thin columns are twenty noisy estimates.
MAX_LEVELS = 10
#: A level held by fewer rows than this is folded into the reference.
MIN_LEVEL_ROWS = 25

TREND_MAX_BINS = 12
TREND_MIN_BIN = 60
TREND_GRID = 60
HIST_BINS = 30

GBM_BINS = 32
GBM_ROUNDS = 250
GBM_RATE = 0.08
GBM_DEPTH = 3
GBM_MIN_LEAF = 30
GBM_L2 = 1.0
GBM_PATIENCE = 30
#: Rows the booster trains and validates on. Boosting is the one costly step;
#: past this more rows buy a smoother curve nobody can see.
GBM_MAX_ROWS = 40_000
PD_GRID = 16
PD_SAMPLE = 600
PAIR_GRID = 10
PAIR_SAMPLE = 500
OBSERVED_CELLS = 5

#: Curve model (section 2's curves): points along each measure, and rows the
#: "everyone set to x" averages run over.
GAM_GRID = 40
GAM_SAMPLE = 2000

#: Bootstrap refits of the tree model. Twenty-five is enough for a 95% band to
#: read as a band rather than a point estimate of one; each refit is a second
#: or less, and the page fetches them after everything else is drawn.
BOOT_REPS = 25
#: Rows each refit trains on. Past this a refit costs time and only narrows a
#: band that the frame count, not the box count, mostly sets.
BOOT_MAX_ROWS = 10_000

RULE_DEPTH = 3
RULE_MIN_LEAF = 40
RULE_MIN_SHARE = 0.02
#: A split must clear this likelihood-ratio statistic (chi-square, 1 df) --
#: p < 0.001 -- or the branch stays a leaf. Depth alone would happily carve
#: noise into a rule that reads like a finding.
RULE_MIN_LR = 10.83

SEED = 20261023


# --------------------------------------------------------------------------
# Small numeric helpers
# --------------------------------------------------------------------------


def _num(value, digits: int = 5):
    if value is None:
        return None
    value = float(value)
    return round(value, digits) if math.isfinite(value) else None


def _nums(values, digits: int = 5) -> list:
    return [_num(v, digits) for v in np.asarray(values, dtype=np.float64)]


def _sigmoid(eta):
    return 1.0 / (1.0 + np.exp(-np.clip(eta, -35, 35)))


def _normal_sf(z: float) -> float:
    """P(Z > z) for a standard normal."""
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def _chi2_sf(stat: float, df: int) -> float:
    """Upper tail of chi-square via Wilson-Hilferty; plenty for a verdict chip."""
    if stat <= 0 or df <= 0:
        return 1.0
    k = float(df)
    z = ((stat / k) ** (1 / 3) - (1 - 2 / (9 * k))) / math.sqrt(2 / (9 * k))
    return _normal_sf(z)


def _rank(values: np.ndarray) -> np.ndarray:
    """Average ranks, ties shared -- what Spearman's rho is a Pearson of."""
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.size, dtype=np.float64)
    ranks[order] = np.arange(values.size, dtype=np.float64)
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    sums = np.bincount(inverse, weights=ranks)
    return sums[inverse] / counts[inverse]


def _spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    if a.size < 10:
        return None
    ra, rb = _rank(a), _rank(b)
    ra -= ra.mean()
    rb -= rb.mean()
    denominator = math.sqrt(float((ra * ra).sum() * (rb * rb).sum()))
    return float((ra * rb).sum() / denominator) if denominator > 0 else None


def _auc(y: np.ndarray, p: np.ndarray) -> float | None:
    """Area under the ROC curve via the rank-sum identity, ties averaged."""
    positives = int(y.sum())
    negatives = y.size - positives
    if not positives or not negatives:
        return None
    ranks = _rank(p)
    return float((ranks[y == 1].sum() - positives * (positives - 1) / 2) / (positives * negatives))


def _logloss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def _wilson(events: float, n: float) -> tuple:
    low, high = tag_curves.wilson(events, n)
    return _num(low), _num(high)


def _deviance(events: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Binomial deviance (2 * negative log-likelihood) of groups at their own rate."""
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.where(n > 0, events / np.maximum(n, 1), 0.0)
        a = np.where(events > 0, events * np.log(np.where(p > 0, p, 1)), 0.0)
        b = np.where(n - events > 0, (n - events) * np.log(np.where(p < 1, 1 - p, 1)), 0.0)
    return -2.0 * (a + b)


def fit_logistic(X: np.ndarray, y: np.ndarray, l2: float = 0.0,
                 iterations: int = 30) -> tuple[np.ndarray, np.ndarray, float]:
    """``(beta, covariance, deviance)`` by Newton/IRLS; column 0 must be the intercept.

    A light ridge (never on the intercept) keeps a level that every one of its
    rows misses from running its coefficient off to infinity; at the sizes
    here it does not visibly move anything else.
    """
    n, k = X.shape
    beta = np.zeros(k)
    mean = min(max(float(y.mean()), 1e-4), 1 - 1e-4)
    beta[0] = math.log(mean / (1 - mean))
    penalty = np.full(k, l2)
    penalty[0] = 0.0
    hessian = np.eye(k)
    for _ in range(iterations):
        p = _sigmoid(X @ beta)
        w = np.maximum(p * (1 - p), 1e-9)
        gradient = X.T @ (y - p) - penalty * beta
        hessian = (X * w[:, None]).T @ X + np.diag(penalty)
        try:
            step = np.linalg.solve(hessian, gradient)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(hessian, gradient, rcond=None)[0]
        beta += step
        if float(np.max(np.abs(step))) < 1e-7:
            break
    p = _sigmoid(X @ beta)
    w = np.maximum(p * (1 - p), 1e-9)
    hessian = (X * w[:, None]).T @ X + np.diag(penalty)
    try:
        covariance = np.linalg.inv(hessian)
    except np.linalg.LinAlgError:
        covariance = np.linalg.pinv(hessian)
    return beta, covariance, 2 * n * _logloss(y, p)


def frame_covariance(X: np.ndarray, y: np.ndarray, beta: np.ndarray, bread: np.ndarray,
                     groups: np.ndarray) -> np.ndarray:
    """Sandwich covariance with frames, not rows, as the independent units.

    ``bread`` is the model-based covariance (the inverse Hessian). The meat
    sums each frame's score before squaring it, so eight boxes of one frame
    that are missed together count as one piece of evidence rather than eight
    -- which is what makes a frame-wide measure's band honest.
    """
    _, inverse = np.unique(groups, return_inverse=True)
    count = int(inverse.max()) + 1 if inverse.size else 0
    if count < 2:
        return bread
    scores = X * (y - _sigmoid(X @ beta))[:, None]
    summed = np.zeros((count, X.shape[1]))
    np.add.at(summed, inverse, scores)
    meat = summed.T @ summed * (count / (count - 1))
    return bread @ meat @ bread


def _wald_p(beta: np.ndarray, covariance: np.ndarray, columns: list[int]) -> float | None:
    """p of "all these coefficients are zero", from the covariance alone (no refit)."""
    if not columns:
        return None
    b = beta[columns]
    V = covariance[np.ix_(columns, columns)]
    try:
        stat = float(b @ np.linalg.solve(V, b))
    except np.linalg.LinAlgError:
        stat = float(b @ np.linalg.pinv(V) @ b)
    return _chi2_sf(max(stat, 0.0), len(columns))


# --------------------------------------------------------------------------
# The design table
# --------------------------------------------------------------------------


@dataclass
class Feature:
    """One column of the population: a measure, or one categorical tag."""

    key: str
    label: str
    kind: str                 # "numeric" | "categorical"
    source: str = "auto"
    # numeric
    raw: np.ndarray | None = field(default=None, repr=False)
    valid: np.ndarray | None = field(default=None, repr=False)
    log: bool = False
    x_format: str = ""
    unit: str = ""
    scope: str = ""
    #: What an entry outside ``valid`` is. Usually "not measured"; crowding on
    #: false alarms uses it for the empty frame, which is a state, not a gap.
    missing_label: str = "not measured"
    # categorical: an index into ``levels`` per row
    levels: list[str] = field(default_factory=list)
    codes: np.ndarray | None = field(default=None, repr=False)
    reference: int = 0

    @property
    def transformed(self) -> np.ndarray:
        """The axis effects are linear on: log10 for sizes, the value otherwise."""
        if not self.log:
            return self.raw
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(self.raw > 0, np.log10(np.where(self.raw > 0, self.raw, 1)), 0.0)

    @property
    def coverage(self) -> float:
        return float(self.valid.mean()) if self.valid is not None and self.valid.size else 0.0

    def fmt(self, value) -> str:
        """A raw value as the page writes it."""
        return format_value(value, self.x_format, self.unit, self.log)

    def describe(self) -> dict:
        return {"key": self.key, "label": self.label, "kind": self.kind,
                "source": self.source, "scope": self.scope,
                "log": self.log, "x_format": self.x_format, "unit": self.unit,
                "coverage": _num(self.coverage, 3) if self.kind == "numeric" else 1.0,
                "levels": self.levels, "reference": (self.levels[self.reference]
                                                     if self.levels else None)}


def format_value(value, x_format: str = "", unit: str = "", log: bool = False) -> str:
    if value is None or not math.isfinite(float(value)):
        return "—"
    value = float(value)
    if x_format == "px":
        return f"{round(value)} px"
    if x_format == "fraction" or (log and value < 1.5):
        p = value * 100
        return (f"{p:.0f}%" if p >= 10 else f"{p:.1f}%" if p >= 1 else f"{p:.2f}%")
    text = f"{value:.0f}" if abs(value) >= 20 else f"{value:.2f}".rstrip("0").rstrip(".")
    if unit and len(unit) <= 3:
        return text + unit if unit in ("°", "%") else f"{text} {unit}"
    return text


@dataclass
class Design:
    population: str
    y: np.ndarray
    features: list[Feature]
    rows: int                       # rows before sampling
    sampled: bool
    class_name: str
    score_cut: float
    iou: float
    notes: list[str]
    skipped: list[dict]
    #: The frame each row came from. Boxes of one frame share its light, its
    #: crowd and its source, and tend to be missed together, so uncertainty that
    #: treats them as independent is too sure of itself; the curve model's bands
    #: and the tree model's bootstrap both count frames, not boxes. ``None``
    #: treats every row as its own frame.
    groups: np.ndarray | None = None
    #: Each row's position in the match table -- a ground-truth box under
    #: ``miss``, an operating prediction under ``false_alarm`` -- so a slice of
    #: rows can be shown as the boxes behind it.
    table_rows: np.ndarray | None = None

    def feature(self, key: str) -> Feature | None:
        for item in self.features:
            if item.key == key:
                return item
        return None


def _row_image(table: ta.MatchTable, population: str) -> tuple[np.ndarray, np.ndarray,
                                                                np.ndarray, np.ndarray]:
    """``(rows, row_image, row_class, y)`` for one population, before any filter."""
    if population == "miss":
        score, _iou = ta.gt_claims(table, tag_curves._primary(table))
        rows = np.arange(table.num_gt)
        return rows, table.gt_image, table.gt_class, (score < table.score_threshold).astype(np.float64)
    verdicts = tag_curves._op_verdicts(table)
    rows = np.nonzero(table.op_score >= table.score_threshold)[0]
    return rows, table.op_image[rows], table.op_class[rows], (1.0 - verdicts[rows])


def _prediction_size(table: ta.MatchTable, index: ta.TagIndex, rows: np.ndarray,
                     in_pixels: bool) -> tuple[np.ndarray, np.ndarray]:
    """Each kept prediction's linear size, where the table recorded its box."""
    size = np.zeros(rows.size)
    valid = np.zeros(rows.size, dtype=bool)
    if not table.has_prediction_geometry:
        return size, valid
    position = np.full(table.op_score.size, -1, dtype=np.int64)
    position[table.op_geom_row] = np.arange(table.op_geom_row.size)
    where = position[rows]
    has = where >= 0
    boxes = table.op_geom_box[where[has]]
    width = np.clip(boxes[:, 2] - boxes[:, 0], 0, None)
    height = np.clip(boxes[:, 3] - boxes[:, 1], 0, None)
    if in_pixels and index.frame_w is not None and index.frame_w.size:
        images = table.op_image[rows[has]]
        fw, fh = index.frame_w[images], index.frame_h[images]
        ok = (fw > 0) & (fh > 0)
        value = np.sqrt(width * fw * height * fh)
        size[np.nonzero(has)[0][ok]] = np.round(value[ok])
        valid[np.nonzero(has)[0][ok]] = True
    else:
        size[has] = np.sqrt(width * height)
        valid[has] = True
    valid &= size > 0
    return size, valid


def build_design(table: ta.MatchTable, index: ta.TagIndex, population: str = "miss",
                 class_id: int | None = None) -> Design:
    """The population as one table: an outcome per row and every usable column."""
    if population not in POPULATIONS:
        raise ValueError(f"unknown population {population!r}")
    rows, row_image, row_class, y = _row_image(table, population)
    notes, skipped = [], []

    keep = np.ones(rows.size, dtype=bool)
    class_name = ""
    if class_id is not None:
        keep &= row_class == class_id
        class_name = table.classes.get(class_id, str(class_id))
    total = int(np.count_nonzero(keep))
    sampled = False
    if total > MAX_ROWS:
        chosen = np.random.default_rng(SEED).choice(np.nonzero(keep)[0], MAX_ROWS, replace=False)
        keep = np.zeros(rows.size, dtype=bool)
        keep[np.sort(chosen)] = True
        sampled = True
        notes.append(f"{total} rows; the analyses below use a fixed random sample of {MAX_ROWS}.")
    rows, row_image, row_class, y = rows[keep], row_image[keep], row_class[keep], y[keep]

    features: list[Feature] = []
    for definition in index.tags:
        if not definition.usable or definition.kind == "person":
            continue
        if definition.name in (ta.BOX_WIDTH_TAG, ta.BOX_HEIGHT_TAG):
            continue  # size already carries them; width and height are collinear with it
        box_scope = definition.kind == "box"
        if box_scope and population != "miss":
            if definition.name == ta.BOX_SIZE_TAG:
                size, valid = _prediction_size(table, index, rows, definition.x_format == "px")
                if valid.any():
                    features.append(Feature(
                        key=definition.name, label="predicted box size", kind="numeric",
                        raw=size, valid=valid, log=True, x_format=definition.x_format,
                        unit=definition.unit, scope="box", source="auto"))
            else:
                skipped.append({"label": definition.display,
                                "why": "measured on ground-truth boxes, which a false alarm has none of"})
            continue
        align = rows if box_scope else row_image
        if definition.raw is not None:
            values = definition.raw[align].astype(np.float64)
            valid = definition.raw_valid[align].copy()
            log = definition.name in tag_curves.LOG_SCALE_TAGS
            if log:
                valid &= values > 0
            missing_label = "not measured"
            if definition.name == ta.CROWDING_TAG and population != "miss":
                # A false alarm in a frame with no ground truth is one by
                # definition. Left on the line, those frames would drag a
                # straight fit into "crowding 0 -> 96% false alarms" and swamp
                # what crowding does among frames that have objects; as the
                # missing flag they become their own column instead.
                valid &= values > 0
                missing_label = "0 — empty frame"
            if np.unique(values[valid]).size < 2:
                continue
            features.append(Feature(
                key=definition.name, label=definition.display, kind="numeric",
                raw=values, valid=valid, log=log,
                x_format=tag_curves._x_format(definition), unit=definition.unit,
                scope="box" if box_scope else "frame", source=definition.source,
                missing_label=missing_label))
            continue

        masks = index.gt_masks if box_scope else index.image_masks
        levels = [value for value in definition.values if (definition.name, value) in masks]
        if len(levels) < 2:
            continue
        if len(levels) > MAX_LEVELS:
            skipped.append({"label": definition.display,
                            "why": f"{len(levels)} values; the models take at most {MAX_LEVELS}"})
            continue
        # First matching level wins for a multi-select answer -- one code per row.
        codes = np.full(rows.size, -1, dtype=np.int64)
        for position, value in enumerate(levels):
            hit = masks[(definition.name, value)][align]
            codes[(codes < 0) & hit] = position
        counts = np.bincount(codes[codes >= 0], minlength=len(levels))
        alive = [i for i, c in enumerate(counts) if c >= MIN_LEVEL_ROWS]
        if len(alive) < 2:
            continue
        if (codes < 0).any():
            levels = levels + ["(other)"]
            codes[codes < 0] = len(levels) - 1
            counts = np.bincount(codes, minlength=len(levels))
        # Thin levels fold into "(other)" so each column has rows behind it.
        thin = [i for i, c in enumerate(counts) if c < MIN_LEVEL_ROWS]
        if thin:
            if "(other)" not in levels:
                levels = levels + ["(other)"]
            other = levels.index("(other)")
            for i in thin:
                codes[codes == i] = other
            used = sorted(set(codes.tolist()))
            remap = {old: new for new, old in enumerate(used)}
            levels = [levels[i] for i in used]
            codes = np.array([remap[c] for c in codes.tolist()], dtype=np.int64)
            counts = np.bincount(codes, minlength=len(levels))
        if len(levels) < 2:
            continue
        features.append(Feature(
            key=definition.name, label=definition.display, kind="categorical",
            levels=levels, codes=codes, reference=int(np.argmax(counts)),
            scope="box" if box_scope else "frame", source=definition.source))

    if class_id is None:
        present = np.unique(row_class)
        if present.size > 1:
            levels = [table.classes.get(int(c), str(int(c))) for c in present]
            codes = np.searchsorted(present, row_class)
            counts = np.bincount(codes, minlength=len(levels))
            features.append(Feature(key="class", label="class", kind="categorical",
                                    levels=levels, codes=codes,
                                    reference=int(np.argmax(counts)), scope="box",
                                    source="match"))

    return Design(population=population, y=y, features=features, rows=total,
                  sampled=sampled, class_name=class_name,
                  score_cut=float(table.score_threshold),
                  iou=float(tag_curves._primary(table)), notes=notes, skipped=skipped,
                  groups=np.asarray(row_image, dtype=np.int64),
                  table_rows=np.asarray(rows, dtype=np.int64))


# --------------------------------------------------------------------------
# 1. Trends: one measure at a time, with the band that says what is real
# --------------------------------------------------------------------------


def _spline_basis(x: np.ndarray, knots: np.ndarray) -> np.ndarray:
    """Natural cubic spline basis (Harrell's form): linear past the end knots.

    ``len(knots) - 1`` columns. Linear tails keep the curve from flicking up
    or down at the edges where the data runs out -- the classic way a smooth
    invents a trend.
    """
    k = knots.size
    scale = (knots[-1] - knots[0]) ** 2 or 1.0
    columns = [x]

    def cube(v):
        return np.maximum(v, 0) ** 3

    for j in range(k - 2):
        term = (cube(x - knots[j])
                - cube(x - knots[k - 2]) * (knots[k - 1] - knots[j]) / (knots[k - 1] - knots[k - 2])
                + cube(x - knots[k - 1]) * (knots[k - 2] - knots[j]) / (knots[k - 1] - knots[k - 2]))
        columns.append(term / scale)
    return np.column_stack(columns)


def _trend_bins(raw: np.ndarray, y: np.ndarray) -> tuple[str, list[dict]]:
    order = np.argsort(raw, kind="mergesort")
    sorted_raw, sorted_y = raw[order], y[order]
    distinct = np.unique(sorted_raw)
    groups = []
    if distinct.size <= TREND_MAX_BINS:
        for value in distinct:
            inside = sorted_raw == value
            groups.append((float(value), float(value), float(value), sorted_y[inside]))
        mode = "discrete"
    else:
        count = max(1, min(TREND_MAX_BINS, raw.size // TREND_MIN_BIN))
        for chunk_raw, chunk_y in zip(np.array_split(sorted_raw, count),
                                      np.array_split(sorted_y, count)):
            groups.append((float(np.median(chunk_raw)), float(chunk_raw[0]),
                           float(chunk_raw[-1]), chunk_y))
        mode = "bins"
    bins = []
    for x, low, high, outcome in groups:
        n, events = int(outcome.size), float(outcome.sum())
        lo, hi = _wilson(events, n)
        bins.append({"x": _num(x), "lo": _num(low), "hi": _num(high), "n": n,
                     "events": int(events), "rate": _num(events / n) if n else None,
                     "low": lo, "high": hi})
    return mode, bins


def _histogram(raw: np.ndarray, log: bool) -> dict:
    values = raw[raw > 0] if log else raw
    if not values.size:
        return {"edges": [], "counts": []}
    low, high = float(values.min()), float(values.max())
    if high <= low:
        return {"edges": [low, low], "counts": [int(values.size)]}
    edges = (np.geomspace(low, high, HIST_BINS + 1) if log
             else np.linspace(low, high, HIST_BINS + 1))
    counts, edges = np.histogram(values, bins=edges)
    return {"edges": _nums(edges), "counts": counts.tolist()}


def _verdict(p_value: float | None, swing: float) -> str:
    """The badge: a real effect (p) that is also big enough to matter (swing)."""
    if p_value is not None and p_value < 0.001 and swing >= 0.03:
        return "clear"
    if p_value is not None and p_value < 0.05 and swing >= 0.015:
        return "weak"
    return "none"


def _describe(grid_t: np.ndarray, grid_raw: np.ndarray, fitted: np.ndarray,
              t: np.ndarray) -> dict:
    """A curve's start, end, swing and shape, read off the middle 90% of the rows."""
    inner_lo, inner_hi = np.quantile(t, [0.05, 0.95])
    inner = (grid_t >= inner_lo) & (grid_t <= inner_hi)
    span = fitted[inner] if inner.any() else fitted
    xs = grid_raw[inner] if inner.any() else grid_raw
    start, end = float(span[0]), float(span[-1])
    peak, trough = float(span.max()), float(span.min())
    swing = peak - trough
    if abs(end - start) >= 0.7 * swing:
        shape = "rising" if end > start else "falling"
    elif peak - max(start, end) > min(start, end) - trough:
        shape = "peaks in the middle"
    else:
        shape = "dips in the middle"
    return {"start": _num(start), "end": _num(end), "min": _num(trough), "max": _num(peak),
            "swing": _num(swing), "shape": shape,
            "from_x": _num(xs[0]), "to_x": _num(xs[-1])}


def trend(feature: Feature, y: np.ndarray, baseline: float) -> dict:
    """One numeric measure against the outcome, alone."""
    valid = feature.valid
    raw, t, outcome = feature.raw[valid], feature.transformed[valid], y[valid]
    result = {"key": feature.key, "label": feature.label, "n": int(raw.size),
              "coverage": _num(feature.coverage, 3), "log": feature.log,
              "x_format": feature.x_format, "unit": feature.unit, "scope": feature.scope}
    mode, bins = _trend_bins(raw, outcome)
    result.update(mode=mode, bins=bins, histogram=_histogram(raw, feature.log),
                  rho=_num(_spearman(raw, outcome), 3))

    distinct = np.unique(t)
    smooth = None
    if outcome.size >= 40 and 0 < outcome.sum() < outcome.size and distinct.size >= 3:
        knots_n = 4 if distinct.size >= 8 else 3
        knots = np.unique(np.quantile(t, np.linspace(0.05, 0.95, knots_n)))
        if knots.size < 3:
            knots = np.unique(np.quantile(t, [0.0, 0.5, 1.0]))
        if knots.size >= 3:
            centre, spread = float(t.mean()), float(t.std()) or 1.0
            z = (t - centre) / spread
            zk = (knots - centre) / spread
            basis = _spline_basis(z, zk)
            X = np.column_stack([np.ones(z.size), basis])
            beta, covariance, deviance = fit_logistic(X, outcome, l2=1e-4)
            null = float(_deviance(np.array([outcome.sum()]), np.array([outcome.size]))[0])
            lr = max(0.0, null - deviance)
            df = basis.shape[1]
            p_value = _chi2_sf(lr, df)

            lo_t, hi_t = np.quantile(t, [0.01, 0.99])
            grid_t = np.linspace(lo_t, hi_t, TREND_GRID)
            G = np.column_stack([np.ones(grid_t.size), _spline_basis((grid_t - centre) / spread, zk)])
            eta = G @ beta
            se = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", G, covariance, G), 0))
            grid_raw = np.power(10.0, grid_t) if feature.log else grid_t
            fitted = _sigmoid(eta)

            # Effect read off the middle 90% of the data, where the curve is held up by rows.
            described = _describe(grid_t, grid_raw, fitted, t)
            smooth = {"x": _nums(grid_raw), "rate": _nums(fitted),
                      "low": _nums(_sigmoid(eta - 1.96 * se)),
                      "high": _nums(_sigmoid(eta + 1.96 * se)),
                      "p_value": _num(p_value, 8), "lr": _num(lr, 3), "df": df,
                      "deviance_explained": _num(lr / null if null > 0 else 0, 4),
                      **described, "verdict": _verdict(p_value, described["swing"] or 0)}
    result["smooth"] = smooth
    # Too few distinct values for a curve (crowding is often just 1 or 2):
    # still say whether the groups differ, by the same likelihood-ratio test
    # over the groups themselves, so the badge never reads "no trend" over two
    # dots 30 points apart.
    result["test"] = None
    if smooth is None and mode == "discrete" and len(bins) >= 2 and outcome.size >= 40:
        events = np.array([b["events"] for b in bins], dtype=np.float64)
        counts = np.array([b["n"] for b in bins], dtype=np.float64)
        lr = float(_deviance(events.sum(), counts.sum()) - _deviance(events, counts).sum())
        p_value = _chi2_sf(lr, len(bins) - 1)
        rates = events / np.maximum(counts, 1)
        swing = float(rates.max() - rates.min())
        result["test"] = {"p_value": _num(p_value, 8), "verdict": _verdict(p_value, swing),
                          "shape": "rising" if rates[-1] > rates[0] else "falling",
                          "start": _num(rates[0]), "end": _num(rates[-1]),
                          "swing": _num(swing),
                          "from_x": bins[0]["x"], "to_x": bins[-1]["x"]}
    result["baseline"] = _num(baseline)
    return result


# --------------------------------------------------------------------------
# 2. Regression: every measure at once
# --------------------------------------------------------------------------


@dataclass
class Column:
    feature: str
    level: str | None      # categorical level, or None for the measure itself
    missing: bool = False  # the "not measured" indicator of a measure


def _matrix(design: Design, features: list[Feature]) -> tuple[np.ndarray, list[Column], dict]:
    """Standardized numeric columns (+ missing flags) and level indicators.

    Unmeasured entries take the median, and a flag column takes the
    difference -- dropping every row missing any one measure would leave the
    model a much smaller and differently-shaped population.
    """
    n = design.y.size
    blocks = [np.ones((n, 1))]
    columns: list[Column] = []
    scaling = {}
    for feature in features:
        if feature.kind == "numeric":
            t = feature.transformed
            valid = feature.valid
            centre = float(np.median(t[valid]))
            filled = np.where(valid, t, centre)
            mean, sd = float(filled.mean()), float(filled.std()) or 1.0
            blocks.append(((filled - mean) / sd)[:, None])
            columns.append(Column(feature.key, None))
            # The fill's own position on the column: where a "not measured" row sits.
            scaling[feature.key] = (mean, sd, (centre - mean) / sd)
            if (~valid).mean() > 0.01 or feature.missing_label != "not measured":
                blocks.append((~valid).astype(np.float64)[:, None])
                columns.append(Column(feature.key, None, missing=True))
        else:
            for position, level in enumerate(feature.levels):
                if position == feature.reference:
                    continue
                blocks.append((feature.codes == position).astype(np.float64)[:, None])
                columns.append(Column(feature.key, level))
    return np.hstack(blocks), columns, scaling


def _effects(design: Design, features: list[Feature], X: np.ndarray, columns: list[Column],
             scaling: dict, beta: np.ndarray, covariance: np.ndarray) -> dict:
    """``{(feature, level): effect}`` -- each coefficient in the reader's units.

    The odds ratio is one number for every row (the model has no interactions),
    but the rates it implies are not: the same x2 on the odds moves a 5% row
    four points and a 40% row seventeen. So ``rate_from``/``rate_to`` set every
    real row to the "from" state, then to the "to" state, and average the
    predictions -- an average marginal effect. Evaluating one "average row"
    instead would quote a box that does not exist (30% of a source, a fraction
    of an occlusion level) and, the sigmoid being curved, a different rate.
    """
    eta = X @ beta
    positions: dict[str, list[int]] = {}
    for position, column in enumerate(columns, start=1):
        positions.setdefault(column.feature, []).append(position)
    effects = {}
    for position, column in enumerate(columns, start=1):
        feature = design.feature(column.feature)
        b, se = float(beta[position]), float(math.sqrt(max(covariance[position, position], 0)))
        own = positions[column.feature]
        if column.missing:
            delta = 1.0
            contrast = ("the rest", feature.missing_label)
            # "To": flagged, the value at the fill an unmeasured row carries.
            # "From": every row as it is, unflagged.
            value = own[0]
            fill = scaling[feature.key][2]
            eta_from = eta - b * X[:, position]
            eta_to = eta_from + b + beta[value] * (fill - X[:, value])
        elif column.level is not None:
            delta = 1.0
            contrast = (feature.levels[feature.reference], column.level)
            # Every row moved to the reference level, then to this one -- so a
            # row already on a third level is not left holding two at once.
            eta_from = eta - X[:, own] @ beta[own]
            eta_to = eta_from + b
        else:
            mean, sd, _fill = scaling[feature.key]
            t = feature.transformed[feature.valid]
            q25, q75 = np.quantile(t, [0.25, 0.75])
            if q75 <= q25:
                # Heavy ties (most frames hold one box): the 10th/90th, and failing
                # that one step up from the typical value -- never min to max,
                # which on a long tail would quote the effect of a rare extreme.
                q25, q75 = np.quantile(t, [0.10, 0.90])
            if q75 <= q25:
                above = np.unique(t[t > q25])
                q75 = float(above[0]) if above.size else q25 + 1.0
            delta = float((q75 - q25) / sd)
            raw_lo = 10 ** q25 if feature.log else q25
            raw_hi = 10 ** q75 if feature.log else q75
            contrast = (feature.fmt(raw_lo), feature.fmt(raw_hi))
            z25 = (q25 - mean) / sd
            eta_from = eta + b * (z25 - X[:, position])
            eta_to = eta_from + b * delta
        log_or = b * delta
        z = b / se if se > 0 else 0.0
        effects[(column.feature, column.level, column.missing)] = {
            "feature": column.feature, "label": feature.label,
            "level": column.level, "missing": column.missing,
            "missing_label": feature.missing_label if column.missing else None,
            "from": contrast[0], "to": contrast[1],
            "odds_ratio": _num(math.exp(max(min(log_or, 30), -30)), 4),
            "low": _num(math.exp(max(min((b - 1.96 * se) * delta, 30), -30)), 4),
            "high": _num(math.exp(max(min((b + 1.96 * se) * delta, 30), -30)), 4),
            "p_value": _num(2 * _normal_sf(abs(z)), 8),
            "rate_from": _num(float(_sigmoid(eta_from).mean())),
            "rate_to": _num(float(_sigmoid(eta_to).mean())),
        }
    return effects


def _model_features(design: Design) -> tuple[list[Feature], list[dict]]:
    chosen, left_out = [], []
    for feature in design.features:
        if feature.kind == "numeric" and feature.coverage < MIN_COVERAGE:
            left_out.append({"label": feature.label,
                             "why": f"measured on only {feature.coverage:.0%} of rows"})
            continue
        chosen.append(feature)
    return chosen, left_out


def regression(design: Design) -> dict:
    features, left_out = _model_features(design)
    y = design.y
    if not features or y.sum() == 0 or y.sum() == y.size:
        return {"available": False, "why": "Nothing to regress: no usable measure, "
                "or every row has the same outcome.", "left_out": left_out}
    X, columns, scaling = _matrix(design, features)
    beta, covariance, deviance = fit_logistic(X, y, l2=1.0)
    null = 2 * y.size * _logloss(y, np.full(y.size, y.mean()))
    adjusted = _effects(design, features, X, columns, scaling, beta, covariance)
    auc = _auc(y, _sigmoid(X @ beta))

    rows = []
    for feature in features:
        Xf, cf, sf = _matrix(design, [feature])
        bf, covf, _ = fit_logistic(Xf, y, l2=1.0)
        alone = _effects(design, [feature], Xf, cf, sf, bf, covf)
        for key, effect in adjusted.items():
            if key[0] != feature.key:
                continue
            solo = alone.get(key) or {}
            row = {**effect, "alone": {k: solo.get(k) for k in
                                       ("odds_ratio", "low", "high", "p_value",
                                        "rate_from", "rate_to")}}
            a = max(effect["odds_ratio"] or 1, 1e-6)
            s = max(solo.get("odds_ratio") or 1, 1e-6)
            # Confounded: alone and adjusted disagree in direction, or by over 2x in size.
            row["confounded"] = bool(
                (math.log(a) * math.log(s) < 0 and min(abs(math.log(a)), abs(math.log(s))) > 0.1)
                or abs(math.log(a) - math.log(s)) > math.log(2))
            rows.append(row)
    rows.sort(key=lambda r: -abs(math.log(r["odds_ratio"] or 1)))
    return {"available": True, "effects": rows, "rows": int(y.size),
            "pseudo_r2": _num(1 - deviance / null if null > 0 else 0, 4),
            "auc_in_sample": _num(auc, 4), "left_out": left_out,
            "baseline": _num(float(y.mean()))}


# --------------------------------------------------------------------------
# 2b. Curves: every measure at once, each free to bend
# --------------------------------------------------------------------------


@dataclass
class Smooth:
    """Where one measure lives in the curve model's matrix, and how to rebuild it."""

    columns: list[int]          # spline columns; the first is the straight term
    flag: int | None            # its "not measured" column, if it has one
    centre: float
    spread: float
    knots: np.ndarray           # standardized; fewer than 3 means straight only

    def basis(self, t: np.ndarray) -> np.ndarray:
        z = (np.asarray(t, dtype=np.float64) - self.centre) / self.spread
        return _spline_basis(z, self.knots) if self.knots.size >= 3 else z[:, None]


def _curve_matrix(design: Design, features: list[Feature]) -> tuple[np.ndarray, dict[str, Smooth]]:
    """Section 2's matrix with each measure's single column swapped for a spline.

    The spline is section 1's: a natural cubic on the measure's own axis (log
    for sizes), knots at the 5th..95th percentiles of the measured rows,
    straight past the ends. Unmeasured rows take the median and a flag, as in
    the straight model; categoricals are the same 0/1 columns.
    """
    n = design.y.size
    blocks = [np.ones((n, 1))]
    smooths: dict[str, Smooth] = {}
    width = 1
    for feature in features:
        if feature.kind == "numeric":
            t, valid = feature.transformed, feature.valid
            fill = float(np.median(t[valid]))
            filled = np.where(valid, t, fill)
            centre, spread = float(filled.mean()), float(filled.std()) or 1.0
            z = (t[valid] - centre) / spread
            count = 4 if np.unique(z).size >= 8 else 3
            knots = np.unique(np.quantile(z, np.linspace(0.05, 0.95, count)))
            if knots.size < 3:
                knots = np.unique(np.quantile(z, [0.0, 0.5, 1.0]))
            smooth = Smooth([], None, centre, spread, knots)
            basis = smooth.basis(filled)
            smooth.columns = list(range(width, width + basis.shape[1]))
            blocks.append(basis)
            width += basis.shape[1]
            if (~valid).mean() > 0.01 or feature.missing_label != "not measured":
                blocks.append((~valid).astype(np.float64)[:, None])
                smooth.flag = width
                width += 1
            smooths[feature.key] = smooth
        else:
            for position, _level in enumerate(feature.levels):
                if position == feature.reference:
                    continue
                blocks.append((feature.codes == position).astype(np.float64)[:, None])
                width += 1
    return np.hstack(blocks), smooths


def curves(design: Design) -> dict:
    """Each measure's own curve, with every other column held at its real values.

    Section 2's model gives each measure one straight slope; this one lets it
    bend, so a hill or a plateau survives being adjusted for the rest. Each
    curve is "everyone set to x": every sampled row moved to x, predicted,
    averaged -- the same reading as section 3's effect curves, but from a model
    that carries a confidence band. The band, and both p-values, count frames
    rather than boxes (see :func:`frame_covariance`).
    """
    features, left_out = _model_features(design)
    y = design.y
    numeric = [f for f in features if f.kind == "numeric"]
    if not numeric or y.size < 100 or y.sum() < 10 or y.size - y.sum() < 10:
        return {"available": False, "left_out": left_out,
                "why": "Too few rows, too few errors, or no measure to draw a curve for."}
    X, smooths = _curve_matrix(design, features)
    beta, bread, _ = fit_logistic(X, y, l2=1.0)
    by_frame = design.groups is not None
    covariance = frame_covariance(X, y, beta, bread, design.groups) if by_frame else bread
    # The straight model of section 2, drawn on the same axes for comparison.
    Xl, lcolumns, scaling = _matrix(design, features)
    beta_l, _, _ = fit_logistic(Xl, y, l2=1.0)
    straight_at = {(c.feature, c.missing): i for i, c in enumerate(lcolumns, start=1)
                   if c.level is None}

    sample = np.random.default_rng(SEED).choice(y.size, min(GAM_SAMPLE, y.size), replace=False)
    Xs, Xls = X[sample], Xl[sample]
    out = []
    for feature in numeric:
        smooth = smooths[feature.key]
        t = feature.transformed[feature.valid]
        distinct = np.unique(t)
        discrete = distinct.size <= TREND_MAX_BINS
        grid_t = distinct if discrete else np.linspace(*np.quantile(t, [0.01, 0.99]), GAM_GRID)
        grid_raw = np.power(10.0, grid_t) if feature.log else grid_t
        mean_l, sd_l, _fill = scaling[feature.key]
        rate, low, high, straight = [], [], [], []
        for g, row in zip(grid_t, smooth.basis(grid_t)):
            Xg = Xs.copy()
            Xg[:, smooth.columns] = row
            if smooth.flag is not None:
                Xg[:, smooth.flag] = 0.0
            p = _sigmoid(Xg @ beta)
            r = min(max(float(p.mean()), 1e-6), 1 - 1e-6)
            # Delta method on the averaged rate, then carried to the log-odds
            # scale so the band bends toward 0% and 100% instead of crossing them.
            gradient = (p * (1 - p)) @ Xg / p.size
            se = math.sqrt(max(float(gradient @ covariance @ gradient), 0.0)) / (r * (1 - r))
            logit = math.log(r / (1 - r))
            rate.append(r)
            low.append(float(_sigmoid(logit - 1.96 * se)))
            high.append(float(_sigmoid(logit + 1.96 * se)))
            Xlg = Xls.copy()
            Xlg[:, straight_at[(feature.key, False)]] = (g - mean_l) / sd_l
            if (feature.key, True) in straight_at:
                Xlg[:, straight_at[(feature.key, True)]] = 0.0
            straight.append(float(_sigmoid(Xlg @ beta_l).mean()))
        p_value = _wald_p(beta, covariance, smooth.columns)
        p_curved = _wald_p(beta, covariance, smooth.columns[1:]) if len(smooth.columns) > 1 else None
        described = _describe(grid_t, grid_raw, np.array(rate), t)
        mode, bins = _trend_bins(feature.raw[feature.valid], y[feature.valid])
        out.append({"key": feature.key, "label": feature.label, "log": feature.log,
                    "x_format": feature.x_format, "unit": feature.unit, "scope": feature.scope,
                    "coverage": _num(feature.coverage, 3), "discrete": bool(discrete),
                    "x": _nums(grid_raw), "rate": _nums(rate), "low": _nums(low),
                    "high": _nums(high), "straight": _nums(straight), "bins": bins,
                    "p_value": _num(p_value, 8), "p_curved": _num(p_curved, 8),
                    **described, "verdict": _verdict(p_value, described["swing"] or 0)})
    order = {"clear": 0, "weak": 1, "none": 2}
    out.sort(key=lambda c: (order[c["verdict"]], -(c["swing"] or 0)))
    return {"available": True, "curves": out, "rows": int(y.size), "by_frame": by_frame,
            "frames": int(np.unique(design.groups).size) if by_frame else int(y.size),
            "baseline": _num(float(y.mean())), "left_out": left_out}


# --------------------------------------------------------------------------
# 3. Gradient-boosted trees: curves, interactions, importance
# --------------------------------------------------------------------------


@dataclass
class Binned:
    """Features as small integers: 0 = not measured, 1..k = quantile bins."""

    codes: np.ndarray                 # (rows, columns) uint8
    columns: list[tuple[str, str | None]]   # (feature key, level) per column
    nbins: list[int]                  # bins per column, counting the missing bin 0
    edges: list[np.ndarray]           # raw-value upper edges of bins 1..k-1
    reps: list[np.ndarray]            # representative raw value per bin 1..k


def bin_features(features: list[Feature]) -> Binned:
    codes, columns, nbins, edges, reps = [], [], [], [], []
    for feature in features:
        if feature.kind == "numeric":
            t, raw, valid = feature.transformed, feature.raw, feature.valid
            quantiles = np.unique(np.quantile(t[valid], np.linspace(0, 1, GBM_BINS + 1)[1:-1]))
            # A cut at the minimum itself (heavy ties there) would leave bin 1
            # empty, and a rule could then read "crowding < 1" for no rows.
            quantiles = quantiles[quantiles > t[valid].min()]
            bins = np.zeros(t.size, dtype=np.int64)
            bins[valid] = np.searchsorted(quantiles, t[valid], side="right") + 1
            k = int(quantiles.size + 1)
            rep = np.array([float(np.median(raw[valid][bins[valid] == b])) if
                            np.any(bins[valid] == b) else np.nan for b in range(1, k + 1)])
            upper = np.power(10.0, quantiles) if feature.log else quantiles
            codes.append(bins)
            columns.append((feature.key, None))
            nbins.append(k + 1)
            edges.append(upper)
            reps.append(rep)
        else:
            for position, level in enumerate(feature.levels):
                if position == feature.reference:
                    continue
                codes.append((feature.codes == position).astype(np.int64) + 1)
                columns.append((feature.key, level))
                nbins.append(3)
                edges.append(np.array([0.5]))
                reps.append(np.array([0.0, 1.0]))
    return Binned(np.column_stack(codes).astype(np.uint8) if codes else np.zeros((0, 0), np.uint8),
                  columns, nbins, edges, reps)


@dataclass
class Tree:
    feature: np.ndarray     # column per node, -1 for a leaf
    threshold: np.ndarray   # go left when 1 <= bin <= threshold
    missing_left: np.ndarray
    left: np.ndarray
    right: np.ndarray
    value: np.ndarray


def _best_split(codes: np.ndarray, nbins: list[int], node_of: np.ndarray, nodes: int,
                stat_a: np.ndarray, stat_b: np.ndarray, gain_fn, min_leaf: int):
    """Per node, the best ``(gain, column, threshold, missing_left)`` over every column.

    ``stat_a``/``stat_b`` are what the gain needs summed per side (gradient and
    hessian for boosting; events and count for the rule tree). One bincount per
    column per tree level finds every node's split at once.
    """
    best = [(0.0, -1, 0, False)] * nodes
    count = np.ones(node_of.size)
    for column in range(codes.shape[1]):
        k = nbins[column]
        key = node_of * k + codes[:, column]
        a = np.bincount(key, weights=stat_a, minlength=nodes * k).reshape(nodes, k)
        b = np.bincount(key, weights=stat_b, minlength=nodes * k).reshape(nodes, k)
        c = np.bincount(key, weights=count, minlength=nodes * k).reshape(nodes, k)
        # Left = bins 1..t (cumulative), optionally plus the missing bin 0.
        ca, cb, cc = np.cumsum(a[:, 1:], axis=1)[:, :-1], np.cumsum(b[:, 1:], axis=1)[:, :-1], \
            np.cumsum(c[:, 1:], axis=1)[:, :-1]
        if ca.shape[1] == 0:
            continue
        ta_, tb, tc = a.sum(axis=1, keepdims=True), b.sum(axis=1, keepdims=True), \
            c.sum(axis=1, keepdims=True)
        for missing_left in (False, True):
            la = ca + (a[:, :1] if missing_left else 0)
            lb = cb + (b[:, :1] if missing_left else 0)
            lc = cc + (c[:, :1] if missing_left else 0)
            gain = gain_fn(la, lb, ta_ - la, tb - lb, ta_, tb)
            if missing_left and not c[:, 0].any():
                continue  # nothing unmeasured: both directions are the same split
            gain = np.where((lc >= min_leaf) & (tc - lc >= min_leaf), gain, -np.inf)
            arg = np.argmax(gain, axis=1)
            for node in range(nodes):
                g = float(gain[node, arg[node]])
                if g > best[node][0]:
                    best[node] = (g, column, int(arg[node]) + 1, missing_left)
    return best


def _grow(codes, nbins, stat_a, stat_b, gain_fn, leaf_fn, depth, min_leaf, min_gain=0.0):
    """One tree, level by level. Leaves are filled by ``leaf_fn(a, b)``."""
    n = codes.shape[0]
    feature, threshold, missing_left, left, right, value = [-1], [0], [False], [0], [0], [0.0]
    node_of = np.zeros(n, dtype=np.int64)
    frontier = [0]
    for _level in range(depth):
        if not frontier:
            break
        local = {node: i for i, node in enumerate(frontier)}
        mapped = np.array([local.get(int(v), -1) for v in range(len(feature))])[node_of]
        live = mapped >= 0
        if not live.any():
            break
        if live.all():
            best = _best_split(codes, nbins, mapped, len(frontier), stat_a, stat_b,
                               gain_fn, min_leaf)
        else:
            best = _best_split(codes[live], nbins, mapped[live], len(frontier),
                               stat_a[live], stat_b[live], gain_fn, min_leaf)
        next_frontier = []
        for node, (gain, column, cut, miss_left) in zip(frontier, best):
            if column < 0 or gain <= min_gain:
                continue
            feature[node], threshold[node], missing_left[node] = column, cut, miss_left
            for side in ("l", "r"):
                feature.append(-1)
                threshold.append(0)
                missing_left.append(False)
                left.append(0)
                right.append(0)
                value.append(0.0)
            left[node], right[node] = len(feature) - 2, len(feature) - 1
            next_frontier += [left[node], right[node]]
        node_of = _route(codes, np.array(feature), np.array(threshold), np.array(missing_left),
                         np.array(left), np.array(right), node_of)
        frontier = next_frontier
    sums_a = np.bincount(node_of, weights=stat_a, minlength=len(feature))
    sums_b = np.bincount(node_of, weights=stat_b, minlength=len(feature))
    for node in range(len(feature)):
        if feature[node] < 0:
            value[node] = leaf_fn(sums_a[node], sums_b[node])
    return Tree(np.array(feature), np.array(threshold), np.array(missing_left, dtype=bool),
                np.array(left), np.array(right), np.array(value)), node_of


def _route(codes, feature, threshold, missing_left, left, right, node_of):
    """Advance every row one step down from the node it is at."""
    f = feature[node_of]
    split = f >= 0
    if not split.any():
        return node_of
    idx = np.nonzero(split)[0]
    bins = codes[idx, f[idx]]
    go_left = np.where(bins == 0, missing_left[node_of[idx]], bins <= threshold[node_of[idx]])
    out = node_of.copy()
    out[idx] = np.where(go_left, left[node_of[idx]], right[node_of[idx]])
    return out


def _leaf_of(tree: Tree, codes: np.ndarray, depth: int) -> np.ndarray:
    node = np.zeros(codes.shape[0], dtype=np.int64)
    for _ in range(depth):
        node = _route(codes, tree.feature, tree.threshold, tree.missing_left,
                      tree.left, tree.right, node)
    return node


@dataclass
class Booster:
    base: float
    trees: list[Tree]

    def margin(self, codes: np.ndarray) -> np.ndarray:
        eta = np.full(codes.shape[0], self.base)
        for tree in self.trees:
            eta += tree.value[_leaf_of(tree, codes, GBM_DEPTH)]
        return eta

    def predict(self, codes: np.ndarray) -> np.ndarray:
        return _sigmoid(self.margin(codes))

    def contributions(self, codes: np.ndarray) -> np.ndarray:
        """``(trees, rows)``: what each tree adds to each row's margin."""
        return np.array([tree.value[_leaf_of(tree, codes, GBM_DEPTH)] for tree in self.trees]) \
            if self.trees else np.zeros((0, codes.shape[0]))

    def uses(self, columns: list[int]) -> np.ndarray:
        """Which trees split on any of ``columns``."""
        wanted = set(columns)
        return np.array([bool(wanted & set(tree.feature[tree.feature >= 0].tolist()))
                         for tree in self.trees], dtype=bool)


def _boost_gain(gl, hl, gr, hr, gt, ht):
    return gl * gl / (hl + GBM_L2) + gr * gr / (hr + GBM_L2) - gt * gt / (ht + GBM_L2)


def train_booster(codes: np.ndarray, nbins: list[int], y: np.ndarray, train: np.ndarray,
                  hold: np.ndarray) -> tuple[Booster, dict]:
    """Logistic-loss boosting with early stopping on the held-out rows."""
    mean = min(max(float(y[train].mean()), 1e-4), 1 - 1e-4)
    base = math.log(mean / (1 - mean))
    booster = Booster(base, [])
    eta_train = np.full(train.size, base)
    eta_hold = np.full(hold.size, base)
    ct, ch, yt, yh = codes[train], codes[hold], y[train], y[hold]
    best_loss, best_round, history = _logloss(yh, _sigmoid(eta_hold)), 0, []
    baseline_loss = best_loss
    for round_ in range(GBM_ROUNDS):
        p = _sigmoid(eta_train)
        g, h = yt - p, np.maximum(p * (1 - p), 1e-6)
        tree, leaves = _grow(ct, nbins, g, h, _boost_gain,
                             lambda a, b: GBM_RATE * a / (b + GBM_L2), GBM_DEPTH, GBM_MIN_LEAF)
        booster.trees.append(tree)
        eta_train += tree.value[leaves]
        eta_hold += tree.value[_leaf_of(tree, ch, GBM_DEPTH)]
        loss = _logloss(yh, _sigmoid(eta_hold))
        history.append(loss)
        if loss < best_loss - 1e-6:
            best_loss, best_round = loss, round_ + 1
        elif round_ + 1 - best_round >= GBM_PATIENCE:
            break
    booster.trees = booster.trees[:best_round]
    return booster, {"rounds": best_round, "holdout_loss": _num(best_loss, 5),
                     "baseline_loss": _num(baseline_loss, 5)}


def _groups(binned: Binned) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = {}
    for position, (key, _level) in enumerate(binned.columns):
        groups.setdefault(key, []).append(position)
    return groups


def _pd_picks(binned: Binned, column: int) -> list[int]:
    """The bins a measure's effect curve is drawn at: up to ``PD_GRID``, spread evenly."""
    k = binned.nbins[column]
    return [int(b) for b in np.unique(np.linspace(1, k - 1, min(PD_GRID, k - 1)).round())
            if math.isfinite(binned.reps[column][int(b) - 1])]


def _partial_dependence(booster: Booster, binned: Binned, features: list[Feature],
                        base_codes: np.ndarray) -> dict[str, list[float]]:
    """``{feature: rates}``: every sampled row set to one value, predicted, averaged.

    One rate per grid bin for a measure, one per level for a categorical. Every
    other column keeps each row's real value, so the curve is that one
    column's own effect over the eval's real mix of everything else.
    """
    out = {}
    for key, positions in _groups(binned).items():
        feature = next(f for f in features if f.key == key)
        if feature.kind == "numeric":
            column = positions[0]
            picks = _pd_picks(binned, column)
            # Every grid point's copy of the sample in one stacked predict call.
            trial = np.repeat(base_codes[None], len(picks), axis=0)
            trial[:, :, column] = np.array(picks, dtype=np.uint8)[:, None]
            out[key] = booster.predict(trial.reshape(-1, base_codes.shape[1])) \
                .reshape(len(picks), -1).mean(axis=1).tolist()
        else:
            rates = []
            for level in feature.levels:
                trial = base_codes.copy()
                for column in positions:
                    trial[:, column] = 2 if binned.columns[column][1] == level else 1
                rates.append(float(booster.predict(trial).mean()))
            out[key] = rates
    return out


def boosted(design: Design, cache: dict) -> dict:
    features, left_out = _model_features(design)
    y = design.y
    if not features or y.size < 200 or y.sum() < 20 or y.size - y.sum() < 20:
        return {"available": False, "left_out": left_out,
                "why": "Too few rows or too few events to train a model worth reading."}
    binned = bin_features(features)
    rng = np.random.default_rng(SEED)
    order = rng.permutation(y.size)[:GBM_MAX_ROWS]
    split = int(order.size * 0.8)
    train, hold = np.sort(order[:split]), np.sort(order[split:])
    booster, fit = train_booster(binned.codes, binned.nbins, y, train, hold)
    cache["booster"], cache["binned"], cache["features"] = booster, binned, features

    ch, yh = binned.codes[hold], y[hold]
    contributions = booster.contributions(ch)
    margin = booster.base + contributions.sum(axis=0)
    base_auc = _auc(yh, _sigmoid(margin))
    importance = []
    for key, positions in _groups(binned).items():
        drops = []
        # Shuffling a column only changes the trees that split on it, so only
        # those are re-run -- the rest of the margin is reused as it stands.
        touched = booster.uses(positions)
        for repeat in range(3):
            shuffled = ch.copy()
            perm = np.random.default_rng(SEED + repeat).permutation(ch.shape[0])
            shuffled[:, positions] = ch[perm][:, positions]
            trial = margin.copy()
            for t in np.nonzero(touched)[0]:
                tree = booster.trees[t]
                trial += tree.value[_leaf_of(tree, shuffled, GBM_DEPTH)] - contributions[t]
            auc = _auc(yh, _sigmoid(trial))
            if base_auc is not None and auc is not None:
                drops.append(base_auc - auc)
        feature = next(f for f in features if f.key == key)
        importance.append({"feature": key, "label": feature.label,
                           "drop": _num(float(np.mean(drops)) if drops else 0.0, 4),
                           "spread": _num(float(np.std(drops)) if drops else 0.0, 4)})
    importance.sort(key=lambda row: -(row["drop"] or 0))

    sample = np.random.default_rng(SEED).choice(y.size, min(PD_SAMPLE, y.size), replace=False)
    cache["pd_sample"], cache["rounds"] = sample, fit["rounds"]
    dependence = _partial_dependence(booster, binned, features, binned.codes[sample])
    curves = []
    for key, positions in _groups(binned).items():
        feature = next(f for f in features if f.key == key)
        if feature.kind == "numeric":
            column = positions[0]
            k = binned.nbins[column]
            xs = [binned.reps[column][b - 1] for b in _pd_picks(binned, column)]
            observed = _observed_by_bin(binned.codes[:, column], y, k, binned.reps[column])
            curves.append({"feature": key, "label": feature.label, "kind": "numeric",
                           "x": _nums(xs), "rate": _nums(dependence[key]), "observed": observed,
                           "log": feature.log, "x_format": feature.x_format,
                           "unit": feature.unit})
        else:
            bars = []
            for position, level in enumerate(feature.levels):
                share = feature.codes == position
                bars.append({"level": level, "rate": _num(dependence[key][position]),
                             "observed": _num(float(y[share].mean())) if share.any() else None,
                             "n": int(share.sum())})
            curves.append({"feature": key, "label": feature.label, "kind": "categorical",
                           "bars": bars})
    rank = {row["feature"]: i for i, row in enumerate(importance)}
    curves.sort(key=lambda c: rank.get(c["feature"], 99))

    numeric = [row["feature"] for row in importance
               if next(f for f in features if f.key == row["feature"]).kind == "numeric"]
    return {"available": True, "rows": int(y.size), "train": int(train.size),
            "holdout": int(hold.size), "auc": _num(base_auc, 4), **fit,
            "importance": importance, "curves": curves,
            "numeric": [{"key": k, "label": next(f for f in features if f.key == k).label}
                        for k in numeric],
            "default_pair": numeric[:2] if len(numeric) >= 2 else None,
            "left_out": left_out, "baseline": _num(float(y.mean()))}


def _observed_by_bin(codes: np.ndarray, y: np.ndarray, k: int, reps: np.ndarray) -> list:
    """Raw outcome rate per model bin, merged to ~10 points so it reads as dots."""
    counts = np.bincount(codes, minlength=k)[1:]
    events = np.bincount(codes, weights=y, minlength=k)[1:]
    groups = np.array_split(np.arange(k - 1), min(10, k - 1))
    out = []
    for group in groups:
        n = float(counts[group].sum())
        if n < 1:
            continue
        e = float(events[group].sum())
        x = np.nanmedian(reps[group]) if np.isfinite(reps[group]).any() else None
        lo, hi = _wilson(e, n)
        out.append({"x": _num(x), "rate": _num(e / n), "low": lo, "high": hi, "n": int(n)})
    return out


def _cells(feature: Feature, values: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Each value's cell on an observed-heatmap axis, and the cells' labels.

    Quintiles for a continuous measure; one cell per value for a measure with
    only a few (crowding) -- quantile edges over two integers collapse into
    one cell and hide the very split the reader is asking about.
    """
    distinct = np.unique(values)
    if distinct.size <= OBSERVED_CELLS + 1:
        return np.searchsorted(distinct, values), [feature.fmt(v) for v in distinct]
    edges = np.unique(np.quantile(values, np.linspace(0, 1, OBSERVED_CELLS + 1)))
    index = np.clip(np.searchsorted(edges, values, side="right") - 1, 0, edges.size - 2)
    labels = [f"{feature.fmt(edges[i])}–{feature.fmt(edges[i + 1])}" for i in range(edges.size - 1)]
    return index, labels


def pair_heatmap(design: Design, cache: dict, a: str, b: str) -> dict:
    """Two measures at once: the model's partial dependence and the raw rate."""
    booster, binned, features = cache.get("booster"), cache.get("binned"), cache.get("features")
    if booster is None:
        raise ValueError("no model")
    groups = _groups(binned)
    fa = next((f for f in features if f.key == a and f.kind == "numeric"), None)
    fb = next((f for f in features if f.key == b and f.kind == "numeric"), None)
    if fa is None or fb is None or a == b:
        raise ValueError("pick two different measures")
    ca, cb = groups[a][0], groups[b][0]

    def grid(column):
        k = binned.nbins[column] - 1
        picks = np.unique(np.linspace(1, k, min(PAIR_GRID, k)).round().astype(int))
        return [int(p) for p in picks if math.isfinite(binned.reps[column][p - 1])]

    ga, gb = grid(ca), grid(cb)
    y = design.y
    sample = np.random.default_rng(SEED).choice(y.size, min(PAIR_SAMPLE, y.size), replace=False)
    base_codes = binned.codes[sample]
    cells = [(va, vb) for vb in gb for va in ga]
    trial = np.repeat(base_codes[None], len(cells), axis=0)
    trial[:, :, ca] = np.array([c[0] for c in cells], dtype=np.uint8)[:, None]
    trial[:, :, cb] = np.array([c[1] for c in cells], dtype=np.uint8)[:, None]
    means = booster.predict(trial.reshape(-1, base_codes.shape[1])).reshape(len(cells), -1).mean(axis=1)
    model = [[_num(means[j * len(ga) + i]) for i in range(len(ga))] for j in range(len(gb))]

    # Observed: quantile cells over rows measured on both, with the count behind each.
    both = fa.valid & fb.valid
    observed = {"x_labels": [], "y_labels": [], "cells": []}
    if both.sum() >= 100:
        xa, xb, yy = fa.raw[both], fb.raw[both], y[both]
        ia, la = _cells(fa, xa)
        ib, lb = _cells(fb, xb)
        cells = []
        for j in range(len(lb)):
            row = []
            for i in range(len(la)):
                inside = (ia == i) & (ib == j)
                n = int(inside.sum())
                e = float(yy[inside].sum())
                lo, hi = _wilson(e, n)
                row.append({"rate": _num(e / n) if n else None, "n": n, "low": lo, "high": hi})
            cells.append(row)
        observed = {"x_labels": la, "y_labels": lb, "cells": cells}

    def axis(feature, column, picks):
        return {"key": feature.key, "label": feature.label, "log": feature.log,
                "x_format": feature.x_format, "unit": feature.unit,
                "values": _nums([binned.reps[column][p - 1] for p in picks])}

    return {"x": axis(fa, ca, ga), "y": axis(fb, cb, gb), "model": model,
            "observed": observed, "baseline": _num(float(y.mean()))}


def _frame_rows(groups: np.ndarray) -> list[np.ndarray]:
    """Row positions per frame."""
    order = np.argsort(groups, kind="mergesort")
    _, starts = np.unique(groups[order], return_index=True)
    return np.split(order, starts[1:])


def _boost_fixed(codes: np.ndarray, nbins: list[int], y: np.ndarray, rounds: int) -> Booster:
    """``rounds`` trees on every row given: a bootstrap refit, with no early stop."""
    mean = min(max(float(y.mean()), 1e-4), 1 - 1e-4)
    booster = Booster(math.log(mean / (1 - mean)), [])
    eta = np.full(y.size, booster.base)
    for _ in range(rounds):
        p = _sigmoid(eta)
        tree, leaves = _grow(codes, nbins, y - p, np.maximum(p * (1 - p), 1e-6), _boost_gain,
                             lambda a, b: GBM_RATE * a / (b + GBM_L2), GBM_DEPTH, GBM_MIN_LEAF)
        booster.trees.append(tree)
        eta += tree.value[leaves]
    return booster


def booster_bands(design: Design, cache: dict) -> dict:
    """95% bands on the tree model's effect curves, by refitting it on resampled frames.

    Each refit draws whole frames with replacement -- a frame's boxes come and
    go together, because they fail together -- trains the same number of trees
    the real model kept, and redraws every effect curve over the same rows.
    Where the refits agree the band is thin; where the curve was the trees
    fitting noise, it is wide. The tree model has no formula for its own
    uncertainty, so this is the only honest way to get one.
    """
    booster, binned, features = cache.get("booster"), cache.get("binned"), cache.get("features")
    if booster is None:
        return {"available": False, "why": "No tree model to put bands on."}
    rounds = int(cache.get("rounds") or 0)
    if rounds == 0:
        return {"available": False, "why": "The tree model kept no trees: nothing it learned "
                "beat the average, so there is no curve to put a band around."}
    y = design.y
    by_frame = design.groups is not None
    frames = _frame_rows(design.groups if by_frame else np.arange(y.size))
    rng = np.random.default_rng(SEED + 1)
    base_codes = binned.codes[cache["pd_sample"]]
    draws: dict[str, list] = {}
    reps = 0
    for _ in range(BOOT_REPS):
        rows = np.concatenate([frames[i] for i in rng.integers(0, len(frames), len(frames))])
        if rows.size > BOOT_MAX_ROWS:
            rows = rng.choice(rows, BOOT_MAX_ROWS, replace=False)
        outcome = y[rows]
        if outcome.sum() == 0 or outcome.sum() == outcome.size:
            continue
        refit = _boost_fixed(binned.codes[rows], binned.nbins, outcome, rounds)
        for key, rates in _partial_dependence(refit, binned, features, base_codes).items():
            draws.setdefault(key, []).append(rates)
        reps += 1
    bands = {}
    for key, runs in draws.items():
        low, high = np.quantile(np.array(runs), [0.025, 0.975], axis=0)
        bands[key] = {"low": _nums(low), "high": _nums(high)}
    return {"available": bool(bands), "reps": reps, "by_frame": by_frame,
            "frames": len(frames), "curves": bands,
            **({} if bands else {"why": "Every resample came out with a single outcome."})}


# --------------------------------------------------------------------------
# 4. Rules: one shallow tree, read as slices
# --------------------------------------------------------------------------


def _rule_gain(el, nl, er, nr, et, nt):
    """Likelihood-ratio statistic of splitting a node in two."""
    return _deviance(et, nt) - _deviance(el, nl) - _deviance(er, nr)


def _condition_text(feature: Feature, level: str | None, op: str, edges_lo, edges_hi,
                    missing: bool) -> str:
    if level is not None:
        return f"{feature.label} is {level}" if op == "is" else f"{feature.label} is not {level}"
    parts = []
    if edges_lo is not None and edges_hi is not None:
        parts.append(f"{feature.label} {feature.fmt(edges_lo)}–{feature.fmt(edges_hi)}")
    elif edges_hi is not None:
        parts.append(f"{feature.label} < {feature.fmt(edges_hi)}")
    elif edges_lo is not None:
        parts.append(f"{feature.label} ≥ {feature.fmt(edges_lo)}")
    text = parts[0] if parts else feature.label
    if missing == "only":
        return f"{feature.label} {feature.missing_label}"
    if missing:
        text += f" (or {feature.missing_label})"
    return text


def rules(design: Design, cache: dict | None = None) -> dict:
    """The rule tree's leaves, worst first. ``cache["rule_rows"]`` gets each
    leaf's design rows in the same order, for showing what a slice holds."""
    features, left_out = _model_features(design)
    y = design.y
    if not features or y.size < 100 or y.sum() == 0 or y.sum() == y.size:
        return {"available": False, "why": "Too few rows or no variation to split on.",
                "left_out": left_out}
    binned = bin_features(features)
    min_leaf = max(RULE_MIN_LEAF, int(RULE_MIN_SHARE * y.size))
    tree, leaves = _grow(binned.codes, binned.nbins, y, np.ones(y.size), _rule_gain,
                         lambda e, n: e / n if n else 0.0, RULE_DEPTH, min_leaf,
                         min_gain=RULE_MIN_LR)
    total_events = float(y.sum())
    baseline = float(y.mean())

    # Walk root -> leaf, keeping per-column constraints so repeated splits on
    # one measure collapse into one range ("8–20 px", not "< 20 px and >= 8 px").
    out, picked_rows = [], []

    def walk(node, constraints):
        if tree.feature[node] < 0:
            members = leaves == node
            picked_rows.append(np.nonzero(members)[0])
            n, e = int(members.sum()), float(y[members].sum())
            lo, hi = _wilson(e, n)
            conditions = []
            # Levels of one categorical tag read as one condition: "class is bat"
            # already says "not rifle", and two "is not"s become one list.
            levels: dict[str, dict] = {}
            for column, c in constraints.items():
                key, level = binned.columns[column]
                if level is not None:
                    levels.setdefault(key, {"is": [], "is not": []})[c["level"]].append(level)
            for key, picked in levels.items():
                feature = next(f for f in features if f.key == key)
                if picked["is"]:
                    conditions.append(f"{feature.label} is {picked['is'][0]}")
                else:
                    conditions.append(f"{feature.label} is not {' or '.join(picked['is not'])}")
            for column, c in constraints.items():
                key, level = binned.columns[column]
                feature = next(f for f in features if f.key == key)
                if level is not None:
                    continue
                if c.get("missing_only"):
                    conditions.append(_condition_text(feature, None, "", None, None, "only"))
                    continue
                low_bin, high_bin = c.get("low", 1), c.get("high", binned.nbins[column] - 1)
                edges = binned.edges[column]
                lo_edge = edges[low_bin - 2] if low_bin > 1 else None
                hi_edge = edges[high_bin - 1] if high_bin < binned.nbins[column] - 1 else None
                conditions.append(_condition_text(feature, None, "", lo_edge, hi_edge,
                                                  c.get("missing", False) and
                                                  (~feature.valid).any()))
            out.append({"conditions": conditions or ["everything"], "n": n,
                        "events": int(e), "rate": _num(e / n) if n else None,
                        "low": lo, "high": hi,
                        "share_rows": _num(n / y.size, 4),
                        "share_events": _num(e / total_events if total_events else 0, 4),
                        "lift": _num((e / n) / baseline if n and baseline else None, 3)})
            return
        column = int(tree.feature[node])
        key, level = binned.columns[column]
        cut, miss_left = int(tree.threshold[node]), bool(tree.missing_left[node])
        for side, child in (("left", tree.left[node]), ("right", tree.right[node])):
            c = dict(constraints.get(column, {}))
            if level is not None:
                c["level"] = "is not" if side == "left" else "is"
            else:
                if side == "left":
                    c["high"] = min(c.get("high", 10 ** 6), cut)
                    c["missing"] = c.get("missing", True) and miss_left
                else:
                    c["low"] = max(c.get("low", 1), cut + 1)
                    c["missing"] = c.get("missing", True) and not miss_left
                if c.get("low", 1) > c.get("high", 10 ** 6):
                    c["missing_only"] = True
            walk(child, {**constraints, column: c})

    walk(0, {})
    order = sorted(range(len(out)), key=lambda i: -(out[i]["rate"] or 0))
    out = [out[i] for i in order]
    if cache is not None:
        cache["rule_rows"] = [picked_rows[i] for i in order]
    return {"available": True, "leaves": out, "rows": int(y.size), "min_leaf": min_leaf,
            "baseline": _num(baseline), "events": int(total_events),
            "left_out": left_out}


# --------------------------------------------------------------------------
# 5. Correlation between the measures themselves
# --------------------------------------------------------------------------


def correlation(design: Design, outcome_label: str) -> dict:
    numeric = [f for f in design.features if f.kind == "numeric"]
    labels = [f.label for f in numeric] + [outcome_label]
    k = len(labels)
    rho = [[None] * k for _ in range(k)]
    counts = [[0] * k for _ in range(k)]
    columns = [(f.raw, f.valid) for f in numeric] + [(design.y, np.ones(design.y.size, bool))]
    for i in range(k):
        for j in range(i, k):
            both = columns[i][1] & columns[j][1]
            n = int(both.sum())
            value = 1.0 if i == j else _spearman(columns[i][0][both], columns[j][0][both])
            rho[i][j] = rho[j][i] = _num(value, 3)
            counts[i][j] = counts[j][i] = n
    pairs = []
    for i in range(k - 1):
        for j in range(i + 1, k - 1):
            if rho[i][j] is not None and abs(rho[i][j]) >= 0.5:
                pairs.append({"a": labels[i], "b": labels[j], "rho": rho[i][j]})
    pairs.sort(key=lambda p: -abs(p["rho"]))
    return {"labels": labels, "rho": rho, "n": counts, "tangled": pairs,
            "keys": [f.key for f in numeric] + ["__outcome__"]}


# --------------------------------------------------------------------------
# Summary and the whole report
# --------------------------------------------------------------------------


def _summary(population: str, regression_part: dict, rules_part: dict, model_part: dict,
             baseline: float) -> list[dict]:
    noun = "miss rate" if population == "miss" else "false-alarm rate"
    what = "missed" if population == "miss" else "false alarms"
    lines = []
    if regression_part.get("available"):
        # p rounds to exactly 0.0 on a strong effect, so ``or 1`` would drop the best ones.
        strong = [e for e in regression_part["effects"]
                  if e["p_value"] is not None and e["p_value"] < 0.01
                  and (not e["missing"] or e["missing_label"] != "not measured")
                  and abs((e["rate_to"] or 0) - (e["rate_from"] or 0)) >= 0.02]
        strong.sort(key=lambda e: -abs((e["rate_to"] or 0) - (e["rate_from"] or 0)))
        for effect in strong[:4]:
            if effect["missing"]:
                text = (f"<b>{effect['label']} {effect['missing_label']}</b> vs the rest: "
                        f"{noun} {_pct(effect['rate_from'])} → <b>{_pct(effect['rate_to'])}</b>")
            elif effect["level"] is not None:
                text = (f"<b>{effect['label']} = {effect['level']}</b> vs {effect['from']}: "
                        f"{noun} {_pct(effect['rate_from'])} → <b>{_pct(effect['rate_to'])}</b>")
            else:
                text = (f"<b>{effect['label']}</b> from {effect['from']} to {effect['to']}: "
                        f"{noun} {_pct(effect['rate_from'])} → <b>{_pct(effect['rate_to'])}</b>")
            lines.append({"kind": "effect", "html": text + " <span class='q'>(others held fixed)</span>",
                          "direction": "up" if (effect["rate_to"] or 0) > (effect["rate_from"] or 0)
                          else "down"})
        if not strong:
            lines.append({"kind": "none", "html": "No measure moves the " + noun +
                          " by 2 points or more with any confidence, once the others are held fixed."})
    if rules_part.get("available") and rules_part["leaves"]:
        worst = rules_part["leaves"][0]
        if (worst["lift"] or 0) >= 1.3 and len(rules_part["leaves"]) > 1:
            lines.append({"kind": "rule", "direction": "up", "html": (
                f"Worst slice: <b>{' and '.join(worst['conditions'])}</b> — "
                f"{_pct(worst['rate'])} {what} ({worst['n']} rows, "
                f"{worst['lift']:.1f}× the average, {_pct(worst['share_events'])} of all of them)")})
    if model_part.get("available") and model_part.get("auc") is not None:
        auc = model_part["auc"]
        reading = ("barely better than a coin flip — these measures say little about"
                   if auc < 0.6 else "some signal — they explain part of"
                   if auc < 0.7 else "a real signal — they explain a good part of"
                   if auc < 0.8 else "a strong signal — they explain much of")
        lines.append({"kind": "model", "html": (
            f"All measures together predict which rows go wrong with AUC <b>{auc:.2f}</b> on held-out "
            f"rows (0.5 = coin flip, 1.0 = perfect): {reading} what goes wrong.")})
    return lines


def _pct(value) -> str:
    if value is None:
        return "—"
    p = value * 100
    return f"{p:.0f}%" if p >= 10 else f"{p:.1f}%"


def _cache_key(table, index, population, class_id) -> tuple:
    signature = tuple((d.name, d.status, int(d.raw_valid.sum()) if d.raw_valid is not None
                       else d.answered) for d in index.tags)
    return ("drivers", population, class_id, float(table.score_threshold), signature)


def report(table: ta.MatchTable, index: ta.TagIndex, population: str = "miss",
           class_id: int | None = None) -> dict:
    """Everything the drivers page draws, for one population."""
    key = _cache_key(table, index, population, class_id)
    cached = table.cache.get(key)
    if cached is not None:
        return cached["report"]
    design = build_design(table, index, population, class_id)
    y = design.y
    baseline = float(y.mean()) if y.size else 0.0
    store: dict = {"design": design}
    outcome = "missed" if population == "miss" else "false alarm"

    trends = [trend(f, y, baseline) for f in design.features if f.kind == "numeric"
              and f.valid.sum() >= 40]
    order = {"clear": 0, "weak": 1, "none": 2}
    trends.sort(key=lambda t: (order[(t["smooth"] or t["test"] or {}).get("verdict", "none")],
                               -((t["smooth"] or t["test"] or {}).get("swing") or 0)))
    regression_part = regression(design)
    model_part = boosted(design, store)
    rules_part = rules(design, store)
    result = {
        "population": population, "population_label": POPULATIONS[population],
        "outcome": outcome, "rows": int(y.size), "rows_total": design.rows,
        "events": int(y.sum()), "baseline": _num(baseline),
        "class_name": design.class_name, "score_cut": _num(design.score_cut, 4),
        "iou": design.iou, "notes": design.notes, "skipped": design.skipped,
        "features": [f.describe() for f in design.features],
        "classes": [{"id": int(c), "name": n} for c, n in sorted(table.classes.items())],
        "trends": trends, "regression": regression_part, "curves": curves(design),
        "model": model_part,
        "rules": rules_part, "correlation": correlation(design, outcome),
        "summary": _summary(population, regression_part, rules_part, model_part, baseline),
    }
    if model_part.get("default_pair"):
        a, b = model_part["default_pair"]
        result["pair"] = pair_heatmap(design, store, a, b)
    store["report"] = result
    # One report per population/class is a few hundred KB of model; keep the
    # latest few and let the rest go.
    stale = [k for k in table.cache if isinstance(k, tuple) and k and k[0] == "drivers"]
    for old in stale[:-5]:
        table.cache.pop(old, None)
    table.cache[key] = store
    return result


def _stored(table: ta.MatchTable, index: ta.TagIndex, population: str,
            class_id: int | None) -> dict:
    """The cached models behind :func:`report`, fitting them if they are gone."""
    key = _cache_key(table, index, population, class_id)
    if key not in table.cache:
        report(table, index, population, class_id)
    return table.cache[key]


def pair(table: ta.MatchTable, index: ta.TagIndex, population: str, class_id: int | None,
         a: str, b: str) -> dict:
    """The two-measure heatmap for a pair the reader picked."""
    store = _stored(table, index, population, class_id)
    return pair_heatmap(store["design"], store, a, b)


def bands(table: ta.MatchTable, index: ta.TagIndex, population: str,
          class_id: int | None) -> dict:
    """The tree model's bootstrap bands -- fetched after the page, since they refit it."""
    store = _stored(table, index, population, class_id)
    if "bands" not in store:
        store["bands"] = booster_bands(store["design"], store)
    return store["bands"]


def rule_members(table: ta.MatchTable, index: ta.TagIndex, population: str,
                 class_id: int | None, leaf: int, *, errors_only: bool = False,
                 offset: int = 0, limit: int = tag_curves.MEMBERS_PAGE) -> dict:
    """The boxes (or predictions) in one section-4 slice, as a members page.

    ``leaf`` indexes the rules as the report lists them, worst first. Scored at
    the eval's own confidence, the cut the slice's rate was counted at.
    """
    store = _stored(table, index, population, class_id)
    picked = store.get("rule_rows") or []
    if not 0 <= leaf < len(picked):
        raise ValueError(f"no slice {leaf}")
    rows = store["design"].table_rows[picked[leaf]]
    kind = "box" if population == "miss" else "prediction"
    page = tag_curves._members_page(table, index, kind, rows, None,
                                    float(table.score_threshold), errors_only, offset, limit)
    page["conditions"] = store["report"]["rules"]["leaves"][leaf]["conditions"]
    return page


# --------------------------------------------------------------------------
# Ranking tags by how much they matter
# --------------------------------------------------------------------------

#: Pseudo-rows at the overall rate added to every bucket before its rate is
#: read, so a bucket of six boxes that happened to all miss cannot outrank a
#: tag that splits two hundred boxes cleanly.
IMPORTANCE_PRIOR = 20


def _bucket_effect(y: np.ndarray, buckets: list[np.ndarray]) -> float:
    """How strongly a tag's buckets separate errors from successes, 0 to 1.

    Cramér's V of the bucket x outcome table (the square root of chi² / n),
    computed on rates shrunk towards the overall rate by
    :data:`IMPORTANCE_PRIOR`. It does not grow with the row count, so a tag
    measured on every frame and one measured on a few hundred boxes compare.
    """
    n = y.size
    if n == 0:
        return 0.0
    base = float(y.mean())
    if base <= 0.0 or base >= 1.0:
        return 0.0
    spread = 0.0
    for mask in buckets:
        held = int(np.count_nonzero(mask))
        if held == 0:
            continue
        rate = (float(y[mask].sum()) + IMPORTANCE_PRIOR * base) / (held + IMPORTANCE_PRIOR)
        spread += held * (rate - base) ** 2
    return math.sqrt(spread / (n * base * (1.0 - base)))


def _person_errors(table: ta.MatchTable, persons) -> np.ndarray:
    """Per person: did the model get any class on them wrong (a miss or a false alarm)."""
    wrong = np.zeros(persons.count, dtype=bool)
    for class_id in ta.scored_class_ids(table, persons):
        wrong |= ta._presence(table, persons, class_id, "gt") != ta._presence(
            table, persons, class_id, "pred")
    return wrong.astype(np.float64)


def tag_importance(table: ta.MatchTable, index: ta.TagIndex) -> dict[str, float]:
    """Each usable tag's :func:`_bucket_effect` on the errors it can explain.

    A box tag is scored on misses; a frame tag on misses and on false alarms
    (whichever it separates better); a person tag on the per-person verdicts.
    The same buckets the breakdown tables show, so the order a page lists tags
    in is the order their tables differ in.
    """
    # Keys, not masks: a video eval's frame masks are made on read (see
    # ta.MaskTable), and holding every clip's at once is gigabytes.
    by_tag: dict[tuple[str, str], list[tuple[str, str]]] = {}
    all_masks = {"frame": index.image_masks, "box": index.gt_masks,
                 "person": index.person_masks}
    for kind, masks in all_masks.items():
        for key in masks:
            by_tag.setdefault((kind, key[0]), []).append(key)

    _rows, _image, _class, missed = _row_image(table, "miss")
    kept, kept_image, _kept_class, false_alarm = _row_image(table, "false_alarm")
    person_wrong = None
    if index.persons is not None and index.persons.count:
        person_wrong = _person_errors(table, index.persons)

    scores = {}
    for definition in index.tags:
        if not definition.usable:
            continue
        keys = by_tag.get((definition.kind, definition.name)) or []
        masks = all_masks[definition.kind]
        if definition.kind == "box":
            score = _bucket_effect(missed, [masks[key] for key in keys])
        elif definition.kind == "person":
            score = 0.0 if person_wrong is None else _bucket_effect(
                person_wrong, [masks[key] for key in keys])
        else:
            score = max(
                _bucket_effect(missed, [ta.mask_rows(masks, key, table.gt_image)
                                        for key in keys]),
                _bucket_effect(false_alarm, [ta.mask_rows(masks, key, kept_image)
                                             for key in keys]))
        scores[definition.name] = score
    return scores


def rank_tags(table: ta.MatchTable, index: ta.TagIndex) -> dict[str, float]:
    """Reorder ``index.tags`` most important first, in place; returns the scores.

    Every list a page draws from the index -- tables, curves, bars, the
    drivers' columns -- then reads in that order. Tags that cannot slice keep
    their relative order at the end.
    """
    scores = tag_importance(table, index)
    index.tags.sort(key=lambda d: (d.name not in scores, -scores.get(d.name, 0.0)))
    return scores
