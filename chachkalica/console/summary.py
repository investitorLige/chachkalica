"""The visual header every console list gets: what the rows look like at a
glance before you read any of them.

Computed over the same ChangeList queryset the table shows (search, filters,
folder, section), minus the status pick itself, so the status gate always
shows every status's count under the other filters.

* status: the status the classic list *displays*, not only the stored field.
  Some states are worked out on read (an eval whose labels changed since it
  ran shows "stale" though its row says "ok"), so the token is taken from the
  list's own badge column, the same way the table cell is.
* activity: rows created per day over the last 60 days, split by status.
* facets: the biggest groups for each FK / choice column the list shows,
  each with the admin filter param that selects it.
* metrics: per-row values of metric columns in [0, 1] (mAP, precision, ...),
  for a strip plot.
* view: extra data for resources with a bespoke picture (eval matrix, model
  stages, training timeline, dataset sizes).
"""

import datetime
from collections import Counter, defaultdict

from django.db import models
from django.utils import timezone

from console.serialize import cell, column_meta, jsonable

# Above this many rows the per-row passes (derived status, metric strips) are
# skipped: the header falls back to the stored status field.
ROW_CAP = 3000
ACTIVITY_DAYS = 60
STATUS_ORDER = [
    "running", "queued", "created", "pending", "cropping", "awaiting_review", "paused", "cancel_requested",
    "ok", "stale", "error", "cancelled",
]
METRIC_HINTS = ("map", "ap50", "precision", "recall", "f1", "accuracy")


def status_column(columns):
    return next((c for c in columns if c["kind"] == "status"), None)


def derived_status(obj, ma, column):
    return cell(column["name"], obj, ma, "status").get("status") or None


def _field(model, name):
    try:
        return model._meta.get_field(name)
    except Exception:  # noqa: BLE001
        return None


def _order_key(status):
    try:
        return STATUS_ORDER.index(status)
    except ValueError:
        return len(STATUS_ORDER)


# Time windows the summary pictures can be narrowed to (``?_since=``), in
# calendar days counted back from today, today included.
WINDOWS = {"today": 1, "3d": 3, "7d": 7}


def window_start(token):
    """Local midnight at the start of the ``_since`` window, or None for all time."""
    days = WINDOWS.get(token or "")
    if not days:
        return None
    start = timezone.localtime().replace(hour=0, minute=0, second=0, microsecond=0)
    return start - datetime.timedelta(days=days - 1)


def _window_field(model):
    """When a row "happened" for the window: it finished, else it was made."""
    return [f for f in ("finished_at", "created_at", "started_at") if _field(model, f)]


def _in_window(queryset, model, since):
    names = _window_field(model)
    if since is None or not names:
        return queryset
    from django.db.models.functions import Coalesce  # noqa: PLC0415

    at = Coalesce(*names) if len(names) > 1 else models.F(names[0])
    return queryset.annotate(_console_at=at).filter(_console_at__gte=since)


def build(model, ma, names, queryset, key, since=None):
    """``since`` narrows everything but the created-per-day bars to rows that
    finished or were made in the window: the status gate (which drives the
    table, itself narrowed the same way), the matrix, metric strips and
    facets. The bars keep every row: they are the time axis the window is
    drawn on."""
    columns = [column_meta(n, model, ma) for n in names]
    status_col = status_column(columns)
    total = queryset.count()
    all_rows = list(queryset[:ROW_CAP]) if total <= ROW_CAP else None
    window_qs = _in_window(queryset, model, since)
    rows = all_rows
    if since is not None and all_rows is not None:
        keep = set(window_qs.values_list("pk", flat=True))
        rows = [o for o in all_rows if o.pk in keep]

    # ── status gate ──
    status = None
    tokens = {}
    if status_col:
        if all_rows is not None:
            for obj in all_rows:
                tokens[obj.pk] = derived_status(obj, ma, status_col)
            counts = Counter(tokens[o.pk] for o in rows if tokens.get(o.pk))
        else:
            raw = status_col["name"] if _field(model, status_col["name"]) else "status"
            counts = Counter(dict(window_qs.values_list(raw).annotate(n=models.Count("pk")))) if _field(model, raw) else Counter()
        status = {
            "column": status_col["name"],
            "label": status_col["label"],
            "counts": [{"status": s, "count": n} for s, n in sorted(counts.items(), key=lambda kv: _order_key(kv[0]))],
            "derived": all_rows is not None,
        }

    # ── activity ──
    activity = None
    stamp = next((f for f in ("created_at", "started_at", "finished_at") if _field(model, f)), None)
    if stamp:
        first_day = (timezone.now() - datetime.timedelta(days=ACTIVITY_DAYS - 1)).date()
        per_day = defaultdict(Counter)
        source = all_rows if all_rows is not None else queryset.filter(**{f"{stamp}__date__gte": first_day}).only("pk", stamp)
        for obj in source:
            when = getattr(obj, stamp, None)
            if not when:
                continue
            day = timezone.localtime(when).date() if isinstance(when, datetime.datetime) else when
            if day < first_day:
                continue
            per_day[day.isoformat()][tokens.get(obj.pk) or "rows"] += 1
        activity = {
            "field": stamp,
            "since": first_day.isoformat(),
            "days": ACTIVITY_DAYS,
            "series": [{"day": d, "counts": dict(c)} for d, c in sorted(per_day.items())],
            "window_start": since.date().isoformat() if since is not None else None,
        }

    # ── facets ──
    # The list's own columns first, then the admin's simple list_filter fields
    # (an eval list shows "models" as text but filters by trained_model).
    facets = []
    seen = {c["name"] for c in columns}
    extra = []
    for entry in getattr(ma, "list_filter", ()) or ():
        if isinstance(entry, str) and "__" not in entry and entry not in seen and _field(model, entry):
            extra.append(column_meta(entry, model, ma))
    for col in columns + extra:
        f = _field(model, col["name"])
        if f is None or col["kind"] == "status":
            continue
        if isinstance(f, models.ForeignKey):
            grouped = (
                window_qs.values(f"{f.name}_id").annotate(n=models.Count("pk")).order_by("-n")[:8]
            )
            ids = [g[f"{f.name}_id"] for g in grouped if g[f"{f.name}_id"] is not None]
            labels = {o.pk: str(o) for o in f.related_model._default_manager.filter(pk__in=ids)}
            items = [
                {"label": labels.get(g[f"{f.name}_id"], "—"), "count": g["n"],
                 "param": f"{f.name}__id__exact", "value": str(g[f"{f.name}_id"])}
                for g in grouped if g[f"{f.name}_id"] is not None
            ]
        elif getattr(f, "choices", None) or (isinstance(f, (models.CharField,)) and f.name in ("pipeline", "kind", "arch", "model_arch", "fmt", "model_source", "storage_type", "stage", "role")):
            display = dict(f.flatchoices) if f.choices else {}
            grouped = window_qs.values(f.name).annotate(n=models.Count("pk")).order_by("-n")[:8]
            items = [
                {"label": str(display.get(g[f.name], g[f.name]) or "—"), "count": g["n"],
                 "param": f"{f.name}__exact", "value": str(g[f.name])}
                for g in grouped
            ]
        else:
            continue
        if len(items) >= 2:
            facets.append({"name": col["name"], "label": col["label"], "items": items})

    # ── metric strips ──
    metrics = []
    if rows is not None:
        for col in columns:
            if not any(h in col["name"].lower() for h in METRIC_HINTS):
                continue
            points = []
            for obj in rows:
                v = cell(col["name"], obj, ma, col["kind"]).get("value")
                if isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v <= 1:
                    points.append({"pk": jsonable(obj.pk), "label": str(obj), "value": float(v),
                                   "status": tokens.get(obj.pk)})
            if len(points) >= 2:
                metrics.append({"name": col["name"], "label": col["label"], "points": points})

    return {
        "total": total,
        "window": {"since": since.isoformat(), "count": len(rows) if rows is not None else window_qs.count()} if since is not None else None,
        "status": status,
        "activity": activity,
        "facets": facets[:4],
        "metrics": metrics[:2],
        "view": _view(key, model, ma, window_qs, rows, tokens),
    }


# ── bespoke pictures ─────────────────────────────────────────────────────────

EVAL_KEYS = {
    "eval_pipelines.combinedeval", "eval_pipelines.baseeval", "eval_pipelines.batchdetecteval",
    "eval_pipelines.peopledetectfirsteval", "eval_pipelines.batchpeopleeval", "eval_pipelines.chaineval",
    "eval_pipelines.peoplegatebatcheval", "eval_pipelines.peoplegatefulleval",
}


def _metric(metrics, name):
    try:
        v = (metrics or {}).get(name)
        return float(v) if v is not None else None
    except (TypeError, ValueError, AttributeError):
        return None


def merged_parts(names) -> dict[str, list[str]]:
    """``{merged dataset: [the datasets it was merged from]}`` for these names
    and, recursively, for any part that is itself merged, so the matrix can
    drill down level by level. A part is the last step of an image's chain in
    ``ImageSource`` (the dataset it came into this one from); datasets with no
    other part than themselves are left out."""
    from fleet.models import ImageSource  # noqa: PLC0415

    parts: dict[str, set[str]] = {}
    todo = {n for n in names if n and n != "—"}
    seen: set[str] = set()
    while todo:
        seen |= todo
        found: dict[str, set[str]] = {}
        for name, chain in (ImageSource.objects.filter(dataset_name__in=todo)
                            .values_list("dataset_name", "chain").distinct()):
            if chain and chain[-1] != name:
                found.setdefault(name, set()).add(str(chain[-1]))
        parts.update(found)
        todo = {p for ps in found.values() for p in ps} - seen
    return {k: sorted(v) for k, v in parts.items()}


def _model_label(obj):
    tm = getattr(obj, "trained_model", None)
    return str(tm) if tm else (getattr(obj, "model_label_snapshot", "") or "—")


#: Curve points a text run's single answer point can fill: (key, constrained side, floor).
_ANSWER_POINTS = [
    ("p_at_r95", "recall", 0.95), ("p_at_r90", "recall", 0.90),
    ("r_at_p95", "precision", 0.95), ("r_at_p90", "precision", 0.90),
    ("r_at_p100", "precision", 1.0),
]


def _answer_points(alert) -> dict:
    """A text run's curve points from its one operating point (its yes/no
    answers, alert level). A text run cannot move along a curve, so a point is
    filled only when that single answer already meets the floor; no confidence
    goes with it. Empty without a positive or a positive call to score."""
    tp, fp, fn = (int(alert.get(k) or 0) for k in ("tp", "fp", "fn"))
    if not tp + fn or not tp + fp:
        return {}
    precision, recall = tp / (tp + fp), tp / (tp + fn)
    out = {}
    for key, side, floor in _ANSWER_POINTS:
        ok = (recall if side == "recall" else precision) >= floor - 1e-12
        out[key] = round(precision if side == "recall" else recall, 4) if ok else None
    return out


def vlm_metrics(metrics) -> dict:
    """A VLM dataset run's ``metrics`` flattened into the matrix's vocabulary
    (frontend ``VLM_METRICS``). Operating-point numbers exist for every graded
    run; the curve ones only for confidence-scored runs."""
    metrics = metrics or {}
    micro = metrics.get("micro") or {}
    alert = metrics.get("alert") or {}
    conf = metrics.get("confidence") or {}
    sweep = conf.get("alert") or {}
    best = sweep.get("best") or {}
    points = sweep.get("points") or {}
    if not conf:
        points = _answer_points(alert)
    return {
        "answer_point": bool(points) and not conf,
        "map": _metric(conf, "map"),
        "auc": _metric(sweep, "auc"),
        "best_f1": _metric(best, "f1"),
        "best_precision": _metric(best, "precision"),
        "best_recall": _metric(best, "recall"),
        "best_conf": _metric(best, "threshold"),
        **{k: _metric(points, k) for k in (
            "p_at_r95", "p_at_r95_conf", "p_at_r90", "p_at_r90_conf",
            "r_at_p95", "r_at_p95_conf", "r_at_p90", "r_at_p90_conf",
            "r_at_p100", "r_at_p100_conf")},
        "precision": _metric(micro, "precision"),
        "recall": _metric(micro, "recall"),
        "f1": _metric(micro, "f1"),
        "accuracy": _metric(metrics, "exact_match_accuracy"),
        "false_alarm_rate": _metric(alert, "false_alarm_rate"),
    }


#: Pipeline value → the per-pipeline proxy whose console page shows that run.
_PIPELINE_RESOURCES = {
    "batch_detect": "eval_pipelines.batchdetecteval",
    "people_detect_first": "eval_pipelines.peopledetectfirsteval",
    "batch_people": "eval_pipelines.batchpeopleeval",
    "people_gate_batch": "eval_pipelines.peoplegatebatcheval",
    "people_gate_full": "eval_pipelines.peoplegatefulleval",
    "chain": "eval_pipelines.chaineval",
}


def eval_page(obj) -> str | None:
    """The console page of the eval a combined-eval row stands for.

    A combined row lives in a read-only database view; its own page is a thin
    copy. The eval's real page (fields, actions, reports) sits under its own
    resource: base evals under Base evals, pipeline runs under their pipeline's
    list. None for anything that is not a combined row (its own page is it).
    """
    kind = getattr(obj, "kind", None)
    orig = getattr(obj, "orig_id", None)
    if kind is None or orig is None:
        return None
    if kind == "base":
        return f"/evals/eval_pipelines.baseeval/{orig}"
    resource = _PIPELINE_RESOURCES.get(getattr(obj, "pipeline", "") or "")
    return f"/evals/{resource}/{orig}" if resource else None


def _gpu_pool_view():
    """The GPU pool at a glance: each GPU, what it runs, and the queue."""
    from training.services import scheduler  # noqa: PLC0415

    try:
        pool = scheduler.overview()
    except Exception:  # noqa: BLE001 - the list renders without its picture
        return None

    def job(entry):
        if not entry:
            return None
        return {k: jsonable(entry.get(k)) for k in (
            "id", "kind", "label", "status", "row_status", "resets", "priority", "position",
            "pin", "min_vram_gb", "created_at", "started_at")}

    return {
        "type": "gpu_pool",
        "paused": pool["settings"]["paused"],
        "use_local_gpu": pool["settings"]["use_local_gpu"],
        "slots": [{**{k: s.get(k) for k in ("key", "name", "gpu_name", "vram_mb", "usable",
                                             "reason", "external_busy", "local")},
                   "job": job(s.get("job"))} for s in pool["slots"]],
        "queue": [job(j) for j in pool["queue"][:12]],
        "waiting": len(pool["queue"]),
    }


def folder_parts(clips: dict[str, set[int]]) -> dict[str, list[str]]:
    """``{video test set: [the Videos-tab folders its clips are in]}``, the
    video matrix's twin of :func:`merged_parts`; a set whose clips all sit
    together is left out."""
    from console.eval_metrics import group_by_folder  # noqa: PLC0415

    found = {name: sorted(group_by_folder(ids)) for name, ids in clips.items()}
    return {name: folders for name, folders in found.items() if len(folders) > 1}


def _view(key, model, ma, queryset, rows, tokens):
    from console.eval_metrics import dataset_metrics  # noqa: PLC0415

    if key == "training.gpujob":
        return _gpu_pool_view()
    if rows is None:
        return None
    if key in EVAL_KEYS:
        # Latest eval per (model, dataset): the one the matrix cell stands for.
        cells = {}
        for obj in sorted(rows, key=lambda o: (getattr(o, "finished_at", None) or timezone.now()), reverse=True):
            ds = getattr(obj, "dataset", None)
            k = (_model_label(obj), str(ds) if ds else "—")
            if k in cells:
                cells[k]["runs"] += 1
                continue
            cells[k] = {
                "model": k[0], "dataset": k[1], "pk": jsonable(obj.pk), "status": tokens.get(obj.pk),
                **dataset_metrics(obj.metrics),
                "runs": 1,
            }
            to = eval_page(obj)
            if to:
                cells[k]["to"] = to
            elif key != "eval_pipelines.combinedeval":
                # A base or pipeline list: the cell's per-eval APIs (parts,
                # slices, images) look rows up in the combined view, whose id
                # is "be-<pk>"/"pe-<pk>". Carry that id, and link the cell to
                # the row's own page here.
                prefix = "be" if key == "eval_pipelines.baseeval" else "pe"
                cells[k]["pk"] = f"{prefix}-{obj.pk}"
                cells[k]["to"] = f"/evals/{key}/{obj.pk}"
        return {"type": "eval_matrix", "cells": list(cells.values()),
                "parts": merged_parts({c["dataset"] for c in cells.values()})}
    if key == "vlm.vlmdatasetrun":
        # Latest graded run per (model + mode, dataset). The mode is part of the
        # column: a yes/no-scored run and a free-text run of one model ask
        # different questions, and only the scored one has curve metrics.
        # A finished run beats a newer cancelled or failed one: a run stopped
        # early is graded on whatever images it reached (sometimes negatives
        # only), so it would hide the complete numbers.
        cells = {}
        for obj in sorted(rows, key=lambda o: (o.status == "ok", o.finished_at or o.created_at or timezone.now()),
                          reverse=True):
            if not obj.grade:
                continue
            mode = "yes/no scored" if obj.scored else "text"
            k = (f"{obj.model_label_snapshot or 'VLM'} · {mode}", obj.dataset_name_snapshot or "dataset")
            if k in cells:
                cells[k]["runs"] += 1
                continue
            cells[k] = {"model": k[0], "dataset": k[1], "pk": obj.pk, "status": tokens.get(obj.pk),
                        "to": f"/vlm/runs/{obj.pk}", "values": vlm_metrics(obj.metrics), "runs": 1}
        return {"type": "vlm_matrix", "cells": list(cells.values()),
                "parts": merged_parts({c["dataset"] for c in cells.values()})}
    if key == "videos.videoevalrun":
        # Latest run per (model, test set); the metrics are fetched per cell
        # (console.eval_metrics.video_metrics) since each costs a search.
        cells, clips = {}, defaultdict(set)
        for obj in sorted(rows, key=lambda o: (o.finished_at or o.created_at or timezone.now()), reverse=True):
            k = (obj.model_label(), obj.test_set_name_snapshot or "videos")
            if k in cells:
                cells[k]["runs"] += 1
                continue
            cells[k] = {"model": k[0], "dataset": k[1], "pk": obj.pk, "status": tokens.get(obj.pk),
                        "has_results": obj.status == "ok" and bool(obj.results), "runs": 1}
            if cells[k]["has_results"]:
                clips[k[1]].update(int(v) for v in obj.results)
        return {"type": "video_matrix", "cells": list(cells.values()), "parts": folder_parts(clips)}
    if key == "training.trainedmodel":
        lanes = defaultdict(list)
        for obj in rows:
            lanes[obj.stage].append({
                "pk": obj.pk, "label": obj.name, "arch": obj.arch,
                "map50": _metric(obj.metrics, "map50"), "map50_95": _metric(obj.metrics, "map50_95"),
                "created_at": jsonable(obj.created_at),
            })
        order = [s for s, _ in model._meta.get_field("stage").choices]
        return {"type": "model_stages", "lanes": [{"stage": s, "models": lanes.get(s, [])} for s in order]}
    if key in ("training.trainingrun", "training.finetuningrun"):
        runs = []
        for obj in sorted(rows, key=lambda o: o.created_at, reverse=True)[:24]:
            runs.append({
                "pk": obj.pk, "label": str(obj), "status": tokens.get(obj.pk) or obj.status,
                "created_at": jsonable(obj.created_at), "started_at": jsonable(obj.started_at),
                "finished_at": jsonable(obj.finished_at),
            })
        return {"type": "run_timeline", "runs": runs}
    if key == "fleet.dataset":
        from fleet.admin import DatasetAdmin  # noqa: PLC0415,F401 (image_count lives on the admin)

        sizes = []
        for obj in rows:
            v = cell("image_count", obj, ma, "number")
            n = v.get("value") if isinstance(v.get("value"), (int, float)) else None
            if n is None and v.get("text"):
                try:
                    n = int(str(v["text"]).replace(",", ""))
                except ValueError:
                    n = None
            sizes.append({"pk": obj.pk, "label": obj.name, "images": n, "has_labels": obj.has_labels,
                          "dup_status": obj.dup_status or "unchecked"})
        sizes.sort(key=lambda s: s["images"] or 0, reverse=True)
        return {"type": "dataset_sizes", "datasets": sizes}
    return None
