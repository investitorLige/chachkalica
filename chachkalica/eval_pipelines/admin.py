"""The "Eval Pipelines" admin section: Base Eval + Pipeline Eval + combined list.

Base Eval is the existing :class:`training.EvalRun` re-homed here via the
:class:`~eval_pipelines.models.BaseEval` proxy. Pipeline Eval is
:class:`~eval_pipelines.models.PipelineEvalRun`, split into one list per pipeline
type. The single "All pipeline evals" list is backed by
:class:`~eval_pipelines.models.CombinedEval` — a read-only union of base and
pipeline evals so both sit in one changelist and can be Analyzed together.

Every list shares the read-only, job-driven shape, the "Analyze" comparison
action, and a "Promote predictions to source labels" action that turns a finished
run's predictions into the dataset's source-of-truth labels.
"""

import json
from pathlib import Path

import django_rq
import numpy as np
from django.contrib import admin, messages
from django.contrib.admin.helpers import ACTION_CHECKBOX_NAME
from django.http import FileResponse, Http404, HttpResponse, HttpResponseRedirect, JsonResponse
from django.template.loader import render_to_string
from django.template.response import TemplateResponse
from django.urls import path, reverse
from django.utils.decorators import method_decorator
from django.views.decorators.http import require_POST
from django.utils.http import urlencode
from django.utils.html import format_html
from django.utils.safestring import mark_safe

from fleet import admin as fleet_admin
from fleet import jobs as fleet_jobs
from fleet.admin import _status_badge
from admin_folders import services as admin_folder_services
from fleet.models import Dataset, DatasetMeasureRun
from fleet.services import datasets as datasets_svc
from fleet.services import image_sources as image_sources_svc
from fleet.services import label_backups
from fleet.services import measures as measures_svc
from fleet.services.paths import source_root
from training import jobs
from training.admin import _hard_image_path_from_request, _hard_image_token, _preview_index
from training.models import EvalRun
from training.services import (config_gen, eval_analytics, eval_head_to_head, label_fingerprint,
                               local_quality, runner, tag_analytics, tag_curves, tag_drivers,
                               tag_images, test_sets)
from vlm import jobs as vlm_jobs
from vlm.models import VlmLabelReview, VlmModel
from vlm.services import label_review
from videos.services import video_tag_analysis

from eval_pipelines.models import (
    BaseEval,
    BatchDetectEval,
    BatchPeopleEval,
    ChainEval,
    CombinedEval,
    PeopleDetectFirstEval,
    PeopleGateBatchEval,
    PeopleGateFullEval,
    PipelineEvalRun,
)


def _queue():
    return django_rq.get_queue("default")


def _hard_images_artifact(output_dir):
    """The one ``*_hard_images.json`` file in an eval's ``output_dir``, or None.

    Named ``eval_hard_images.json`` for a base eval and
    ``predictions_hard_images.json`` for a chachak pipeline eval (single-model
    or combined-checkpoint) — matched by glob so this doesn't have to know
    which. Missing for evals that predate the feature or had no ground truth.
    """
    if not output_dir:
        return None
    matches = sorted(Path(output_dir).glob("*_hard_images.json"))
    return matches[0] if matches else None


#: Said on the compare page when an eval has no match table, in place of the
#: Tag analytics button. Naming the action beats omitting the button silently,
#: which is indistinguishable from the feature not existing.
NO_MATCH_TABLE_NOTE = (
    "no match table — run “Build tag analytics data” on this eval to slice it"
)


def _attach_eval_links(columns):
    """Add the per-eval viewer links to each compare-page column, in place.

    ``hard_images_url`` is None when that eval wrote no worst-images artifact.
    ``tag_analytics_url`` now hangs on the match table alone, which is genuinely
    the page's one requirement: tag analytics renders from the match outcomes and
    reports whatever else is missing rather than refusing. Previously this gate
    was right by accident and wrong in effect — a missing tag sidecar still let
    the button through, and the page it led to then declined to render.
    """
    for column in columns:
        query = urlencode({"kind": column["kind"], "eval": column["orig_id"]})
        has_hard_images = _hard_images_artifact(column.get("output_dir")) is not None
        column["hard_images_url"] = (
            reverse("admin:eval_pipelines_combinedeval_hard_images") + "?" + query
        ) if has_hard_images else None
        has_matches = tag_analytics.match_table_artifact(column.get("output_dir")) is not None
        column["tag_analytics_url"] = (
            reverse("admin:eval_pipelines_combinedeval_tag_analytics") + "?" + query
        ) if has_matches else None
        column["tag_analytics_note"] = "" if has_matches else NO_MATCH_TABLE_NOTE
    return columns


def _resolve_eval_for_hard_images(request):
    """Look up the real ``EvalRun``/``PipelineEvalRun`` a hard-images URL points at.

    The worst-images viewer is shared by every eval list (see
    :meth:`CombinedEvalAdmin.hard_images_view`), so it's addressed by
    ``?kind=base|pipeline&eval=<pk>`` rather than a list-specific pk space.
    """
    kind = request.GET.get("kind")
    pk = request.GET.get("eval")
    model = PipelineEvalRun if kind == CombinedEval.PIPELINE else EvalRun
    obj = model.objects.filter(pk=pk).first()
    if obj is None:
        raise Http404("unknown eval")
    return obj


def _load_hard_images_for(eval_obj):
    """Parse the eval's hard-images artifact, or None if missing/unreadable."""
    artifact = _hard_images_artifact(getattr(eval_obj, "output_dir", ""))
    if artifact is None:
        return None
    try:
        return json.loads(artifact.read_text())
    except (ValueError, OSError):
        return None


def _pool_launch(model_admin, request, targets):
    """"Launch / relaunch": queue each eval on the GPU pool (any free GPU)."""
    from training.services import scheduler

    queued = 0
    for row, label in targets:
        if not row.request_yaml_path:
            model_admin.message_user(request, f"{label} #{row.pk} has no request; skipped.",
                                     level=messages.WARNING)
            continue
        try:
            scheduler.submit(row)
        except scheduler.AlreadyRunning as exc:
            model_admin.message_user(request, str(exc), level=messages.WARNING)
            continue
        queued += 1
    if queued:
        model_admin.message_user(request, f"{queued} eval(s) queued on the GPU pool — "
                                          "refresh to see progress.")


def _run_evals_on_node(model_admin, request, queryset, job, noun):
    """"Run on build node…" for base and pipeline evals — see training.node_actions."""
    from training.node_actions import run_on_node

    def skip(row):
        if not row.request_yaml_path:
            return "it has no request"
        if row.status in (row.QUEUED, row.RUNNING):
            return f"it is {row.status}"
        return None

    def enqueue(row, pin, _mode):
        from training.services import scheduler

        scheduler.submit(row, pin=pin)

    return run_on_node(model_admin, request, queryset, noun=noun, enqueue=enqueue, skip=skip)


def _analyze(model_admin, request, queryset, title):
    """Shared "Analyze / compare" action body for base and pipeline evals."""
    runs = [e for e in queryset if isinstance(e.metrics, dict) and e.metrics]
    skipped = [e for e in queryset if not (isinstance(e.metrics, dict) and e.metrics)]
    if skipped:
        model_admin.message_user(
            request,
            "Skipped eval(s) with no ingested metrics yet: "
            + ", ".join(f"#{e.pk}" for e in skipped),
            level=messages.WARNING,
        )
    if not runs:
        model_admin.message_user(request, "No evaluated metrics to analyze.",
                                 level=messages.WARNING)
        return None

    compared = eval_analytics.compare(runs)
    _attach_eval_links(compared["columns"])
    context = {
        **model_admin.admin_site.each_context(request),
        "title": title,
        # How the per-tag section addresses these same evals: the kind/orig_id
        # pair every column already carries, so no new identity is invented.
        "eval_tokens": ",".join(
            f"{column['kind']}:{column['orig_id']}" for column in compared["columns"]),
        "tag_compare_url": reverse("admin:eval_pipelines_combinedeval_tag_compare"),
        **compared,
    }
    return TemplateResponse(request, "admin/training/eval_analytics.html", context)


class EvalDisplayMixin:
    """Shared metric columns for every eval list (base, pipeline, combined)."""

    class Media:
        css = {"all": ("eval_pipelines/metrics_summary.css",)}

    @admin.display(description="metrics")
    def metrics_pretty(self, obj):
        """Headline tiles + per-class table + confusion matrix, not a JSON dump.

        Swapped in for the raw ``metrics`` field in ``readonly_fields`` — left
        alone, Django's default readonly rendering for a JSONField is a single
        unbroken ``json.dumps(...)`` line. ``eval_analytics.summary`` does the
        reshaping (shared with the "Analyze / compare" action); this just
        renders it.
        """
        html = render_to_string("admin/eval_pipelines/metrics_summary.html",
                                 eval_analytics.summary(obj))
        return mark_safe(html)

    @admin.display(description="class map")
    def class_map_display(self, obj):
        """How the dataset's classes were translated before scoring, if at all.

        Worth a row of its own rather than a raw JSONField dump: it is the one
        thing that changes what the metrics beside it *mean*. An eval that
        collapsed four weapon classes onto a single-class detector, or dropped
        the two it could not predict, does not report the same number as one
        that scored the dataset as labelled — and months later the request YAML
        is not where anyone looks first.
        """
        from training.services import class_sync

        return class_sync.describe(obj.class_map) or "— scored the dataset's own classes"

    @admin.display(description="models")
    def models_display(self, obj):
        """The primary model, plus any combined ones ("A + B").

        ``model_label()`` rather than the FK's name: an eval of an exported
        artifact or a bundle has no catalogue entry, and names itself by the
        path it stamped on itself when it was queued.

        ``CombinedEval`` rows (the read-only union view) have no
        ``combined_models`` — the view only carries the primary FK — so those
        just show the one model name.
        """
        combined = getattr(obj, "combined_models", None)
        extra = combined.all() if combined is not None else []
        if not extra:
            return obj.model_label()
        return " + ".join([obj.model_label(), *(m.name for m in extra)])

    @admin.display(description="status", ordering="status")
    def status_badge(self, obj):
        """The status, or "stale" for a finished eval whose ground truth changed since.

        Worked out on read rather than stored: labels change through syncs,
        reviews, promotes and hand edits, most of which never pass through here.
        """
        if obj.status == "ok" and label_fingerprint.is_stale(self._fingerprint_source(obj)):
            return format_html(
                '<b style="color:#d97706;" title="The labels or images this eval scored '
                'against changed after it ran — relaunch it to refresh the metrics.">●</b> '
                "stale")
        return _status_badge(obj.status)

    def _fingerprint_source(self, obj):
        """The row carrying ``labels_fingerprint`` and the label-source fields."""
        return obj

    @admin.display(description="mAP50")
    def map50(self, obj):
        return obj.metric("map50")

    @admin.display(description="mAP50-95")
    def map50_95(self, obj):
        return obj.metric("map50_95")

    @admin.display(description="eval time")
    def eval_time(self, obj):
        seconds = obj.metric("eval_seconds")
        return f"{seconds:.1f}s" if isinstance(seconds, (int, float)) else "—"


class PromoteLabelsMixin:
    """Shared "promote predictions to source labels" action.

    Reads a finished run's predictions trainer-side (they are torch pickles the
    app can't open), remaps the predicted classes onto the dataset's own class
    space by name, keeps boxes above an operator-chosen confidence, backs up any
    existing source labels, and writes the predictions as the dataset's source
    ``labels/``. Refreshes the dataset's ``has_labels`` flag afterwards.

    Subclasses set :attr:`promote_kind` (``"base"`` / ``"pipeline"``); the
    combined list overrides :meth:`_eval_target` to resolve each row back to
    its real eval before promoting.
    """

    promote_kind = None

    def _eval_target(self, obj):
        """Return ``(real_eval, kind)`` for one selected row.

        Shared with :class:`TagAnalyticsMixin`, which needs the same
        resolution: the combined list's rows come from a database view and have
        to be traced back to a real eval before anything reads their files.
        """
        return obj, self.promote_kind

    @admin.action(description="Promote predictions to source labels…")
    def promote_labels(self, request, queryset):
        targets = [self._eval_target(obj) for obj in queryset]

        if request.POST.get("apply"):
            try:
                threshold = float(request.POST.get("score_threshold"))
            except (TypeError, ValueError):
                self.message_user(request, "Enter a numeric confidence threshold.",
                                  level=messages.ERROR)
                return None
            for eval_obj, kind in targets:
                label = f"{kind} eval #{eval_obj.pk}"
                try:
                    payload = config_gen.build_promote_payload(eval_obj, kind, threshold)
                    # Keep a full copy (nested labels and the tag sidecar too)
                    # where the label-backups page can find and restore it; the
                    # trainer's own move of the old top-level .txt files then
                    # lands in that same folder instead of a second one.
                    backup = label_backups.snapshot(eval_obj.dataset, f"before promoting {label}")
                    if backup:
                        payload["backup_dir"] = str(backup["path"])
                    summary = runner.promote_labels(payload)
                except (ValueError, RuntimeError, OSError) as exc:
                    self.message_user(request, f"{label}: {exc}", level=messages.ERROR)
                    continue
                # Files changed on disk — refresh the source-labels flag so the
                # admin/training/project-creation paths see the new labels.
                datasets_svc.detect_labels(eval_obj.dataset)
                msg = (f"{label}: wrote {summary['labels_written']} label file(s) "
                       f"({summary['boxes_written']} box(es) ≥ {threshold:g}) to "
                       f"{summary['labels_dir']}")
                if backup:
                    msg += (f"; backed up {backup['label_files']} prior label(s) as "
                            f"{backup['id']} (restore it from the dataset's Label backups page)")
                if summary["dropped_unmapped"]:
                    msg += (f"; dropped {summary['dropped_unmapped']} prediction(s) whose "
                            "class is not in the dataset")
                self.message_user(request, msg)
            return None

        default_threshold = next(
            (o.score_threshold for o, _ in targets if o.score_threshold is not None), None
        ) or 0.25
        context = {
            **self.admin_site.each_context(request),
            "title": "Promote predictions to source labels",
            "targets": [{"label": str(o), "dataset": o.dataset.name} for o, _ in targets],
            "default_threshold": default_threshold,
            "action": "promote_labels",
            "selected": [str(o.pk) for o in queryset],
            "action_checkbox_name": ACTION_CHECKBOX_NAME,
        }
        return TemplateResponse(request, "admin/eval_pipelines/promote_labels.html", context)


def _parse_clauses(raw) -> list[tuple[str, str]]:
    clauses = json.loads(raw or "[]")
    if not isinstance(clauses, list):
        raise ValueError("clauses must be a list of [tag, value] pairs")
    return [(str(pair[0]), str(pair[1])) for pair in clauses]


def _members(params, table, index, threshold, limit=None) -> dict:
    """The entries behind one curve point or bar (``tag`` + ``point``/``bar``),
    one tag table cell (``clauses``), one People cell (``people=<outcome>``),
    one Boxes-on-nobody cell (``orphans=<group>``) or one Partial detections
    segment (``partials=<group>``), the last three narrowed by ``class``, or one
    What-drives-errors slice (``rule=<leaf>`` with ``population`` and ``class``);
    a page at a time (``offset``, ``errors=1``).

    ``params`` is the request's query (or form) dict; ``limit`` overrides the
    page size for callers that want the whole population at once."""
    def optional_int(key):
        raw = params.get(key)
        return None if raw in (None, "") else int(raw)

    common = {"errors_only": params.get("errors") == "1",
              "offset": optional_int("offset") or 0}
    if limit is not None:
        common["limit"] = limit
    if params.get("orphans"):
        return tag_curves.orphan_members(
            table, index, params["orphans"], optional_int("class"), **common)
    if params.get("rule") not in (None, ""):
        # Counted at the eval's own confidence, like the slice's rate.
        return tag_drivers.rule_members(
            table, index, params.get("population") or "miss", optional_int("class"),
            int(params["rule"]), **common)
    common["score_cut"] = threshold
    if params.get("partials"):
        raw_iou = params.get("iou")
        return tag_curves.partial_members(
            table, index, params["partials"], optional_int("class"),
            iou=None if raw_iou in (None, "") else float(raw_iou), **common)
    if params.get("people"):
        return tag_curves.person_outcome_members(
            table, index, params["people"], optional_int("class"), **common)
    if params.get("clauses"):
        return tag_curves.slice_members(
            table, index, _parse_clauses(params.get("clauses")), **common)
    return tag_curves.measure_members(
        table, index, params.get("tag", ""),
        point=optional_int("point"), bar=optional_int("bar"), **common)


#: Large enough to mean "the whole population" for a members call.
_ALL_MEMBERS = 10 ** 9


def _reviewed_members(params, table, index, threshold, labels_dir) -> dict:
    """:func:`_members`, each entry carrying its image's VLM review.

    With ``sort=vlm`` the whole population is ordered by how wrong the VLM
    judged its image's labels, worst first and unreviewed last, before the
    page is cut -- sorting just the loaded page would put the worst image of
    page one above the worst of the bucket.
    """
    if params.get("sort") != "vlm":
        page = _members(params, table, index, threshold)
        reviews = label_review.reviews_by_image(labels_dir, {i["image"] for i in page["items"]})
    else:
        page = _members({**params.dict(), "offset": "0"}, table, index, threshold,
                        limit=_ALL_MEMBERS)
        reviews = label_review.reviews_by_image(labels_dir, {i["image"] for i in page["items"]})

        def badness(item):
            review = reviews.get(item["image"])
            score = review.wrongness if review is not None else None
            return (score is None, -(score or 0.0))

        offset = max(0, int(params.get("offset") or 0))
        page["items"] = sorted(page["items"], key=badness)[offset:offset + tag_curves.MEMBERS_PAGE]
        page["offset"] = offset
    for item in page["items"]:
        item["review"] = label_review.summary(reviews.get(item["image"]))
    page["sort"] = params.get("sort") or ""
    return page


def _bucket_images(params, table, index, threshold) -> list[str]:
    """Every distinct frame behind a members selector, worst entries' first."""
    page = _members({**params.dict(), "offset": "0", "errors": "0"}, table, index, threshold,
                    limit=_ALL_MEMBERS)
    return list(dict.fromkeys(item["image"] for item in page["items"]))


def _vlm_progress(params, table, index, threshold, labels_dir) -> dict:
    """How far a bucket's "Verify through VLM" has got."""
    images = _bucket_images(params, table, index, threshold)[:label_review.MAX_VERIFY_IMAGES]
    reviews = label_review.reviews_by_image(labels_dir, images)
    counts = {"queued": 0, "running": 0, "ok": 0, "error": 0, "none": 0}
    for image in images:
        review = reviews.get(image)
        counts[(review.verify_status if review is not None else "") or "none"] += 1
    return {"total": len(images), **counts,
            "active": counts["queued"] + counts["running"]}


def _vlm_models() -> list[dict]:
    return [{"id": model.pk, "name": model.name, "family": model.family,
             "grounding": model.family in label_review.GROUNDING_FAMILIES}
            for model in VlmModel.objects.order_by("name")]


def _scored_label_boxes(labels_dir, image, images_dir, review):
    """The boxes this eval was scored against, for one frame.

    The label file itself, unless the VLM has since rewritten it: then the
    annotator's original, which is what the match table's row numbers still
    index. Reading the new file would crop row 3 of the VLM's boxes for row 3
    of the annotator's.
    """
    if review is not None and review.reannotated_at is not None:
        return label_review.boxes_from_text(review.original_labels)
    return tag_images.label_boxes(labels_dir, image, images_dir)


def _reannotated_buckets(table, index, images: set[str]) -> dict:
    """``{tag: {value: count}}`` -- how many re-annotated frames each bucket holds.

    A bucket holds a frame when the frame itself carries the value, or one of
    its boxes or people does.
    """
    frames = np.array([name in images for name in table.images], dtype=bool)
    if not frames.any():
        return {}
    persons = index.persons
    flags: dict[str, dict[str, int]] = {}

    def record(key, hit):
        count = int(np.count_nonzero(hit))
        if count:
            flags.setdefault(key[0], {})[key[1]] = count

    flagged_rows = np.nonzero(frames)[0]
    for key in index.image_masks:
        record(key, tag_analytics.mask_rows(index.image_masks, key, flagged_rows))
    for key, mask in index.gt_masks.items():
        touched = np.zeros(table.num_images, dtype=bool)
        touched[table.gt_image[mask]] = True
        record(key, touched & frames)
    if persons is not None:
        for key, mask in index.person_masks.items():
            touched = np.zeros(table.num_images, dtype=bool)
            touched[persons.image[mask]] = True
            record(key, touched & frames)
    return flags


def _eval_labels_dir(eval_obj):
    """The labels this eval was scored against, or None where they cannot be located."""
    if video_tag_analysis.is_video(eval_obj):
        # Tracks in Label Studio, not a label folder: nothing a VLM can rewrite.
        return None
    try:
        return config_gen.resolve_label_dir(
            eval_obj.dataset, eval_obj.label_source,
            getattr(eval_obj, "annotator", None),
            getattr(eval_obj, "explicit_labels_path", "") or "",
        )
    except ValueError:
        return None


#: Outline colour of a crop, by what happened to the box or person in it.
_CROP_COLORS = {"found": tag_images.FOUND, "ok": tag_images.FOUND,
                "missed": tag_images.MISSED, "error": tag_images.MISSED}


def _tag_analytics_url(eval_obj, kind: str) -> str:
    """Link to the shared tag-analytics report for one eval."""
    return reverse("admin:eval_pipelines_combinedeval_tag_analytics") + "?" + urlencode(
        {"kind": kind, "eval": eval_obj.pk}
    )


#: Ceiling on a compare request. Each column parses its own match table, so a
#: hand-edited URL asking for 200 is a way to make the box read them all.
MAX_COMPARE_COLUMNS = 12


def _eval_by_kind(kind: str, pk):
    """One eval addressed as ``base:12`` / ``pipeline:7`` is."""
    model = PipelineEvalRun if kind == CombinedEval.PIPELINE else EvalRun
    return model.objects.filter(pk=pk).first()


def _resolve_eval_for_tags(request):
    """The real ``EvalRun``/``PipelineEvalRun`` a tag-analytics URL points at.

    Addressed by ``?kind=base|pipeline&eval=<pk>`` for the same reason the
    worst-images viewer is: one report serves every eval list, so it cannot be
    hung off any one list's pk space.
    """
    kind = request.GET.get("kind")
    if kind == video_tag_analysis.KIND:
        # ``eval=<video eval pk>:<annotator>`` -- see videos.services.video_tag_analysis.
        target = video_tag_analysis.resolve(request.GET.get("eval", ""))
        if target is None:
            raise Http404("unknown video eval")
        return target, video_tag_analysis.KIND
    model = PipelineEvalRun if kind == CombinedEval.PIPELINE else EvalRun
    obj = model.objects.filter(pk=request.GET.get("eval")).first()
    if obj is None:
        raise Http404("unknown eval")
    return obj, (CombinedEval.PIPELINE if kind == CombinedEval.PIPELINE else CombinedEval.BASE)


def _source_filter(request) -> str:
    """The source dataset the page is narrowed to, or "" for every frame."""
    return (request.GET.get("source") or "").strip()


def _scope_filter(request):
    """``(conditions, frames_with_match)`` from ``scope=`` / ``scope_frames=1``.

    A malformed scope is not an error page: it comes back as no conditions and
    the loader carries on unscoped, saying why (see ``_load_tag_analysis``).
    """
    raw = request.GET.get("scope") or ""
    try:
        conditions = tag_analytics.parse_scope(raw)
    except tag_analytics.ScopeError:
        # Let the loader name the problem: hand it something it will refuse.
        conditions = [("(malformed scope)", "=", raw[:80])] if raw else []
    return conditions, request.GET.get("scope_frames") == "1"


def _scoped(request) -> bool:
    """Whether the page is narrowed at all -- the eval's stored headline then no
    longer describes it, so there is nothing to reproduce."""
    return bool(_source_filter(request) or (request.GET.get("scope") or "").strip()
                not in ("", "[]"))


def _scope_kw(request) -> dict:
    """The scope half of a page query, carried onto every link the page builds."""
    return {"scope": (request.GET.get("scope") or "").strip(),
            "scope_frames": request.GET.get("scope_frames") == "1"}


def _hidden_tags(request) -> list[str]:
    """Tags the reader unticked on the page (``hide=a,b``), left out of every chart."""
    raw = request.GET.get("hide") or ""
    return sorted({name.strip() for name in raw.split(",") if name.strip()})


def _match_iou(params) -> float | None:
    """The match IoU the page is scored at (``iou=``), or ``None`` for the eval's own.

    Unparseable is treated as absent: this rides on every link and fetch the
    page makes, and a stale bookmark should open the page, not a 400.
    """
    raw = params.get("iou")
    if raw in (None, ""):
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return value if 0 < value < 1 else None


def _page_query(kind, eval_obj, source="", hidden=(), iou=None, scope="",
                scope_frames=False) -> dict:
    query = {"kind": kind, "eval": eval_obj.pk}
    if source:
        query["source"] = source
    if scope and scope != "[]":
        query["scope"] = scope
        if scope_frames:
            query["scope_frames"] = "1"
    if hidden:
        query["hide"] = ",".join(hidden)
    if iou is not None:
        query["iou"] = f"{iou:g}"
    return query


def _visible(loaded, request):
    """``loaded`` from :func:`_load_tag_analysis` with the hidden tags taken out."""
    if loaded is None:
        return None
    table, index, sources = loaded
    # Scored at the reader's match IoU, when they picked one (see tag_analytics.at_iou).
    table = tag_analytics.at_iou(table, _match_iou(request.GET))
    return table, tag_analytics.without_tags(index, _hidden_tags(request)), sources


def _source_choices(eval_obj) -> list[dict]:
    """``[{"name", "frames"}]`` -- every source dataset this eval's frames came from."""
    if video_tag_analysis.is_video(eval_obj):
        return []
    artifact = tag_analytics.match_table_artifact(getattr(eval_obj, "output_dir", ""))
    if artifact is None:
        return []
    try:
        table = tag_analytics.load_table(artifact)
    except (OSError, ValueError):
        return []
    origins = image_sources_svc.origin_by_image(eval_obj.dataset.name)
    counts: dict[str, int] = {}
    for image in table.images:
        origin = origins.get(image)
        if origin:
            counts[origin] = counts.get(origin, 0) + 1
    return [{"name": name, "frames": counts[name]} for name in sorted(counts)]


def _dataset_folders() -> dict[str, str]:
    """``{dataset name: console folder path}`` for every filed dataset row.

    Keyed by name, because image sources name datasets by folder name; when
    several rows share a name the first filed one wins.
    """
    paths = admin_folder_services.paths_by_object(Dataset)
    if not paths:
        return {}
    out: dict[str, str] = {}
    for pk, name in Dataset.objects.filter(pk__in=[int(k) for k in paths if k.isdigit()]) \
            .order_by("pk").values_list("pk", "name"):
        out.setdefault(name, paths[str(pk)])
    return out


def _load_tag_analysis(eval_obj, source: str = "", scope=None):
    """``((table, index, sources), None)`` for an eval, or ``(None, fatal)``.

    ``source`` narrows everything to the frames that came from that source
    dataset (see ``image_sources``): the table itself is cut down before any
    tag is built, so every number on the page is that source's alone.

    The match table is the one hard requirement: without it there are no images,
    no ground-truth rows and nothing to score, so its absence is the only thing
    that blanks the page. Everything else — the annotator's tag answers, and in
    time the measured sidecar — costs some tags and not the page, so it comes
    back as a *source* row naming what is missing and what produces it. That is
    the difference between "tag analytics needs annotators" and "tag analytics
    works on every eval, and here is what would make it say more".
    """
    if video_tag_analysis.is_video(eval_obj):
        loaded, problem = video_tag_analysis.load(eval_obj)
        if loaded is not None:
            tag_drivers.rank_tags(loaded[0], loaded[1])
        return loaded, problem
    artifact = tag_analytics.match_table_artifact(getattr(eval_obj, "output_dir", ""))
    if artifact is None:
        return None, (
            "This eval has no match table. Evals run before tag analytics existed "
            "did not write one — select the eval and run “Build tag analytics data…”, "
            "which rebuilds it from the predictions it already saved (no GPU, no "
            "re-inference)."
        )
    try:
        table = tag_analytics.load_table(artifact)
    except (OSError, ValueError) as exc:
        return None, f"Could not read {artifact.name}: {exc}"

    chains = image_sources_svc.chain_by_image(eval_obj.dataset.name)
    if source:
        keep = np.array([(chains.get(image) or [None])[0] == source for image in table.images],
                        dtype=bool)
        if not keep.any():
            return None, f"No frame of this eval came from the source dataset {source!r}."
        table = tag_analytics.subset_table(table, keep)

    detail = f"{artifact.name}, version {table.version}"
    if table.backfilled:
        detail += ", rebuilt from the saved predictions"
    # Two separate gaps, two separate sentences: version 2 added ground-truth
    # extents (the box-size tag) and version 3 prediction boxes (the whole
    # per-person section). Naming only the older one would leave somebody on a
    # version 2 table wondering why People says nothing.
    missing = []
    if not table.has_geometry:
        missing.append("no per-box geometry, so the box-size tag is unavailable")
    if table.version < 3:
        missing.append("no prediction geometry, so people cannot be scored")
    sources = [{
        "key": "match_table", "label": "Match outcomes",
        "state": "ok" if not missing else "partial",
        "detail": detail + (" — " + "; ".join(missing) if missing else ""),
        "path": str(artifact),
    }]
    referenced = sum(1 for image in table.images if image in chains)
    origins = {chains[image][0] for image in table.images if image in chains}
    sources.append({
        "key": "image_sources", "label": "Image sources",
        "state": ("ok" if referenced == table.num_images
                  else "partial" if referenced else "missing"),
        "detail": (f"{referenced} of {table.num_images} frame(s) reference a source "
                   f"dataset ({len(origins)} source(s))"
                   + (f"; showing only frames from {source}" if source else "")
                   if referenced else tag_analytics.NO_IMAGE_SOURCES_DETAIL),
        "path": str(image_sources_svc.path_for(eval_obj.dataset.name)),
    })

    labels_dir = None
    try:
        labels_dir = config_gen.resolve_label_dir(
            eval_obj.dataset, eval_obj.label_source,
            getattr(eval_obj, "annotator", None),
            getattr(eval_obj, "explicit_labels_path", "") or "",
        )
    except ValueError as exc:
        sources.append({"key": "annotator_tags", "label": "Annotator answers",
                        "state": "missing", "path": "",
                        "detail": f"Cannot locate this eval's labels: {exc}"})

    document = tag_analytics.load_tag_document(labels_dir) if labels_dir else None
    specs = datasets_svc.dataset_tag_specs(eval_obj.dataset)
    reasons = {}
    if labels_dir is not None:
        if document is None:
            missing = (
                f"No annotation_tags.json next to this eval's labels ({labels_dir}). "
                "Tag answers land there when the dataset's annotator projects are "
                "synced — define tags on the dataset, sync, and re-run or rebuild."
            )
            sources.append({"key": "annotator_tags", "label": "Annotator answers",
                            "state": "missing", "detail": missing,
                            "path": str(labels_dir)})
            # Every declared tag is missing for the same one reason; saying it
            # per tag beats making the reader infer it from an absence.
            reasons = {str(spec["name"]): missing for spec in specs}
        else:
            sources.append({
                "key": "annotator_tags", "label": "Annotator answers", "state": "ok",
                "detail": f"{len(document.get('tags') or [])} tag(s) answered over "
                          f"{len(document.get('images') or {})} image(s)",
                "path": str(labels_dir),
            })

    # Image measurements are a property of the dataset, not of any one eval or
    # label set, so they are looked up by dataset rather than beside the labels.
    measures = measures_svc.load(eval_obj.dataset.name)
    state, detail = measures_svc.freshness(eval_obj.dataset.name, measures)
    sources.append({
        "key": "measures", "label": "Image measurements",
        "state": "ok" if state == "ok" else ("partial" if state == "stale" else "missing"),
        "detail": detail,
        "path": str(measures_svc.measures_path(eval_obj.dataset.name)),
    })
    if state == "stale":
        # Still describes the frames it was taken from, so it is offered with a
        # warning rather than thrown away.
        for _name, _key, label, _unit in tag_analytics.IMAGE_MEASURE_TAGS:
            reasons.setdefault(label, detail)

    # How this eval's class map translates the dataset's own class ids into the
    # space the match table numbers ground truth in. Both sidecars record the
    # dataset's ids, so without this the drift guards compare two different
    # numberings and drop every box of a collapsed class -- see ClassAlias.
    try:
        class_alias = tag_analytics.build_class_alias(
            getattr(eval_obj, "class_map", None) or {},
            config_gen.dataset_classes(eval_obj.dataset),
            table.classes,
        )
    except (OSError, ValueError):
        # No readable classes.txt. The joins fall back to comparing raw ids,
        # which is what they did before and is right for an eval that did not
        # remap; an eval that did will show it as drift, which is visible.
        class_alias = None

    box_measures = tag_analytics.load_box_measures(labels_dir) if labels_dir else None
    if box_measures is None:
        box_detail = (
            "Person size and pose have not been measured for this label set. "
            "This one needs the trainer's GPU — a person detector and the posture "
            "engine over each frame once."
        )
        box_state = "missing"
    elif not box_measures.get("complete", True):
        done = (box_measures.get("totals") or {}).get("images_done", "?")
        total = (box_measures.get("totals") or {}).get("images", "?")
        box_state = "partial"
        box_detail = (
            f"Measured {done} of {total} frame(s) before the pass was stopped. The "
            "buckets below are cut over what it did measure, which is a smaller "
            "population than the eval."
        )
    else:
        totals = box_measures.get("totals") or {}
        box_state = "ok"
        box_detail = (
            f"{totals.get('boxes', 0)} box(es) measured against "
            f"{box_measures.get('person_source', 'unknown')} person boxes; "
            f"{totals.get('without_person', 0)} had no person around them; "
            f"{totals.get('people_found', 0)} person(s) found"
        )
    if box_measures is not None and box_state == "ok" and int(box_measures.get("version") or 0) < 4:
        box_state = "partial"
        box_detail += (" — measured before joints were kept, so the hand measures "
                       "(wrist distance, arm extension…) are unavailable; re-run to add them")
    sources.append({"key": "box_measures", "label": "Box measures (person / pose)",
                    "state": box_state, "detail": box_detail,
                    "path": str(labels_dir or "")})

    local = local_quality.load(labels_dir) if labels_dir else None
    if local is None:
        local_state, local_detail = "missing", (
            "The neighbourhood of each box (local sharpness, contrast, colour, texture) "
            "has not been measured for this label set. A CPU pass; no GPU."
            if table.has_gt_boxes else
            "Needs box positions: run 'Build tag analytics data' on this eval to rewrite "
            "its match table at version 4, then measure.")
    else:
        local_boxes = sum(len((entry or {}).get("boxes") or [])
                          for entry in (local.get("images") or {}).values())
        local_state, local_detail = "ok", (
            f"{local_boxes} box(es) measured on {local.get('generated_at', 'an unknown date')}")
    sources.append({"key": "local_quality", "label": "Local quality (around each box)",
                    "state": local_state, "detail": local_detail,
                    "can_measure": table.has_gt_boxes,
                    "path": str(local_quality.sidecar_path(labels_dir)) if labels_dir else ""})

    # People are the third population this page can score, and they need both
    # halves: the sidecar's person boxes and the match table's prediction
    # geometry. build_persons returns None when either is missing, and the page
    # prints which rather than rendering an empty section.
    persons = tag_analytics.build_persons(table, box_measures)
    if persons is not None and persons.count:
        person_detail = (
            f"{persons.count} person(s) over {persons.measured_images} measured frame(s)"
            + (f"; {persons.drifted_images} frame(s) skipped for row drift"
               if persons.drifted_images else ""))
        person_cause = ""
    elif table.version < 3:
        person_detail, person_cause = tag_analytics.NO_PREDICTION_GEOMETRY_DETAIL, "match_table"
    else:
        person_detail, person_cause = tag_analytics.NO_PERSONS_DETAIL, "measures"
    sources.append({
        "key": "persons", "label": "People (per-person scoring)",
        "state": "ok" if not person_cause else "missing",
        # Which pass to run differs by cause, and the page puts the button for
        # it on this row, so the cause travels rather than being re-guessed
        # from the wording of the sentence above.
        "cause": person_cause,
        "detail": person_detail,
        "path": str(labels_dir or ""),
    })

    index = tag_analytics.build_tag_index(
        table, document, declared_specs=specs, measures=measures,
        box_measures=box_measures, reasons=reasons,
        class_alias=class_alias, persons=persons, image_sources=chains,
        local_quality=local, dataset_folders=_dataset_folders(),
        dataset_name=eval_obj.dataset.name)

    # A guard that silently discarded a quarter of the ground truth would leave
    # its buckets reading as a measurement gap. Say it on the source row that
    # otherwise reports the pass as complete.
    if index.box_measure_mismatches:
        for source in sources:
            if source["key"] != "box_measures":
                continue
            source["state"] = "partial"
            source["detail"] += (
                f" — {index.box_measure_mismatches} image(s) were dropped because "
                "the sidecar and this eval's labels disagree about what sits on a "
                "row, so their boxes fall into “not measured”"
            )
    # The scope bar: narrow to the section the reader asked for, then build the
    # index again over what is left, so every tag, bucket and curve below
    # describes that section alone. The bar's options come from the whole
    # eval, so narrowing never takes a choice away.
    conditions, frames_with_match = scope if scope else ([], False)
    scope_state = {"options": tag_analytics.scope_options(index), "applied": None, "error": ""}
    if conditions:
        try:
            table, applied = tag_analytics.apply_scope(table, index, conditions, frames_with_match)
        except tag_analytics.ScopeError as exc:
            scope_state["error"] = f"Scope not applied: {exc}"
        else:
            scope_state["applied"] = applied
            persons = tag_analytics.build_persons(table, box_measures)
            index = tag_analytics.build_tag_index(
                table, document, declared_specs=specs, measures=measures,
                box_measures=box_measures, reasons=reasons,
                class_alias=class_alias, persons=persons, image_sources=chains,
                local_quality=local, dataset_folders=_dataset_folders(),
                dataset_name=eval_obj.dataset.name)
    index.scope = scope_state

    # Most telling first, on every list the page draws from the index.
    tag_drivers.rank_tags(table, index)
    return (table, index, sources), None


def _catalogue_status(index, hidden=()):
    """The built-in tags, each with what it is on *this* eval.

    The page's explainer lists every computed tag whether or not this eval can
    use it, because "which tags exist and what would turn this one on" is the
    question someone new to the page is asking.
    """
    rows = []
    for spec in tag_analytics.AUTO_TAG_CATALOGUE:
        definition = index.tag(spec["name"])
        rows.append({
            **spec,
            "population": (definition.kind if definition is not None
                           else ("box" if spec["scope"] == "region" else "frame")),
            "available": bool(definition is not None and definition.usable),
            "why": "" if definition is None or definition.usable
                   else definition.status_detail,
            "shown": spec["name"] not in hidden,
        })
    # The index's order, which is importance; tags this eval has none of last.
    position = {definition.name: i for i, definition in enumerate(index.tags)}
    rows.sort(key=lambda row: (not row["available"], position.get(row["name"], len(position))))
    return rows


class TagAnalyticsMixin:
    """"Tag analytics" + "Build tag analytics data" actions for an eval list.

    The report itself lives on the combined list (one page, every eval kind —
    see :meth:`CombinedEvalAdmin.tag_analytics_view`); these actions are how
    each list reaches it and how an older eval gets the data it needs first.
    """

    def _tag_analytics_target(self, obj):
        """``(pk, kind)`` of the real eval behind one list row, without a query."""
        return obj.pk, self.promote_kind

    @admin.display(description="Eval")
    def name_link(self, obj):
        # Same as ticking just this row and running "Tag analytics…" -- the
        # report is what an eval is opened for, so the change form moves to
        # its own "Edit" column (as on the datasets list).
        pk, kind = self._tag_analytics_target(obj)
        url = reverse("admin:eval_pipelines_combinedeval_tag_analytics") + "?" + urlencode(
            {"kind": kind, "eval": pk})
        return format_html('<a href="{}">{}</a>', url, obj)

    @admin.display(description="")
    def edit_link(self, obj):
        return "Edit"

    @admin.action(description="Tag analytics (per-tag / cross-tag metrics)…")
    def open_tag_analytics(self, request, queryset):
        rows = list(queryset)
        if len(rows) != 1:
            self.message_user(
                request,
                "Select exactly one eval — tag analytics slices a single eval's own "
                "predictions. Use “Analyze / compare” to put several side by side.",
                level=messages.WARNING,
            )
            return None
        eval_obj, kind = self._eval_target(rows[0])
        return HttpResponseRedirect(_tag_analytics_url(eval_obj, kind))

    @admin.action(description="Build tag analytics data (rebuild match table)")
    def build_tag_data(self, request, queryset):
        """Rebuild each selected eval's match table from its saved predictions.

        Synchronous, like "Promote predictions to source labels": the trainer
        reads the predictions file and the label files and writes one JSON. It
        loads no model and never touches the GPU, so it does not queue behind a
        training run — but it is not instant on a large eval, which is why the
        result is reported per row rather than fired and forgotten.
        """
        for row in queryset:
            eval_obj, kind = self._eval_target(row)
            label = f"{kind} eval #{eval_obj.pk}"
            try:
                payload = config_gen.build_match_table_payload(eval_obj, kind)
                summary = runner.build_match_table(payload)
            except (ValueError, RuntimeError, OSError) as exc:
                self.message_user(request, f"{label}: {exc}", level=messages.ERROR)
                continue
            note = ""
            if summary["images_without_labels"]:
                note = (f"; {summary['images_without_labels']} image(s) had no readable "
                        "label file and contribute no ground truth")
            self.message_user(
                request,
                f"{label}: built {Path(summary['match_table_path']).name} — "
                f"{summary['images']} image(s), {summary['ground_truth_boxes']} "
                f"ground-truth box(es), {summary['predictions']} prediction(s){note}",
            )


def _eval_token(kind: str, eval_obj) -> str:
    return f"{kind}:{eval_obj.pk}"


def _head_to_head_url(a, kind_a, b, kind_b) -> str:
    return reverse("admin:eval_pipelines_combinedeval_compare_two") + "?" + urlencode(
        {"a": _eval_token(kind_a, a), "b": _eval_token(kind_b, b)})


class HeadToHeadMixin:
    """"Compare two evals head to head" for an eval list.

    The page itself hangs off the combined list (``compare-two/?a=&b=``, see
    :meth:`CombinedEvalAdmin.compare_two_view`) so base and pipeline evals can
    be paired with each other; this action checks the pair is comparable and
    sends the reader there. A is the older eval — the baseline — and B the
    newer; the page has a link to swap them.
    """

    @admin.action(description="Compare two evals head to head (same dataset)…")
    def compare_two_evals(self, request, queryset):
        rows = list(queryset)
        if len(rows) != 2:
            self.message_user(
                request,
                f"Select exactly two evals of the same dataset to compare head to head "
                f"({len(rows)} selected). Use “Analyze / compare” for more than two.",
                level=messages.WARNING,
            )
            return None
        targets = sorted((self._eval_target(row) for row in rows),
                         key=lambda target: (target[0].created_at, target[0].pk))
        (a, kind_a), (b, kind_b) = targets
        problems, _warnings = eval_head_to_head.comparability(a, b)
        if problems:
            for problem in problems:
                self.message_user(request, problem, level=messages.ERROR)
            return None
        return HttpResponseRedirect(_head_to_head_url(a, kind_a, b, kind_b))


@admin.register(BaseEval)
class BaseEvalAdmin(EvalDisplayMixin, PromoteLabelsMixin, TagAnalyticsMixin, HeadToHeadMixin, admin.ModelAdmin):
    # Rendered by class_map_display instead — the raw JSONField would show the
    # same thing again, as an editable widget on an otherwise read-only page.
    exclude = ["class_map"]
    promote_kind = "base"
    list_display = ["name_link", "models_display", "dataset", "status_badge",
                    "map50", "map50_95", "eval_time", "created_at", "edit_link"]
    list_display_links = ["edit_link"]
    list_filter = ["status", "model_source", "trained_model"]
    actions = ["analyze_selected", "compare_two_evals", "open_tag_analytics", "build_tag_data",
               "launch_selected", "run_on_node", "reconcile_selected", "promote_labels"]
    readonly_fields = [
        "trained_model", "model_source", "artifact_path", "bundle_path",
        "model_label_snapshot",
        "dataset", "label_source", "annotator", "explicit_labels_path",
        "class_map_display",
        "score_threshold",
        "status", "request_yaml_path", "output_dir", "metrics_pretty", "last_error",
        "started_at", "finished_at", "created_at",
    ]

    def has_add_permission(self, request):
        return False

    @admin.action(description="Analyze / compare metrics of selected eval(s)…")
    def analyze_selected(self, request, queryset):
        return _analyze(self, request, queryset, "Eval metrics comparison")

    @admin.action(description="Launch / relaunch (any free GPU)")
    def launch_selected(self, request, queryset):
        _pool_launch(self, request, [(row, "Eval") for row in queryset])

    @admin.action(description="Run on build node…")
    def run_on_node(self, request, queryset):
        return _run_evals_on_node(self, request, queryset, jobs.run_eval, "eval(s)")

    @admin.action(description="Reconcile status from trainer / disk")
    def reconcile_selected(self, request, queryset):
        from training.services import reconcile

        for eval_run in queryset:
            outcome = reconcile.reconcile_eval(eval_run)
            self.message_user(request, f"Eval #{eval_run.pk}: {outcome}")


class PipelineEvalRunAdmin(EvalDisplayMixin, PromoteLabelsMixin, TagAnalyticsMixin, HeadToHeadMixin, admin.ModelAdmin):
    """Shared admin for the per-pipeline proxies (Batch detect, Chain, …).

    Each pipeline type gets its own list via a proxy subclass registered below, so
    a run lands under the list matching the pipeline chosen in the "Evaluate with
    a pipeline…" action. ``pipeline`` is dropped from the columns/filters since
    every row in a given list shares it.
    """

    # Rendered by class_map_display instead — the raw JSONField would show the
    # same thing again, as an editable widget on an otherwise read-only page.
    exclude = ["class_map"]
    promote_kind = "pipeline"
    list_display = ["name_link", "models_display", "dataset", "status_badge",
                    "map50", "map50_95", "eval_time", "created_at", "edit_link"]
    list_display_links = ["edit_link"]
    list_filter = ["status", "model_source", "trained_model"]
    actions = ["analyze_selected", "compare_two_evals", "open_tag_analytics", "build_tag_data",
               "launch_selected", "run_on_node", "reconcile_selected", "promote_labels"]
    readonly_fields = [
        "trained_model", "model_source", "artifact_path", "bundle_path",
        "model_label_snapshot",
        "dataset", "label_source", "annotator", "explicit_labels_path",
        "class_map_display",
        "pipeline", "detector_checkpoint", "detector_expand_ratio",
        "tile_width_pct", "tile_height_pct", "overlap", "chain",
        "score_threshold",
        "status", "request_yaml_path", "output_dir", "metrics_pretty", "last_error",
        "started_at", "finished_at", "created_at",
    ]

    def has_add_permission(self, request):
        return False

    @admin.action(description="Analyze / compare metrics of selected pipeline eval(s)…")
    def analyze_selected(self, request, queryset):
        return _analyze(self, request, queryset, "Pipeline eval metrics comparison")

    @admin.action(description="Launch / relaunch (any free GPU)")
    def launch_selected(self, request, queryset):
        _pool_launch(self, request, [(row, "Pipeline eval") for row in queryset])

    @admin.action(description="Run on build node…")
    def run_on_node(self, request, queryset):
        return _run_evals_on_node(self, request, queryset, jobs.run_pipeline_eval,
                                  "pipeline eval(s)")

    @admin.action(description="Reconcile status from trainer / disk")
    def reconcile_selected(self, request, queryset):
        from training.services import reconcile

        for pe in queryset:
            outcome = reconcile.reconcile_pipeline(pe)
            self.message_user(request, f"Pipeline eval #{pe.pk}: {outcome}")


@admin.register(CombinedEval)
class CombinedEvalAdmin(EvalDisplayMixin, PromoteLabelsMixin, TagAnalyticsMixin, HeadToHeadMixin, admin.ModelAdmin):
    """The combined "All pipeline evals" list — base + every pipeline in one place.

    Read-only union view (see :class:`CombinedEval`): rows can't be edited here,
    but "Analyze / compare" spans base and pipeline runs at once, and the launch /
    reconcile / promote actions route each selected row back to its real
    :class:`EvalRun` / :class:`PipelineEvalRun` by ``kind``.
    """

    list_display = ["name_link", "models_display", "pipeline", "dataset", "status_badge",
                    "map50", "map50_95", "eval_time", "created_at"]
    list_display_links = None
    list_filter = ["status", "pipeline", "model_source", "trained_model"]
    actions = ["analyze_selected", "compare_two_evals", "open_tag_analytics", "build_tag_data",
               "launch_selected", "reconcile_selected", "promote_labels",
               "delete_selected_evals"]

    def has_add_permission(self, request):
        return False

    def has_change_permission(self, request, obj=None):
        return False  # backed by a DB view — read-only

    def has_delete_permission(self, request, obj=None):
        return False

    def _tag_analytics_target(self, obj):
        return obj.orig_id, obj.kind

    def _eval_target(self, obj):
        if obj.kind == CombinedEval.BASE:
            return EvalRun.objects.get(pk=obj.orig_id), "base"
        return PipelineEvalRun.objects.get(pk=obj.orig_id), "pipeline"

    def _fingerprint_source(self, obj):
        # The union view carries neither the fingerprint nor the label source.
        model = EvalRun if obj.kind == CombinedEval.BASE else PipelineEvalRun
        return model.objects.select_related("dataset", "annotator").get(pk=obj.orig_id)

    def get_urls(self):
        custom = [
            path("tag-analytics/", self.admin_site.admin_view(self.tag_analytics_view),
                 name="eval_pipelines_combinedeval_tag_analytics"),
            path("tag-analytics/data/", self.admin_site.admin_view(self.tag_analytics_data),
                 name="eval_pipelines_combinedeval_tag_analytics_data"),
            path("tag-analytics/drivers/", self.admin_site.admin_view(self.tag_drivers_view),
                 name="eval_pipelines_combinedeval_tag_drivers"),
            path("tag-analytics/drivers/data/", self.admin_site.admin_view(self.tag_drivers_data),
                 name="eval_pipelines_combinedeval_tag_drivers_data"),
            path("tag-analytics/compare/", self.admin_site.admin_view(self.tag_compare_data),
                 name="eval_pipelines_combinedeval_tag_compare"),
            path("compare-two/", self.admin_site.admin_view(self.compare_two_view),
                 name="eval_pipelines_combinedeval_compare_two"),
            path("tag-analytics/measure/", self.admin_site.admin_view(self.tag_measure),
                 name="eval_pipelines_combinedeval_tag_measure"),
            path("tag-analytics/image/", self.admin_site.admin_view(self.tag_analytics_image),
                 name="eval_pipelines_combinedeval_tag_image"),
            path("tag-analytics/vlm/<str:action>/", self.admin_site.admin_view(self.tag_vlm),
                 name="eval_pipelines_combinedeval_tag_vlm"),
            path("hard-images/", self.admin_site.admin_view(self.hard_images_view),
                 name="eval_pipelines_combinedeval_hard_images"),
            path("hard-images/image/", self.admin_site.admin_view(self.hard_images_image),
                 name="eval_pipelines_combinedeval_hard_images_image"),
            path("hard-images/data/", self.admin_site.admin_view(self.hard_images_data),
                 name="eval_pipelines_combinedeval_hard_images_data"),
        ]
        return custom + super().get_urls()

    # ------------------------------------------------------------- worst images
    # Linked from the "Analyze / compare" page (see ``_attach_hard_images_links``),
    # not from a changelist action — one viewer shared by every eval kind/list,
    # addressed by ``?kind=&eval=`` rather than a list-specific pk space. Mirrors
    # ``TrainedModelAdmin``'s "hardest val images" viewer (``training.admin``),
    # but the worst 10% rather than a fixed top-50 — see
    # ``friendy_chachkalica.metrics.EVAL_HARD_IMAGES_FRACTION``.
    # ------------------------------------------------------- tag analytics
    # One report for every eval list, addressed by ``?kind=&eval=`` like the
    # worst-images viewer. The page renders the per-tag tables server-side and
    # then talks to ``tag_analytics_data`` for anything the operator builds by
    # hand — a cross-tab, an arbitrary intersection of tag values. Those are
    # numpy passes over a table already in memory, so a round trip is cheaper
    # (and far less code) than shipping the whole table to the browser and
    # re-implementing AP in JavaScript.
    def tag_analytics_view(self, request):
        eval_obj, kind = _resolve_eval_for_tags(request)
        source = _source_filter(request)
        hidden = _hidden_tags(request)
        iou = _match_iou(request.GET)
        loaded, problem = _load_tag_analysis(eval_obj, source, _scope_filter(request))
        query = _page_query(kind, eval_obj, source, hidden, iou, **_scope_kw(request))
        context = {
            **self.admin_site.each_context(request),
            "title": f"Tag analytics — {eval_obj}",
            "subject_name": str(eval_obj),
            "dataset": eval_obj.dataset.name,
            "fatal": problem,
            "query": urlencode(query),
            "source": source,
            "source_choices": _source_choices(eval_obj),
            # Switching source keeps the hidden tags; the tags form keeps the source.
            "unfiltered_query": urlencode(_page_query(kind, eval_obj, hidden=hidden, iou=iou)),
            "unhidden_query": urlencode(_page_query(kind, eval_obj, source, iou=iou,
                                                    **_scope_kw(request))),
            # The page minus its IoU, for the IoU slider to append its own.
            "iou_free_query": urlencode(_page_query(kind, eval_obj, source, hidden,
                                                    **_scope_kw(request))),
            "hidden_tags": hidden,
            "data_url": reverse("admin:eval_pipelines_combinedeval_tag_analytics_data"),
            "drivers_url": reverse("admin:eval_pipelines_combinedeval_tag_drivers")
                           + "?" + urlencode(query),
            "measure_url": reverse("admin:eval_pipelines_combinedeval_tag_measure"),
            "image_url": reverse("admin:eval_pipelines_combinedeval_tag_image"),
            "vlm_url": reverse("admin:eval_pipelines_combinedeval_tag_vlm",
                               kwargs={"action": "ACTION"}),
            "vlm_models": _vlm_models(),
            "vlm_models_url": reverse("admin:vlm_vlmmodel_changelist"),
            "reannotated": sorted(label_review.reannotated_images(_eval_labels_dir(eval_obj))),
            # Independent of this eval's own table: a set still running (or one
            # that failed) should not hide how its siblings did.
            "test_sets": test_sets.section(eval_obj, kind),
            # A video eval has no label folder to verify or rewrite.
            "is_video": kind == video_tag_analysis.KIND,
        }
        if loaded is not None:
            # The catalogue lists every built-in tag, hidden or not, so one can
            # be ticked back on; everything else sees only the visible ones.
            context["catalogue"] = _catalogue_status(loaded[1], hidden)
            table, index, sources = _visible(loaded, request)
            context["sources"] = sources
            # Narrowed to one source the eval's stored headline no longer
            # describes these frames, so there is nothing to reproduce.
            report = tag_analytics.report(table, index,
                                          None if _scoped(request) else eval_obj.metrics)
            context["report"] = report
            context["ap_label"] = report["ap_label"]
            # Measured tags are drawn as curves along their raw value; the rest
            # (named answers, pose, source class) as bars. The tables stay
            # behind both, folded, for the exact numbers.
            curve_tags = tag_curves.curve_tags(index)
            context["curve_tags"] = curve_tags
            context["curve_names"] = [entry["name"] for entry in curve_tags]
            context["bars"] = tag_curves.breakdown_bars(
                report["breakdowns"] + report["person_breakdowns"])
            context["tag_glossary"] = tag_analytics.tag_glossary(index)
        return TemplateResponse(request, "admin/eval_pipelines/tag_analytics.html", context)

    # ------------------------------------------------------- what drives errors
    # The same eval read as a regression problem (see ``tag_drivers``). Its own
    # page because it answers a different question -- "which measures matter,
    # once the others are accounted for" rather than "how good is this slice"
    # -- and because fitting the models costs a second or two that the main
    # report should not pay on every load. The page shell renders at once and
    # fetches the analysis, so switching population or class is one request.
    def tag_drivers_view(self, request):
        eval_obj, kind = _resolve_eval_for_tags(request)
        source = _source_filter(request)
        iou = _match_iou(request.GET)
        query = _page_query(kind, eval_obj, source, _hidden_tags(request), iou,
                            **_scope_kw(request))
        context = {
            **self.admin_site.each_context(request),
            "title": f"What drives errors — {eval_obj}",
            "match_iou": iou,
            "iou_free_query": urlencode(_page_query(kind, eval_obj, source,
                                                    _hidden_tags(request),
                                                    **_scope_kw(request))),
            "subject_name": str(eval_obj),
            "dataset": eval_obj.dataset.name,
            "source": source,
            "query": urlencode(query),
            "analytics_url": reverse("admin:eval_pipelines_combinedeval_tag_analytics")
                             + "?" + urlencode(query),
            "data_url": reverse("admin:eval_pipelines_combinedeval_tag_drivers_data"),
            # Section 4's slices open in the same gallery as a tag-analytics bin.
            "members_url": reverse("admin:eval_pipelines_combinedeval_tag_analytics_data"),
            "image_url": reverse("admin:eval_pipelines_combinedeval_tag_image"),
        }
        return TemplateResponse(request, "admin/eval_pipelines/tag_drivers.html", context)

    def tag_drivers_data(self, request):
        """The drivers report as JSON.

        ``?population=miss|false_alarm&class=<id>``; ``&mode=pair&a=&b=`` is
        only the two-measure heatmap, for a pair the reader picked -- the model
        behind it is cached on the table, so it is not refitted. ``&mode=bands``
        is the tree model's bootstrap bands, fetched once the page is drawn
        because they refit the model a few dozen times.
        """
        eval_obj, _kind = _resolve_eval_for_tags(request)
        loaded, problem = _load_tag_analysis(eval_obj, _source_filter(request), _scope_filter(request))
        if loaded is None:
            return JsonResponse({"error": problem}, status=400)
        table, index, _sources = _visible(loaded, request)
        population = request.GET.get("population") or "miss"
        raw_class = request.GET.get("class")
        try:
            class_id = None if raw_class in (None, "") else int(raw_class)
            if request.GET.get("mode") == "pair":
                return JsonResponse(tag_drivers.pair(
                    table, index, population, class_id,
                    request.GET.get("a", ""), request.GET.get("b", "")))
            if request.GET.get("mode") == "bands":
                return JsonResponse(tag_drivers.bands(table, index, population, class_id))
            return JsonResponse({**tag_drivers.report(table, index, population, class_id),
                                 "glossary": tag_analytics.tag_glossary(index)})
        except ValueError as exc:
            return JsonResponse({"error": str(exc)}, status=400)

    @method_decorator(require_POST)
    def tag_measure(self, request):
        """Queue an image-measurement pass for this eval's dataset, then come back.

        The person looking at a "not measured yet" row is exactly the person who
        wants it measured; making them find the Datasets list and remember which
        dataset this eval used is a detour with no purpose. The bulk path stays
        on the Dataset action.

        POST because it starts work — a URL someone pasted should not.
        """
        eval_obj, kind = _resolve_eval_for_tags(request)
        if video_tag_analysis.is_video(eval_obj):
            # One CPU pass decodes the scored frames and measures both the
            # frame quality and the neighbourhood of every tracked box.
            from videos import jobs as video_jobs
            from videos.services import video_measures

            if video_measures.in_flight(eval_obj.run, eval_obj.username):
                messages.info(request, "This video eval is already being measured.")
                return HttpResponseRedirect(_tag_analytics_url(eval_obj, kind))
            video_measures._progress(eval_obj.run, eval_obj.username,
                                     state="running", done=0, total=None)
            django_rq.get_queue("default").enqueue(
                video_jobs.measure_video_eval, eval_obj.run.pk, eval_obj.username,
                job_timeout=video_jobs.MEASURE_JOB_TIMEOUT)
            messages.info(request, "Measuring this video eval's frames and boxes — a CPU "
                                   "pass on the worker. Reload this page when it finishes.")
            return HttpResponseRedirect(_tag_analytics_url(eval_obj, kind))
        wanted = request.POST.get("measure_kind") or DatasetMeasureRun.IMAGE
        if wanted == DatasetMeasureRun.LOCAL:
            labels_dir = _eval_labels_dir(eval_obj)
            artifact = tag_analytics.match_table_artifact(getattr(eval_obj, "output_dir", ""))
            if labels_dir is None or artifact is None:
                messages.error(request, "This eval has no label set or no match table to "
                                        "take box positions from.")
                return HttpResponseRedirect(_tag_analytics_url(eval_obj, kind))
            run = DatasetMeasureRun.objects.create(
                dataset=eval_obj.dataset, kind=DatasetMeasureRun.LOCAL,
                label_source=eval_obj.label_source,
                annotator=getattr(eval_obj, "annotator", None),
                explicit_labels_path=getattr(eval_obj, "explicit_labels_path", "") or "",
                labels_dir_snapshot=str(labels_dir), match_table_path=str(artifact),
            )
            django_rq.get_queue("default").enqueue(
                jobs.measure_local_quality, run.pk, job_timeout=fleet_admin.MEASURE_JOB_TIMEOUT)
            messages.info(
                request,
                f"Measuring the neighbourhood of every box in {labels_dir} -- a CPU pass on "
                "the worker. Track it under Fleet > Image measures runs, then reload this page.")
            return HttpResponseRedirect(_tag_analytics_url(eval_obj, kind))
        if wanted == DatasetMeasureRun.BOX:
            run = DatasetMeasureRun.objects.create(
                dataset=eval_obj.dataset, kind=DatasetMeasureRun.BOX,
                label_source=eval_obj.label_source,
                annotator=getattr(eval_obj, "annotator", None),
                explicit_labels_path=getattr(eval_obj, "explicit_labels_path", "") or "",
            )
            try:
                config_gen.write_measures_request(run)
            except (ValueError, FileNotFoundError, RuntimeError) as exc:
                run.delete()
                messages.error(request, f"Cannot measure this label set: {exc}")
                return HttpResponseRedirect(_tag_analytics_url(eval_obj, kind))
            _queue().enqueue(jobs.build_box_measures, run.pk, job_timeout=jobs.JOB_TIMEOUT)
            messages.info(
                request,
                f"Measuring {run.labels_dir_snapshot} against "
                f"{run.person_source} person boxes — it takes the trainer's one job "
                "slot, so queued evals will wait. Track it under Fleet > Image "
                "measures runs, then reload this page.",
            )
            return HttpResponseRedirect(_tag_analytics_url(eval_obj, kind))

        run = DatasetMeasureRun.objects.create(dataset=eval_obj.dataset)
        django_rq.get_queue("default").enqueue(
            fleet_jobs.measure_dataset_images, run.id,
            job_timeout=fleet_admin.MEASURE_JOB_TIMEOUT)
        messages.info(
            request,
            f"Measuring {eval_obj.dataset.name}'s images — track it under "
            "Fleet > Image measures runs, then reload this page.",
        )
        return HttpResponseRedirect(_tag_analytics_url(eval_obj, kind))

    @method_decorator(require_POST)
    def tag_vlm(self, request, action):
        """Ask a VLM about the labels behind a bucket, or let it relabel one frame.

        ``verify`` takes the same selector the bucket's panel loaded its
        entries with (see :func:`_members`) and queues every distinct frame in
        it -- up to ``MAX_VERIFY_IMAGES``, worst entries first -- for a
        wrongness verdict; a frame already judged on the same labels by the
        same model is not asked again. ``reannotate`` and ``revert`` take one
        ``image``. All of them answer at once and leave the work to a worker;
        the page polls ``?mode=vlm_progress`` / ``?mode=vlm_review``.

        Everything is keyed to this eval's label set: another annotator's
        labels on the same frame are a different thing to judge.
        """
        eval_obj, _kind = _resolve_eval_for_tags(request)
        if video_tag_analysis.is_video(eval_obj):
            return JsonResponse({"error": "VLM label checks need a dataset's label files; "
                                          "a video eval's labels live in Label Studio."},
                                status=400)
        labels_dir = _eval_labels_dir(eval_obj)
        if labels_dir is None:
            return JsonResponse({"error": "This eval's labels cannot be located, so there "
                                          "is nothing to verify or rewrite."}, status=400)
        params = request.POST

        if action == "revert":
            review = VlmLabelReview.objects.filter(
                labels_dir=str(labels_dir), image=params.get("image", "")).first()
            if review is None:
                return JsonResponse({"error": "no review of that image"}, status=404)
            try:
                review = label_review.revert(review)
            except label_review.ReviewError as exc:
                return JsonResponse({"error": str(exc)}, status=400)
            return JsonResponse({"review": label_review.summary(review)})

        model = VlmModel.objects.filter(pk=params.get("model") or None).first()
        if model is None:
            return JsonResponse({"error": "Pick a VLM model (VLM → Models)."}, status=400)

        if action == "reannotate":
            if model.family not in label_review.GROUNDING_FAMILIES:
                return JsonResponse({"error": f"{model.name} cannot output boxes; "
                                              "re-annotation needs a Qwen2.5-VL or Gemma 4 model."},
                                    status=400)
            name = params.get("image", "")
            try:
                tag_images.image_path(eval_obj.dataset.name, name)
            except FileNotFoundError as exc:
                return JsonResponse({"error": str(exc)}, status=404)
            review, _created = VlmLabelReview.objects.get_or_create(
                labels_dir=str(labels_dir), image=name,
                defaults={"dataset": eval_obj.dataset})
            if review.reannotate_status in (VlmLabelReview.QUEUED, VlmLabelReview.RUNNING):
                return JsonResponse({"review": label_review.summary(review)})
            review.reannotate_status = VlmLabelReview.QUEUED
            review.reannotate_error = ""
            review.save(update_fields=["reannotate_status", "reannotate_error", "updated_at"])
            _queue().enqueue(vlm_jobs.reannotate_labels, review.pk, model.pk,
                             job_timeout=vlm_jobs.VLM_JOB_TIMEOUT)
            return JsonResponse({"review": label_review.summary(review)})

        if action != "verify":
            raise Http404("unknown VLM action")
        loaded, problem = _load_tag_analysis(eval_obj, _source_filter(request), _scope_filter(request))
        if loaded is None:
            return JsonResponse({"error": problem}, status=400)
        table, index, _sources = _visible(loaded, request)
        raw_threshold = params.get("threshold")
        threshold = None if raw_threshold in (None, "") else float(raw_threshold)
        try:
            images = _bucket_images(params, table, index, threshold)
        except (tag_analytics.UnknownClause, tag_curves.UnknownCurve, ValueError) as exc:
            return JsonResponse({"error": str(exc)}, status=400)
        capped = images[:label_review.MAX_VERIFY_IMAGES]
        existing = label_review.reviews_by_image(labels_dir, capped)
        # A verdict from before tags were asked about is redone when there are tags.
        has_tags = bool(label_review.tag_specs(eval_obj.dataset, labels_dir))
        queue_ids = []
        for name in capped:
            review = existing.get(name)
            if review is None:
                review = VlmLabelReview(dataset=eval_obj.dataset, labels_dir=str(labels_dir),
                                        image=name)
            elif review.verify_status in (VlmLabelReview.QUEUED, VlmLabelReview.RUNNING):
                continue
            elif (params.get("force") != "1" and review.verify_status == VlmLabelReview.OK
                  and review.vlm_model_id == model.pk
                  and (not has_tags or (review.tag_answers or {}).get("asked"))
                  and review.verified_labels_hash == self._current_labels_hash(
                      eval_obj, labels_dir, name)):
                continue
            review.verify_status = VlmLabelReview.QUEUED
            review.verify_error = ""
            review.save()
            queue_ids.append(review.pk)
        if queue_ids:
            _queue().enqueue(vlm_jobs.verify_labels, queue_ids, model.pk,
                             job_timeout=vlm_jobs.VLM_JOB_TIMEOUT)
        return JsonResponse({"images": len(images), "considered": len(capped),
                             "queued": len(queue_ids),
                             "capped": len(images) > len(capped)})

    @staticmethod
    def _current_labels_hash(eval_obj, labels_dir, name) -> str:
        try:
            image, images_dir = tag_images.image_path(eval_obj.dataset.name, name)
        except FileNotFoundError:
            return ""
        _directory, label_file = label_review.label_location(labels_dir, image, images_dir)
        return label_review.labels_hash(label_review.read_labels(label_file))

    def compare_two_view(self, request):
        """Two evals of one dataset head to head: ``?a=base:12&b=pipeline:7``.

        The overview and per-class deltas come from the ingested metrics; the
        paired box and image breakdown from the two match tables. Below them
        sit the compare page's own sections (confusion matrices, curves,
        per-tag), so nothing the N-way page offers is lost.
        """
        picked = []
        for param in ("a", "b"):
            kind, _, pk = (request.GET.get(param) or "").partition(":")
            eval_obj = _eval_by_kind(kind, pk) if pk.isdigit() else None
            if eval_obj is None:
                raise Http404(f"unknown eval {request.GET.get(param)!r}")
            picked.append((eval_obj, CombinedEval.PIPELINE if kind == CombinedEval.PIPELINE
                           else CombinedEval.BASE))
        (a, kind_a), (b, kind_b) = picked
        base_context = {
            **self.admin_site.each_context(request),
            "title": "Head to head",
            "eval_a": a, "eval_b": b,
        }
        problems, warnings = eval_head_to_head.comparability(a, b)
        if problems:
            return TemplateResponse(request, "admin/eval_pipelines/head_to_head_refused.html",
                                    {**base_context, "problems": problems})

        try:
            limit = max(1, min(200, int(request.GET.get("limit") or
                                        eval_head_to_head.DEFAULT_IMAGE_LIMIT)))
        except ValueError:
            limit = eval_head_to_head.DEFAULT_IMAGE_LIMIT
        compared = eval_analytics.compare([a, b], keep_order=True)
        _attach_eval_links(compared["columns"])
        col_a, col_b = compared["columns"]
        paired, paired_error = eval_head_to_head.load_paired(a, b, limit=limit)
        image_base = reverse("admin:eval_pipelines_combinedeval_tag_image")

        def image_url(eval_obj, kind):
            return image_base + "?" + urlencode({"kind": kind, "eval": eval_obj.pk, "full": 1})

        h2h = {
            "a": col_a, "b": col_b,
            "overview": eval_head_to_head.overview(col_a, col_b),
            "class_deltas": eval_head_to_head.class_deltas(col_a, col_b),
            "paired": paired, "paired_error": paired_error,
            "warnings": warnings,
            "swap_url": _head_to_head_url(b, kind_b, a, kind_a),
            "more_url": request.path + "?" + urlencode(
                {"a": _eval_token(kind_a, a), "b": _eval_token(kind_b, b), "limit": limit * 2}),
            "image_url_a": image_url(a, kind_a),
            "image_url_b": image_url(b, kind_b),
        }
        context = {
            **base_context,
            "title": f"Head to head — {col_a['model']} vs {col_b['model']} on {col_a['dataset']}",
            "eval_tokens": f"{_eval_token(kind_a, a)},{_eval_token(kind_b, b)}",
            "tag_compare_url": reverse("admin:eval_pipelines_combinedeval_tag_compare"),
            "h2h": h2h,
            **compared,
        }
        return TemplateResponse(request, "admin/training/eval_analytics.html", context)

    def tag_compare_data(self, request):
        """One tag's slices scored across several evals, as JSON.

        ``?evals=base:12,pipeline:7`` — the ``kind``/``orig_id`` pair the compare
        page's columns already carry. ``?mode=tags`` lists what can be compared;
        otherwise ``&tag=&metric=`` fills the grid.

        Lazy on purpose. Each column parses its own match table (tens of MB on a
        large eval), so doing this on page load would make the compare page pay
        for a section most visits never open.
        """
        columns, notes = [], []
        for token in (request.GET.get("evals") or "").split(","):
            kind, _, pk = token.strip().partition(":")
            if not pk:
                continue
            if len(columns) >= MAX_COMPARE_COLUMNS:
                notes.append(f"Only the first {MAX_COMPARE_COLUMNS} evals were compared.")
                break
            eval_obj = _eval_by_kind(kind, pk)
            if eval_obj is None:
                continue
            loaded, problem = _load_tag_analysis(eval_obj)
            if loaded is None:
                notes.append(f"#{pk}: {problem}")
                continue
            table, index, _sources = loaded
            columns.append({
                "label": eval_obj.model_label(), "dataset": eval_obj.dataset.name,
                "table": table, "index": index,
            })

        if not columns:
            return JsonResponse(
                {"error": "; ".join(notes) or "No comparable evals were named."}, status=400)

        if request.GET.get("mode") == "confidence":
            payload = tag_curves.compare_confidence(columns)
            payload["notes"] = notes
            return JsonResponse(payload)
        if request.GET.get("mode") == "measure_curve":
            try:
                payload = tag_curves.compare_measure(
                    columns, request.GET.get("tag", ""), request.GET.get("metric", ""))
            except tag_curves.UnknownCurve as exc:
                return JsonResponse({"error": str(exc)}, status=400)
            payload["notes"] = notes
            return JsonResponse(payload)

        if request.GET.get("mode") == "tags":
            curve_tags = {}
            for column in columns:
                for entry in tag_curves.curve_tags(column["index"]):
                    curve_tags.setdefault(entry["name"], entry)
            return JsonResponse({
                # Measured tags drawable on their raw axis, for the curve picker.
                "curve_tags": list(curve_tags.values()),
                "tags": tag_analytics.comparable_tags(columns),
                "columns": [column["label"] for column in columns],
                # The metric list follows the chosen tag's scope, and the page
                # needs both lists before the first grid is built.
                "frame_metrics": tag_analytics.FRAME_METRICS,
                "box_metrics": tag_analytics.BOX_METRICS,
                "person_metrics": tag_analytics.PERSON_METRICS,
                "notes": notes,
            })

        try:
            payload = tag_analytics.compare_tag(
                columns, request.GET.get("tag", ""), request.GET.get("metric", ""))
        except tag_analytics.UnknownClause as exc:
            return JsonResponse({"error": str(exc)}, status=400)
        payload["notes"] = notes
        return JsonResponse(payload)

    def tag_analytics_data(self, request):
        """Score one operator-built slice, or one cross-tab, as JSON.

        ``?mode=slice&clauses=[["weather","rain"],["shift","night"]]`` intersects
        the clauses; ``?mode=cross&tag_a=&tag_b=&metric=`` fills a grid with one
        metric over every combination of two tags' values;
        ``?mode=scorecard`` scores every value of every usable tag at once.

        The curve modes draw instead of bucket (see ``tag_curves``):
        ``?mode=curve&tag=`` is one measured tag's metrics along its raw value,
        ``?mode=box_shape`` every labelled box at its width and height,
        ``?mode=confidence`` the whole eval swept over confidence,
        ``?mode=value_curves&tag=`` each value of one tag swept the same way, and
        ``?mode=partials`` why each missed box and false positive went wrong.

        ``?mode=members`` lists what sits behind one point, bar or table cell
        (see :func:`_members`), and ``?mode=member_tags&kind=&ref=`` every tag
        value one of those entries carries.

        All three accept ``&threshold=`` to score at a confidence other than the
        eval's own. Nothing is re-run for it: the match table holds every
        prediction down to its score floor, so a different cut is a filter over
        rows already on disk (see ``tag_analytics.resolve_score_cut``).
        """
        eval_obj, _kind = _resolve_eval_for_tags(request)
        loaded, problem = _load_tag_analysis(eval_obj, _source_filter(request), _scope_filter(request))
        if loaded is None:
            return JsonResponse({"error": problem}, status=400)
        table, index, _sources = _visible(loaded, request)

        try:
            # Absent means "the eval's own operating point"; a blank or
            # unparseable one is a client bug worth reporting, not worth
            # silently scoring at a threshold nobody asked for.
            raw_threshold = request.GET.get("threshold")
            threshold = None if raw_threshold in (None, "") else float(raw_threshold)

            mode = request.GET.get("mode")
            if mode == "scorecard":
                return JsonResponse(tag_analytics.scorecard(table, index, threshold))
            if mode == "curve":
                return JsonResponse(tag_curves.measure_curve(
                    table, index, request.GET.get("tag", ""), threshold))
            if mode == "box_shape":
                return JsonResponse(tag_curves.box_shape(table, index, threshold))
            if mode == "confidence":
                return JsonResponse(tag_curves.confidence_curves(table))
            if mode == "partials":
                return JsonResponse(tag_curves.partial_detections(table, index, threshold))
            if mode == "value_curves":
                return JsonResponse(tag_curves.tag_value_curves(
                    table, index, request.GET.get("tag", "")))
            if mode == "members":
                return JsonResponse(_reviewed_members(request.GET, table, index, threshold,
                                                      _eval_labels_dir(eval_obj)))
            if mode == "vlm_progress":
                return JsonResponse(_vlm_progress(request.GET, table, index, threshold,
                                                  _eval_labels_dir(eval_obj)))
            if mode == "vlm_review":
                review = label_review.reviews_by_image(
                    _eval_labels_dir(eval_obj), [request.GET.get("image", "")])
                return JsonResponse({"review": label_review.summary(
                    review.get(request.GET.get("image", "")))})
            if mode == "vlm_flags":
                flagged = label_review.reannotated_images(_eval_labels_dir(eval_obj))
                return JsonResponse({"images": sorted(flagged), "buckets": _reannotated_buckets(
                    table, index, set(flagged))})
            if mode == "member_tags":
                return JsonResponse({"tags": tag_curves.member_tags(
                    table, index, request.GET.get("kind", ""), int(request.GET.get("ref", "-1")))})
            if mode == "cross":
                return JsonResponse(tag_analytics.cross_tab(
                    table, index,
                    request.GET.get("tag_a", ""), request.GET.get("tag_b", ""),
                    request.GET.get("metric", ""), threshold,
                ))
            return JsonResponse(tag_analytics.slice_metrics(
                table, index, _parse_clauses(request.GET.get("clauses")), threshold))
        except (tag_analytics.UnknownClause, tag_curves.UnknownCurve) as exc:
            return JsonResponse({"error": str(exc)}, status=400)
        except (ValueError, TypeError, IndexError) as exc:
            return JsonResponse({"error": f"bad filter: {exc}"}, status=400)

    def tag_analytics_image(self, request):
        """One frame behind a tag-analytics bin, as a tile or annotated in full.

        ``?image=<match-table name>`` plus, for a tile, ``gt_row=`` (a labelled
        box, by its label-file row) or ``box=x0,y0,x1,y1`` (a person, normalized)
        to crop to, outlined by ``state=found|missed``; neither gives a plain
        thumbnail. ``full=1`` draws every labelled box (green found, red missed)
        and the model's own boxes at the eval's confidence (blue, orange where
        they matched nothing), ringing the focus if one was named.

        The tile needs only the label file, so a page of sixty costs no match
        table parse; the full view parses it (cached) for the found/missed state.
        """
        eval_obj, _kind = _resolve_eval_for_tags(request)
        name = request.GET.get("image", "")
        if video_tag_analysis.is_video(eval_obj):
            try:
                body = video_tag_analysis.image_response(eval_obj, request.GET)
            except (FileNotFoundError, ValueError) as exc:
                raise Http404(str(exc))
            response = HttpResponse(body, content_type="image/jpeg")
            response["Cache-Control"] = "private, max-age=3600"
            return response
        try:
            image, images_dir = tag_images.image_path(eval_obj.dataset.name, name)
        except FileNotFoundError as exc:
            raise Http404(str(exc))
        if source_root().resolve() not in image.resolve().parents:
            raise Http404("image outside the source root")
        labels_dir = _eval_labels_dir(eval_obj)
        review = label_review.reviews_by_image(labels_dir, [name]).get(name)

        focus = None
        try:
            if request.GET.get("box"):
                focus = [float(v) for v in request.GET["box"].split(",")]
                if len(focus) != 4:
                    raise ValueError("box needs four numbers")
            elif request.GET.get("gt_row") not in (None, ""):
                boxes = _scored_label_boxes(labels_dir, image, images_dir, review)
                row = int(request.GET["gt_row"])
                if not 0 <= row < len(boxes):
                    raise Http404("no such labelled box")
                focus = boxes[row]

            if request.GET.get("full"):
                drawn = self._frame_boxes(eval_obj, name, image, images_dir, labels_dir, review,
                                          iou=_match_iou(request.GET))
                if review is not None and review.reannotated_at is not None:
                    # The VLM's labels, now in the file, over what was scored.
                    drawn += [(box, tag_images.VLM_LABEL, False)
                              for box in label_review.boxes_from_text(review.new_labels)]
                body = tag_images.annotated(image, drawn, focus)
            elif focus is not None:
                body = tag_images.crop(image, focus, _CROP_COLORS.get(
                    request.GET.get("state", ""), tag_images.PREDICTED))
            else:
                return fleet_admin._thumbnail_response(image, tag_images.CROP_WIDTH)
        except ValueError as exc:
            raise Http404(str(exc))
        response = HttpResponse(body, content_type="image/jpeg")
        response["Cache-Control"] = "private, max-age=3600"
        return response

    @staticmethod
    def _frame_boxes(eval_obj, name, image, images_dir, labels_dir, review=None,
                     iou=None) -> list[tuple]:
        """``(xyxy, colour, thin)`` for every box worth drawing on one full frame."""
        labelled = _scored_label_boxes(labels_dir, image, images_dir, review)
        artifact = tag_analytics.match_table_artifact(getattr(eval_obj, "output_dir", ""))
        table = None
        if artifact is not None:
            try:
                table = tag_analytics.at_iou(tag_analytics.load_table(artifact), iou)
            except (OSError, ValueError):
                table = None
        if table is None or name not in table.images:
            return [(box, tag_images.PREDICTED, False) for box in labelled]

        frame = table.images.index(name)
        cut = tag_analytics.resolve_score_cut(table, None)
        score, _iou = tag_analytics.gt_claims(table, table.primary_iou)
        drawn = []
        for position in np.nonzero(table.gt_image == frame)[0]:
            row = int(table.gt_row[position])
            if row < len(labelled):
                found = score[position] >= cut
                drawn.append((labelled[row], tag_images.FOUND if found else tag_images.MISSED, False))
        if table.has_prediction_geometry:
            verdicts = tag_curves._op_verdicts(table)
            rows = table.op_geom_row
            keep = (table.op_image[rows] == frame) & (table.op_score[rows] >= cut)
            for row, box in zip(rows[keep], table.op_geom_box[keep]):
                drawn.append((box.tolist(), tag_images.PREDICTED if verdicts[row]
                              else tag_images.FALSE_POSITIVE, True))
        return drawn

    def hard_images_view(self, request):
        """Render the viewer shell; the browser pulls images + precomputed boxes per index."""
        eval_obj = _resolve_eval_for_hard_images(request)
        payload = _load_hard_images_for(eval_obj)
        if payload is None:
            raise Http404("no worst-images artifact for this eval")
        images = payload.get("images", [])
        context = {
            **self.admin_site.each_context(request),
            "title": f"Worst images — {eval_obj}",
            "subject_name": str(eval_obj),
            "image_count": len(images),
            "metric": payload.get("metric", ""),
            "metric_description": payload.get("metric_description", ""),
            "iou_threshold": payload.get("iou_threshold"),
            "score_threshold": payload.get("score_threshold"),
            "operating_nms_threshold": payload.get("operating_nms_threshold"),
            "max_display_predictions": payload.get("max_display_predictions"),
            "query": urlencode({
                "kind": request.GET.get("kind", CombinedEval.BASE), "eval": eval_obj.pk,
            }),
            "run_choices": [],
            "run_choices_json": "[]",
            "back_label": "Back to eval",
        }
        return TemplateResponse(request, "admin/training/hard_images_viewer.html", context)

    def hard_images_image(self, request):
        """Stream the raw bytes of the worst image at ``?index=`` (guarded to source_root)."""
        eval_obj = _resolve_eval_for_hard_images(request)
        payload = _load_hard_images_for(eval_obj)
        images = payload.get("images", []) if payload else []
        raw_path = _hard_image_path_from_request(request, images)
        image_path = Path(raw_path).resolve()
        root = source_root().resolve()
        if root not in image_path.parents or not image_path.is_file():
            raise Http404("image not found under source root")
        return FileResponse(open(image_path, "rb"))

    def hard_images_data(self, request):
        """Return the precomputed predictions + ground truth + difficulty for ``?index=``."""
        eval_obj = _resolve_eval_for_hard_images(request)
        payload = _load_hard_images_for(eval_obj)
        images = payload.get("images", []) if payload else []
        if not images:
            return JsonResponse({"error": "no worst images for this eval"}, status=400)
        index = _preview_index(request, len(images))
        entry = images[index]
        return JsonResponse({
            "predictions": entry.get("predictions", []),
            "ground_truth": entry.get("ground_truth", []),
            "image": entry.get("image_name", ""),
            "image_token": _hard_image_token(entry.get("image_path", "")),
            "difficulty": entry.get("difficulty"),
            "precision": entry.get("precision"),
            "recall": entry.get("recall"),
            "f1": entry.get("f1"),
            "missed": entry.get("missed"),
            "false_positives": entry.get("false_positives"),
            "wrong_class": entry.get("wrong_class"),
            "loc_error": entry.get("loc_error"),
            "localization_penalty": entry.get("localization_penalty"),
            "total_errors": entry.get("total_errors"),
            "num_predictions": entry.get("num_predictions"),
            "num_ground_truth": entry.get("num_ground_truth"),
            "index": index,
            "count": len(images),
        })

    @admin.action(description="Analyze / compare metrics of selected eval(s)…")
    def analyze_selected(self, request, queryset):
        return _analyze(self, request, queryset, "Eval metrics comparison")

    @admin.action(description="Launch / relaunch (any free GPU)")
    def launch_selected(self, request, queryset):
        targets = []
        for row in queryset:
            eval_obj, kind = self._eval_target(row)
            targets.append((eval_obj, "Eval" if kind == "base" else "Pipeline eval"))
        _pool_launch(self, request, targets)

    @admin.action(description="Reconcile status from trainer / disk")
    def reconcile_selected(self, request, queryset):
        from training.services import reconcile

        for row in queryset:
            eval_obj, kind = self._eval_target(row)
            outcome = (reconcile.reconcile_eval(eval_obj) if kind == "base"
                       else reconcile.reconcile_pipeline(eval_obj))
            self.message_user(request, f"{kind} eval #{eval_obj.pk}: {outcome}")

    @admin.action(description="Delete selected eval(s) and their generated files…")
    def delete_selected_evals(self, request, queryset):
        """Delete the real base/pipeline eval(s) behind selected combined rows.

        This view is otherwise read-only (see :meth:`has_delete_permission`), so
        it's the one place that needs its own delete action. Deleting the real
        row fires the post_delete cleanup signal (``training.signals`` for base
        evals, ``eval_pipelines.signals`` for pipeline evals), which removes the
        run's output dir and generated request YAML from disk.
        """
        targets = [self._eval_target(obj) for obj in queryset]

        if request.POST.get("apply"):
            for eval_obj, kind in targets:
                label = f"{kind} eval #{eval_obj.pk}"
                eval_obj.delete()
                self.message_user(request, f"Deleted {label} and its generated files.")
            return None

        context = {
            **self.admin_site.each_context(request),
            "title": "Delete selected eval(s)",
            "targets": [{"label": str(o), "dataset": o.dataset.name} for o, _ in targets],
            "action": "delete_selected_evals",
            "selected": [str(o.pk) for o in queryset],
            "action_checkbox_name": ACTION_CHECKBOX_NAME,
        }
        return TemplateResponse(request, "admin/eval_pipelines/delete_evals.html", context)


# One admin list per pipeline type, all sharing the behaviour above. Each proxy's
# manager scopes the queryset to its pipeline, so these lists partition the runs.
admin.site.register(BatchDetectEval, PipelineEvalRunAdmin)
admin.site.register(PeopleDetectFirstEval, PipelineEvalRunAdmin)
admin.site.register(BatchPeopleEval, PipelineEvalRunAdmin)
admin.site.register(PeopleGateBatchEval, PipelineEvalRunAdmin)
admin.site.register(PeopleGateFullEval, PipelineEvalRunAdmin)
admin.site.register(ChainEval, PipelineEvalRunAdmin)
