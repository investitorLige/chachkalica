"""Admin = the fleet operator console.

Long operations (provision / setup / sync / remove) are enqueued as rq jobs —
each action enqueues one job per selected row, flips the row to ``queued``, and
returns immediately. The row's status column then reflects
``queued -> running -> ok/error`` as the worker picks it up (refresh to see it).
"""

import json
from collections import Counter
from pathlib import Path

import cv2
import django_rq
from django import forms
from django.contrib import admin, messages
from django.contrib.admin.helpers import ACTION_CHECKBOX_NAME
from django.core.exceptions import PermissionDenied, ValidationError as DjangoValidationError
from django.http import FileResponse, Http404, HttpResponse, JsonResponse
from django.shortcuts import redirect
from django.template.response import TemplateResponse
from django.urls import path, reverse
from django.utils import timezone
from django.utils.html import format_html
from django.utils.http import url_has_allowed_host_and_scheme, urlencode

from admin_sections.scoping import scope_queryset
from datamachine.queues import home_queue
from fleet import jobs
from fleet.models import (
    AnnotationTag, Annotator, Dataset, DatasetInferenceResult, DatasetInferenceRun,
    DatasetMeasureRun, FleetSettings, GroundingSamRun, ImageSource, Project, TagSet,
)
from fleet.services import analytics as analytics_svc
from fleet.services import annotation_tags as annotation_tags_svc
from fleet.services import data_quality_solve
from fleet.services import dataset_inference
from fleet.services import datasets as datasets_svc
from fleet.services import image_sources
from fleet.services import label_backups as label_backups_svc
from fleet.services import lsapi
from fleet.services import merge as merge_svc
from fleet.services import overlap as overlap_svc
from fleet.services import split as split_svc
from fleet.services.paths import source_root, target_root
from training.services import inference_form, tag_availability
from vlm.services import alerting as vlm_alerting
from videos.services import inference

_STATUS_COLORS = {
    "ok": "#22c55e",
    "running": "#f59e0b",
    "queued": "#9ca3af",
    "paused": "#3b82f6",
    "cropping": "#f59e0b",
    "awaiting_review": "#a855f7",
    "warning": "#f97316",
    "error": "#ef4444",
}


#: Cap on resolve cards per page. The cards carry the operator's decision back
#: in one form field, so an unbounded report would eventually outgrow
#: DATA_UPLOAD_MAX_MEMORY_SIZE — and a five-figure card count is not a page
#: anyone can work through anyway. Past this, prune what's shown and re-run.
_OVERLAP_MAX_CARDS = 1500

#: Width the resolve grid asks for its thumbnails at. Wide enough to tell two
#: similar frames apart at a glance, small enough that a few hundred cards
#: aren't a multi-gigabyte page load.
_OVERLAP_THUMB_WIDTH = 220

#: Width the duplicates page asks for its thumbnails at — a pair side by side
#: should be comparable at a glance without the page pulling full frames.
_DUP_THUMB_WIDTH = 180

#: How many images a dataset inference run measures by default. Enough for a
#: stable median (and a p90 that means something) without tying up the GPU for
#: an afternoon on a 79k-image dataset; 0 in the form means all of them.
_DEFAULT_IMAGE_LIMIT = 200

#: Untimed calls before the timed loop. Three is enough to get past a model load
#: and a TensorRT plan deserialization, both of which are one-off and neither of
#: which is a frame time.
_DEFAULT_WARMUP = 3

#: Width the dataset inference report asks for its thumbnails at, and how many
#: rows one page of it renders. A run may hold thousands of images; the report is
#: for reading the timing distribution and spot-checking detections, not for
#: flipping through the whole dataset.
_RUN_THUMB_WIDTH = 260
_RUN_ROW_LIMIT = 300


#: A measuring pass is a decode plus a histogram per image — roughly the cost of
#: the duplicate-image scan, which the 79k-image `person_all` takes ~35 min for.
#: Two hours leaves room for a slower disk without letting a wedged job sit
#: forever.
MEASURE_JOB_TIMEOUT = 7200


def _queue():
    return django_rq.get_queue("default")


def _posted_similarity(request, dataset_pk) -> float:
    """The duplicates page's prune threshold for one dataset, kept in range.

    Missing or garbled falls back to the default rather than failing the
    batch; anything outside the slider's range is clamped to it, so a
    hand-edited post can't prune below the floor the page shows pairs for.
    """
    try:
        value = float(request.POST.get(f"similarity_{dataset_pk}", ""))
    except ValueError:
        return overlap_svc.DEFAULT_SIMILARITY
    if value != value:  # NaN
        return overlap_svc.DEFAULT_SIMILARITY
    return min(100.0, max(float(overlap_svc.MIN_SIMILARITY), value))


def _thumbnail_response(path: Path, width: int) -> HttpResponse:
    """Re-encode one image down to ``width`` px as JPEG (never upscales)."""
    image = cv2.imread(str(path))
    if image is None:
        raise Http404("unreadable image")
    height, original_width = image.shape[:2]
    if original_width > width:
        image = cv2.resize(image, (width, max(1, round(height * width / original_width))),
                           interpolation=cv2.INTER_AREA)
    ok, buffer = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    if not ok:
        raise Http404("could not encode thumbnail")
    return HttpResponse(buffer.tobytes(), content_type="image/jpeg")


_DUP_STATUS_COLORS = {
    Dataset.DUP_REVIEWING: "#e6c07a",
    Dataset.DUP_CLEAN: "#34d399",
    Dataset.DUP_FOUND: "#f87171",
    Dataset.DUP_SHARED: "#f97316",
    Dataset.DUP_ERROR: "#f87171",
    Dataset.DUP_UNSUPPORTED: "#9ca3af",
    Dataset.DUP_KEPT: "#60a5fa",
}


def _status_badge(value: str):
    if not value:
        return "—"
    color = _STATUS_COLORS.get(value, "#9ca3af")
    return format_html(
        '<b style="color:{};">●</b> {}', color, value
    )


def _stage_rows(timings: dict) -> list[dict]:
    """The per-stage table for a run's report, biggest share first.

    Read as *shares* of the frame, not as absolutes: attributing stages needs a
    sync at every boundary, which inflates the total it measures — the same
    caveat the bundle benchmark's stage pass carries, and the reason the report
    prints the share beside the millisecond mean rather than only the latter.
    """
    shares = (timings or {}).get("stage_share") or {}
    means = (timings or {}).get("stage_ms_mean") or {}
    rows = [
        {
            # "preprocess_ms" -> "preprocess": the trainer names its stages with
            # the unit attached (they arrive as timing keys), which reads as
            # noise once the column header says milliseconds.
            "name": stage[:-3] if stage.endswith("_ms") else stage,
            "share": share,
            "percent": round(100 * share, 1),
            "mean_ms": means.get(stage),
        }
        for stage, share in shares.items()
    ]
    return sorted(rows, key=lambda r: r["share"], reverse=True)


def _run_geometry_rows(run) -> list[tuple[str, object]]:
    """``(label, value)`` for the pipeline knobs this run actually used.

    Only the knobs the run's pipeline uses are listed — a raw run has no tile
    size and printing a blank one invites the reader to wonder what it was. Blank
    means "chachak's default", which is what the value column says.
    """
    from training import pipelines

    uses_detector = pipelines.needs_detector(run.pipeline, run.chain) or \
        run.pipeline == pipelines.CHAIN
    uses_tiling = run.pipeline in pipelines.TILING_PIPELINES

    rows: list[tuple[str, object]] = [("pipeline", run.pipeline)]
    if run.pipeline == pipelines.CHAIN:
        rows.append(("chain", ", ".join(run.chain or [])))
    if uses_detector:
        rows += [
            ("detector checkpoint", run.detector_checkpoint),
            ("person-box expand ratio", run.detector_expand_ratio),
            ("person-crop minimum size (px)", run.detector_min_box_size),
        ]
    if uses_tiling:
        rows += [
            ("tile size (px)", run.tile_size_px),
            ("tile width %", run.tile_width_pct),
            ("tile height %", run.tile_height_pct),
            ("tile overlap", run.overlap),
        ]
    if run.pipeline != run.RAW:
        rows.append(("merge NMS IoU", run.merge_nms_iou))
    rows += [
        ("score threshold", run.score_threshold),
        ("images", f"{run.image_limit or 'all'}"),
        ("warmup calls", run.warmup),
    ]
    return [(label, "chachak default" if value is None or value == "" else value)
            for label, value in rows]


#: What an eval keeps for mAP by default — low, so the precision-recall curve is
#: swept rather than truncated (the same default the Models tab's Evaluate form
#: carries, and EvalRun.map_score_threshold's own).
_DEFAULT_MAP_SCORE_THRESHOLD = 0.001


def _dataset_run_form_values(defaults: dict, posted) -> dict:
    """The values to render the dataset-run form with: the shared pipeline half
    (prefilled from the model's own metadata) plus this form's own two knobs.

    ``image_limit``/``warmup`` are properties of the *measurement*, not of the
    model, so they never come from a model's pipeline metadata — same split as
    the video form's ``frame_stride``.
    """
    return inference_form.form_values(defaults, posted, extra={
        "image_limit": _DEFAULT_IMAGE_LIMIT,
        "warmup": _DEFAULT_WARMUP,
    })


def _dataset_eval_form_values(defaults: dict, posted) -> dict:
    """The values to render the dataset-eval form with.

    The shared pipeline half prefilled from the model's own metadata, plus the
    two knobs that belong to the *scoring* rather than to the model: the mAP
    confidence floor and the labels to score against. ``score_threshold`` is not
    among them — it is the shared half's own field, and an eval's operating point
    and a serving run's confidence threshold are the same number.
    """
    return inference_form.form_values(defaults, posted, extra={
        "map_score_threshold": _DEFAULT_MAP_SCORE_THRESHOLD,
        "label_source": "",
        "annotator": "",
        "explicit_labels_path": "",
    })


@admin.register(FleetSettings)
class FleetSettingsAdmin(admin.ModelAdmin):
    list_display = ["__str__", "base_port", "image_name", "webhook_url"]

    def has_add_permission(self, request):
        # Singleton: only ever one row.
        return not FleetSettings.objects.exists()

    def has_delete_permission(self, request, obj=None):
        return False


@admin.register(Annotator)
class AnnotatorAdmin(admin.ModelAdmin):
    list_display = ["username", "kind", "status", "port", "container_name", "ls_url", "last_action",
                    "status_badge"]
    list_filter = ["kind", "status", "last_status"]
    search_fields = ["username", "email", "container_name"]
    readonly_fields = ["ls_url", "last_action", "last_status", "last_error", "last_run_at", "created_at", "updated_at"]
    actions = ["provision_selected", "remove_selected", "purge_selected"]
    # email/password are editable; leave any of port/container/volume/password
    # blank and save() fills them in. `token` is intentionally not on the form —
    # it is generated and rotated automatically during provisioning.
    fieldsets = [
        (None, {"fields": ["username", "kind", "email", "password", "status"]}),
        (
            "Container (leave blank to auto-fill)",
            {"fields": ["port", "container_name", "volume_name", "ls_url"]},
        ),
        (
            "Last job",
            {
                "classes": ["collapse"],
                "fields": ["last_action", "last_status", "last_error", "last_run_at", "created_at", "updated_at"],
            },
        ),
    ]

    @admin.display(description="last status", ordering="last_status")
    def status_badge(self, obj):
        return _status_badge(obj.last_status)

    def _enqueue_each(self, request, queryset, func, action_label, **kwargs):
        # A VLM review label set has no container to provision or remove.
        reviews = queryset.filter(kind=Annotator.REVIEW)
        if reviews.exists():
            self.message_user(
                request, f"Skipped {reviews.count()} VLM review label set(s): they have no "
                "Label Studio container.", level=messages.WARNING)
        queryset = queryset.filter(kind=Annotator.LABEL_STUDIO)
        queue = home_queue()  # the front whose machine has the containers
        for annotator in queryset:
            queue.enqueue(func, annotator.id, **kwargs)
            annotator.last_action = action_label
            annotator.last_status = "queued"
            annotator.last_error = ""
            annotator.last_run_at = timezone.now()
            annotator.save(update_fields=["last_action", "last_status", "last_error", "last_run_at"])
        self.message_user(request, f"{queryset.count()} {action_label} job(s) queued — refresh to see progress.")

    @admin.action(description="Provision / restore selected annotators")
    def provision_selected(self, request, queryset):
        self._enqueue_each(request, queryset, jobs.provision_annotator, "provision")

    @admin.action(description="Remove containers (keep volume + row)")
    def remove_selected(self, request, queryset):
        self._enqueue_each(request, queryset, jobs.remove_annotator, "remove", purge=False)

    @admin.action(description="Purge (delete container, volume, AND row)")
    def purge_selected(self, request, queryset):
        # No container or volume behind a review label set: just drop the row
        # (its target/ folder stays, like any annotator's output after a purge).
        reviews = list(queryset.filter(kind=Annotator.REVIEW))
        for annotator in reviews:
            annotator.delete()
        queryset = queryset.filter(kind=Annotator.LABEL_STUDIO)
        queue = home_queue()  # the front whose machine has the containers
        for annotator in queryset:
            queue.enqueue(jobs.remove_annotator, annotator.id, purge=True)
        self.message_user(request, f"{queryset.count()} purge job(s) queued — rows are removed once complete.")


class DatasetAdminForm(forms.ModelForm):
    """Turn ``name`` into a dropdown of folders found under the source root.

    Listing the on-disk source directories (rather than free text) keeps the
    name in lockstep with what's actually present to set up. When adding, only
    folders not yet registered *on this same admin front* are offered — main
    admin sees (and so excludes) every dataset everywhere, but a section only
    excludes names already used by a row that's actually visible there, so the
    same on-disk dataset can get its own independent row per project admin
    without two rows of it ever colliding on one front. ``request`` is set by
    ``DatasetAdmin.get_form`` below; its absence (e.g. a form built directly,
    outside the admin) falls back to the original global check. When editing,
    the current name stays selectable even if its folder has since gone missing.
    """

    # Declared by hand: a ModelForm leaves out a many-to-many with its own
    # through model (DatasetTagSet), so "__all__" alone would drop it.
    tag_sets = forms.ModelMultipleChoiceField(
        queryset=TagSet.objects.none(), required=False,
        widget=forms.CheckboxSelectMultiple,
        help_text=Dataset._meta.get_field("tag_sets").help_text,
    )

    class Meta:
        model = Dataset
        fields = "__all__"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.instance and self.instance.pk:
            self.initial.setdefault("tag_sets", [t.pk for t in self.instance.tag_sets.all()])
        name_field = self._meta.model._meta.get_field("name")
        current = self.instance.name if self.instance and self.instance.pk else None

        taken_qs = scope_queryset(Dataset.objects.all(), Dataset, getattr(self, "request", None))
        taken = set(taken_qs.values_list("name", flat=True))
        taken.discard(current)
        choices = [(d, d) for d in self._source_dirs() if d not in taken]
        if current and current not in {value for value, _ in choices}:
            choices.insert(0, (current, f"{current} (missing on disk)"))

        self.fields["name"] = forms.ChoiceField(
            choices=[("", "— select a source folder —")] + choices,
            label=name_field.verbose_name.capitalize(),
            help_text=name_field.help_text,
        )

        # Only the tag sets this front shows — plus the current ones, so editing
        # a dataset never silently drops a set that lives elsewhere.
        if "tag_sets" in self.fields:
            tag_sets = scope_queryset(TagSet.objects.all(), TagSet, getattr(self, "request", None))
            if self.instance and self.instance.pk:
                tag_sets = tag_sets | TagSet.objects.filter(datasets=self.instance)
            self.fields["tag_sets"].queryset = tag_sets.distinct()

    def clean(self):
        cleaned = super().clean()
        name, tag_sets = cleaned.get("name"), cleaned.get("tag_sets")
        if name and tag_sets:
            problems = datasets_svc.tag_problems(Dataset(name=name), tag_sets)
            if problems:
                self.add_error("tag_sets", problems)
        return cleaned

    def _save_m2m(self):
        super()._save_m2m()
        if "tag_sets" in self.cleaned_data:
            self.instance.tag_sets.set(self.cleaned_data["tag_sets"])

    @staticmethod
    def _source_dirs() -> list[str]:
        try:
            root = source_root()
            return sorted(
                p.name for p in root.iterdir()
                if p.is_dir() and not p.name.startswith(".")
            )
        except (FileNotFoundError, NotADirectoryError, OSError):
            return []


def _tag_row(tag) -> dict:
    """One saved tag in the shape the editor template renders a row from —
    the same shape ``annotation_tags.posted_rows`` produces, so a form that
    failed validation redraws exactly what was typed instead of the stale
    database state."""
    return {
        "scope": tag.scope,
        "name": tag.name,
        "widget": tag.widget,
        "choices": tag.cleaned_choices(),
        "max_rating": tag.max_rating,
        "required": tag.required,
        "classes": tag.cleaned_classes(),
    }


def _tag_editor_context(tag_set, rows=None) -> dict:
    """Everything ``_annotation_tag_sections.html`` needs to draw the editor.

    ``tag_set`` is None (or unsaved) on the add page. ``rows`` is the posted
    set when a save failed validation (so the page redraws what was typed
    rather than the stale database state) and None otherwise. Row indices are
    re-densified here: they only have to be unique within one page, and the
    two rendered tables post as one flat list.
    """
    saved = tag_set is not None and tag_set.pk is not None
    if rows is not None:
        indexed = rows
    else:
        indexed = [_tag_row(tag) for tag in tag_set.tags.all()] if saved else []
    for index, row in enumerate(indexed):
        row["index"] = index
    return {
        "frame_rows": [r for r in indexed if r["scope"] != AnnotationTag.REGION],
        "region_rows": [r for r in indexed if r["scope"] == AnnotationTag.REGION],
        "next_index": len(indexed),
        "scope_frame": AnnotationTag.FRAME,
        "scope_region": AnnotationTag.REGION,
        "widget_choices": AnnotationTag.WIDGET_CHOICES,
        "choice_widgets": json.dumps(sorted(lsapi.CHOICE_WIDGETS)),
        "rating_widget": AnnotationTag.RATING,
        "project_count": Project.objects.filter(dataset__tag_sets=tag_set).count() if saved else 0,
        "known_classes": _known_classes(tag_set.datasets.all()) if saved else [],
    }


def _dataset_classes(dataset) -> list[str]:
    """A dataset's class names from its classes.txt, or [] when unreadable."""
    try:
        names, _tools = lsapi.parse_classes_file(source_root() / dataset.name / "classes.txt")
    except (OSError, RuntimeError):
        return []
    return names


def _known_classes(datasets) -> list[str]:
    """Every class the given datasets declare, first-seen order — the tag
    editor's class suggestions."""
    out: list[str] = []
    for dataset in datasets:
        out.extend(c for c in _dataset_classes(dataset) if c not in out)
    return out


def _push_tags_to_projects(model_admin, request, datasets):
    """Queue the rewrite of every existing project's labeling interface.

    Setting a dataset up again cannot do this itself: project creation is
    idempotent on the title, so an existing project is skipped rather than
    rebuilt, and an edited (or newly assigned) tag set would only reach
    annotators set up from here on.
    """
    queue = None
    total = 0
    for dataset in datasets:
        projects = list(dataset.projects.all())
        if not projects:
            continue
        queue = queue or _queue()
        queue.enqueue(jobs.apply_dataset_tags, dataset.id)
        for project in projects:
            project.last_status = "queued"
            project.last_run_at = timezone.now()
            project.save(update_fields=["last_status", "last_run_at"])
        total += len(projects)
    if not total:
        model_admin.message_user(
            request, "No Label Studio projects exist yet — nothing to push to.",
            level=messages.WARNING,
        )
        return
    model_admin.message_user(
        request,
        f"Pushing the new interface onto {total} existing project(s) — "
        "watch the Projects page for the outcome.",
    )


#: The tag-set picker's modes: leave every dataset on the sets it has, or give
#: them all exactly the ticked ones. "Keep" is only offered (and is the default)
#: when the selection disagrees, so there is no one current answer to prefill.
KEEP_TAG_SETS = "keep"
ASSIGN_TAG_SETS = "assign"


def _tag_set_picker_context(request, datasets, *, problems=None) -> dict:
    """What ``_tag_set_picker.html`` needs: the sets on offer and the selection.

    Only tag sets visible on this admin front are offered. On a GET the ticks
    start on the datasets' shared current sets; a redrawn POST keeps what was
    posted. ``problems`` maps dataset pk -> validation messages to show.
    """
    tag_sets = list(scope_queryset(
        TagSet.objects.prefetch_related("tags"), TagSet, request))
    current = {d.pk: sorted(t.pk for t in d.tag_sets.all()) for d in datasets}
    offer_keep = len({tuple(ids) for ids in current.values()}) > 1

    if request.POST.get("tag_set_mode"):
        mode = request.POST["tag_set_mode"]
        chosen = request.POST.getlist("tag_sets")
    else:
        mode = KEEP_TAG_SETS if offer_keep else ASSIGN_TAG_SETS
        chosen = [] if offer_keep else [str(pk) for pk in next(iter(current.values()), [])]

    problems = problems or {}
    return {
        "tag_sets": tag_sets,
        "chosen_tag_sets": chosen,
        "tag_set_mode": mode,
        "offer_keep": offer_keep,
        "keep_tag_sets": KEEP_TAG_SETS,
        "assign_tag_sets": ASSIGN_TAG_SETS,
        "dataset_rows": [
            {
                "dataset": d,
                "classes": _dataset_classes(d),
                "tag_sets": list(d.tag_sets.all()),
                "problems": problems.get(d.pk, []),
            }
            for d in datasets
        ],
        "tag_problem_count": sum(len(v) for v in problems.values()),
        "project_count": Project.objects.filter(dataset__in=datasets).count(),
    }


def _assign_posted_tag_sets(model_admin, request, datasets):
    """Check, then assign, the picker's tag sets on every selected dataset.

    Returns ``(ok, problems)``. Nothing is assigned unless every dataset passes
    ``datasets.tag_problems`` against the sets it would end up with (its own,
    in keep mode) — so a dataset is never set up with a tag tied to a class its
    ``classes.txt`` lacks. ``problems`` maps dataset pk -> messages for the
    redraw; an unknown set is reported as a message instead.
    """
    mode = (request.POST.get("tag_set_mode") or ASSIGN_TAG_SETS).strip()
    chosen = None
    if mode != KEEP_TAG_SETS:
        ids = {i for i in request.POST.getlist("tag_sets") if i.strip()}
        chosen = list(scope_queryset(TagSet.objects.all(), TagSet, request).filter(pk__in=ids))
        if len(chosen) != len(ids):
            model_admin.message_user(
                request, "A chosen tag set no longer exists — pick again.", level=messages.ERROR)
            return False, {}

    problems = {}
    for dataset in datasets:
        found = datasets_svc.tag_problems(dataset, chosen)
        if found:
            problems[dataset.pk] = found
    if problems:
        model_admin.message_user(
            request,
            "Nothing was set up — the tag sets don't fit "
            f"{len(problems)} dataset(s); see below.",
            level=messages.ERROR,
        )
        return False, problems

    if chosen is None:
        return True, {}
    wanted = {t.pk for t in chosen}
    changed = [d for d in datasets if {t.pk for t in d.tag_sets.all()} != wanted]
    for dataset in changed:
        dataset.tag_sets.set(chosen)
        dataset.save(update_fields=["updated_at"])
    if changed:
        names = ", ".join(d.name for d in changed)
        label = ("tag sets " + ", ".join(repr(t.name) for t in chosen)) if chosen else "no tags"
        model_admin.message_user(request, f"{names}: now on {label}.")
    return True, {}


def _preview_bounded_index(request, count):
    """Parse a 0-based ``?index=`` and bound it to ``[0, count)`` or 404."""
    if count <= 0:
        raise Http404("dataset has no images")
    try:
        index = int(request.GET.get("index", 0))
    except (TypeError, ValueError):
        raise Http404("bad index")
    if not 0 <= index < count:
        raise Http404("index out of range")
    return index


def _preview_label_dir(request, dataset):
    """Resolve the ground-truth label dir from the preview query, or None.

    Returns None when the resolved dir is missing so the viewer can say
    "no labels" instead of erroring. ``config_gen`` is imported lazily to avoid
    a fleet -> training import cycle at module load.
    """
    from training.services import config_gen

    label_source = request.GET.get("label_source") or ""
    if not label_source:
        return None
    annotator = Annotator.objects.filter(pk=request.GET.get("annotator")).first()
    try:
        label_dir = config_gen.resolve_label_dir(
            dataset, label_source, annotator,
            (request.GET.get("explicit_labels_path") or "").strip())
    except (ValueError, FileNotFoundError):
        return None
    return label_dir if Path(label_dir).is_dir() else None


def _annotator_output(label_dir):
    """What an annotator's last sync left in ``target/``: label and tag counts.

    ``tagged`` counts images with at least one tag answer in the sidecar, None
    when there is no sidecar at all (the dataset asks no tags, or never synced).
    """
    from training.services import tag_analytics

    label_dir = Path(label_dir)
    labels = sum(1 for _ in label_dir.glob("*.txt")) if label_dir.is_dir() else 0
    document = tag_analytics.load_tag_document(label_dir)
    tagged = None if document is None else len(document.get("images") or {})
    return {"labels": labels, "tagged": tagged}


def _attach_tag_answers(label_dir, image_filename, shapes):
    """Merge an image's ``annotation_tags.json`` answers into the preview payload.

    Returns the image's frame-wide answers and sets ``tags`` on each shape whose
    box-wide answers the sidecar holds. Boxes join on ``row`` — the shape's line
    in the ``.txt`` — and the stored ``class_id`` must still agree, so a sidecar
    gone stale against re-written labels shows nothing rather than the wrong
    box's answers.
    """
    from training.services import tag_analytics

    document = tag_analytics.load_tag_document(label_dir) if label_dir else None
    entry = ((document or {}).get("images") or {}).get(image_filename) or {}
    for box in entry.get("boxes") or []:
        row = box.get("row")
        if (isinstance(row, int) and 0 <= row < len(shapes)
                and shapes[row]["class_id"] == box.get("class_id") and box.get("tags")):
            shapes[row]["tags"] = box["tags"]
    return entry.get("frame") or {}


def _read_label_shapes(label_dir, image_path, class_names):
    """Parse an image's label ``.txt`` into normalized draw shapes.

    Shared with the VLM dataset report, which burns the same shapes onto the
    image server-side, so the parsing lives beside ``labels_source_dir``.
    """
    return datasets_svc.label_shapes(label_dir, image_path.name, class_names)


class TagSetAdminForm(forms.ModelForm):
    """The tag set's own fields, plus the tag editor's rows validated with them.

    The rows are not a formset — the editor posts its own indexed fields (see
    ``annotation_tags.posted_rows``) — so they are checked here in ``clean``,
    which is what makes a bad row redraw the page with the error instead of
    saving the name and silently dropping the tags. ``request`` is set by
    ``TagSetAdmin.get_form``.
    """

    class Meta:
        model = TagSet
        fields = ["name", "description"]

    def clean(self):
        cleaned = super().clean()
        request = getattr(self, "request", None)
        self.tag_rows = annotation_tags_svc.posted_rows(request.POST) if request else []
        try:
            annotation_tags_svc.build_tags(self.instance, self.tag_rows)
        except DjangoValidationError as exc:
            raise forms.ValidationError(exc.messages)
        return cleaned


@admin.register(TagSet)
class TagSetAdmin(admin.ModelAdmin):
    """Where annotation tags are built: one page per reusable set.

    Datasets are assigned a set from the two setup actions (or their own
    change form); the set's questions are then compiled into every project
    created for them.
    """

    form = TagSetAdminForm
    change_form_template = "admin/fleet/tagset_change_form.html"
    list_display = ["name", "frame_tags", "box_tags", "used_by"]
    search_fields = ["name", "tags__name"]

    def get_form(self, request, obj=None, **kwargs):
        # Same hand-off as DatasetAdmin.get_form: the form reads the editor's
        # rows straight off the request.
        Form = super().get_form(request, obj, **kwargs)
        Form.request = request
        return Form

    def get_queryset(self, request):
        return super().get_queryset(request).prefetch_related("tags", "datasets")

    @admin.display(description="Frame-wide")
    def frame_tags(self, obj):
        return ", ".join(t.name for t in obj.tags.all() if t.scope != AnnotationTag.REGION) or "—"

    @admin.display(description="Box-wide")
    def box_tags(self, obj):
        return ", ".join(t.name for t in obj.tags.all() if t.scope == AnnotationTag.REGION) or "—"

    @admin.display(description="Datasets")
    def used_by(self, obj):
        return ", ".join(d.name for d in obj.datasets.all()) or "—"

    def render_change_form(self, request, context, add=False, change=False, form_url="", obj=None):
        # Only a failed POST gets here (a valid one redirects), so redraw the
        # posted rows; a GET draws what is saved.
        rows = annotation_tags_svc.posted_rows(request.POST) if request.method == "POST" else None
        context.update(_tag_editor_context(obj, rows))
        specs = [tag.to_spec() for tag in obj.tags.all()] if obj is not None else []
        context.update({
            "tag_set_datasets": list(obj.datasets.all()) if obj is not None else [],
            "tags_preview": lsapi.tags_xml(specs),
        })
        return super().render_change_form(request, context, add, change, form_url, obj)

    def save_related(self, request, form, formsets, change):
        super().save_related(request, form, formsets, change)
        tags = annotation_tags_svc.save_tags(form.instance, form.tag_rows)
        count = len(tags)
        self.message_user(
            request,
            f"{count} annotation tag{'' if count == 1 else 's'} on {form.instance.name!r}. "
            "New projects on its datasets get them automatically.",
        )
        if change and request.POST.get("push_existing"):
            _push_tags_to_projects(self, request, list(form.instance.datasets.all()))


def _backup_note(promote_result: dict) -> str:
    """The promote message's mention of where the replaced labels went."""
    if not promote_result.get("backup"):
        return ""
    return (f" The previous source labels were backed up as {promote_result['backup']} "
            "(see the dataset's Label backups page).")


@admin.register(Dataset)
class DatasetAdmin(admin.ModelAdmin):
    form = DatasetAdminForm
    list_display = ["name_link", "storage_type", "image_count", "has_labels_display",
                    "dup_status_display", "edit_link"]
    list_filter = ["dup_status"]
    # Adds a "Re-check" button above the Duplicates column header.
    change_list_template = "admin/fleet/dataset/change_list.html"
    # The console draws the same button in the same header (see console/api.py).
    # "all_when_none": with nothing ticked it runs on every dataset, like the classic one.
    console_column_actions = {
        "dup_status_display": {"action": "recheck_duplicates", "label": "Re-check",
                               "all_when_none": True,
                               "title": "Re-check the ticked datasets for duplicate images "
                                        "(every dataset if none are ticked)"},
    }
    # The name opens the label preview (the most common thing done with a
    # dataset), so the change form moves to its own "Edit" column.
    list_display_links = ["edit_link"]
    readonly_fields = ["has_labels", "dup_status", "dup_checked_at", "dup_error", "dup_summary"]
    search_fields = ["name"]
    actions = [
        "run_model_inference",
        "evaluate_on_dataset",
        "measure_images",
        "measure_boxes",
        "setup_for_all_active",
        "sync_all_projects",
        "setup_sync_one_annotator",
        "promote_annotator_labels",
        "build_consensus",
        "generate_grounding_sam_labels",
        "merge_selected",
        "append_to_dataset",
        "fill_image_sources",
        "rebuild_image_source_rows",
        "split_selected",
        "analyze_selected",
        "check_duplicate_images",
        "check_overlapping_images",
        "recheck_duplicates",
        "keep_duplicates_as_is",
        "preview_labels",
        "label_backups",
        "review_labels_with_vlm",
    ]

    def get_form(self, request, obj=None, **kwargs):
        # DatasetAdminForm needs to know which admin front it's rendering on
        # (main vs. a section), to scope its "already taken" dropdown check
        # accordingly — this is the standard way to hand a request through to
        # a ModelForm: get_form() builds a fresh Form subclass per request, so
        # stamping the class attribute here can't leak across requests.
        Form = super().get_form(request, obj, **kwargs)
        Form.request = request
        return Form

    def save_model(self, request, obj, form, change):
        # Refresh has_labels from disk whenever a dataset is added/edited here,
        # so the flag reflects whether a source labels/ folder is present.
        super().save_model(request, obj, form, change)
        datasets_svc.detect_labels(obj)

    @admin.display(ordering="name", description="Name")
    def name_link(self, obj):
        # Same as ticking just this row and running "Preview dataset labels…".
        url = reverse(f"{self.admin_site.name}:fleet_dataset_preview_labels", args=[obj.pk])
        return format_html('<a href="{}">{}</a>', url, obj.name)

    @admin.display(description="")
    def edit_link(self, obj):
        return "Edit"

    @admin.display(description="Images")
    def image_count(self, obj):
        # Images live on disk, not in the database, so count the source folder
        # live — same discovery the preview viewer and project setup use.
        try:
            return len(lsapi.list_dataset_images(source_root() / obj.name))
        except OSError:
            return "—"

    @admin.display(boolean=True, ordering="has_labels", description="Has labels")
    def has_labels_display(self, obj):
        # The stored flag is only refreshed at specific call sites (save,
        # promote, grounding-SAM generation, fleet_setup_dataset), so labels
        # dropped onto disk out-of-band would otherwise show as absent here
        # until something happens to re-save the row. Recompute live instead.
        return datasets_svc.detect_labels(obj, persist=False)

    @admin.display(ordering="dup_status", description="Duplicates")
    def dup_status_display(self, obj):
        label = obj.get_dup_status_display()
        color = _DUP_STATUS_COLORS.get(obj.dup_status)
        if color is None:
            return "—"
        if obj.dup_status not in (Dataset.DUP_FOUND, Dataset.DUP_SHARED, Dataset.DUP_KEPT):
            return format_html('<b style="color:{};">●</b> <span title="{}">{}</span>',
                               color, obj.dup_error, label)
        summary = obj.dup_summary or {}
        overlaps = summary.get("overlaps", ())
        detail = []
        if summary.get("intra_extra"):
            detail.append(f"{summary['intra_extra']} repeated inside")
        if overlaps:
            detail.append(f"shared with {len(overlaps)} dataset{'' if len(overlaps) == 1 else 's'}")
        url = reverse(f"{self.admin_site.name}:fleet_dataset_duplicates", args=[obj.pk])
        return format_html('<b style="color:{};">●</b> <a href="{}" data-dup-link>{}</a> '
                           '<span style="color:#9ca3af;">({})</span>',
                           color, url, label, ", ".join(detail))

    @admin.action(description="Re-check selected dataset(s) for duplicate images")
    def recheck_duplicates(self, request, queryset):
        """Queue the same check that runs when a dataset is added.

        Also how datasets that predate the automatic check get a status. Rows
        sharing a folder share a verdict, so each folder is checked once.
        """
        names = set()
        for dataset in queryset.order_by("pk"):
            if dataset.name not in names:
                names.add(dataset.name)
                jobs.enqueue_duplicate_check(dataset.pk)
        self.message_user(
            request,
            f"Duplicate check queued for {len(names)} dataset{'' if len(names) == 1 else 's'} — "
            "each is compared against every other dataset; refresh to see the status.",
        )

    def recheck_duplicates_view(self, request):
        """The "Re-check" button above the Duplicates column.

        It submits the changelist form here, so the ticked rows come along;
        with none ticked, every dataset this admin lists is re-checked.
        """
        if request.method != "POST":
            raise Http404("POST required")
        if not self.has_change_permission(request):
            raise PermissionDenied
        queryset = self.get_queryset(request)
        ids = [pk for pk in request.POST.getlist(ACTION_CHECKBOX_NAME) if pk.isdigit()]
        if ids:
            queryset = queryset.filter(pk__in=ids)
        self.recheck_duplicates(request, queryset)
        back = request.META.get("HTTP_REFERER", "")
        if not url_has_allowed_host_and_scheme(back, allowed_hosts={request.get_host()}):
            back = reverse(f"{self.admin_site.name}:fleet_dataset_changelist")
        return redirect(back)

    @staticmethod
    def _set_dup_keep(names, keep: bool) -> None:
        """Mark folders "keep as is" (or undo it). By name, like the verdict:
        rows sharing a folder share its images. Only flips between a found
        verdict ("has duplicates" / "only in other datasets") and "kept as
        is" — any other status is left to the check. Undoing restores what the
        last check's summary earns."""
        rows = Dataset.objects.filter(name__in=names)
        rows.update(dup_keep=keep)
        if keep:
            rows.filter(dup_status__in=(Dataset.DUP_FOUND, Dataset.DUP_SHARED)).update(
                dup_status=Dataset.DUP_KEPT)
        else:
            for row in rows.filter(dup_status=Dataset.DUP_KEPT):
                Dataset.objects.filter(pk=row.pk).update(
                    dup_status=jobs.dup_verdict(row.dup_summary or {}, keep=False))
        # The datasets sharing images with these count those copies only while
        # they're not kept, so their verdicts change too: re-check them (prints
        # are cached, so this is a compare, not a re-hash).
        peers = set()
        for row in rows.order_by("pk"):
            peers |= jobs.overlap_names(row.dup_summary)
        for name in sorted(peers - set(names)):
            peer = Dataset.objects.filter(name=name).order_by("pk").first()
            if peer is not None:
                jobs.enqueue_duplicate_check(peer.pk, recheck_peers=False)

    @admin.action(description="Keep selected dataset(s) as is (never prune duplicates)")
    def keep_duplicates_as_is(self, request, queryset):
        names = sorted(set(queryset.values_list("name", flat=True)))
        self._set_dup_keep(names, True)
        self.message_user(
            request,
            f"Kept as is: {', '.join(names)} — duplicates are still reported but never pruned "
            "from these datasets. Undo from each dataset's duplicates page.",
        )

    def duplicates_view(self, request, pk):
        """What the automatic duplicate check found for one dataset, and how to prune it.

        Reached from the "has duplicates" badge. Each button runs one of the two
        existing duplicate actions on this dataset (and the dataset it overlaps)
        and their forms post back here, so their prune steps land here too. The
        actions run on the unscoped queryset on purpose: the check compares
        against every dataset, so an overlap may be with one that this admin
        section doesn't list.
        """
        if not self.has_change_permission(request):
            raise PermissionDenied
        dataset = self.get_queryset(request).filter(pk=pk).first()
        if dataset is None:
            raise Http404("unknown dataset")
        # The changelist query (folder, filters, search) the badge was clicked
        # from, so every way back lands in the same folder. The page's forms
        # post to its own URL, so it rides along on each of them too.
        filters = request.GET.get("_changelist_filters", "")
        here = reverse(f"{self.admin_site.name}:fleet_dataset_duplicates", args=[pk])
        changelist_url = reverse(f"{self.admin_site.name}:fleet_dataset_changelist")
        if filters:
            here += "?" + urlencode({"_changelist_filters": filters})
            changelist_url += "?" + filters

        if request.method == "POST":
            action = request.POST.get("action")
            if action == "recheck":
                jobs.enqueue_duplicate_check(dataset.pk)
                self.message_user(request, f"Duplicate check queued for {dataset.name}.")
                return redirect(here)
            if action == "prune_shared":
                if dataset.dup_keep:
                    self.message_user(request, f"{dataset.name} is kept as is — nothing pruned.",
                                      level=messages.WARNING)
                    return redirect(here)
                _queue().enqueue(
                    jobs.prune_shared_with_others, dataset.pk,
                    job_timeout=jobs.CHECK_DUPLICATES_JOB_TIMEOUT,
                )
                self.message_user(
                    request,
                    f"Prune queued: every image of {dataset.name} that also exists in another "
                    "dataset is backed up and deleted, then the dataset is re-checked — "
                    "check /django-rq/ for progress.",
                )
                return redirect(here)
            if action in ("keep", "unkeep"):
                self._set_dup_keep([dataset.name], action == "keep")
                self.message_user(
                    request,
                    f"{dataset.name} is kept as is — nothing will be pruned from it."
                    if action == "keep" else
                    f"{dataset.name} is no longer kept as is — its duplicates can be pruned again.",
                )
                return redirect(here)
            if action in ("check_duplicate_images", "check_overlapping_images"):
                ids = [pk for pk in request.POST.getlist(ACTION_CHECKBOX_NAME) if pk.isdigit()]
                response = getattr(self, action)(request, Dataset.objects.filter(pk__in=ids))
                return response or redirect(here)
            raise Http404("unknown action")

        summary = dataset.dup_summary or {}
        overlaps = []
        for entry in summary.get("overlaps", ()):
            peer = Dataset.objects.filter(name=entry["name"]).order_by("pk").first()
            if peer is not None:
                overlaps.append({**entry, "dataset": peer})
        kept_overlaps = summary.get("kept_overlaps") or []

        context = {
            **self.admin_site.each_context(request),
            "title": f"Duplicates — {dataset.name}",
            "dataset": dataset,
            "summary": summary,
            "overlaps": overlaps,
            "kept_overlaps": kept_overlaps,
            "all_ids":[str(dataset.pk)] + [str(entry["dataset"].pk) for entry in overlaps],
            "changelist_url": changelist_url,
            "action_checkbox_name": ACTION_CHECKBOX_NAME,
        }
        return TemplateResponse(request, "admin/fleet/dataset_dup_status.html", context)

    @admin.action(description="Set up selected dataset(s) for all active annotators")
    def setup_for_all_active(self, request, queryset):
        """Create every active annotator's project for the selected dataset(s).

        Confirms first rather than firing straight off, because this is the
        moment the labeling interface is decided: a project bakes in the
        dataset's tag set when it is created, and creation is idempotent on the
        project title, so a set changed later needs an explicit push to reach
        it. The confirmation page is therefore the tag-set picker. The sets
        themselves are built on their own admin page (Fleet → Tag sets).
        """
        datasets = list(queryset)
        active = list(Annotator.label_studio().filter(status=Annotator.ACTIVE).order_by("username"))
        if not active:
            self.message_user(request, "No active annotators to set up.", level=messages.WARNING)
            return None

        problems = {}
        if request.POST.get("apply"):
            ok, problems = _assign_posted_tag_sets(self, request, datasets)
            if ok:
                if request.POST.get("push_existing"):
                    _push_tags_to_projects(self, request, datasets)
                queue = _queue()
                count = 0
                for dataset in datasets:
                    for annotator in active:
                        queue.enqueue(jobs.setup_project, dataset.id, annotator.id)
                        count += 1
                self.message_user(
                    request, f"{count} setup job(s) queued (datasets × active annotators)."
                )
                return None
            # Unknown tag set or a failed class check: nothing was queued.
            # Redraw so the operator can fix it rather than bake an interface
            # they didn't choose.

        context = {
            **self.admin_site.each_context(request),
            **_tag_set_picker_context(request, datasets, problems=problems),
            "title": "Set up for all active annotators",
            "datasets": datasets,
            "dataset": datasets[0] if len(datasets) == 1 else None,
            "annotators": active,
            "action": "setup_for_all_active",
            "selected": [str(d.pk) for d in datasets],
            "action_checkbox_name": ACTION_CHECKBOX_NAME,
            "submit_label": "Set up projects",
        }
        return TemplateResponse(request, "admin/fleet/setup_datasets.html", context)

    @admin.action(description="Sync all projects of selected dataset(s)")
    def sync_all_projects(self, request, queryset):
        queue = _queue()
        projects = Project.objects.filter(dataset__in=queryset)
        for project in projects:
            queue.enqueue(jobs.sync_project, project.id)
            project.last_status = "queued"
            project.last_run_at = timezone.now()
            project.save(update_fields=["last_status", "last_run_at"])
        self.message_user(request, f"{projects.count()} sync job(s) queued — refresh to see progress.")

    @admin.action(description="Set up + sync selected dataset(s) for one annotator…")
    def setup_sync_one_annotator(self, request, queryset):
        """Set up, then sync, for a single chosen annotator.

        Carries the same tag-set picker as the all-annotators action, for the
        same reason: this is a project-creation path, and a project's labeling
        interface is fixed the moment it is created.
        """
        datasets = list(queryset)

        problems = {}
        if request.POST.get("apply"):
            annotator = Annotator.label_studio().filter(pk=request.POST.get("annotator")).first()
            if annotator is None:
                self.message_user(request, "Choose an annotator.", level=messages.WARNING)
                return None
            ok, problems = _assign_posted_tag_sets(self, request, datasets)
            if ok:
                if request.POST.get("push_existing"):
                    _push_tags_to_projects(self, request, datasets)
                queue = _queue()
                for dataset in datasets:
                    queue.enqueue(jobs.setup_and_sync_project, dataset.id, annotator.id)
                self.message_user(
                    request,
                    f"{len(datasets)} setup+sync job(s) queued for {annotator.username} — "
                    "refresh the Projects page to see progress.",
                )
                return None
            # Unknown tag set or a failed class check — redraw rather than
            # set up against it.

        active = list(Annotator.label_studio().filter(status=Annotator.ACTIVE).order_by("username"))
        if not active:
            self.message_user(request, "No active annotators to set up.", level=messages.WARNING)
            return None
        context = {
            **self.admin_site.each_context(request),
            **_tag_set_picker_context(request, datasets, problems=problems),
            "title": "Set up + sync for one annotator",
            "datasets": datasets,
            "dataset": datasets[0] if len(datasets) == 1 else None,
            "annotators": active,
            "chosen_annotator": request.POST.get("annotator") or "",
            "action": "setup_sync_one_annotator",
            "selected": [str(d.pk) for d in datasets],
            "action_checkbox_name": ACTION_CHECKBOX_NAME,
        }
        return TemplateResponse(request, "admin/fleet/pick_annotator.html", context)

    @admin.action(description="Promote an annotator's annotations to source labels…")
    def promote_annotator_labels(self, request, queryset):
        """Move an annotator's synced labels into each dataset's source labels/ folder.

        Runs synchronously (a local file move — no Label Studio calls), so the
        result is reported straight back rather than queued. The operator picks
        one annotator, then that annotator's ``.txt`` output is moved from
        ``target/<dataset>/<username>/`` to ``source/<dataset>/labels/`` for every
        selected dataset.
        """
        datasets = sorted(queryset, key=lambda d: d.name)

        if request.POST.get("apply"):
            annotator = Annotator.objects.filter(pk=request.POST.get("annotator")).first()
            if annotator is None:
                self.message_user(request, "Choose an annotator.", level=messages.WARNING)
                return None
            for dataset in datasets:
                try:
                    result = datasets_svc.promote_annotator_labels(dataset, annotator)
                except (FileNotFoundError, OSError) as exc:
                    self.message_user(request, f"{dataset.name}: {exc}", level=messages.ERROR)
                    continue
                tags_note = (" Tag answers (annotation_tags.json) came across too."
                             if result["tags_promoted"] else "")
                self.message_user(
                    request,
                    f"{dataset.name}: promoted {result['moved']} label file(s) from "
                    f"{annotator.username} to {result['dest']}.{tags_note}"
                    f"{_backup_note(result)}",
                )
            return None

        active = list(Annotator.objects.filter(status=Annotator.ACTIVE).order_by("username"))
        if not active:
            self.message_user(request, "No active annotators to promote from.", level=messages.WARNING)
            return None
        context = {
            **self.admin_site.each_context(request),
            "title": "Promote annotator annotations to source",
            "datasets": datasets,
            "annotators": active,
            "action": "promote_annotator_labels",
            "selected": [str(d.pk) for d in datasets],
            "action_checkbox_name": ACTION_CHECKBOX_NAME,
        }
        return TemplateResponse(request, "admin/fleet/promote_annotator.html", context)

    @admin.action(description="Build consensus from annotators / source labels…")
    def build_consensus(self, request, queryset):
        """Combine several label sets of one dataset into a consensus set.

        The operator ticks which label sets take part — the source labels/ and
        any annotator output on disk — and the job writes the result to
        ``target/<dataset>/_consensus/``, then the report page shows the
        agreement and offers to promote it. See ``fleet.services.consensus``.
        """
        from fleet.services import consensus as consensus_svc

        if queryset.count() != 1:
            self.message_user(request, "Select exactly one dataset to build a consensus for.",
                              level=messages.WARNING)
            return None
        dataset = queryset.first()
        available = consensus_svc.available_participants(dataset)

        if request.POST.get("apply"):
            chosen = set(request.POST.getlist("participant"))
            participants = [{"name": p["name"], "dir": str(p["dir"])}
                            for p in available if p["name"] in chosen]
            if len(participants) < 2:
                self.message_user(request, "Tick at least two label sets.", level=messages.WARNING)
                return None
            try:
                iou = float(request.POST.get("iou_threshold") or consensus_svc.DEFAULT_IOU)
            except ValueError:
                iou = consensus_svc.DEFAULT_IOU
            iou = min(max(iou, 0.05), 0.95)
            consensus_svc.write_status(dataset, "running",
                                       participants=[p["name"] for p in participants])
            _queue().enqueue(jobs.build_consensus, dataset.pk, participants, iou,
                             job_timeout=jobs.CONSENSUS_JOB_TIMEOUT)
            return redirect(reverse(f"{self.admin_site.name}:fleet_dataset_consensus",
                                    args=[dataset.pk]))

        if len(available) < 2:
            self.message_user(
                request, f"{dataset.name} has {len(available)} label set(s) on disk — a "
                "consensus needs at least two (source labels and/or synced annotators).",
                level=messages.WARNING)
            return None
        context = {
            **self.admin_site.each_context(request),
            "title": f"Build consensus for {dataset.name}",
            "dataset": dataset,
            "participants": available,
            "default_iou": consensus_svc.DEFAULT_IOU,
            "previous": consensus_svc.load_report(dataset),
            "report_url": reverse(f"{self.admin_site.name}:fleet_dataset_consensus",
                                  args=[dataset.pk]),
            "action": "build_consensus",
            "selected": [str(dataset.pk)],
            "action_checkbox_name": ACTION_CHECKBOX_NAME,
        }
        return TemplateResponse(request, "admin/fleet/build_consensus.html", context)

    def consensus_view(self, request, pk):
        """The last consensus run's report: totals, pairwise agreement, worst images."""
        from fleet.services import consensus as consensus_svc
        from training.models import ExperimentDataset

        dataset = self.get_queryset(request).filter(pk=pk).first()
        if dataset is None:
            raise Http404("unknown dataset")
        report = consensus_svc.load_report(dataset)
        out_dir = consensus_svc.consensus_dir(dataset)
        preview_base = reverse("admin:fleet_dataset_preview") + "?" + urlencode({
            "dataset": dataset.pk,
            "label_source": ExperimentDataset.EXPLICIT,
            "explicit_labels_path": str(out_dir),
        })
        images = (report or {}).get("images") or []
        context = {
            **self.admin_site.each_context(request),
            "title": f"Consensus — {dataset.name}",
            "dataset": dataset,
            "report": report,
            "contested": [r for r in images if r["contested"]][:500],
            "contested_total": sum(1 for r in images if r["contested"]),
            "label_files": sum(1 for _ in out_dir.glob("*.txt")) if out_dir.is_dir() else 0,
            "preview_base": preview_base,
            "promote_url": reverse(f"{self.admin_site.name}:fleet_dataset_consensus_promote",
                                   args=[dataset.pk]),
            "changelist_url": reverse(f"{self.admin_site.name}:fleet_dataset_changelist"),
        }
        return TemplateResponse(request, "admin/fleet/consensus_report.html", context)

    def consensus_promote_view(self, request, pk):
        """Move the consensus labels into the dataset's source labels/ folder."""
        from fleet.services import consensus as consensus_svc

        if request.method != "POST":
            return HttpResponse(status=405)
        dataset = self.get_queryset(request).filter(pk=pk).first()
        if dataset is None:
            raise Http404("unknown dataset")
        try:
            result = datasets_svc.promote_label_dir(
                dataset, consensus_svc.consensus_dir(dataset), "consensus")
        except (FileNotFoundError, OSError) as exc:
            self.message_user(request, f"{dataset.name}: {exc}", level=messages.ERROR)
        else:
            self.message_user(request, f"{dataset.name}: promoted {result['moved']} consensus "
                              f"label file(s) to {result['dest']}.{_backup_note(result)}")
        return redirect(reverse(f"{self.admin_site.name}:fleet_dataset_consensus", args=[dataset.pk]))

    @admin.action(description="Label backups (view / restore earlier source labels)…")
    def label_backups(self, request, queryset):
        if queryset.count() != 1:
            self.message_user(request, "Select exactly one dataset to see its label backups.",
                              level=messages.WARNING)
            return None
        return redirect(reverse(f"{self.admin_site.name}:fleet_dataset_label_backups",
                                args=[queryset.first().pk]))

    def label_backups_view(self, request, pk):
        """Every snapshot of the source labels a promote or restore replaced.

        Each one can be previewed, used as an "explicit path" label source, or
        restored as the source labels (which backs up the current ones first).
        """
        from training.models import ExperimentDataset

        dataset = self.get_queryset(request).filter(pk=pk).first()
        if dataset is None:
            raise Http404("unknown dataset")
        if request.method == "POST":
            try:
                result = label_backups_svc.restore(dataset, request.POST.get("backup", ""))
            except (FileNotFoundError, OSError) as exc:
                self.message_user(request, str(exc), level=messages.ERROR)
            else:
                saved = (f" The labels it replaced were backed up as {result['saved_current']}."
                         if result["saved_current"] else "")
                self.message_user(request, f"{dataset.name}: restored {result['label_files']} "
                                  f"label file(s) from {result['restored']}.{saved}")
            return redirect(request.path)

        preview = reverse(f"{self.admin_site.name}:fleet_dataset_preview")
        backups = [
            {**b, "preview_url": preview + "?" + urlencode({
                "dataset": dataset.pk,
                "label_source": ExperimentDataset.EXPLICIT,
                "explicit_labels_path": str(b["path"]),
            })}
            for b in label_backups_svc.list_backups(dataset)
        ]
        context = {
            **self.admin_site.each_context(request),
            "title": f"Label backups — {dataset.name}",
            "dataset": dataset,
            "backups": backups,
            "changelist_url": reverse(f"{self.admin_site.name}:fleet_dataset_changelist"),
        }
        return TemplateResponse(request, "admin/fleet/label_backups.html", context)

    @admin.action(description="Measure image statistics (brightness / contrast)…")
    def measure_images(self, request, queryset):
        """Measure every image once, so any eval of this dataset can be sliced by it.

        Cached per dataset rather than per eval: brightness and contrast are
        properties of the frames, not of any model run, so one pass serves every
        eval of them forever after. No GPU and no trainer — it is a decode and a
        histogram per image, which is why it can run on the web worker.
        """
        for dataset in queryset:
            run = DatasetMeasureRun.objects.create(dataset=dataset)
            _queue().enqueue(jobs.measure_dataset_images, run.id,
                             job_timeout=MEASURE_JOB_TIMEOUT)
        self.message_user(
            request,
            f"{queryset.count()} dataset(s) queued for measuring — track progress under "
            "Fleet > Image measures runs. The results appear as computed tags on every "
            "eval of these datasets, including ones that have already finished.",
        )

    @admin.action(description="Measure box statistics (person size / pose)…")
    def measure_boxes(self, request, queryset):
        """Measure each ground-truth box's person and posture, against source labels.

        Runs in the trainer — it needs a person detector and the posture engine —
        and takes its one job slot for the duration, so queued evals wait. Scoped
        to the dataset's *source* labels; to measure an annotator's labels
        instead, start from the eval that scored them (Tag analytics names the
        label set it is missing and offers the same button).
        """
        from training import jobs as training_jobs
        from training.models import EvalRun
        from training.services import config_gen as config_gen_svc

        queued = []
        for dataset in queryset:
            run = DatasetMeasureRun.objects.create(
                dataset=dataset, kind=DatasetMeasureRun.BOX,
                label_source=EvalRun.SOURCE)
            try:
                config_gen_svc.write_measures_request(run)
            except (ValueError, FileNotFoundError, RuntimeError) as exc:
                run.delete()
                self.message_user(request, f"{dataset.name}: {exc}", level=messages.ERROR)
                continue
            _queue().enqueue(training_jobs.build_box_measures, run.pk,
                             job_timeout=training_jobs.JOB_TIMEOUT)
            queued.append(f"{dataset.name} ({run.person_source} person boxes)")
        if queued:
            self.message_user(
                request,
                "Measuring " + ", ".join(queued) + ". The trainer runs one job at a "
                "time, so queued evals will wait — track it under Fleet > Image "
                "measures runs.",
            )

    @admin.action(description="Generate labels with Grounding SAM…")
    def generate_grounding_sam_labels(self, request, queryset):
        """Auto-label a dataset's unlabeled images from classes.txt via Grounding SAM.

        Runs off-request (the backend call is slow model inference) — one
        GroundingSamRun row + RQ job per dataset, queued straight away. Progress
        is tracked on the run (Fleet > Grounding SAM runs), not here. Images that
        already have a source label file are left untouched; this only fills in
        what's missing.
        """
        datasets = sorted(queryset, key=lambda d: d.name)
        valid = []
        invalid = []
        for dataset in datasets:
            try:
                names, _tools = lsapi.parse_classes_file(source_root() / dataset.name / "classes.txt")
            except (FileNotFoundError, RuntimeError) as exc:
                invalid.append((dataset, str(exc)))
                continue
            valid.append((dataset, names))

        if request.POST.get("apply"):
            try:
                confidence = float(request.POST.get("confidence", ""))
            except ValueError:
                confidence = -1
            if not 0 < confidence <= 1:
                self.message_user(
                    request, "Confidence must be a number between 0 and 1.", level=messages.WARNING
                )
                return None
            for dataset, _names in valid:
                run = GroundingSamRun.objects.create(dataset=dataset, confidence=confidence)
                _queue().enqueue(jobs.generate_grounding_sam_labels, run.id)
            if valid:
                self.message_user(
                    request,
                    f"{len(valid)} dataset(s) queued for Grounding SAM labeling — "
                    "track progress under Fleet > Grounding SAM runs.",
                )
            for dataset, reason in invalid:
                self.message_user(request, f"{dataset.name}: {reason}", level=messages.ERROR)
            return None

        if not valid:
            self.message_user(
                request, "None of the selected datasets have a readable classes.txt.",
                level=messages.WARNING,
            )
            return None

        for dataset in datasets:
            dataset.has_labels_now = datasets_svc.detect_labels(dataset, persist=False)

        context = {
            **self.admin_site.each_context(request),
            "title": "Generate labels with Grounding SAM",
            "valid": valid,
            "invalid": invalid,
            "action": "generate_grounding_sam_labels",
            "selected": [str(d.pk) for d in datasets],
            "action_checkbox_name": ACTION_CHECKBOX_NAME,
        }
        return TemplateResponse(request, "admin/fleet/generate_grounding_sam.html", context)

    @admin.action(description="Run model inference…")
    def run_model_inference(self, request, queryset):
        """Run one model over this dataset's images and measure how fast it is.

        The same two-step wizard as the video action ("Run model inference…" on
        Videos), over a folder instead of a clip: step 1 picks where the model
        comes from — trained catalogue, exported ``.onnx``/``.engine``, or an
        infer bundle — and step 2 configures that model plus the pipeline the
        images go through, arriving prefilled from the model's own recorded
        pipeline (see ``training.services.pipeline_meta``).

        It exists because the trained-models tab's preview viewer only runs a
        catalogued ``.pt``, while what gets deployed is an exported artifact or a
        bundle — and "how many frames a second does *that* do, on real frames,
        through the pipeline it will be served with" is the question this
        answers. The measured numbers live on the run (Fleet > Dataset inference
        runs), which is where this redirects.

        Both halves of the form — the model list and the pipeline knobs — are
        built and parsed by ``training.services.inference_form``, the same code
        the video action uses, so the two forms cannot drift apart.
        """
        if queryset.count() != 1:
            self.message_user(request, "Select exactly one dataset to run a model on.",
                              level=messages.WARNING)
            return None
        dataset = queryset.first()
        directory = dataset_inference.dataset_dir(dataset.name)

        base_context = {
            **self.admin_site.each_context(request),
            "dataset": dataset,
            "action": "run_model_inference",
            "selected": [str(dataset.pk)],
            "action_checkbox_name": ACTION_CHECKBOX_NAME,
        }

        # ------------------------------------------------- step 1: model source
        model_source = request.POST.get("model_source") or ""
        if model_source not in dict(DatasetInferenceRun.MODEL_SOURCE_CHOICES):
            if request.POST.get("configure") or request.POST.get("apply"):
                self.message_user(request, "Choose which kind of model to run.",
                                  level=messages.WARNING)
            return TemplateResponse(
                request, "admin/fleet/dataset_inference_source.html", {
                    **base_context,
                    "title": f"Run model inference — {dataset.name}",
                    **inference_form.source_step_context(),
                })

        # ------------------------------------------------------- step 2: submit
        if request.POST.get("apply"):
            run, error = self._build_dataset_inference_run(request, dataset, model_source)
            if error:
                self.message_user(request, error, level=messages.WARNING)
            else:
                run.save()
                _queue().enqueue(jobs.run_dataset_inference, run.id,
                                 job_timeout=jobs.DATASET_INFERENCE_JOB_TIMEOUT)
                return redirect(
                    reverse("admin:fleet_datasetinferencerun_report") + f"?run={run.pk}"
                )

        # ------------------------------------------ step 2: render the full form
        image_count = len(dataset_inference.select_images(directory, 0)) \
            if directory.is_dir() else 0
        model_ctx = inference_form.model_context(model_source, request.POST)
        context = {
            **base_context,
            "title": f"Run model inference — {dataset.name}",
            **model_ctx,
            **inference_form.pipeline_context(),
            "values": _dataset_run_form_values(model_ctx["defaults"], request.POST),
            "image_count": image_count,
            "images_dir": str(lsapi.image_source_dir(directory))
                          if directory.is_dir() else str(directory),
            "visible_to_trainer": dataset_inference.visible_to_trainer(directory),
            "shared_data_root": str(dataset_inference.shared_data_root()),
        }
        return TemplateResponse(request, "admin/fleet/dataset_inference.html", context)

    def _build_dataset_inference_run(self, request, dataset, model_source):
        """Validate the step-2 POST into an unsaved :class:`DatasetInferenceRun`.

        Returns ``(run, None)`` or ``(None, message)`` on the first problem found,
        so the caller can re-render the form with a warning. The checks a dataset
        run adds over a video's are about the images being *reachable*: a run is
        pointless if the directory is empty, and impossible if the trainer cannot
        see it (images are handed over as paths, never copied).
        """
        model_fields, error = inference_form.parse_model_source(request.POST, model_source)
        if error:
            return None, error
        knobs, error = inference_form.parse_pipeline_fields(request.POST)
        if error:
            return None, error

        # 0 means "every image", so this one is not the positive-int parser.
        image_limit = inference_form.parse_optional_int(
            request.POST.get("image_limit"), 0, 1000000)
        if image_limit is inference_form._INVALID:
            return None, "Image limit must be 0 (all images) or more."
        warmup = inference_form.parse_optional_int(request.POST.get("warmup"), 0, 1000)
        if warmup is inference_form._INVALID:
            return None, "Warmup calls must be 0 or more."

        directory = dataset_inference.dataset_dir(dataset.name)
        if not directory.is_dir():
            return None, f"{dataset.name}: no dataset directory at {directory}."
        if not dataset_inference.visible_to_trainer(directory):
            return None, (
                f"{directory} is outside {dataset_inference.shared_data_root()}, which "
                f"is the only tree the trainer can open — images are handed to it as "
                f"paths, not copied. Move the dataset under the data root (or point "
                f"source_dir there) to run a model on it."
            )
        if not dataset_inference.select_images(directory, 0):
            return None, f"{dataset.name}: no images found under {directory}."

        run = DatasetInferenceRun(
            dataset=dataset,
            dataset_name_snapshot=dataset.name,
            model_source=model_source,
            image_limit=0 if image_limit is None else image_limit,
            warmup=3 if warmup is None else warmup,
            **model_fields,
            **knobs,
        )

        # A bundle's geometry is the bundle's, not the form's — the server-side
        # half of the locked fields on the form, re-read from the manifest so a
        # stale page still runs what the bundle says today.
        try:
            run.sync_bundle()
        except ValueError as exc:
            return None, str(exc)

        # Pre-flight the exact payload the run will send, so a missing artifact,
        # an out-of-root path or a detector-less person pipeline is reported here
        # rather than as a failed job.
        try:
            inference.build_predict_payload(run)
        except RuntimeError as exc:
            return None, str(exc)

        # Snapshotted after sync_bundle, so a bundle run records the bundle it
        # actually resolved.
        run.model_label_snapshot = run.model_label()
        return run, None

    @admin.action(description="Evaluate a model on these datasets…")
    def evaluate_on_dataset(self, request, queryset):
        """Score a model against this dataset's labels — .pt, artifact or bundle.

        The Models tab's "Evaluate…" starts from a catalogued checkpoint and asks
        which dataset. This one starts from the dataset and asks which model, and
        that is the whole point: it accepts the two formats that tab cannot offer,
        an exported ``.onnx``/``.engine`` and an infer bundle. A ``.pt``'s mAP is
        not the deployed model's mAP — export quantizes, an EfficientNMS plugin
        replaces the framework's NMS, a bundle pins a geometry — so "is the thing
        we ship still as accurate as the thing we trained" needs the artifact
        itself scored, not its parent checkpoint.

        The result is an ordinary eval: a :class:`~training.models.EvalRun` when
        the pipeline is raw, a
        :class:`~eval_pipelines.models.PipelineEvalRun` otherwise, landing in the
        Eval Pipelines section beside every model-side eval, with the same
        metrics, comparison page, tag analytics and promote-to-labels. That is
        why it reuses those rows rather than inventing a dataset-side eval of its
        own: a bundle's mAP is only interesting next to the checkpoint's.

        Same two-step shape as "Run model inference…", and the same shared form
        halves (``training.services.inference_form``), so the model list and the
        pipeline knobs cannot drift from the serving forms.

        Several selected datasets are several test sets for the same model: one
        eval each, grouped (``training.services.test_sets``) so each one's Tag
        analytics page compares them. The first by name is the one the form
        describes -- class check, tag panel -- and the class map applies to every
        set by class name.
        """
        datasets = sorted(queryset, key=lambda d: d.name)
        if not datasets:
            self.message_user(request, "Select at least one dataset to evaluate on.",
                              level=messages.WARNING)
            return None
        dataset = datasets[0]
        directory = dataset_inference.dataset_dir(dataset.name)
        title = (f"Evaluate a model — {dataset.name}" if len(datasets) == 1 else
                 f"Evaluate a model — {len(datasets)} test sets")

        base_context = {
            **self.admin_site.each_context(request),
            "dataset": dataset,
            "datasets": datasets,
            "action": "evaluate_on_dataset",
            "selected": [str(d.pk) for d in datasets],
            "action_checkbox_name": ACTION_CHECKBOX_NAME,
        }

        # ------------------------------------------------- step 1: model source
        model_source = request.POST.get("model_source") or ""
        if (model_source not in dict(inference_form.MODEL_SOURCE_CHOICES)
                and model_source != vlm_alerting.VLM):
            if request.POST.get("configure") or request.POST.get("apply"):
                self.message_user(request, "Choose which kind of model to evaluate.",
                                  level=messages.WARNING)
            step = inference_form.source_step_context()
            step["model_source_choices"] = [*step["model_source_choices"],
                                            vlm_alerting.CHOICE]
            return TemplateResponse(
                request, "admin/fleet/dataset_eval_source.html", {
                    **base_context,
                    "title": title,
                    **step,
                    "vlm_count": len(vlm_alerting.model_choices()),
                })

        if model_source == vlm_alerting.VLM:
            return self._dataset_vlm_eval(request, datasets, base_context, title)

        # ------------------------------------------------------- step 2: submit
        if request.POST.get("apply"):
            queued, error = self._queue_dataset_eval(request, datasets, model_source)
            if error:
                self.message_user(request, error, level=messages.WARNING)
            else:
                self.message_user(request, queued)
                return redirect(reverse("admin:eval_pipelines_combinedeval_changelist"))

        # ------------------------------------------ step 2: render the full form
        from training.models import EvalRun
        from training.services import config_gen

        # The dataset's own class names, so the "Check classes" block can render
        # one row per class before anything is fetched. A dataset with no
        # classes.txt renders the block empty and says so rather than 500-ing a
        # form whose other half is still usable.
        try:
            dataset_class_names = config_gen.dataset_classes(dataset)
        except OSError:
            dataset_class_names = []

        model_ctx = inference_form.model_context(model_source, request.POST)
        from training.node_actions import run_on_context

        context = {
            **base_context,
            **run_on_context(pool=True),
            "title": title,
            **model_ctx,
            **inference_form.pipeline_context(),
            "values": _dataset_eval_form_values(model_ctx["defaults"], request.POST),
            "annotators": Annotator.objects.filter(
                status=Annotator.ACTIVE).order_by("username"),
            "label_source_choices": EvalRun._meta.get_field("label_source").choices,
            "images_dir": str(lsapi.image_source_dir(directory))
                          if directory.is_dir() else str(directory),
            "visible_to_trainer": dataset_inference.visible_to_trainer(directory),
            "shared_data_root": str(dataset_inference.shared_data_root()),
            "class_sync_url": reverse("class-sync"),
            "dataset_class_names": dataset_class_names,
        }
        # The dataset is fixed here, but label_source/annotator are not -- and
        # they are what decides which tag answers a later Tag analytics page
        # finds -- so the panel is rendered for the current values and then kept
        # in step by the same JS the model-side form uses.
        values = context["values"]
        context["availability"] = tag_availability.availability(
            dataset,
            values.get("label_source") or EvalRun.SOURCE,
            Annotator.objects.filter(pk=values.get("annotator") or None).first(),
            values.get("explicit_labels_path") or "",
        )
        context["tag_availability_url"] = reverse("dataset-tags")
        return TemplateResponse(request, "admin/fleet/dataset_eval.html", context)

    def _dataset_vlm_eval(self, request, datasets, base_context, title):
        """Step 2 for a VLM: the model, the alert prompt, how many images.

        A VLM draws no boxes, so there is no mAP to compute and no EvalRun to
        make. Each dataset gets a graded :class:`vlm.models.VlmDatasetRun`
        instead: an image *alerts* when the answer names one of the dataset's
        classes (:mod:`vlm.services.alerting`), and the run's report scores that
        against the label files — per class, and as an alerter overall.
        """
        from vlm import jobs as vlm_jobs
        from vlm.models import VlmDatasetRun
        from vlm.services import dataset_runner, grading

        dataset = datasets[0]
        try:
            classes = dataset_runner.read_classes(dataset_runner.dataset_dir(dataset.name))
        except RuntimeError:
            classes = []

        from training.node_actions import node_from_form, run_on_context

        if request.POST.get("apply"):
            node, error = node_from_form(request)
            form = None
            if error is None:
                form, error = vlm_alerting.parse_form(request.POST)
            limit = inference_form.parse_float_in_range(
                request.POST.get("image_limit"), default=0, low=0, high=10**9)
            if error is None and (limit is None or limit != int(limit)):
                error = "Image limit must be 0 (all images) or a whole number."
            per_dataset = []
            for each in datasets if error is None else []:
                directory = dataset_runner.dataset_dir(each.name)
                if not directory.is_dir():
                    error = f"{each.name}: no directory at {directory}."
                    break
                if not dataset_runner.select_images(directory, 0):
                    error = f"{each.name}: no images under {directory}."
                    break
                try:
                    each_classes = dataset_runner.read_classes(directory)
                except RuntimeError as exc:
                    error = str(exc)
                    break
                if not each_classes:
                    error = (f"{each.name} has no classes.txt, so there are no class "
                             f"names for an answer to alert on.")
                    break
                if not datasets_svc.detect_labels(each, persist=False):
                    error = f"{each.name} has no labels/ folder — nothing to score against."
                    break
                per_dataset.append((each, each_classes))
            if error:
                self.message_user(request, error, level=messages.WARNING)
            else:
                model = form["model"]
                runs = []
                for each, each_classes in per_dataset:
                    run = VlmDatasetRun.objects.create(
                        dataset=each,
                        dataset_name_snapshot=each.name,
                        vlm_model=model,
                        model_config_snapshot=model.config(),
                        prompt_snapshot=form["prompt"],
                        model_label_snapshot=model.name,
                        image_limit=int(limit),
                        grade=True,
                        negation_aware=form["negation"],
                        classes_snapshot=each_classes,
                        alias_map=grading.default_alias_map(each_classes),
                        node=node,
                        status=VlmDatasetRun.QUEUED,
                    )
                    _queue().enqueue(vlm_jobs.run_vlm_on_dataset, run.pk,
                                     job_timeout=vlm_jobs.VLM_JOB_TIMEOUT)
                    runs.append(run)
                self.message_user(
                    request,
                    f"VLM alerting eval queued: {model.name} on "
                    f"{', '.join(d.name for d, _ in per_dataset)} "
                    f"{f'(build node {node.name}) ' if node else ''}"
                    f"(run{'s' if len(runs) > 1 else ''} "
                    f"{', '.join(f'#{r.pk}' for r in runs)}).")
                if len(runs) == 1:
                    return redirect(reverse("admin:vlm_vlmdatasetrun_report")
                                    + f"?run={runs[0].pk}")
                return redirect(reverse("admin:vlm_vlmdatasetrun_changelist"))

        choices = vlm_alerting.model_choices()
        selected = request.POST.get("vlm_model") or ""
        if not selected:
            cached = [m for m, ok in choices if ok]
            selected = str(cached[0].pk) if cached else ""
        return TemplateResponse(request, "admin/vlm/eval_vlm.html", {
            **base_context,
            "title": title,
            "subject": (dataset.name if len(datasets) == 1
                        else f"{len(datasets)} test sets"),
            "unit": "image",
            "classes": classes,
            "vlm_choices": choices,
            "selected_vlm": selected,
            "vlm_prompt": request.POST.get("vlm_prompt")
                          or vlm_alerting.default_prompt(classes),
            "negation_aware": bool(request.POST.get("negation_aware")),
            "image_limit": request.POST.get("image_limit") or "0",
            **run_on_context(),
            "values": {"run_on": request.POST.get("run_on") or ""},
        })

    def _queue_dataset_eval(self, request, datasets, model_source):
        """Validate the step-2 POST, create one eval row per dataset and enqueue them.

        Returns ``(message, None)`` once the job is queued, or ``(None, message)``
        on the first problem found, so the caller can re-render with a warning.
        Every dataset is checked, and every request written, before anything is
        queued: one set that cannot be evaluated refuses the whole request rather
        than leaving half a test-set group behind.

        Which *kind* of eval is decided by the pipeline, exactly as the Models
        tab decides it: raw (no chachak pipeline) is a base
        :class:`~training.models.EvalRun`, anything else a
        :class:`~eval_pipelines.models.PipelineEvalRun`. For a bundle the
        pipeline is not the form's to choose — it is read back out of the
        manifest here, so an operator who never pressed "Sync bundle" still gets
        the geometry the bundle ships rather than a raw eval of a model that was
        tuned for tiling.
        """
        from eval_pipelines.models import PipelineEvalRun
        from training.models import EvalRun
        from training.node_actions import pin_from_form
        from training.services import bundles, config_gen, scheduler, test_sets

        pin, error = pin_from_form(request)
        if error:
            return None, error
        model_fields, error = inference_form.parse_model_source(request.POST, model_source)
        if error:
            return None, error
        knobs, error = inference_form.parse_pipeline_fields(request.POST)
        if error:
            return None, error

        map_score_threshold = inference_form.parse_float_in_range(
            request.POST.get("map_score_threshold"), default=0.001, low=0.0, high=1.0)
        if map_score_threshold is None:
            return None, "mAP confidence floor must be between 0 and 1."

        label_source = request.POST.get("label_source") or EvalRun.SOURCE
        annotator = Annotator.objects.filter(pk=request.POST.get("annotator") or None).first()
        explicit = (request.POST.get("explicit_labels_path") or "").strip()
        if label_source == EvalRun.ANNOTATOR and annotator is None:
            return None, "Pick an annotator for 'annotator output'."
        if label_source == EvalRun.EXPLICIT and not explicit:
            return None, "Give a labels path for 'explicit path'."
        if label_source == EvalRun.EXPLICIT and len(datasets) > 1:
            return None, ("An explicit labels path is one dataset's labels — select a "
                          "single dataset for it, or use source labels / annotator "
                          "output for several.")

        class_maps = {}
        for dataset in datasets:
            error = self._check_eval_dataset(
                request, dataset, label_source, annotator, explicit, class_maps)
            if error:
                return None, error

        # A bundle's geometry is the bundle's, not the form's — the server-side
        # half of the locked fields on the page, re-read from the manifest so a
        # stale page (or one whose "Sync bundle" was never pressed) still
        # evaluates what the bundle actually says today.
        if model_source == inference_form.BUNDLE:
            defaults = bundles.pipeline_defaults(model_fields["bundle_path"])
            if defaults is None:
                return None, (f"{model_fields['bundle_path']}: cannot read the bundle's "
                              "pipeline.json, so there is no geometry to evaluate with.")
            knobs.update(bundles.geometry(defaults))

        pipeline = knobs.pop("pipeline")
        common = dict(
            label_source=label_source,
            annotator=annotator,
            explicit_labels_path=explicit,
            map_score_threshold=map_score_threshold,
            score_threshold=knobs.pop("score_threshold"),
            model_source=model_source,
            **model_fields,
        )

        if pipeline != inference_form.RAW and knobs.get("detector_expand_ratio") is None:
            # Non-null on the row but optional on the form, so a blank field
            # means the model's default rather than a null write.
            knobs["detector_expand_ratio"] = (
                PipelineEvalRun._meta.get_field("detector_expand_ratio").get_default())

        group = test_sets.new_group(len(datasets))
        created = []
        for dataset in datasets:
            if pipeline == inference_form.RAW:
                # A base eval has no geometry columns at all: raw means the whole
                # image goes straight to the model, and parse_pipeline_fields has
                # already blanked every knob that implies otherwise.
                eval_obj = EvalRun(dataset=dataset, class_map=class_maps[dataset.pk],
                                   test_group=group, **common)
            else:
                eval_obj = PipelineEvalRun(dataset=dataset, class_map=class_maps[dataset.pk],
                                           test_group=group, pipeline=pipeline,
                                           **common, **knobs)
            eval_obj.model_label_snapshot = eval_obj.model_label()
            eval_obj.save()
            created.append(eval_obj)
            try:
                if isinstance(eval_obj, EvalRun):
                    config_gen.write_eval_request(eval_obj)
                else:
                    config_gen.write_pipeline_request(eval_obj)
            except (ValueError, FileNotFoundError, RuntimeError, OSError) as exc:
                for done in created:
                    done.delete()
                return None, f"Cannot build the eval request for {dataset.name}: {exc}"

        # Each eval is its own GPU-pool job: they run side by side on free GPUs.
        for eval_obj in created:
            scheduler.submit(eval_obj, pin=pin)

        first = created[0]
        label = ("Eval" if isinstance(first, EvalRun)
                 else f"Pipeline eval ({pipeline})")
        ids = ", ".join(f"#{row.pk}" for row in created)
        names = ", ".join(d.name for d in datasets)
        return (f"{label} {ids} queued for {first.model_label()} on {names}."
                + (" Tag analytics on any of them compares the test sets."
                   if group else ""), None)

    def _check_eval_dataset(self, request, dataset, label_source, annotator, explicit,
                            class_maps):
        """One dataset's half of :meth:`_queue_dataset_eval`'s checks.

        Returns an error message, or None after recording the dataset's class map
        in ``class_maps`` (keyed by pk). The posted map is keyed by class name, so
        with several datasets each takes the entries for the classes it has.
        """
        from training.services import class_sync, config_gen

        directory = dataset_inference.dataset_dir(dataset.name)
        if not directory.is_dir():
            return f"{dataset.name}: no dataset directory at {directory}."
        if not dataset_inference.visible_to_trainer(directory):
            return (
                f"{directory} is outside {dataset_inference.shared_data_root()}, which "
                f"is the only tree the trainer can open — images are handed to it as "
                f"paths, not copied. Move the dataset under the data root (or point "
                f"source_dir there) to evaluate on it."
            )

        # Where the ground truth will come from, checked here rather than left
        # to fail in the trainer: a missing labels directory is the ordinary case
        # of an annotator who never synced, and "eval #12 errored" half an hour
        # later is a worse way to learn it. A "no labels" source resolves to None
        # and is left alone — that run legitimately scores nothing and only
        # writes predictions.
        try:
            labels = config_gen.resolve_label_dir(
                dataset, label_source, annotator, explicit)
        except ValueError as exc:
            return str(exc)
        if labels is not None and not Path(labels).is_dir():
            return (f"{dataset.name}: no labels directory at {labels} — there "
                    "is nothing to score against.")

        # The optional class map from the "Check classes" block, read only once
        # the dataset itself has checked out. Absent — the operator never pressed
        # the button — is an empty map, which scores the dataset's own classes
        # exactly as every eval did before that block existed. A dataset with no
        # classes.txt can't have produced a map either, so it degrades to that
        # same empty map rather than failing a form whose other half is fine.
        try:
            names = config_gen.dataset_classes(dataset)
        except OSError:
            names = []
        class_map, error = class_sync.parse_posted(request.POST, names)
        if error:
            return f"{dataset.name}: {error}"
        class_maps[dataset.pk] = class_map
        return None

    @admin.action(description="Merge selected datasets into a new dataset…")
    def merge_selected(self, request, queryset):
        datasets = sorted(queryset, key=lambda d: d.name)
        if len(datasets) < 2:
            self.message_user(request, "Select at least two datasets to merge.", level=messages.WARNING)
            return None

        if request.POST.get("apply"):
            new_name = (request.POST.get("new_name") or "").strip()
            # The form marks that it sent a class pick, so ticking nothing is
            # "keep nothing" (refused), not "keep the default".
            classes = request.POST.getlist("classes") if request.POST.get("pick_classes") else None
            try:
                _common, _dropped, tools = merge_svc.compute_intersection(datasets)
                kept, _dropped = merge_svc.resolve_classes(datasets, classes)
            except Exception as exc:
                self.message_user(request, f"Cannot merge: {exc}", level=messages.ERROR)
                return None
            if not new_name:
                self.message_user(request, "Enter a name for the merged dataset.", level=messages.WARNING)
                return None
            if Dataset.objects.filter(name=new_name).exists():
                self.message_user(request, f"A dataset named {new_name!r} already exists.", level=messages.ERROR)
                return None
            if not kept:
                text = ("Pick at least one class to keep." if classes is not None
                        else "The selected datasets share no common class names.")
                self.message_user(request, text, level=messages.ERROR)
                return None
            if not tools:
                self.message_user(request, "The selected datasets share no common labeling tools.", level=messages.ERROR)
                return None
            _queue().enqueue(jobs.merge_datasets, [d.id for d in datasets], new_name, classes)
            self.message_user(
                request,
                f"Merge queued — dataset {new_name!r} will appear here when the worker finishes.",
            )
            return None

        try:
            kept, dropped, tools = merge_svc.compute_intersection(datasets)
            coverage = merge_svc.class_coverage(datasets)
        except Exception as exc:
            self.message_user(request, f"Cannot merge: {exc}", level=messages.ERROR)
            return None
        for row in coverage:
            row["common"] = row["name"] in kept
        cloud = [d.name for d in datasets if d.storage_type != Dataset.LOCAL]
        # Annotate each row with a fresh labels check so the preview can say whose
        # annotations will be carried over and remapped (vs. images only).
        for d in datasets:
            d.will_carry_labels = datasets_svc.detect_labels(d, persist=False)
        any_labeled = any(d.will_carry_labels for d in datasets)
        context = {
            **self.admin_site.each_context(request),
            "title": "Merge datasets",
            "datasets": datasets,
            "kept": kept,
            "dropped": dropped,
            "coverage": coverage,
            "tools": tools,
            "cloud": cloud,
            "any_labeled": any_labeled,
            "action": "merge_selected",
            "selected": [str(d.pk) for d in datasets],
            "action_checkbox_name": ACTION_CHECKBOX_NAME,
        }
        return TemplateResponse(request, "admin/fleet/merge_datasets.html", context)

    @admin.action(description="Merge into an existing dataset…")
    def append_to_dataset(self, request, queryset):
        """Add the selected datasets' images and labels to a dataset that already exists.

        Unlike "Merge datasets…" this keeps the target's row, classes and image
        names, so its evals stay attached and a re-run only predicts the new
        images. Runs on the worker; see :func:`merge.append_to_dataset`.
        """
        datasets = sorted(queryset, key=lambda d: d.name)
        if request.POST.get("apply"):
            target = Dataset.objects.filter(pk=request.POST.get("target")).first()
            if target is None:
                self.message_user(request, "Choose the dataset to merge into.", level=messages.WARNING)
                return None
            sources = [d for d in datasets if d.pk != target.pk]
            if not sources:
                self.message_user(request, "Select at least one dataset besides the target.",
                                  level=messages.WARNING)
                return None
            _queue().enqueue(jobs.append_to_dataset, target.pk, [d.pk for d in sources])
            self.message_user(
                request,
                f"Queued: adding {', '.join(d.name for d in sources)} to {target.name}. "
                "Its evals will show as stale; re-running them predicts only the new images.")
            return None

        selected = {d.pk for d in datasets}
        targets = [d for d in Dataset.objects.filter(storage_type=Dataset.LOCAL).order_by("name")
                   if d.pk not in selected]
        for d in datasets:
            d.will_carry_labels = datasets_svc.detect_labels(d, persist=False)
        context = {
            **self.admin_site.each_context(request),
            "title": "Merge into an existing dataset",
            "datasets": datasets,
            "targets": targets,
            "chosen_target": request.POST.get("target") or "",
            "action": "append_to_dataset",
            "selected": [str(d.pk) for d in datasets],
            "action_checkbox_name": ACTION_CHECKBOX_NAME,
        }
        return TemplateResponse(request, "admin/fleet/append_to_dataset.html", context)

    @admin.action(description="Fill image sources from merge filenames…")
    def fill_image_sources(self, request, queryset):
        """Give a dataset merged before references existed its references.

        Only images with no reference are touched -- a set one, by a merge or
        by hand, is never overwritten.
        """
        datasets = sorted({d.name for d in queryset})
        if request.POST.get("apply"):
            accept_unknown = bool(request.POST.get("accept_unknown"))
            for name in datasets:
                try:
                    result = image_sources.backfill_from_filenames(
                        name, accept_unknown=accept_unknown)
                except OSError as exc:
                    self.message_user(request, f"{name}: {exc}", level=messages.ERROR)
                    continue
                text = (f"{name}: filled {result['filled']}, already set "
                        f"{result['already_set']}, unresolved {result['unresolved']}")
                if result["unresolved_examples"]:
                    text += " (e.g. " + ", ".join(result["unresolved_examples"]) + ")"
                self.message_user(request, text,
                                  level=messages.WARNING if result["unresolved"] else messages.SUCCESS)
            return None
        return TemplateResponse(request, "admin/fleet/image_sources_form.html", {
            **self.admin_site.each_context(request),
            "title": "Fill image sources from merge filenames",
            "intro": "A merged image is named <source>__<image>. For every image in these datasets "
                     "that has no source reference yet, read its source (and, for a re-merged image, "
                     "its whole chain) off that prefix.",
            "help": "Images that already have a reference are left exactly as they are.",
            "items": datasets, "ask_unknown": True, "submit_label": "Fill references",
            "action": "fill_image_sources", "selected": [str(d.pk) for d in queryset],
            "action_checkbox_name": ACTION_CHECKBOX_NAME,
        })

    @admin.action(description="Restore image-source rows from disk")
    def rebuild_image_source_rows(self, request, queryset):
        for name in sorted({d.name for d in queryset}):
            count = image_sources.rebuild_rows(name)
            self.message_user(request, f"{name}: {count} image-source row(s) restored from "
                                       f"{image_sources.FILENAME}.")

    @admin.action(description="Split into two datasets by percentage…")
    def split_selected(self, request, queryset):
        datasets = list(queryset)
        if len(datasets) != 1:
            self.message_user(request, "Select exactly one dataset to split.", level=messages.WARNING)
            return None
        dataset = datasets[0]

        if request.POST.get("apply"):
            left_name = (request.POST.get("left_name") or "").strip()
            right_name = (request.POST.get("right_name") or "").strip()
            try:
                left_percent = int(request.POST.get("left_percent", ""))
            except ValueError:
                left_percent = -1
            shuffle = bool(request.POST.get("shuffle"))
            if not left_name or not right_name:
                self.message_user(request, "Enter a name for both split datasets.", level=messages.WARNING)
                return None
            if not 1 <= left_percent <= 99:
                self.message_user(request, "Split percentage must be between 1 and 99.", level=messages.WARNING)
                return None
            for name in (left_name, right_name):
                if Dataset.objects.filter(name=name).exists():
                    self.message_user(request, f"A dataset named {name!r} already exists.", level=messages.ERROR)
                    return None
            if left_name == right_name:
                self.message_user(request, "The two split dataset names must differ.", level=messages.ERROR)
                return None
            _queue().enqueue(
                jobs.split_dataset, dataset.id, left_name, right_name, left_percent, shuffle=shuffle
            )
            self.message_user(
                request,
                f"Split queued — {left_name!r} and {right_name!r} will appear here when the worker "
                f"finishes, and {dataset.name!r} will be removed.",
            )
            return None

        if dataset.storage_type != Dataset.LOCAL:
            self.message_user(request, "Split supports local-storage datasets only.", level=messages.ERROR)
            return None
        try:
            image_count = split_svc.dataset_image_count(dataset)
        except (FileNotFoundError, RuntimeError) as exc:
            self.message_user(request, f"Cannot split: {exc}", level=messages.ERROR)
            return None
        if not image_count:
            self.message_user(request, f"{dataset.name!r} has no images to split.", level=messages.ERROR)
            return None

        context = {
            **self.admin_site.each_context(request),
            "title": "Split dataset",
            "dataset": dataset,
            "image_count": image_count,
            "has_labels": datasets_svc.detect_labels(dataset, persist=False),
            "action": "split_selected",
            "selected": [str(dataset.pk)],
            "action_checkbox_name": ACTION_CHECKBOX_NAME,
        }
        return TemplateResponse(request, "admin/fleet/split_dataset.html", context)

    @admin.action(description="Analyze labeled dataset(s) — class distribution…")
    def analyze_selected(self, request, queryset):
        reports = []
        skipped = []
        for dataset in sorted(queryset, key=lambda d: d.name):
            # Refresh the flag from disk so labels added after the row was created
            # are still recognised; analytics needs a source labels/ folder.
            if not datasets_svc.detect_labels(dataset, persist=False):
                skipped.append(dataset.name)
                continue
            try:
                reports.append(analytics_svc.analyze_dataset(dataset))
            except (FileNotFoundError, RuntimeError) as exc:
                self.message_user(request, f"{dataset.name}: {exc}", level=messages.ERROR)

        if skipped:
            self.message_user(
                request,
                "Skipped unlabeled dataset(s) (no source labels/ folder): "
                + ", ".join(skipped),
                level=messages.WARNING,
            )
        if not reports:
            return None

        context = {
            **self.admin_site.each_context(request),
            "title": "Dataset analytics",
            "reports": reports,
            "selected": [str(report["dataset"].pk) for report in reports],
            "action": "analyze_selected",
            "action_checkbox_name": ACTION_CHECKBOX_NAME,
        }
        return TemplateResponse(request, "admin/fleet/dataset_analytics.html", context)

    @admin.action(description="Check for duplicate images in selected dataset(s)…")
    def check_duplicate_images(self, request, queryset):
        """Find duplicate/near-duplicate images *within* each selected dataset.

        This used to be one of the checks in ``analyze_selected``, but it is the
        only one that hashes image bytes rather than reading label files — on a
        large dataset it dominated the runtime of a report operators otherwise
        wanted to run often, so it lives on its own action.

        Images are matched by file MD5 and an 8x8 difference hash, and each
        match is shown as a similarity percentage. Every pair down to
        ``overlap_svc.MIN_SIMILARITY`` goes to the page, whose per-dataset
        slider regroups them in the browser; the threshold it is left at is
        posted with the prune. Runs synchronously (disk I/O, not model
        inference), so a big dataset can take a minute or two. Pruning keeps the
        alphabetically first image of each group and is enqueued as an rq job,
        which re-hashes on the worker rather than trusting this report.
        """
        datasets = sorted(queryset, key=lambda d: d.name)
        if not datasets:
            return None

        cloud = [d.name for d in datasets if d.storage_type != Dataset.LOCAL]
        if cloud:
            self.message_user(
                request,
                "Duplicate checking only supports local-storage datasets: " + ", ".join(cloud),
                level=messages.ERROR,
            )
            return None

        if request.POST.get("apply"):
            prune_ids = {str(pk) for pk in request.POST.getlist("prune")}
            targets = [d for d in datasets if str(d.pk) in prune_ids and not d.dup_keep]
            if not targets:
                self.message_user(request, "Select at least one dataset to prune from.",
                                  level=messages.WARNING)
                return None
            queued = []
            for dataset in targets:
                threshold = _posted_similarity(request, dataset.pk)
                _queue().enqueue(
                    jobs.prune_intra_duplicates, dataset.id, threshold,
                    job_timeout=jobs.PRUNE_INTRA_DUPLICATES_JOB_TIMEOUT,
                )
                queued.append(f"{dataset.name} (≥{threshold:g}% similar)")
            self.message_user(
                request,
                f"Prune queued for {', '.join(queued)} — re-hashes each dataset and "
                "deletes the extra copies on the worker; check /django-rq/ for progress and the "
                "backup dir once it finishes.",
            )
            return None

        reports = []
        for dataset in datasets:
            try:
                reports.append(overlap_svc.find_intra_duplicates(
                    dataset, report_similarity=overlap_svc.MIN_SIMILARITY))
            except (FileNotFoundError, RuntimeError) as exc:
                self.message_user(request, f"{dataset.name}: {exc}", level=messages.ERROR)
        if not reports:
            return None

        context = {
            **self.admin_site.each_context(request),
            "title": "Duplicate images",
            "reports": [
                {
                    **report,
                    "groups": [{"keep": group[0], "extras": group[1:]} for group in report["groups"]],
                    "pair_data": overlap_svc.duplicate_levels(report),
                    "pair_data_id": f"dup-pairs-{report['dataset'].pk}",
                }
                for report in reports
            ],
            "min_similarity": overlap_svc.MIN_SIMILARITY,
            "default_similarity": overlap_svc.DEFAULT_SIMILARITY,
            # The resolve grid's image endpoint, so each listed image can show
            # a thumbnail and open full size on click.
            "image_url": reverse("admin:fleet_dataset_overlap_image"),
            "thumb_width": _DUP_THUMB_WIDTH,
            "action": "check_duplicate_images",
            "selected": [str(report["dataset"].pk) for report in reports],
            "action_checkbox_name": ACTION_CHECKBOX_NAME,
            # The page this form was posted from — the changelist in whatever
            # folder it was in, or a dataset's duplicates page — since the
            # form posts back to the same URL, query string and all.
            "back_url": request.get_full_path(),
        }
        return TemplateResponse(request, "admin/fleet/dataset_duplicates.html", context)

    @admin.action(description="Check for overlapping images…")
    def check_overlapping_images(self, request, queryset):
        """Find images duplicated across the selected datasets, and resolve them.

        Every image is matched by file MD5 (byte-identical copies) and, failing
        that, by an 8x8 difference hash (the same photo re-exported at a
        different size/compression — the common case for datasets pulled
        through Roboflow/Kaggle more than once). Runs synchronously like
        ``analyze_selected`` — it's disk I/O, not model inference — so large
        datasets can take a minute or two.

        The findings are shown twice over. First a table per dataset pair: which
        image matched which, unchanged from what this action has always
        reported. Then a *resolve* section that regroups those matches into one
        card per picture listing every copy of it, with the survivor picked per
        copy and bulk buttons for the usual "keep everything from this one"
        answer. The regrouping is the point — a near-duplicate matches several
        images on the other side, so pair rows let an operator make
        contradictory choices about the same file, while a group has exactly one
        survivor by construction (see ``overlap.group_overlaps``).

        Pruning is enqueued as an rq job: backing up and deleting thousands of
        full-resolution frames outruns the request timeout on its own. Unlike
        the whole-dataset prunes it does *not* re-hash on the worker — the
        operator's per-copy choice is the input, and re-deriving it would throw
        that choice away.
        """
        datasets = sorted(queryset, key=lambda d: d.name)
        if len(datasets) < 2:
            self.message_user(request, "Select at least two datasets to check for overlaps.", level=messages.WARNING)
            return None

        cloud = [d.name for d in datasets if d.storage_type != Dataset.LOCAL]
        if cloud:
            self.message_user(
                request,
                "Overlap checking only supports local-storage datasets: " + ", ".join(cloud),
                level=messages.ERROR,
            )
            return None

        if request.POST.get("apply"):
            return self._queue_overlap_prune(request)

        # Dataset.name isn't unique at the DB level (two sections may each hold a
        # row for the same folder), and every path here is source_root()/name —
        # so two such rows are the *same files* and would show up as overlapping
        # copies of each other. Pruning "one of them" would delete the other's
        # images out from under it, so say so rather than let it happen quietly.
        counts = Counter(dataset.name for dataset in datasets)
        shared = sorted(name for name, rows in counts.items() if rows > 1)
        if shared:
            self.message_user(
                request,
                "Selected more than one dataset row pointing at the same folder ("
                + ", ".join(shared) + ") — they share their images on disk, so every "
                "image will look overlapping and pruning either row deletes the same files. "
                "Deselect the duplicates.",
                level=messages.ERROR,
            )
            return None

        try:
            prints = {d.pk: overlap_svc.fingerprint_dataset(d) for d in datasets}
        except (FileNotFoundError, NotADirectoryError) as exc:
            self.message_user(request, f"Could not read a dataset's images: {exc}",
                              level=messages.ERROR)
            return None

        reports = overlap_svc.find_overlaps(datasets, prints)
        grouped = overlap_svc.group_overlaps(datasets, prints)
        listed = grouped["groups"][:_OVERLAP_MAX_CARDS]
        context = {
            **self.admin_site.each_context(request),
            "title": "Overlapping images",
            "datasets": datasets,
            "reports": reports,
            "grouped": grouped,
            # Only the cards the page will actually render, numbered for the
            # "group N had no copy kept" error the prune handler can raise.
            "resolve_groups": [
                {**group, "number": number}
                for number, group in enumerate(listed, start=1)
            ],
            "hidden_group_count": len(grouped["groups"]) - len(listed),
            "max_cards": _OVERLAP_MAX_CARDS,
            "thumb_url": reverse("admin:fleet_dataset_overlap_image"),
            "preview_url": reverse("admin:fleet_dataset_overlap_preview"),
            "thumb_width": _OVERLAP_THUMB_WIDTH,
            "action": "check_overlapping_images",
            # The dataset whose duplicates page this was opened from, if any —
            # its "Prune only from" button is listed first.
            "origin": request.POST.get("origin", ""),
            "selected": [str(d.pk) for d in datasets],
            "action_checkbox_name": ACTION_CHECKBOX_NAME,
            "back_url": request.get_full_path(),  # see check_duplicate_images
        }
        return TemplateResponse(request, "admin/fleet/dataset_overlaps.html", context)

    # ---------------------------------------------------------- overlap resolve
    @staticmethod
    def _posted_overlap_groups(request) -> list[dict]:
        """The resolve form's groups and choices, as ``{kind, tokens, delete}``.

        The whole decision travels in ONE field, assembled by the page's script,
        for two reasons. It has to travel at all — recomputing the groups here
        would mean fingerprinting every image again (the most expensive thing in
        this module) to answer a *different* question: what overlaps right now,
        not what the operator was looking at when they chose. And it has to be
        one field rather than a hidden input plus a radio pair per copy, because
        that shape hits Django's 1000-field ``DATA_UPLOAD_MAX_NUMBER_FIELDS``
        ceiling at a couple of hundred groups — well inside the range this
        section exists to handle.

        Anything malformed is dropped rather than raising: the field is rebuilt
        from scratch on every submit, so a bad one means a bug on the page, and
        the caller's "nothing to prune" path is the safe answer. Tokens are
        validated against the datasets' own image listings at deletion time.
        """
        try:
            payload = json.loads(request.POST.get("selection") or "{}")
            raw_groups = payload["groups"]
        except (TypeError, ValueError, KeyError):
            return []

        groups = []
        for entry in raw_groups if isinstance(raw_groups, list) else ():
            try:
                tokens = [str(token) for token in entry["tokens"]]
                deleting = {str(token) for token in entry.get("delete", ())}
            except (TypeError, ValueError, KeyError):
                continue
            if tokens:
                groups.append({
                    "kind": str(entry.get("kind", "near")),
                    "tokens": tokens,
                    "delete": [token for token in tokens if token in deleting],
                })
        return groups

    def _queue_overlap_prune(self, request):
        """Validate the resolve form's per-copy choices and enqueue the deletion."""
        groups = self._posted_overlap_groups(request)
        if not groups:
            self.message_user(request, "Nothing to prune — the form carried no duplicate groups.",
                              level=messages.WARNING)
            return None

        # Copies in a dataset marked "keep as is" are never deleted — dropped
        # before the survivor check, so such a copy counts as the survivor.
        kept = {str(pk) for pk in Dataset.objects.filter(dup_keep=True).values_list("pk", flat=True)}
        spared = 0
        for group in groups:
            delete = [t for t in group["delete"] if t.partition(":")[0] not in kept]
            spared += len(group["delete"]) - len(delete)
            group["delete"] = delete
        if spared:
            self.message_user(
                request,
                f"Skipped {spared} cop{'y' if spared == 1 else 'ies'} in dataset(s) kept as is.",
                level=messages.WARNING,
            )

        doomed: dict[int, list[str]] = {}
        wiped = []
        for number, group in enumerate(groups, start=1):
            if len(group["delete"]) == len(group["tokens"]):
                wiped.append(number)
                continue
            for token in group["delete"]:
                pk, _, name = token.partition(":")
                if pk.isdigit() and name:
                    doomed.setdefault(int(pk), []).append(name)

        # Every group must keep a survivor: the point of the action is to
        # de-duplicate, never to lose the picture from every dataset at once.
        if wiped:
            numbers = ", ".join(str(n) for n in wiped[:10])
            self.message_user(
                request,
                f"Nothing was pruned: group{'' if len(wiped) == 1 else 's'} {numbers}"
                + (" …" if len(wiped) > 10 else "")
                + " had every copy marked for deletion. Keep one copy per group and resubmit.",
                level=messages.ERROR,
            )
            return None
        if not doomed:
            self.message_user(request, "Nothing selected for deletion.", level=messages.WARNING)
            return None

        total = sum(len(names) for names in doomed.values())
        _queue().enqueue(
            jobs.prune_overlap_selection, doomed,
            job_timeout=jobs.PRUNE_OVERLAP_SELECTION_JOB_TIMEOUT,
        )
        self.message_user(
            request,
            f"Prune queued for {total} image{'' if total == 1 else 's'} across "
            f"{len(doomed)} dataset{'' if len(doomed) == 1 else 's'} — each image and its label "
            "file is copied into the backup dir before deletion; check /django-rq/ for progress.",
        )
        return None

    def overlap_preview_view(self, request):
        """Full-screen pager over the duplicate groups, one group per step.

        Reached by submitting the resolve form to this URL, so it inherits the
        exact groups on screen for free — no query string long enough to hold
        them, and no second fingerprinting pass. That also means it is POST-only
        and not bookmarkable, which is fine for a look-before-you-delete view.
        """
        if request.method != "POST":
            raise Http404("the overlap preview opens from the overlap report")

        groups = self._posted_overlap_groups(request)
        names = {}
        for token in (token for group in groups for token in group["tokens"]):
            pk, _, _name = token.partition(":")
            if pk.isdigit():
                names[int(pk)] = None
        for dataset in Dataset.objects.filter(pk__in=list(names)):
            names[dataset.pk] = dataset.name

        payload = []
        for group in groups:
            copies = []
            for token in group["tokens"]:
                pk, _, name = token.partition(":")
                if not pk.isdigit() or not name:
                    continue
                copies.append({"dataset": int(pk), "dataset_name": names.get(int(pk)) or "?",
                               "name": name})
            if copies:
                payload.append({"kind": group["kind"], "copies": copies})

        context = {
            **self.admin_site.each_context(request),
            "title": "Preview overlapping images",
            "groups_payload": payload,
            "group_count": len(payload),
            "image_url": reverse("admin:fleet_dataset_overlap_image"),
            "thumb_width": _OVERLAP_THUMB_WIDTH,
        }
        return TemplateResponse(request, "admin/fleet/dataset_overlap_viewer.html", context)

    def overlap_image(self, request):
        """Stream one dataset image by filename, downscaled when ``?w=`` is given.

        Addressed by name, not by the label viewer's ``?index=``: a prune shifts
        every index after the deleted file, and the resolve grid outlives the
        prune it queues. ``?w=`` matters for the grid specifically — a few
        hundred cards pulling 4K frames at full size is tens of gigabytes, so
        the thumbnails ask for a downscaled re-encode instead.
        """
        dataset = Dataset.objects.filter(pk=request.GET.get("dataset")).first()
        if dataset is None:
            raise Http404("unknown dataset")

        image = overlap_svc.resolve_dataset_image(
            lsapi.image_source_dir(source_root() / dataset.name), request.GET.get("name") or "")
        if image is None:
            raise Http404("unknown image")

        try:
            width = int(request.GET.get("w") or 0)
        except (TypeError, ValueError):
            raise Http404("bad width")
        if width <= 0:
            return FileResponse(open(image, "rb"))
        return _thumbnail_response(image, min(max(width, 32), 1024))

    # -------------------------------------------------------------- label preview
    @admin.action(description="Preview dataset labels…")
    def preview_labels(self, request, queryset):
        """Open the interactive label viewer for one dataset.

        Draws the on-disk annotations (source labels, an annotator's output, or an
        explicit path) on each image and lets the operator scroll through — no model,
        no inference. Like the model preview this persists nothing: on submit it just
        redirects to the viewer with the chosen label source as query params.
        """
        from training.models import ExperimentDataset

        if queryset.count() != 1:
            self.message_user(request, "Select exactly one dataset to preview.",
                              level=messages.WARNING)
            return None
        dataset = queryset.first()

        if request.POST.get("apply"):
            params = {
                "dataset": dataset.pk,
                "label_source": request.POST.get("label_source") or ExperimentDataset.SOURCE,
                "annotator": request.POST.get("annotator") or "",
                "explicit_labels_path": (request.POST.get("explicit_labels_path") or "").strip(),
            }
            query = urlencode({k: v for k, v in params.items() if v not in ("", None)})
            return redirect(reverse("admin:fleet_dataset_preview") + "?" + query)

        # Synced annotations land in target/<dataset>/<username>, not the source
        # labels/ folder, so a freshly synced dataset has no source labels yet.
        # Default to the first annotator with synced output in that case.
        annotators = Annotator.objects.filter(status=Annotator.ACTIVE).order_by("username")
        default_label_source = ExperimentDataset.SOURCE
        default_annotator = None
        if not datasets_svc.detect_labels(dataset, persist=False):
            default_annotator = next(
                (a for a in annotators
                 if any((target_root() / dataset.name / a.username).glob("*.txt"))),
                None)
            if default_annotator is not None:
                default_label_source = ExperimentDataset.ANNOTATOR

        context = {
            **self.admin_site.each_context(request),
            "title": f"Preview labels for {dataset.name}",
            "dataset": dataset,
            "annotators": annotators,
            "default_annotator": default_annotator,
            "label_source_choices": ExperimentDataset.LABEL_SOURCE_CHOICES,
            "default_label_source": default_label_source,
            "action": "preview_labels",
            "changelist_url": reverse(f"{self.admin_site.name}:fleet_dataset_changelist"),
            "selected": [str(dataset.pk)],
            "action_checkbox_name": ACTION_CHECKBOX_NAME,
        }
        return TemplateResponse(request, "admin/fleet/dataset_preview.html", context)

    @admin.action(description="Review labels and tags with a VLM…")
    def review_labels_with_vlm(self, request, queryset):
        """Ask a VLM for per-box / per-frame corrections to one dataset's labels.

        Reviews either the dataset's source labels or one annotator's labels
        (boxes, box tags, frame tags, and optionally missed boxes), and opens a
        review page where each proposal is kept, taken or overridden. Accepted
        ones go into the run's own "review" annotator label set; the reviewed
        labels are never changed. See ``vlm.services.label_corrections``.
        """
        from vlm import jobs as vlm_jobs
        from vlm.models import VlmCorrectionRun, VlmModel
        from vlm.services import label_review

        if queryset.count() != 1:
            self.message_user(request, "Select exactly one dataset to review.",
                              level=messages.WARNING)
            return None
        dataset = queryset.first()
        projects = list(dataset.projects.select_related("annotator")
                        .filter(ls_project_id__isnull=False))
        has_source = datasets_svc.detect_labels(dataset, persist=False)
        if not projects and not has_source:
            self.message_user(
                request, f"{dataset.name} has neither source labels nor a Label Studio "
                "project to review.", level=messages.WARNING)
            return None
        try:
            classes, tools = lsapi.parse_classes_file(source_root() / dataset.name / "classes.txt")
        except (FileNotFoundError, RuntimeError) as exc:
            self.message_user(request, f"{dataset.name}: {exc}", level=messages.ERROR)
            return None
        # New boxes are written as rectangles, which only a bbox tool can hold.
        boxes_allowed = bool({"bbox", "rectangle"} & set(tools))
        models = list(VlmModel.objects.order_by("name"))

        if request.POST.get("apply"):
            label_set = request.POST.get("label_set") or ""
            source = label_set == "source" and has_source
            project = next((p for p in projects if str(p.pk) == label_set), None)
            model = next((m for m in models if str(m.pk) == request.POST.get("model")), None)
            if (project is None and not source) or model is None:
                self.message_user(request, "Pick the labels to review and a model.",
                                  level=messages.WARNING)
                return None
            # Where the tag definitions are read from: the reviewed labels' own
            # sidecar names the tags they were actually answered against.
            origin = (datasets_svc.labels_source_dir(dataset) if source
                      else target_root() / dataset.name / project.annotator.username)
            try:
                limit = max(0, int(request.POST.get("image_limit") or 0))
            except ValueError:
                limit = 0
            propose_new = (bool(request.POST.get("propose_new_boxes")) and boxes_allowed
                           and model.family in label_review.GROUNDING_FAMILIES)
            run = VlmCorrectionRun.objects.create(
                dataset=dataset, dataset_name_snapshot=dataset.name,
                project=project,
                annotator_snapshot="source labels" if source else project.annotator.username,
                label_source=VlmCorrectionRun.SOURCE if source else VlmCorrectionRun.ANNOTATOR,
                vlm_model=model, model_label_snapshot=model.name,
                model_config_snapshot=model.config(),
                propose_new_boxes=propose_new, image_limit=limit,
                classes_snapshot=classes,
                tag_specs_snapshot=label_review.tag_specs(dataset, origin),
            )
            _queue().enqueue(vlm_jobs.run_label_corrections, run.pk,
                             job_timeout=vlm_jobs.VLM_JOB_TIMEOUT)
            return redirect(reverse("admin:vlm_vlmcorrectionrun_review") + f"?run={run.pk}")

        context = {
            **self.admin_site.each_context(request),
            "title": f"Review labels of {dataset.name} with a VLM",
            "dataset": dataset,
            "projects": projects,
            "has_source": has_source,
            "models": [{"pk": m.pk, "name": m.name,
                        "grounding": m.family in label_review.GROUNDING_FAMILIES}
                       for m in models],
            "classes": classes,
            "tag_specs": datasets_svc.dataset_tag_specs(dataset),
            "boxes_allowed": boxes_allowed,
            "action": "review_labels_with_vlm",
            "selected": [str(dataset.pk)],
            "action_checkbox_name": ACTION_CHECKBOX_NAME,
        }
        return TemplateResponse(request, "admin/fleet/review_labels_vlm.html", context)

    def preview_labels_view(self, request, pk):
        """Run the preview action for one dataset, reached from its name link.

        The action's form posts back to this same URL, so the "Open preview"
        submit lands here too and goes through the action unchanged.
        """
        queryset = self.get_queryset(request).filter(pk=pk)
        if not queryset.exists():
            raise Http404("unknown dataset")
        return self.preview_labels(request, queryset) or redirect(
            reverse(f"{self.admin_site.name}:fleet_dataset_changelist"))

    def get_urls(self):
        custom = [
            path("<int:pk>/preview-labels/", self.admin_site.admin_view(self.preview_labels_view),
                 name="fleet_dataset_preview_labels"),
            path("<int:pk>/consensus/", self.admin_site.admin_view(self.consensus_view),
                 name="fleet_dataset_consensus"),
            path("<int:pk>/consensus/promote/",
                 self.admin_site.admin_view(self.consensus_promote_view),
                 name="fleet_dataset_consensus_promote"),
            path("<int:pk>/label-backups/", self.admin_site.admin_view(self.label_backups_view),
                 name="fleet_dataset_label_backups"),
            path("dataset-preview/", self.admin_site.admin_view(self.preview_view),
                 name="fleet_dataset_preview"),
            path("dataset-preview/image/", self.admin_site.admin_view(self.preview_image),
                 name="fleet_dataset_preview_image"),
            path("dataset-preview/data/", self.admin_site.admin_view(self.preview_data),
                 name="fleet_dataset_preview_data"),
            path("dataset-quality/fix/", self.admin_site.admin_view(self.quality_fix),
                 name="fleet_dataset_quality_fix"),
            path("recheck-duplicates/", self.admin_site.admin_view(self.recheck_duplicates_view),
                 name="fleet_dataset_recheck_duplicates"),
            path("<int:pk>/duplicates/", self.admin_site.admin_view(self.duplicates_view),
                 name="fleet_dataset_duplicates"),
            path("dataset-overlaps/preview/", self.admin_site.admin_view(self.overlap_preview_view),
                 name="fleet_dataset_overlap_preview"),
            path("dataset-overlaps/image/", self.admin_site.admin_view(self.overlap_image),
                 name="fleet_dataset_overlap_image"),
        ]
        return custom + super().get_urls()

    def quality_fix(self, request):
        """Apply one source-label quality repair from the analytics page."""
        if request.method != "POST":
            return JsonResponse({"error": "POST required"}, status=405)

        dataset = Dataset.objects.filter(pk=request.POST.get("dataset_id")).first()
        if dataset is None:
            return JsonResponse({"error": "unknown dataset"}, status=400)

        issue = request.POST.get("issue") or ""
        action = request.POST.get("action") or None

        try:
            result = data_quality_solve.solve_dataset_quality(dataset, issue, action)
        except (FileNotFoundError, RuntimeError, ValueError) as exc:
            return JsonResponse({"error": str(exc)}, status=400)
        return JsonResponse(result)

    def preview_view(self, request):
        """Render the viewer shell; the browser pulls images + labels per index."""
        dataset = Dataset.objects.filter(pk=request.GET.get("dataset")).first()
        if dataset is None:
            raise Http404("preview requires ?dataset=")

        images = lsapi.list_dataset_images(source_root() / dataset.name)
        has_labels = _preview_label_dir(request, dataset) is not None

        context = {
            **self.admin_site.each_context(request),
            "title": f"Labels — {dataset.name}",
            "dataset": dataset,
            "image_count": len(images),
            "has_labels": has_labels,
            "tag_sets": list(dataset.tag_sets.all()),
            "tag_names": [t.name for t in dataset.annotation_tags()],
            "query": request.GET.urlencode(),
        }
        return TemplateResponse(request, "admin/fleet/dataset_preview_viewer.html", context)

    def preview_image(self, request):
        """Stream the raw bytes of the dataset image at ``?index=``."""
        dataset = Dataset.objects.filter(pk=request.GET.get("dataset")).first()
        if dataset is None:
            raise Http404("unknown dataset")
        images = lsapi.list_dataset_images(source_root() / dataset.name)
        index = _preview_bounded_index(request, len(images))
        return FileResponse(open(images[index], "rb"))

    def preview_data(self, request):
        """Return the label shapes for one image (no inference)."""
        from training.services import config_gen

        dataset = Dataset.objects.filter(pk=request.GET.get("dataset")).first()
        if dataset is None:
            return JsonResponse({"error": "unknown dataset"}, status=400)

        images = lsapi.list_dataset_images(source_root() / dataset.name)
        if not images:
            return JsonResponse({"error": "dataset has no images"}, status=400)
        index = _preview_bounded_index(request, len(images))
        image_path = images[index]
        dimensions = analytics_svc._image_dimensions(image_path)
        width, height = dimensions if dimensions is not None else (None, None)


        label_dir = _preview_label_dir(request, dataset)
        shapes = (
            _read_label_shapes(label_dir, image_path, config_gen.dataset_classes(dataset))
            if label_dir is not None else []
        )
        frame_tags = _attach_tag_answers(label_dir, image_path.name, shapes)
        return JsonResponse({
            "shapes": shapes,
            "frame_tags": frame_tags,
            "image": image_path.name,
            "width": width,
            "height": height,
            "index": index,
            "count": len(images),
        })


@admin.register(Project)
class ProjectAdmin(admin.ModelAdmin):
    list_display = ["title", "annotator", "dataset", "ls_project_id", "webhook_id", "status_badge"]
    list_filter = ["dataset", "last_status"]
    search_fields = ["title", "annotator__username", "dataset__name"]
    readonly_fields = ["last_status", "last_error", "last_run_at", "created_at"]
    actions = ["label_images", "sync_selected", "promote_to_source"]

    @admin.display(description="last status", ordering="last_status")
    def status_badge(self, obj):
        return _status_badge(obj.last_status)

    @admin.action(description="Label images (box labeller)…")
    def label_images(self, request, queryset):
        if queryset.count() != 1:
            self.message_user(request, "Select exactly one project.", level=messages.WARNING)
            return None
        return redirect(reverse("admin:fleet_project_label", args=[queryset.first().pk]))

    def get_urls(self):
        custom = [
            path("<int:pk>/label/", self.admin_site.admin_view(self.label_view),
                 name="fleet_project_label"),
        ]
        return custom + super().get_urls()

    def label_view(self, request, pk):
        """The image box labeller lives only in the console (``/app/label/<pk>``,
        API ``console.label_pages``); this classic URL forwards there."""
        return redirect(f"/app/label/{int(pk)}")

    @admin.action(description="Sync selected projects from Label Studio")
    def sync_selected(self, request, queryset):
        queue = _queue()
        for project in queryset:
            queue.enqueue(jobs.sync_project, project.id)
            project.last_status = "queued"
            project.last_run_at = timezone.now()
            project.save(update_fields=["last_status", "last_run_at"])
        self.message_user(request, f"{queryset.count()} sync job(s) queued — refresh to see progress.")

    @admin.action(description="Promote annotations to the dataset's source labels…")
    def promote_to_source(self, request, queryset):
        """Promote a project's synced output into its dataset's source labels.

        The same file move as the Dataset action, reached from the project. The
        confirmation lists, for each selected project's dataset, *every*
        annotator with a project on it and what their last sync left on disk, so
        the operator can see who actually annotated before choosing. One
        annotator per dataset: promoting two would just have the second
        overwrite the first.
        """
        datasets = {p.dataset_id: p.dataset for p in queryset.select_related("dataset")}
        selected_annotator = {p.dataset_id: p.annotator_id for p in queryset}

        if request.POST.get("apply"):
            for dataset in sorted(datasets.values(), key=lambda d: d.name):
                annotator = Annotator.objects.filter(
                    pk=request.POST.get(f"annotator_{dataset.pk}") or None).first()
                if annotator is None:
                    continue
                try:
                    result = datasets_svc.promote_annotator_labels(dataset, annotator)
                except (FileNotFoundError, OSError) as exc:
                    self.message_user(request, f"{dataset.name}: {exc}", level=messages.ERROR)
                    continue
                tags_note = (" Tag answers (annotation_tags.json) came across too."
                             if result["tags_promoted"] else "")
                self.message_user(
                    request,
                    f"{dataset.name}: promoted {result['moved']} label file(s) from "
                    f"{annotator.username} to {result['dest']}.{tags_note}"
                    f"{_backup_note(result)}",
                )
            return None

        root = target_root()
        groups = []
        for dataset in sorted(datasets.values(), key=lambda d: d.name):
            rows = [
                {"project": project, **_annotator_output(root / dataset.name / project.annotator.username)}
                for project in dataset.projects.select_related("annotator")
            ]
            groups.append({
                "dataset": dataset,
                "rows": rows,
                "selected_annotator": selected_annotator[dataset.pk],
            })
        context = {
            **self.admin_site.each_context(request),
            "title": "Promote annotations to source labels",
            "groups": groups,
            "action": "promote_to_source",
            "selected": [str(pk) for pk in queryset.values_list("pk", flat=True)],
            "action_checkbox_name": ACTION_CHECKBOX_NAME,
        }
        return TemplateResponse(request, "admin/fleet/promote_project.html", context)


@admin.register(GroundingSamRun)
class GroundingSamRunAdmin(admin.ModelAdmin):
    """Progress tracker for Grounding SAM auto-labeling jobs.

    Purely a monitoring view — runs are created from the Dataset admin's
    "Generate labels with Grounding SAM…" action, never here. Refresh the list
    to watch ``images_processed`` move along as the worker gets through a
    dataset's batches.
    """

    list_display = [
        "dataset", "status_badge", "progress", "images_labeled",
        "detections_written", "confidence", "created_at", "finished_at",
    ]
    list_filter = ["status", "dataset"]
    ordering = ["-created_at"]
    fields = [
        "dataset", "confidence", "status_badge", "progress", "images_labeled",
        "detections_written", "error", "created_at", "started_at", "finished_at",
    ]
    readonly_fields = fields

    def has_add_permission(self, request):
        return False

    def has_change_permission(self, request, obj=None):
        return False

    @admin.display(description="status", ordering="status")
    def status_badge(self, obj):
        return _status_badge(obj.status)

    @admin.display(description="progress")
    def progress(self, obj):
        return f"{obj.images_processed}/{obj.images_total}"


@admin.register(DatasetMeasureRun)
class DatasetMeasureRunAdmin(admin.ModelAdmin):
    """Progress tracker for image-measurement passes.

    Monitoring only — runs are created from the Dataset admin's "Measure image
    statistics…" action. Refresh to watch ``images_processed`` move; the numbers
    it produces live in the dataset's own sidecar, not on these rows, because
    they outlive the run and are read by every later eval.
    """

    list_display = ["dataset", "status_badge", "progress", "images_failed",
                    "created_at", "finished_at"]
    list_filter = ["status", "dataset"]
    ordering = ["-created_at"]
    fields = ["dataset", "status_badge", "progress", "images_failed", "signature",
              "error", "created_at", "started_at", "finished_at"]
    readonly_fields = fields

    def has_add_permission(self, request):
        return False

    def has_change_permission(self, request, obj=None):
        return False

    @admin.display(description="status", ordering="status")
    def status_badge(self, obj):
        return _status_badge(obj.status)

    @admin.display(description="progress")
    def progress(self, obj):
        return obj.progress()


@admin.register(DatasetInferenceRun)
class DatasetInferenceRunAdmin(admin.ModelAdmin):
    """The Dataset inference runs tab: every "Run model inference…", each opening
    a timing report.

    A tab rather than something hanging off the dataset's page, for the reason
    the VLM dataset runs are one: the point of making a run is usually to compare
    it with another (this engine against that ONNX, fp16 against fp32, this tile
    size against that one), and comparing wants a list. The changelist therefore
    carries the two headline numbers — fps and median latency — so a comparison
    often needs no report opened at all.

    Rows are not editable: every field is either a snapshot of what ran or a
    measurement of what happened.
    """

    list_display = ["dataset_name_snapshot", "model_label_column", "pipeline",
                    "status_badge", "progress", "fps_column", "p50_column",
                    "detections_total", "errors_count", "created_at", "report_link"]
    list_display_links = None
    list_filter = ["status", "model_source", "pipeline", "trained_model"]
    search_fields = ["dataset_name_snapshot", "model_label_snapshot",
                     "artifact_path", "bundle_path"]
    date_hierarchy = "created_at"

    def has_add_permission(self, request):
        """Runs come from the Datasets tab's action, never from an add form."""
        return False

    def has_change_permission(self, request, obj=None):
        return False

    def get_queryset(self, request):
        return super().get_queryset(request).select_related("dataset", "trained_model")

    # --------------------------------------------------------------- displays
    @admin.display(description="model")
    def model_label_column(self, obj):
        return obj.model_label()

    @admin.display(description="status", ordering="status")
    def status_badge(self, obj):
        return _status_badge(obj.status)

    @admin.display(description="images")
    def progress(self, obj):
        if obj.images_total:
            return f"{obj.images_processed}/{obj.images_total}"
        return str(obj.images_processed)

    @admin.display(description="fps", ordering="fps")
    def fps_column(self, obj):
        """Model fps, marked when it is really the round trip.

        A run measured against a trainer that reports no per-call timing has only
        the HTTP round trip to divide into a second, and that is a slower number
        for a reason that has nothing to do with the model — so it is labelled
        rather than shown as if it were the same measurement.
        """
        if obj.fps is None:
            return "—"
        if (obj.timings or {}).get("timing_source") == "request":
            return format_html("<b>{}</b> <span style='color:#666'>(round trip)</span>",
                               f"{obj.fps:.1f}")
        return format_html("<b>{}</b>", f"{obj.fps:.1f}")

    @admin.display(description="p50 ms", ordering="p50_ms")
    def p50_column(self, obj):
        return f"{obj.p50_ms:.1f}" if obj.p50_ms is not None else "—"

    @admin.display(description="")
    def report_link(self, obj):
        url = reverse("admin:fleet_datasetinferencerun_report") + f"?run={obj.pk}"
        return format_html('<a class="button" href="{}">open report</a>', url)

    # ------------------------------------------------------------------- urls
    def get_urls(self):
        custom = [
            path("report/", self.admin_site.admin_view(self.report_view),
                 name="fleet_datasetinferencerun_report"),
            path("report-progress/", self.admin_site.admin_view(self.progress_view),
                 name="fleet_datasetinferencerun_progress"),
            path("report-cancel/", self.admin_site.admin_view(self.cancel_view),
                 name="fleet_datasetinferencerun_cancel"),
            path("report-image/", self.admin_site.admin_view(self.image_view),
                 name="fleet_datasetinferencerun_image"),
        ]
        return custom + super().get_urls()

    def _get_run(self, request) -> DatasetInferenceRun:
        run = DatasetInferenceRun.objects.select_related("dataset", "trained_model").filter(
            pk=request.GET.get("run") or request.POST.get("run")).first()
        if run is None:
            raise Http404("unknown dataset inference run")
        return run

    def report_view(self, request):
        """The run's report: what ran, what it measured, and the images.

        A finished run renders entirely server-side; a live one renders what
        exists so far and lets the JS extend it from the last ``seq``. The poll
        is not a heartbeat — the run keeps going whether or not anyone is
        looking, and Stop is the only thing that ends it early.
        """
        run = self._get_run(request)
        only_detections = request.GET.get("only") == "detections"

        results = run.results.all()
        if only_detections:
            results = results.filter(detections__gt=0)
        rows = list(results[:_RUN_ROW_LIMIT])

        timings = run.timings or {}
        context = {
            **self.admin_site.each_context(request),
            "title": f"{run.model_label()} on {run.dataset_name_snapshot}",
            "run": run,
            "rows": rows,
            "shown": len(rows),
            "total_rows": results.count(),
            "row_limit": _RUN_ROW_LIMIT,
            "thumb_width": _RUN_THUMB_WIDTH,
            "only_detections": only_detections,
            # A filtered slice must not be appended to by the live poll: an
            # image that detected nothing does not belong in it.
            "live_append": not only_detections,
            "last_seq": rows[-1].seq if rows and not only_detections else 0,
            "is_terminal": run.is_terminal(),
            "timings": timings,
            "stage_rows": _stage_rows(timings),
            "geometry": _run_geometry_rows(run),
            "progress_url": reverse("admin:fleet_datasetinferencerun_progress") + f"?run={run.pk}",
            "cancel_url": reverse("admin:fleet_datasetinferencerun_cancel") + f"?run={run.pk}",
            "image_url": reverse("admin:fleet_datasetinferencerun_image"),
            "report_url": reverse("admin:fleet_datasetinferencerun_report") + f"?run={run.pk}",
            "back_url": reverse("admin:fleet_datasetinferencerun_changelist"),
        }
        return TemplateResponse(request, "admin/fleet/dataset_inference_report.html",
                                context)

    def progress_view(self, request):
        """Counters, the headline timings, and the results since ``after``."""
        run = self._get_run(request)
        try:
            after = int(request.GET.get("after", 0))
        except (TypeError, ValueError):
            after = 0

        rows = run.results.filter(seq__gt=after).order_by("seq")[:_RUN_ROW_LIMIT]
        timings = run.timings or {}
        return JsonResponse({
            "run": {
                "status": run.status,
                "images_processed": run.images_processed,
                "images_total": run.images_total,
                "errors_count": run.errors_count,
                "detections_total": run.detections_total,
                "last_error": run.last_error,
                "terminal": run.is_terminal(),
                "fps": run.fps,
                "p50_ms": run.p50_ms,
                "timing_source": timings.get("timing_source"),
            },
            "results": [
                {
                    "pk": row.pk,
                    "seq": row.seq,
                    "image": row.image_filename,
                    "detections": row.detections,
                    "model_ms": row.model_ms,
                    "request_ms": row.request_ms,
                    "error": row.error,
                }
                for row in rows
            ],
        })

    def cancel_view(self, request):
        """Ask a running job to stop after its current image.

        POST-only so the CSRF middleware protects it. A cancelled run keeps the
        images it already measured — they are paid for, and their numbers are
        still true of the model.
        """
        if request.method != "POST":
            raise Http404("POST only")
        run = self._get_run(request)
        if not run.is_terminal():
            run.status = DatasetInferenceRun.CANCEL_REQUESTED
            run.save(update_fields=["status"])
            self.message_user(request, "Stopping after the current image.")
        return redirect(reverse("admin:fleet_datasetinferencerun_report") + f"?run={run.pk}")

    def image_view(self, request):
        """One result's image: a thumbnail by default, its boxes drawn with ``?boxes=1``.

        Resolved by result row rather than by an index into the dataset, so a page
        of thumbnails costs one stat each instead of a directory listing each, and
        the containment check in
        :func:`fleet.services.dataset_inference.result_image_path` keeps a stored
        filename from addressing anything outside its own dataset.

        The thumbnails ask for the plain file (re-encoded small) and the
        click-through asks for the annotated full-size copy, so a page of them
        does not pay to decode and redraw every image — the same split the VLM
        dataset report uses.
        """
        result = DatasetInferenceResult.objects.select_related("run").filter(
            pk=request.GET.get("result")).first()
        if result is None:
            raise Http404("unknown result")

        try:
            path = dataset_inference.result_image_path(result)
        except ValueError:
            raise Http404("image outside its dataset")
        except FileNotFoundError:
            raise Http404("image not found on disk")

        if not request.GET.get("boxes"):
            return _thumbnail_response(path, _RUN_THUMB_WIDTH)
        try:
            return HttpResponse(dataset_inference.render_result(result),
                                content_type="image/jpeg")
        except RuntimeError as exc:
            raise Http404(str(exc))


@admin.register(ImageSource)
class ImageSourceAdmin(admin.ModelAdmin):
    """Per-image references to the dataset each merged image came from.

    The rows mirror each dataset's ``image_sources.json``. Editing an origin
    here writes the file too and marks the entry manual; merges never change
    it afterwards.
    """

    list_display = ["image", "dataset_name", "origin", "chain_display", "manual"]
    list_filter = ["dataset_name", "origin", "manual"]
    search_fields = ["image", "origin", "dataset_name"]
    readonly_fields = ["dataset_name", "image", "chain", "manual", "updated_at"]
    fields = ["dataset_name", "image", "origin", "chain", "manual", "updated_at"]
    actions = ["set_origin", "restore_origin_datasets"]

    def has_add_permission(self, request):
        return False

    @admin.display(description="Chain")
    def chain_display(self, obj):
        return " → ".join(obj.chain or [obj.origin])

    def save_model(self, request, obj, form, change):
        # Through the service, so the file on disk changes with the row.
        image_sources.set_origin(obj.dataset_name, [obj.image], obj.origin)

    @admin.action(description="Set origin of selected images…")
    def set_origin(self, request, queryset):
        if request.POST.get("apply"):
            origin = (request.POST.get("origin") or "").strip()
            if not origin:
                self.message_user(request, "Enter an origin dataset name.", level=messages.WARNING)
                return None
            by_dataset: dict[str, list[str]] = {}
            for row in queryset:
                by_dataset.setdefault(row.dataset_name, []).append(row.image)
            changed = sum(image_sources.set_origin(name, images, origin)
                          for name, images in by_dataset.items())
            self.message_user(request, f"Set origin {origin!r} on {changed} image(s).")
            return None
        known = sorted(set(Dataset.objects.values_list("name", flat=True))
                       | set(ImageSource.objects.values_list("origin", flat=True).distinct()))
        return TemplateResponse(request, "admin/fleet/image_sources_form.html", {
            **self.admin_site.each_context(request),
            "title": "Set image origin",
            "intro": f"Set the origin dataset of {queryset.count()} selected image(s).",
            "help": "This replaces their current origin and chain, and marks them as set by hand.",
            "ask_origin": True, "known_names": known, "submit_label": "Set origin",
            "action": "set_origin", "selected": [str(row.pk) for row in queryset],
            "action_checkbox_name": ACTION_CHECKBOX_NAME,
        })

    @admin.action(description="Restore deleted origin datasets as dataset rows…")
    def restore_origin_datasets(self, request, queryset):
        names = set()
        for row in queryset:
            names.add(row.origin)
            names.update(row.chain or [])
        missing = sorted(names - set(Dataset.objects.values_list("name", flat=True)))
        if not missing:
            self.message_user(request, "Every dataset these images reference still has a row.")
            return None
        if request.POST.get("apply"):
            restored = image_sources.restore_datasets(missing)
            self.message_user(request, "Restored dataset row(s): " + ", ".join(restored))
            return None
        return TemplateResponse(request, "admin/fleet/image_sources_form.html", {
            **self.admin_site.each_context(request),
            "title": "Restore origin datasets",
            "intro": "These datasets are referenced as an origin but no longer have a dataset row:",
            "help": "Each gets its record back by name, without a folder: its images live on "
                    "inside the merged datasets.",
            "items": missing, "submit_label": "Restore rows",
            "action": "restore_origin_datasets", "selected": [str(row.pk) for row in queryset],
            "action_checkbox_name": ACTION_CHECKBOX_NAME,
        })
