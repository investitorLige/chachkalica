"""Videos admin — import from disk, download from a link, and play.

Two ways to create a row (Add page):
  * pick a file already present under the videos root, or
  * paste a link, which a background rq job downloads into the videos root.

A "Play selected video…" action (and per-row ▶ play link) opens an HTML5 player
backed by a Range-aware streaming endpoint so seeking works.
"""

import base64
import json
import re
from pathlib import Path

import django_rq
from django import forms
from django.contrib import admin, messages
from django.contrib.admin.helpers import ACTION_CHECKBOX_NAME
from django.http import Http404, HttpResponse, HttpResponseRedirect, JsonResponse
from django.shortcuts import redirect
from django.template.response import TemplateResponse
from django.urls import path, reverse
from django.utils.html import format_html, format_html_join
from django.utils.http import urlencode
from django.utils.safestring import mark_safe

from fleet.admin import _status_badge as _job_status_badge
from training.services import exports, inference_form
from videos import jobs
from videos.models import (
    FrameExtractionJob, InferenceJob, MarketingVideo, RenderPreset, Video,
    VideoAnnotationProject, VideoEvalRun, VideoSegment, VideoTestSet,
)
from videos.services import (
    downloader, eval_topup, frame_extraction, inference, playback, recovery, render_style, streaming,
    video_analytics, video_compare, video_eval, video_labels, video_matches, video_segments,
    video_tag_analysis, video_test_sets,
)
from videos.services.videos import list_video_files

_STATUS_COLORS = {
    "ready": "#22c55e",
    "downloading": "#f59e0b",
    "pending": "#9ca3af",
    "error": "#ef4444",
}

_QUALITY_CHOICES = [
    ("", "best available"),
    ("2160", "2160p (4K)"),
    ("1440", "1440p"),
    ("1080", "1080p"),
    ("720", "720p"),
    ("480", "480p"),
]


# The model + pipeline half of this form is shared with the dataset-inference
# action (see training.services.inference_form) — the two must offer the same
# knobs, since they run the same models through the same geometry. `frame_stride`
# is this run's own, being a property of a video rather than of the model.
_DEFAULT_SCORE_THRESHOLD = inference_form.DEFAULT_SCORE_THRESHOLD
_DEFAULT_FRAME_STRIDE = 1


def _queue():
    return django_rq.get_queue("default")


def _top_up(runs) -> tuple[list[int], list[int], list[tuple[int, str]]]:
    """Top up each of ``runs`` (``eval_topup.top_up``) and queue the ones with
    new clips to score. Returns ``(queued pks, already-current pks after a
    mark-only update, [(pk, why skipped)])``."""
    queued, current, skipped = [], [], []
    for run in runs:
        why = eval_topup.topup_problem(run)
        if why:
            skipped.append((run.pk, why))
            continue
        done = eval_topup.top_up(run)
        if not done["needs_scoring"]:
            current.append(run.pk)
            continue
        run.status = VideoEvalRun.QUEUED
        run.save(update_fields=["status"])
        recovery.forget(run.pk)
        _queue().enqueue(jobs.run_video_eval, run.pk, resume=True,
                         job_timeout=jobs.VIDEO_EVAL_JOB_TIMEOUT)
        queued.append(run.pk)
    return queued, current, skipped


def _top_up_message(queued, current) -> str:
    parts = []
    if queued:
        parts.append("scoring only the new clips of " + ", ".join(f"#{pk}" for pk in queued))
    if current:
        parts.append("negative marks updated on " + ", ".join(f"#{pk}" for pk in current))
    return ("Top-up: " + "; ".join(parts) + ".") if parts else "Nothing to top up."


def _status_badge(value: str):
    if not value:
        return "—"
    color = _STATUS_COLORS.get(value, "#9ca3af")
    return format_html('<b style="color:{};">●</b> {}', color, value)


def _parse_positive_int(raw: str, default):
    """Parse a positive int from POST data; blank -> ``default``, invalid -> ``None``."""
    raw = (raw or "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        return None
    return value if value >= 1 else None


def _parse_int_in_range(raw: str, default, low: int, high: int):
    """Parse an int within ``[low, high]`` from POST data; blank -> ``default``, invalid -> ``None``."""
    raw = (raw or "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        return None
    return value if low <= value <= high else None


def _parse_float_in_range(raw: str, default, low: float, high: float):
    """Parse a float within ``[low, high]`` from POST data; blank -> ``default``, invalid -> ``None``."""
    raw = (raw or "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        return None
    return value if low <= value <= high else None


# The optional parsers and their blank/nonsense sentinel live in
# training.services.inference_form, which the dataset-inference form parses with
# too; re-exported here under their old names because this module is where
# marketing_studio.admin imports them from.
_INVALID = inference_form._INVALID
_parse_optional_float = inference_form.parse_optional_float
_parse_optional_int = inference_form.parse_optional_int


def _form_values(defaults: dict, posted) -> dict:
    """The values to render the step-2 form with: the shared pipeline half plus
    this form's own ``frame_stride``."""
    return inference_form.form_values(
        defaults, posted, extra={"frame_stride": _DEFAULT_FRAME_STRIDE})


class VideoAddForm(forms.ModelForm):
    """Add-video form: import an existing file OR download from a link.

    ``import_file`` and ``source_url`` are declared (non-model) fields; exactly
    one must be provided. Mirrors ``fleet.admin.DatasetAdminForm`` in offering the
    on-disk files as a dropdown, minus those already registered.
    """

    import_file = forms.ChoiceField(
        required=False,
        label="Import existing file",
        help_text="A video already sitting in the videos folder.",
    )
    source_url = forms.URLField(
        required=False,
        label="Download from link",
        help_text="Paste a YouTube (or other) link to download into the videos folder.",
    )
    quality = forms.ChoiceField(
        choices=_QUALITY_CHOICES, required=False,
        label="Download quality",
        help_text="Only used when downloading from a link.",
    )

    class Meta:
        model = Video
        fields = ["name", "quality"]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        taken = set(Video.objects.values_list("filename", flat=True))
        choices = [(f, f) for f in list_video_files() if f not in taken]
        self.fields["import_file"].choices = [("", "— select a file —")] + choices
        self.fields["name"].required = False
        self.fields["name"].help_text = "Optional — defaults to the file/video title."

    def clean(self):
        cleaned = super().clean()
        import_file = cleaned.get("import_file")
        source_url = cleaned.get("source_url")
        if bool(import_file) == bool(source_url):
            raise forms.ValidationError(
                "Provide exactly one of: an existing file to import, or a link to download."
            )
        if import_file and not cleaned.get("name"):
            cleaned["name"] = Path(import_file).stem
        return cleaned


class VideoSegmentInline(admin.TabularInline):
    """The clip's hand-marked incidents, for a quick look or a one-off fix; the
    "Mark incidents" page is where they are made."""

    model = VideoSegment
    extra = 0
    fields = ["label", "start", "end", "note"]
    verbose_name_plural = "Incident segments (mark them on the “Mark incidents” page)"


@admin.register(Video)
class VideoAdmin(admin.ModelAdmin):
    add_form = VideoAddForm
    add_fieldsets = ((None, {"fields": ("import_file", "source_url", "quality", "name")}),)

    list_display = ["name", "status_badge", "negative_display", "incidents_display", "source_url",
                    "filename", "created_at", "play_link"]
    list_filter = ["status", "incidents_marked", "test_sets",
                   ("negative_in_sets", admin.RelatedOnlyFieldListFilter)]
    search_fields = ["name", "filename", "source_url"]
    readonly_fields = ["status", "filename", "player", "negative_display", "last_error",
                       "created_at", "updated_at"]
    actions = ["play_video", "extract_frames", "run_inference",
               "run_inference_marketing", "import_all_new", "redownload",
               "make_test_set", "add_to_test_set", "mark_negative", "unmark_negative", "mark_incidents",
               "label_boxes", "make_playable"]

    def get_queryset(self, request):
        return super().get_queryset(request).prefetch_related("negative_in_sets")

    @admin.display(description="negative in")
    def negative_display(self, obj):
        return ", ".join(t.name for t in obj.negative_in_sets.all()) or "—"

    @admin.action(description="Make browser-playable copies (H.264)")
    def make_playable(self, request, queryset):
        ids = list(queryset.values_list("pk", flat=True))
        _queue().enqueue(jobs.make_playback_copies, ids, job_timeout=12 * 3600)
        self.message_user(
            request, f"Queued browser-playable copies for {len(ids)} video(s). Clips a "
                     "browser already plays are skipped; evals keep reading the originals.")

    def get_inlines(self, request, obj):
        return [VideoSegmentInline] if obj is not None else []

    @admin.display(description="incidents")
    def incidents_display(self, obj):
        url = reverse("admin:videos_video_segments", args=[obj.pk])
        count = obj.segments.count()
        text = (f"{count} marked" if obj.incidents_marked
                else f"{count} (incomplete)" if count else "mark…")
        return format_html('<a href="{}">{}</a>', url, text)

    @admin.action(description="Mark incidents on a timeline…")
    def mark_incidents(self, request, queryset):
        if queryset.count() != 1:
            self.message_user(request, "Select exactly one video.", level=messages.WARNING)
            return None
        return redirect(reverse("admin:videos_video_segments", args=[queryset.first().pk]))

    @admin.action(description="Label boxes (video labeller)…")
    def label_boxes(self, request, queryset):
        if queryset.count() != 1:
            self.message_user(request, "Select exactly one video.", level=messages.WARNING)
            return None
        return redirect(reverse("admin:videos_video_boxes", args=[queryset.first().pk]))

    def get_actions(self, request):
        """Relabel the stock ``delete_selected`` — deleting a video also deletes
        its file under ``videos_root`` (see ``videos.signals``), not just the row."""
        actions = super().get_actions(request)
        if "delete_selected" in actions:
            func, name, _desc = actions["delete_selected"]
            actions["delete_selected"] = (
                func, name, "Delete selected video(s) (also deletes the file on disk)",
            )
        return actions

    # ------------------------------------------------------------------ forms
    def get_form(self, request, obj=None, **kwargs):
        defaults = {}
        if obj is None:
            defaults["form"] = self.add_form
        defaults.update(kwargs)
        return super().get_form(request, obj, **defaults)

    def get_fieldsets(self, request, obj=None):
        if obj is None:
            return self.add_fieldsets
        return [
            (None, {"fields": ["name", "status", "negative_display", "incidents_marked",
                               "player"]}),
            ("File", {"fields": ["filename", "source_url", "quality"]}),
            ("Details", {"classes": ["collapse"],
                         "fields": ["last_error", "created_at", "updated_at"]}),
        ]

    def save_model(self, request, obj, form, change):
        if change:
            super().save_model(request, obj, form, change)
            return

        import_file = form.cleaned_data.get("import_file")
        source_url = form.cleaned_data.get("source_url")
        if import_file:
            obj.filename = import_file
            obj.source_url = ""
            obj.status = Video.READY
            if not obj.name:
                obj.name = Path(import_file).stem
            super().save_model(request, obj, form, change)
            return

        # Download flow: create the row now, let the worker fetch the bytes.
        obj.source_url = source_url
        obj.filename = ""
        obj.status = Video.DOWNLOADING
        if not obj.name:
            obj.name = jobs._unique_name(source_url)
        super().save_model(request, obj, form, change)
        _queue().enqueue(jobs.download_video, obj.id)
        self.message_user(
            request,
            f"Download queued for {source_url} — refresh to see it turn ready.",
        )

    # --------------------------------------------------------------- displays
    @admin.display(description="status", ordering="status")
    def status_badge(self, obj):
        return _status_badge(obj.status)

    @admin.display(description="")
    def play_link(self, obj):
        if not obj.exists():
            return "—"
        url = reverse("admin:videos_video_play") + f"?video={obj.pk}"
        return format_html('<a class="button" href="{}">▶ play</a>', url)

    @admin.display(description="Player")
    def player(self, obj):
        if obj is None or not obj.pk or not obj.exists():
            return "—"
        url = reverse("admin:videos_video_stream") + f"?video={obj.pk}"
        return format_html(
            '<video controls preload="metadata" style="max-width:640px;width:100%;'
            'border-radius:6px" src="{}"></video>',
            url,
        )

    # ---------------------------------------------------------------- actions
    @admin.action(description="Play selected video…")
    def play_video(self, request, queryset):
        if queryset.count() != 1:
            self.message_user(request, "Select exactly one video to play.",
                              level=messages.WARNING)
            return None
        video = queryset.first()
        if not video.exists():
            self.message_user(request, f"{video.name}: no file on disk yet.",
                              level=messages.WARNING)
            return None
        return redirect(reverse("admin:videos_video_play") + f"?video={video.pk}")

    @admin.action(description="Extract frames…")
    def extract_frames(self, request, queryset):
        """Extract frames from one or more videos with shared settings — each
        video gets its own dataset (named per video on the form) and its own job."""
        videos = list(queryset.order_by("name"))
        missing = [v.name for v in videos if not v.exists()]
        if missing:
            self.message_user(request, f"No file on disk yet: {', '.join(missing)}.",
                              level=messages.WARNING)
            return None

        if request.POST.get("apply"):
            dataset_names = {}
            for video in videos:
                name = (request.POST.get(f"dataset_name_{video.pk}") or "").strip()
                if not name:
                    self.message_user(request, f"Enter a dataset name for {video.name}.",
                                      level=messages.WARNING)
                    return None
                error = frame_extraction.dataset_name_error(name)
                if error:
                    self.message_user(request, error, level=messages.WARNING)
                    return None
                dataset_names[video.pk] = name
            if len(set(dataset_names.values())) != len(dataset_names):
                self.message_user(request, "Each video needs a different dataset name.",
                                  level=messages.WARNING)
                return None

            every_n_frames = _parse_positive_int(request.POST.get("every_n_frames"), default=30)
            if every_n_frames is None:
                self.message_user(request, "Every-N-frames must be a positive integer.",
                                  level=messages.WARNING)
                return None

            max_frames_raw = (request.POST.get("max_frames_per_video") or "").strip()
            max_frames_per_video = None
            if max_frames_raw:
                max_frames_per_video = _parse_positive_int(max_frames_raw, default=None)
                if max_frames_per_video is None:
                    self.message_user(
                        request, "Max frames per video must be a positive integer.",
                        level=messages.WARNING)
                    return None

            image_ext = request.POST.get("image_ext") or ".jpg"
            if image_ext not in (".jpg", ".png"):
                image_ext = ".jpg"

            # One per line or comma-separated — "gun, knife, bat" typed on one
            # line must not become a single class with commas in its name.
            classes = [
                name.strip() for name in re.split(r"[,\n\r]+", request.POST.get("classes") or "")
                if name.strip()
            ]
            if not classes:
                self.message_user(request, "Enter at least one class name.",
                                  level=messages.WARNING)
                return None

            only_with_people = bool(request.POST.get("only_with_people"))

            similarity_threshold = None
            if request.POST.get("remove_similar_frames"):
                similarity_threshold = _parse_int_in_range(
                    request.POST.get("similarity_threshold"), default=5, low=0, high=64)
                if similarity_threshold is None:
                    self.message_user(
                        request, "Similarity threshold must be an integer between 0 and 64.",
                        level=messages.WARNING)
                    return None

            for video in videos:
                job = FrameExtractionJob.objects.create(
                    video=video,
                    dataset_name=dataset_names[video.pk],
                    every_n_frames=every_n_frames,
                    max_frames_per_video=max_frames_per_video,
                    image_ext=image_ext,
                    classes_text="\n".join(classes),
                    only_with_people=only_with_people,
                    similarity_threshold=similarity_threshold,
                )
                _queue().enqueue(jobs.extract_frames, job.id, job_timeout=jobs.JOB_TIMEOUT)
            queued = ", ".join(f"{v.name} → {dataset_names[v.pk]!r}" for v in videos)
            self.message_user(
                request,
                f"Frame extraction queued for {queued} — refresh to see progress.",
            )
            return None

        taken = set()
        rows = []
        for video in videos:
            name = frame_extraction.unique_dataset_name(video.name, taken)
            taken.add(name)
            rows.append({"video": video, "suggested_name": name})
        title = (f"Extract frames — {videos[0].name}" if len(videos) == 1
                 else f"Extract frames — {len(videos)} videos")
        context = {
            **self.admin_site.each_context(request),
            "title": title,
            "rows": rows,
            "action": "extract_frames",
            "selected": [str(v.pk) for v in videos],
            "action_checkbox_name": ACTION_CHECKBOX_NAME,
        }
        return TemplateResponse(request, "admin/videos/extract_frames.html", context)

    @admin.action(description="Run model inference…")
    def run_inference(self, request, queryset):
        """Two-step "Run model inference…": pick where the model comes from, then
        configure that model plus the pipeline the frames go through.

        Step 1 asks trained-catalogue vs exported-artifact vs infer bundle; step 2
        is rendered for the chosen source, so the model selector is the
        ``TrainedModel`` list, a scan of the export output directory, or a scan of
        the bundle root (neither an exported ``.onnx``/``.engine`` nor a bundle has
        a DB row). All three land on the same submit, which pre-flights the
        resulting ``/predict_image`` payload before enqueuing so a missing
        detector/artifact is reported here rather than as a failed job.

        The bundle source differs in one way, deliberately: its pipeline fields are
        filled and locked by the "Sync bundle" button rather than being the
        operator's to set, and are re-derived from the manifest on submit (see
        ``training.services.bundles``). A bundle carries the geometry its weights
        were tuned with, so the bundle is the record of what runs.
        """
        return self._inference_wizard(request, queryset, marketing=False)

    @admin.action(description="Run model inference for marketing…")
    def run_inference_marketing(self, request, queryset):
        """The same run, configured to be *watched* rather than inspected.

        Identical machinery to "Run model inference…" — same model sources, same
        pipeline, same job row, same queue — with one addition: a Look section
        whose thirty-odd knobs are stored on the job as
        ``InferenceJob.render_style`` and drive
        :class:`videos.services.render_style.MarketingRenderer` instead of the
        plain ``draw_boxes`` overlay. Rounded or bracketed boxes, translucent
        fills, pill labels, a spotlit background, a per-class counter, a
        watermark, temporal easing so boxes glide instead of flickering, and a
        delivery resolution / encode quality for the file that comes out.

        A separate action rather than a checkbox on the existing one, because the
        two have different jobs: the plain action answers "what did the model
        do?", where a stable, boring overlay is a feature and re-tuning its looks
        would be noise. This one answers "can we show this to someone?".

        It also carries a preview: styling is iterative and re-encoding a clip per
        iteration is not, so the form renders one frame through the very same
        renderer (see :meth:`marketing_preview_view`) and re-uses the model's
        answer for that frame across style changes.
        """
        return self._inference_wizard(request, queryset, marketing=True)

    def _inference_wizard(self, request, queryset, *, marketing: bool):
        """The shared body of both inference actions; ``marketing`` picks the
        step-2 template, the Look section and the message wording."""
        if queryset.count() != 1:
            self.message_user(request, "Select exactly one video to run inference on.",
                              level=messages.WARNING)
            return None
        video = queryset.first()
        if not video.exists():
            self.message_user(request, f"{video.name}: no file on disk yet.",
                              level=messages.WARNING)
            return None

        action = "run_inference_marketing" if marketing else "run_inference"
        heading = "Run model inference for marketing" if marketing else "Run model inference"
        base_context = {
            **self.admin_site.each_context(request),
            "video": video,
            "action": action,
            "marketing": marketing,
            "selected": [str(video.pk)],
            "action_checkbox_name": ACTION_CHECKBOX_NAME,
        }

        # ------------------------------------------------- step 1: model source
        model_source = request.POST.get("model_source") or ""
        if model_source not in dict(InferenceJob.MODEL_SOURCE_CHOICES):
            if request.POST.get("configure") or request.POST.get("apply"):
                self.message_user(request, "Choose which kind of model to run.",
                                  level=messages.WARNING)
            return TemplateResponse(request, "admin/videos/run_inference_source.html", {
                **base_context,
                "title": f"{heading} — {video.name}",
                **inference_form.source_step_context(),
            })

        # ------------------------------------------------------- step 2: submit
        if request.POST.get("apply"):
            job, error = self._build_inference_job(request, video, model_source,
                                                   marketing=marketing)
            if error:
                self.message_user(request, error, level=messages.WARNING)
            else:
                job.save()
                _queue().enqueue(jobs.run_inference, job.id,
                                 job_timeout=jobs.INFERENCE_JOB_TIMEOUT)
                tab = "Marketing videos" if marketing else "Inferred videos"
                self.message_user(
                    request,
                    f"{'Marketing render' if marketing else 'Inference'} queued for "
                    f"{video.name} with {job.model_label()} [{job.pipeline}] — see the "
                    f"{tab} tab for progress.",
                )
                return None

        # ------------------------------------------ step 2: render the full form
        # The model lists, their pipeline prefills and the pipeline vocabulary are
        # the shared half of every serving form (training.services.inference_form);
        # this action adds the video and its own frame_stride around them.
        model_ctx = inference_form.model_context(model_source, request.POST)
        selected = model_ctx["selected_model"]
        context = {
            **base_context,
            "title": f"{heading} — {video.name}",
            **model_ctx,
            **inference_form.pipeline_context(),
            "values": _form_values(model_ctx["defaults"], request.POST),
            "show_frame_stride": True,
        }

        if not marketing:
            return TemplateResponse(request, "admin/videos/run_inference.html", context)

        classes = self._class_names_by_model(
            model_source, model_ctx["trained_models"], model_ctx["artifacts"],
            model_ctx["bundles"])
        context.update(self._style_context(request, classes.get(selected) or []))
        # Keyed by the same string the model <select> posts, so the Look section's
        # "label every box as" dropdown can refill itself when a different model
        # is picked — same trick as the pipeline prefills above.
        context["classes_by_model"] = classes
        return TemplateResponse(request, "admin/videos/run_inference_marketing.html",
                                context)

    @staticmethod
    def _class_names_by_model(model_source, trained_models, artifacts, bundle_list):
        """``{<model select value>: [class name, …]}`` for the model list this
        render is showing — the vocabulary the relabel dropdown offers.

        Three sources for the three kinds of model, and any of them may come back
        empty: a bundle carries its class map in its manifest, a catalogued model
        on its row, and an exported artifact in the sidecars beside it (or in the
        catalogue entry it was exported from). Only the marketing form asks for
        this, because building it for the exported case reads a sidecar per
        artifact.
        """
        if model_source == InferenceJob.BUNDLE:
            return {b["relpath"]: list(b["classes"]) for b in bundle_list}
        if model_source == InferenceJob.EXPORTED:
            return {a["relpath"]: exports.read_class_names(a["relpath"])
                    for a in artifacts}
        return {str(tm.pk): list(tm.classes or []) for tm in trained_models}

    def _style_context(self, request, class_names=()):
        """Everything the Look section needs: the values to render it with, and
        the vocabularies its selects are built from — including ``class_names``,
        the selected model's class space, which the relabel dropdown offers.

        The starting values are the *last* marketing style used on this instance
        rather than the module defaults, so a house look, once dialled in, is one
        press away on the next clip — and a form re-rendered after a validation
        warning keeps what was typed, same rule as the pipeline fields above.
        """
        if request.POST.get("apply"):
            style, _error = render_style.parse_form(request.POST)
        else:
            previous = (
                InferenceJob.objects
                .exclude(render_style={})
                .order_by("-created_at")
                .values_list("render_style", flat=True)
                .first()
            )
            style = render_style.normalize(previous or {})
        # A relabel carried over from the last render (or loaded from a preset)
        # can name a class the selected model does not have — it is only ever
        # drawn, never matched — so it stays in the list rather than silently
        # reverting to "off" the moment the form re-renders.
        forced = style["force_class"]
        class_choices = list(class_names)
        if forced and forced not in class_choices:
            class_choices.append(forced)
        return {
            "style_values": render_style.form_values(style),
            "class_choices": class_choices,
            # Passed as form-shaped values (``style_<knob>`` keys), not raw style
            # dicts: loading a preset is then "assign each value to the input of
            # that name" and the page needs to know nothing about what a knob is.
            "presets": [
                {"pk": preset.pk, "name": preset.name,
                 "values": render_style.form_values(
                     render_style.normalize(preset.style))}
                for preset in RenderPreset.objects.all()
            ],
            "preset_save_url": reverse("admin:videos_video_render_preset_save"),
            "palette_choices": render_style.PALETTE_CHOICES,
            "color_mode_choices": render_style.COLOR_MODE_CHOICES,
            "box_style_choices": render_style.BOX_STYLE_CHOICES,
            "label_text_choices": render_style.LABEL_TEXT_CHOICES,
            "label_style_choices": render_style.LABEL_STYLE_CHOICES,
            "label_position_choices": render_style.LABEL_POSITION_CHOICES,
            "label_color_choices": render_style.LABEL_COLOR_CHOICES,
            "font_choices": render_style.FONT_CHOICES,
            "animation_choices": render_style.ANIMATION_CHOICES,
            "counter_choices": render_style.CORNER_CHOICES,
            "watermark_position_choices": [
                c for c in render_style.CORNER_CHOICES if c[0] != "none"],
            "preview_url": reverse("admin:videos_video_marketing_preview"),
        }

    def _build_inference_job(self, request, video, model_source, *, marketing=False):
        """Validate the step-2 POST into an unsaved :class:`InferenceJob`.

        Returns ``(job, None)`` on success or ``(None, message)`` on the first
        problem found, so the caller can re-render the form with a warning. With
        ``marketing`` the Look section is parsed too, onto ``render_style`` — the
        one field that separates the two actions' output.
        """
        # Which model, and the geometry it runs through: the shared half of every
        # serving form, parsed and pruned in one place
        # (training.services.inference_form).
        model_fields, error = inference_form.parse_model_source(request.POST, model_source)
        if error:
            return None, error
        knobs, error = inference_form.parse_pipeline_fields(request.POST)
        if error:
            return None, error

        frame_stride = _parse_positive_int(request.POST.get("frame_stride"), default=1)
        if frame_stride is None:
            return None, "Frame stride must be a positive integer."

        style = {}
        if marketing:
            style, style_error = render_style.parse_form(request.POST)
            if style_error:
                return None, style_error

        job = InferenceJob(
            video=video,
            model_source=model_source,
            frame_stride=frame_stride,
            render_style=style,
            output_filename=inference.unique_output_filename(video.name),
            **model_fields,
            **knobs,
        )

        # A bundle's geometry is the bundle's, not the form's: whatever was posted
        # for the pipeline fields is replaced by the manifest's own values. This is
        # the server-side half of the locked fields on the form — a stale page or a
        # bundle that changed on disk since the sync still runs what the bundle
        # says today.
        try:
            job.sync_bundle()
        except ValueError as exc:
            return None, str(exc)

        # Pre-flight the exact payload the job will send, so a missing artifact,
        # an out-of-root path, or a detector-less person pipeline fails here.
        try:
            inference.build_predict_payload(job)
        except RuntimeError as exc:
            return None, str(exc)
        return job, None

    def _negative_in_sets(self, request, queryset, *, negative: bool):
        """Mark (or unmark) the selected clips negative in the test sets picked
        on the intermediate page — negative is per set, since what counts as
        "nothing to find" depends on the set's classes. A clip is only marked
        in a set it belongs to."""
        videos = list(queryset.order_by("name"))
        ids = [v.pk for v in videos]
        candidates = list(VideoTestSet.objects.filter(videos__in=ids).distinct())
        action = "mark_negative" if negative else "unmark_negative"
        if not candidates:
            self.message_user(request, "None of the selected videos is in a test set — "
                              "add them to one first (or use “Make a test set from "
                              "selected videos…”).", level=messages.WARNING)
            return None
        if request.POST.get("apply"):
            chosen = [t for t in candidates
                      if str(t.pk) in request.POST.getlist("test_sets")]
            if not chosen:
                self.message_user(request, "Choose at least one test set.",
                                  level=messages.WARNING)
            else:
                parts = []
                for test_set in chosen:
                    members = list(test_set.videos.filter(pk__in=ids))
                    if negative:
                        test_set.negative_videos.add(*members)
                    else:
                        test_set.negative_videos.remove(*members)
                    parts.append(f"{test_set.name} ({len(members)})")
                self.message_user(
                    request, f"{'Marked' if negative else 'Unmarked'} negative in "
                             + ", ".join(parts) + ".")
                return None
        return TemplateResponse(request, "admin/videos/video_negative.html", {
            **self.admin_site.each_context(request),
            "title": ("Mark negative in test sets" if negative
                      else "Unmark negative in test sets"),
            "negative": negative,
            "videos": videos,
            "test_sets": [{"pk": t.pk, "name": t.name,
                           "classes": ", ".join(t.class_names()) or "no classes",
                           "members": t.videos.filter(pk__in=ids).count()}
                          for t in candidates],
            "chosen": request.POST.getlist("test_sets"),
            "action": action,
            "selected": [str(pk) for pk in ids],
            "action_checkbox_name": ACTION_CHECKBOX_NAME,
        })

    @admin.action(description="Mark negative in a test set… (contains none of its classes)")
    def mark_negative(self, request, queryset):
        return self._negative_in_sets(request, queryset, negative=True)

    @admin.action(description="Unmark negative in a test set…")
    def unmark_negative(self, request, queryset):
        return self._negative_in_sets(request, queryset, negative=False)

    @admin.action(description="Add to a test set…")
    def add_to_test_set(self, request, queryset):
        """Add the selected clips to an existing test set (optionally negative
        in it). Its finished evals then show as stale until their new clips are
        scored (``videos.services.eval_topup``)."""
        videos = list(queryset.order_by("name"))
        ids = [v.pk for v in videos]
        test_sets = list(VideoTestSet.objects.order_by("name"))
        if not test_sets:
            self.message_user(request, "There is no test set yet — use “Make a test set "
                              "from selected videos…”.", level=messages.WARNING)
            return None
        chosen = request.POST.get("test_set") or ""
        negative = bool(request.POST.get("negative"))
        if request.POST.get("apply"):
            test_set = next((t for t in test_sets if str(t.pk) == chosen), None)
            if test_set is None:
                self.message_user(request, "Choose a test set.", level=messages.WARNING)
            else:
                before = set(test_set.videos.filter(pk__in=ids).values_list("pk", flat=True))
                test_set.videos.add(*videos)
                if negative:
                    test_set.negative_videos.add(*videos)
                test_set.save(update_fields=["updated_at"])
                added = len(ids) - len(before)
                stale = sum(1 for r in test_set.eval_runs.filter(
                    status__in=VideoEvalRun.TERMINAL_STATUSES)
                    if eval_topup.staleness(r) is not None)
                note = (f" {stale} finished eval(s) of the set are now stale — run “Score new "
                        "clips on this set's stale evals” on the test set to catch them up."
                        if stale else "")
                self.message_user(
                    request, f"Added {added} clip(s) to {test_set.name}"
                             f"{' as negative' if negative else ''}"
                             f"{f' ({len(before)} were already in it)' if before else ''}.{note}")
                return None
        return TemplateResponse(request, "admin/videos/video_add_to_test_set.html", {
            **self.admin_site.each_context(request),
            "title": "Add to a test set",
            "videos": videos,
            "test_sets": [{"pk": t.pk, "name": t.name, "size": t.videos.count(),
                           "already": t.videos.filter(pk__in=ids).count(),
                           "evals": t.eval_runs.filter(
                               status__in=VideoEvalRun.TERMINAL_STATUSES).count(),
                           "classes": ", ".join(t.class_names()) or "no classes"}
                          for t in test_sets],
            "chosen": chosen,
            "negative": negative,
            "action": "add_to_test_set",
            "selected": [str(pk) for pk in ids],
            "action_checkbox_name": ACTION_CHECKBOX_NAME,
        })

    @admin.action(description="Make a test set from selected videos…")
    def make_test_set(self, request, queryset):
        """A new :class:`VideoTestSet` holding the selected clips, optionally
        every clip of existing sets too (with the negatives they mark), and the
        selected clips optionally all negative in it."""
        videos = list(queryset.order_by("name"))
        all_sets = list(VideoTestSet.objects.order_by("name"))
        name = (request.POST.get("name") or "").strip()
        classes_text = request.POST.get("classes_text") or ""
        description = request.POST.get("description") or ""
        include = [t for t in all_sets if str(t.pk) in request.POST.getlist("include_sets")]
        mark_negative = bool(request.POST.get("selected_negative"))
        if request.POST.get("apply"):
            error = None
            if not name:
                error = "Give the test set a name."
            elif VideoTestSet.objects.filter(name=name).exists():
                error = f"A test set named {name} already exists — pick a fresh name."
            if error:
                self.message_user(request, error, level=messages.WARNING)
            else:
                test_set, summary = video_test_sets.make_test_set(
                    name, videos, include=include, selected_negative=mark_negative,
                    classes_text=classes_text, description=description)
                self.message_user(
                    request, f"Test set {test_set.name}: {summary['videos']} clip(s), "
                             f"{summary['negative']} negative.")
                return redirect(reverse("admin:videos_videotestset_change",
                                        args=[test_set.pk]))
        if not request.POST.get("apply"):
            mark_negative = False
        return TemplateResponse(request, "admin/videos/video_make_test_set.html", {
            **self.admin_site.each_context(request),
            "title": "Make a test set from selected videos",
            "videos": videos,
            "all_sets": all_sets,
            "name": name,
            "classes_text": classes_text,
            "description": description,
            "include": [str(t.pk) for t in include],
            "selected_negative": mark_negative,
            "action": "make_test_set",
            "selected": [str(v.pk) for v in videos],
            "action_checkbox_name": ACTION_CHECKBOX_NAME,
        })

    @admin.action(description="Import every new file in the videos folder")
    def import_all_new(self, request, queryset):
        taken = set(Video.objects.values_list("filename", flat=True))
        created = 0
        for filename in list_video_files():
            if filename in taken:
                continue
            name = jobs._unique_name(Path(filename).stem)
            Video.objects.create(name=name, filename=filename, status=Video.READY)
            created += 1
        if created:
            self.message_user(request, f"Imported {created} new video file(s).")
        else:
            self.message_user(request, "No new files to import.", level=messages.INFO)

    @admin.action(description="Re-download selected link-backed video(s)")
    def redownload(self, request, queryset):
        queued = 0
        for video in queryset:
            if not video.source_url:
                self.message_user(request, f"{video.name}: no source link to re-download.",
                                  level=messages.WARNING)
                continue
            video.status = Video.DOWNLOADING
            video.last_error = ""
            video.save(update_fields=["status", "last_error", "updated_at"])
            _queue().enqueue(jobs.download_video, video.id)
            queued += 1
        if queued:
            self.message_user(request, f"{queued} re-download job(s) queued — refresh to see progress.")

    # ------------------------------------------------------------------- urls
    def get_urls(self):
        custom = [
            path("play/", self.admin_site.admin_view(self.play_view),
                 name="videos_video_play"),
            path("stream/", self.admin_site.admin_view(self.stream_view),
                 name="videos_video_stream"),
            path("marketing-preview/",
                 self.admin_site.admin_view(self.marketing_preview_view),
                 name="videos_video_marketing_preview"),
            path("render-preset/save/",
                 self.admin_site.admin_view(self.render_preset_save_view),
                 name="videos_video_render_preset_save"),
            path("<int:pk>/segments/", self.admin_site.admin_view(self.segments_view),
                 name="videos_video_segments"),
            path("<int:pk>/boxes/", self.admin_site.admin_view(self.boxes_view),
                 name="videos_video_boxes"),
        ]
        return custom + super().get_urls()

    def boxes_view(self, request, pk):
        """The video box labeller lives only in the console (``/app/video-boxes/<pk>``,
        API ``console.media_pages.video_boxes``); this classic URL forwards there."""
        return redirect(f"/app/video-boxes/{int(pk)}")

    def segments_view(self, request, pk):
        """The "Mark incidents" page: GET renders the timeline editor, POST
        (JSON ``{"segments": [...], "complete": bool}``) replaces the clip's
        whole segment set — see :mod:`videos.services.video_segments`."""
        video = Video.objects.filter(pk=pk).first()
        if video is None:
            raise Http404("unknown video")
        if request.method == "POST":
            if not self.has_change_permission(request, video):
                return JsonResponse({"error": "You may not edit this video."}, status=403)
            try:
                body = json.loads(request.body or b"{}")
            except ValueError:
                return JsonResponse({"error": "Expected JSON."}, status=400)
            duration = None
            if video.exists():
                info = video_labels.probe(video)
                if info["fps"] and info["frames"]:
                    duration = info["frames"] / info["fps"]
            segments, error = video_segments.parse(body.get("segments"), duration)
            if error:
                return JsonResponse({"error": error}, status=400)
            video_segments.replace(video, segments, complete=bool(body.get("complete")),
                                   user=request.user)
            return JsonResponse({"segments": video_segments.serialize(video),
                                 "complete": video.incidents_marked})
        return TemplateResponse(request, "admin/videos/video_segments.html", {
            **self.admin_site.each_context(request),
            "title": f"Mark incidents — {video.name}",
            "video": video,
            "exists": video.exists(),
            "stream_url": reverse("admin:videos_video_stream") + f"?video={video.pk}",
            "segments": video_segments.serialize(video),
            "classes": video_segments.class_choices(video),
            "change_url": reverse("admin:videos_video_change", args=[video.pk]),
        })

    def marketing_preview_view(self, request):
        """Render one frame the way the finished marketing video will look.

        POSTs the whole step-2 form (the marketing template's preview button
        submits the same field names, so nothing has to be kept in sync) plus
        ``video``, ``position`` (0–1 along the clip) and optionally ``refresh=1``
        to re-run the model rather than re-use its cached answer for that frame.
        Returns the frame as a data URI.

        POST-only and staff-only for the same reason as the bundle-sync endpoint:
        a cache miss runs the model, which takes the trainer's GPU. The base64
        round-trip costs ~33% over serving bytes, and buys a reply that carries
        the box count and the cache flag alongside the image, and a page that
        needs no second request to show it.
        """
        if request.method != "POST":
            return JsonResponse({"error": "POST required."}, status=405)

        video = Video.objects.filter(pk=request.POST.get("video")).first()
        if video is None or not video.exists():
            return JsonResponse({"error": "No such video on disk."}, status=404)

        model_source = request.POST.get("model_source") or ""
        if model_source not in dict(InferenceJob.MODEL_SOURCE_CHOICES):
            return JsonResponse({"error": "Choose which kind of model to run."}, status=400)

        job, error = self._build_inference_job(request, video, model_source, marketing=True)
        if error:
            return JsonResponse({"error": error}, status=400)

        try:
            position = float(request.POST.get("position") or 0.5)
        except ValueError:
            position = 0.5

        # The model is remote (the trainer container) and the video is a file
        # someone else's tooling wrote: every failure here belongs in the preview
        # panel as text, not as an opaque 500 behind a fetch.
        try:
            result = inference.preview_frame(
                job, position, use_cache=not request.POST.get("refresh"))
        except Exception as exc:  # noqa: BLE001 - reported in the preview panel
            return JsonResponse({"error": f"{type(exc).__name__}: {exc}"}, status=500)

        encoded = base64.b64encode(result["jpeg"]).decode()
        return JsonResponse({
            "image": f"data:image/jpeg;base64,{encoded}",
            "width": result["width"],
            "height": result["height"],
            "boxes": result["boxes"],
            "detections": result["detections"],
            "frame_index": result["frame_index"],
            "frames_total": result["frames_total"],
            "cached": result["cached"],
        })

    def render_preset_save_view(self, request):
        """Save the Look section of the marketing form as a named preset.

        POSTs the whole form plus ``preset_name`` — same "the form is the
        payload" contract as the preview endpoint, so this knows nothing about
        individual knobs either. Saving by name is an **upsert**: pressing save
        again with a preset's own name is how you amend it, which is what
        someone who has just tweaked a loaded preset means by "save".

        The reply is the preset in the form's own shape, so the page can add it
        to the dropdown and select it without a reload.
        """
        if request.method != "POST":
            return JsonResponse({"error": "POST required."}, status=405)

        name = (request.POST.get("preset_name") or "").strip()
        if not name:
            return JsonResponse({"error": "Name the preset first."}, status=400)
        if len(name) > 120:
            return JsonResponse({"error": "That name is too long (120 max)."},
                                status=400)

        style, error = render_style.parse_form(request.POST)
        if error:
            return JsonResponse({"error": error}, status=400)

        preset, created = RenderPreset.objects.update_or_create(
            name=name, defaults={"style": style})
        return JsonResponse({
            "pk": preset.pk,
            "name": preset.name,
            "created": created,
            "values": render_style.form_values(style),
        })

    def play_view(self, request):
        video = Video.objects.filter(pk=request.GET.get("video")).first()
        if video is None:
            raise Http404("unknown video")
        context = {
            **self.admin_site.each_context(request),
            "title": f"Play — {video.name}",
            "video": video,
            "label_sources": video_labels.overlay_sources(video),
            "exists": video.exists(),
            "stream_url": reverse("admin:videos_video_stream") + f"?video={video.pk}",
        }
        return TemplateResponse(request, "admin/videos/video_player.html", context)

    def stream_view(self, request):
        """Stream the mp4 bytes, honouring HTTP Range so the player can seek."""
        video = Video.objects.filter(pk=request.GET.get("video")).first()
        if video is None or not video.exists():
            raise Http404("video file not found")
        return streaming.serve(request, playback.stream_path(video))


@admin.register(RenderPreset)
class RenderPresetAdmin(admin.ModelAdmin):
    """Presets are created by the marketing form's "Save as preset" button; this
    page is for renaming, deleting, and reading back exactly what a look is."""

    list_display = ["name", "summary", "updated_at"]
    search_fields = ["name"]
    readonly_fields = ["created_at", "updated_at"]
    ordering = ["name"]

    @admin.display(description="look")
    def summary(self, obj):
        return obj.summary()


@admin.register(FrameExtractionJob)
class FrameExtractionJobAdmin(admin.ModelAdmin):
    """Read-only log of "Extract frames…" runs — rows are only created by the action."""

    list_display = ["video", "dataset_name", "status_badge", "frames_extracted",
                     "dataset_link", "created_at"]
    list_filter = ["status"]
    search_fields = ["dataset_name", "video__name"]
    readonly_fields = [f.name for f in FrameExtractionJob._meta.fields]
    ordering = ["-created_at"]

    def has_add_permission(self, request):
        return False

    @admin.display(description="status", ordering="status")
    def status_badge(self, obj):
        return _job_status_badge(obj.status)

    @admin.display(description="dataset")
    def dataset_link(self, obj):
        if not obj.dataset_id:
            return "—"
        url = reverse("admin:fleet_dataset_change", args=[obj.dataset_id])
        return format_html('<a href="{}">{}</a>', url, obj.dataset.name)


@admin.register(InferenceJob)
class InferenceJobAdmin(admin.ModelAdmin):
    """Read-only log of "Run model inference…" runs — rows are only created by the action."""

    list_display = ["video", "model_display", "pipeline", "look", "status_badge",
                     "frames_processed", "play_link", "download_link", "created_at"]
    list_filter = ["status", "model_source", "pipeline", "trained_model"]
    search_fields = ["video__name", "trained_model__name", "artifact_path",
                     "bundle_path"]
    readonly_fields = [f.name for f in InferenceJob._meta.fields]
    ordering = ["-created_at"]

    def has_add_permission(self, request):
        return False

    def get_queryset(self, request):
        # Marketing renders live under their own "Marketing videos" tab (see
        # MarketingVideoAdmin below) so they don't clutter this one — same split
        # as training.admin.TrainingRunAdmin / FineTuningRunAdmin.
        return super().get_queryset(request).filter(render_style={})

    def get_actions(self, request):
        """Relabel the stock ``delete_selected`` so it's clear the annotated
        mp4 goes with the row, not just orphaned under ``inferred/``.

        The file removal itself lives in ``videos.signals`` (a ``post_delete``
        receiver) rather than here, so it also fires when a row disappears by
        cascade (e.g. deleting the row's ``TrainedModel``) — a path that never
        goes through this ``ModelAdmin`` at all.
        """
        actions = super().get_actions(request)
        if "delete_selected" in actions:
            func, name, _desc = actions["delete_selected"]
            actions["delete_selected"] = (
                func, name,
                "Delete selected inferred videos (also deletes the annotated file)",
            )
        return actions

    @admin.display(description="status", ordering="status")
    def status_badge(self, obj):
        return _job_status_badge(obj.status)

    @admin.display(description="model")
    def model_display(self, obj):
        """The trained model's name, or the exported artifact's / bundle's path."""
        if obj.model_source == InferenceJob.EXPORTED:
            return format_html('<span title="exported artifact">{}</span>',
                               obj.artifact_path or "—")
        if obj.model_source == InferenceJob.BUNDLE:
            return format_html('<span title="infer bundle">{}</span>',
                               obj.bundle_path or "—")
        if not obj.trained_model_id:
            return "—"
        url = reverse("admin:training_trainedmodel_change", args=[obj.trained_model_id])
        return format_html('<a href="{}">{}</a>', url, obj.trained_model.name)

    @admin.display(description="look")
    def look(self, obj):
        """Which of the two overlays this row was rendered with, and the couple of
        style choices that actually change what the clip looks like from across
        the room — enough to tell two marketing renders of the same clip apart in
        the list, with the full style dict on the row's own page."""
        if not obj.render_style:
            return format_html('<span style="color:#9ca3af">plain</span>')
        style = render_style.normalize(obj.render_style)
        # The relabel earns its place here: it is the one style choice that changes
        # what the clip *says* rather than how it looks, so a row rendered with one
        # should never be mistaken for the model's own labels.
        forced = style["force_class"]
        return format_html(
            '<span title="{}">🎬 {} · {}{}</span>',
            "marketing render", style["box_style"], style["palette"],
            f" · all “{forced}”" if forced else "",
        )

    @admin.display(description="")
    def play_link(self, obj):
        if not obj.output_exists():
            return "—"
        url = reverse(f"admin:{self._url_name('play')}") + f"?job={obj.pk}"
        return format_html('<a class="button" href="{}">▶ play</a>', url)

    @admin.display(description="")
    def download_link(self, obj):
        # Same trick as the player page's own download button: a same-origin
        # link with a `download` attribute makes the browser save the file
        # rather than navigate to it, with no server-side attachment handling
        # needed — the stream endpoint already serves the raw mp4 bytes.
        if not obj.output_exists():
            return "—"
        url = reverse(f"admin:{self._url_name('stream')}") + f"?job={obj.pk}"
        return format_html(
            '<a class="button" href="{}" download="{}">⭳ download</a>',
            url, obj.output_filename,
        )

    def _url_name(self, suffix: str) -> str:
        """A URL name scoped to this ModelAdmin's own model.

        MarketingVideoAdmin subclasses this admin over the MarketingVideo proxy
        (see videos.models.MarketingVideo) rather than overriding get_urls, so
        deriving the name from ``self.model`` — the same trick Django's own
        admin uses for its changelist/add/change routes, and
        training.admin.TrainingRunAdmin uses for the same reason — is what
        keeps its routes (``videos_marketingvideo_play`` etc.) distinct from
        InferenceJobAdmin's, instead of two ``path()`` entries silently sharing
        one name and ``reverse()`` picking whichever was registered last.
        """
        opts = self.model._meta
        return f"{opts.app_label}_{opts.model_name}_{suffix}"

    def get_urls(self):
        custom = [
            path("play/", self.admin_site.admin_view(self.play_view),
                 name=self._url_name("play")),
            path("stream/", self.admin_site.admin_view(self.stream_view),
                 name=self._url_name("stream")),
        ]
        return custom + super().get_urls()

    def play_view(self, request):
        job = InferenceJob.objects.select_related("video").filter(
            pk=request.GET.get("job")).first()
        if job is None:
            raise Http404("unknown inference job")
        context = {
            **self.admin_site.each_context(request),
            "title": f"Inferred — {job.video.name}",
            "job": job,
            "exists": job.output_exists(),
            "stream_url": reverse(f"admin:{self._url_name('stream')}") + f"?job={job.pk}",
        }
        return TemplateResponse(request, "admin/videos/inference_player.html", context)

    def stream_view(self, request):
        """Stream the annotated mp4, honouring HTTP Range so the player can seek."""
        job = InferenceJob.objects.filter(pk=request.GET.get("job")).first()
        if job is None or not job.output_exists():
            raise Http404("inference output not found")
        return streaming.serve(request, job.output_path())


@admin.register(MarketingVideo)
class MarketingVideoAdmin(InferenceJobAdmin):
    """"Marketing videos" tab: the same log as "Inferred videos", scoped to the
    runs made by "Run model inference for marketing…".

    A plain subclass over the ``MarketingVideo`` proxy (see
    ``videos.models.MarketingVideo``) — every display, action, and the play/
    stream views (see ``InferenceJobAdmin._url_name``) come along for free.
    Only the queryset differs, and only in which half of the split it keeps.
    """

    def get_queryset(self, request):
        return InferenceJob.objects.exclude(render_style={})


# ----------------------------------------------------------------- video evals
_DEFAULT_EVAL_FRAME_STRIDE = VideoEvalRun._meta.get_field("frame_stride").default
_DEFAULT_PREDICTION_FLOOR = VideoEvalRun._meta.get_field("prediction_floor").default
#: One VLM answer per second at 25 fps: a VLM costs about a second per frame,
#: so the detector default (every 5th frame) would take ~5x real time.
_DEFAULT_VLM_FRAME_STRIDE = 25


@admin.register(VideoTestSet)
class VideoTestSetAdmin(admin.ModelAdmin):
    """Named groups of clips a model is tested against — see
    :class:`videos.models.VideoTestSet`. "Evaluate a model on this test set…"
    queues a :class:`VideoEvalRun` over it."""

    list_display = ["name", "video_count", "negative_count", "classes_display",
                    "labelled_by", "eval_count", "stale_evals", "updated_at"]
    search_fields = ["name", "description"]
    filter_horizontal = ["videos", "negative_videos"]
    fields = ["name", "description", "classes_text", "videos", "negative_videos"]
    actions = ["evaluate", "top_up_evals", "set_up_annotation", "sync_annotation"]

    @admin.display(description="stale evals")
    def stale_evals(self, obj):
        """Finished evals of this set that lack clips added to it since."""
        stale = [r.pk for r in obj.eval_runs.filter(status__in=VideoEvalRun.TERMINAL_STATUSES)
                 if eval_topup.staleness(r) is not None]
        if not stale:
            return "—"
        url = (reverse("admin:videos_videoevalrun_changelist")
               + "?id__in=" + ",".join(map(str, stale)))
        return format_html('<a href="{}">{} stale</a>', url, len(stale))

    @admin.action(description="Score new clips on this set's stale evals")
    def top_up_evals(self, request, queryset):
        """Every finished eval of the selected sets that is missing clips added
        since it ran: score just those clips and fold them into the run."""
        runs = [r for test_set in queryset
                for r in test_set.eval_runs.filter(
                    status__in=VideoEvalRun.TERMINAL_STATUSES).order_by("pk")
                if eval_topup.staleness(r) is not None]
        if not runs:
            self.message_user(request, "No stale evals on the selected set(s).")
            return
        queued, current, skipped = _top_up(runs)
        for pk, why in skipped:
            self.message_user(request, f"#{pk}: {why}.", level=messages.WARNING)
        self.message_user(request, _top_up_message(queued, current))

    @admin.display(description="classes")
    def classes_display(self, obj):
        return ", ".join(obj.class_names()) or "—"

    @admin.display(description="labelled by")
    def labelled_by(self, obj):
        projects = list(obj.annotation_projects.select_related("annotator"))
        if not projects:
            return "—"
        url = (reverse("admin:videos_videoannotationproject_changelist")
               + f"?test_set__id__exact={obj.pk}")
        return format_html('<a href="{}">{}</a>', url,
                           ", ".join(p.annotator.username for p in projects))

    @admin.action(description="Set up annotation in Label Studio…")
    def set_up_annotation(self, request, queryset):
        """One Label Studio project per (test set, chosen annotator), one task
        per clip, boxes tracked through time — see
        :mod:`videos.services.video_labels`. Re-running imports clips added to
        the set since and pushes an edited class list."""
        from fleet.models import Annotator

        test_sets = list(queryset)
        unready = [t.name for t in test_sets if not t.class_names() or not t.videos.exists()]
        if unready:
            self.message_user(
                request, "Give every set its classes and at least one video first: "
                + ", ".join(unready), level=messages.WARNING)
            return None
        annotators = list(Annotator.objects.filter(
            status=Annotator.ACTIVE).order_by("username"))
        if not annotators:
            self.message_user(request, "No active annotators.", level=messages.WARNING)
            return None

        base_url = (request.POST.get("base_url") or "").strip()
        if request.POST.get("apply"):
            chosen = [a for a in annotators
                      if str(a.pk) in request.POST.getlist("annotators")]
            if not chosen:
                self.message_user(request, "Choose at least one annotator.",
                                  level=messages.WARNING)
            elif not base_url.startswith(("http://", "https://")):
                self.message_user(request, "The base URL must start with http:// or "
                                  "https://.", level=messages.WARNING)
            else:
                count = 0
                for test_set in test_sets:
                    for annotator in chosen:
                        project, _ = VideoAnnotationProject.objects.get_or_create(
                            test_set=test_set, annotator=annotator)
                        project.last_status = "queued"
                        project.save(update_fields=["last_status"])
                        _queue().enqueue(jobs.setup_video_annotation, project.pk, base_url)
                        count += 1
                self.message_user(
                    request, f"{count} Label Studio setup job(s) queued — see Video "
                    "annotation projects for progress.")
                return None

        return TemplateResponse(request, "admin/videos/video_annotation_setup.html", {
            **self.admin_site.each_context(request),
            "title": "Set up video annotation in Label Studio",
            "test_sets": test_sets,
            "annotators": annotators,
            "chosen": request.POST.getlist("annotators"),
            "base_url": base_url or request.build_absolute_uri("/").rstrip("/"),
            "action": "set_up_annotation",
            "selected": [str(t.pk) for t in test_sets],
            "action_checkbox_name": ACTION_CHECKBOX_NAME,
        })

    @admin.action(description="Sync video labels from Label Studio")
    def sync_annotation(self, request, queryset):
        projects = VideoAnnotationProject.objects.filter(
            test_set__in=queryset, ls_project_id__isnull=False)
        count = _queue_video_syncs(projects)
        self.message_user(request, f"{count} sync job(s) queued.")

    @admin.display(description="videos")
    def video_count(self, obj):
        return obj.videos.count()

    @admin.display(description="negative")
    def negative_count(self, obj):
        return len(obj.negative_ids())

    @admin.display(description="evals")
    def eval_count(self, obj):
        count = obj.eval_runs.count()
        if not count:
            return "—"
        url = (reverse("admin:videos_videoevalrun_changelist")
               + f"?test_set__id__exact={obj.pk}")
        return format_html('<a href="{}">{}</a>', url, count)

    @admin.action(description="Evaluate a model on this test set…")
    def evaluate(self, request, queryset):
        """Two steps, same shape as the Videos tab's "Run model inference…": pick
        where the model comes from, then the model, its pipeline (the shared
        half, ``training.services.inference_form``) and this run's own knobs."""
        if queryset.count() != 1:
            self.message_user(request, "Select exactly one test set.",
                              level=messages.WARNING)
            return None
        test_set = queryset.first()
        videos = list(test_set.videos.order_by("pk"))
        negatives = test_set.negative_ids()
        for video in videos:  # for the clip list on the form
            video.negative = video.pk in negatives
        if not videos:
            self.message_user(request, f"{test_set.name} has no videos yet.",
                              level=messages.WARNING)
            return None
        missing = [v.name for v in videos if not v.exists()]
        if missing:
            self.message_user(
                request, f"No file on disk yet for: {', '.join(missing)}",
                level=messages.WARNING)
            return None

        base_context = {
            **self.admin_site.each_context(request),
            "test_set": test_set,
            "videos": videos,
            "action": "evaluate",
            "selected": [str(test_set.pk)],
            "action_checkbox_name": ACTION_CHECKBOX_NAME,
            "title": f"Evaluate a model — {test_set.name}",
        }

        model_source = request.POST.get("model_source") or ""
        if model_source not in dict(VideoEvalRun.MODEL_SOURCE_CHOICES):
            if request.POST.get("configure") or request.POST.get("apply"):
                self.message_user(request, "Choose which kind of model to run.",
                                  level=messages.WARNING)
            from vlm.services import alerting as vlm_alerting

            step = inference_form.source_step_context()
            step["model_source_choices"] = VideoEvalRun.MODEL_SOURCE_CHOICES
            return TemplateResponse(request, "admin/videos/video_eval_source.html", {
                **base_context, **step,
                "vlm_count": len(vlm_alerting.model_choices()),
            })

        if model_source == VideoEvalRun.VLM:
            return self._vlm_eval(request, test_set, videos, base_context)

        if request.POST.get("apply"):
            run, error = self._build_eval_run(request, test_set, model_source)
            if error:
                self.message_user(request, error, level=messages.WARNING)
            else:
                run.save()
                run.snapshot_videos(videos, test_set)
                _queue().enqueue(jobs.run_video_eval, run.id,
                                 job_timeout=jobs.VIDEO_EVAL_JOB_TIMEOUT)
                self.message_user(
                    request,
                    f"Video eval queued: {run.model_label()} [{run.pipeline}] on "
                    f"{test_set.name} ({len(videos)} clip(s)).")
                return redirect(reverse("admin:videos_videoevalrun_change",
                                        args=[run.pk]))

        model_ctx = inference_form.model_context(model_source, request.POST)
        values = inference_form.form_values(
            model_ctx["defaults"], request.POST,
            extra={"frame_stride": _DEFAULT_EVAL_FRAME_STRIDE,
                   "prediction_floor": _DEFAULT_PREDICTION_FLOOR})
        from training.node_actions import run_on_context

        return TemplateResponse(request, "admin/videos/video_eval.html", {
            **base_context,
            **run_on_context(),
            **model_ctx,
            **inference_form.pipeline_context(),
            "values": values,
            "class_sync_url": reverse("class-sync"),
            "test_set_classes": test_set.class_names(),
            "negative_count": sum(1 for v in videos if v.negative),  # set by evaluate()
            "score_threshold_help": (
                "The operating point: where reports start and what the summary "
                "counts. Boxes below it are still kept, down to the prediction "
                "floor."),
        })

    def _vlm_eval(self, request, test_set, videos, base_context):
        """Step 2 for a VLM: the model, the alert prompt and the frame stride.

        The run is an ordinary :class:`VideoEvalRun` — same per-clip prediction
        files, same alerts page — whose frames go to the VLM backend instead of
        the trainer; each class the answer names is a full-frame detection
        (``video_eval._ask_vlm``).
        """
        from training.node_actions import node_from_form, run_on_context
        from vlm.services import alerting as vlm_alerting

        from vlm.services import dataset_runner

        classes = test_set.class_names()
        # Unchecked checkboxes do not post: "absent" means off on a submit but
        # the default (on) on the first render.
        scored = (bool(request.POST.get("scored")) if request.POST.get("apply")
                  else True)
        yesno_prompt = (request.POST.get("yesno_prompt")
                        or dataset_runner.DEFAULT_YESNO_PROMPT)
        threshold_value = request.POST.get("score_threshold") or "0.5"
        if request.POST.get("apply"):
            node, error = node_from_form(request)
            form = None
            if error is None:
                form, error = vlm_alerting.parse_form(request.POST)
            stride = _parse_positive_int(request.POST.get("frame_stride"),
                                         default=_DEFAULT_VLM_FRAME_STRIDE)
            if error is None and stride is None:
                error = "Frame stride must be a positive integer."
            try:
                threshold = float(threshold_value)
            except (TypeError, ValueError):
                threshold = -1.0
            if error is None and scored and not 0 <= threshold <= 1:
                error = "The confidence threshold must be between 0 and 1."
            if error is None and scored and "{class}" not in yesno_prompt:
                error = ("The yes/no question needs {class} in it — it is asked once "
                         "per class with the class name there.")
            if error is None and not classes:
                error = (f"{test_set.name} has no classes — give it some, so there is "
                         f"something for an answer to name.")
            if error:
                self.message_user(request, error, level=messages.WARNING)
            else:
                model = form["model"]
                run = VideoEvalRun(
                    test_set=test_set,
                    test_set_name_snapshot=test_set.name,
                    model_source=VideoEvalRun.VLM,
                    vlm_model=model,
                    vlm_config_snapshot=model.config(),
                    vlm_prompt=yesno_prompt if scored else form["prompt"],
                    vlm_classes=classes,
                    vlm_scored=scored,
                    vlm_negation_aware=form["negation"],
                    model_label_snapshot=f"VLM {model.name}",
                    frame_stride=stride,
                    score_threshold=threshold if scored else 0.5,
                    # Scored: keep every frame's P(yes) as a box, so the alert
                    # and frame curves sweep all the way down.
                    prediction_floor=0.0 if scored else 0.5,
                    node=node,
                )
                run.save()
                run.snapshot_videos(videos, test_set)
                _queue().enqueue(jobs.run_video_eval, run.id,
                                 job_timeout=jobs.VIDEO_EVAL_JOB_TIMEOUT)
                self.message_user(
                    request, f"VLM alerting eval queued: {model.name} on "
                             f"{test_set.name} ({len(videos)} clip(s))"
                             + (f" on build node {node.name}." if node else "."))
                return redirect(reverse("admin:videos_videoevalrun_change",
                                        args=[run.pk]))

        stride = request.POST.get("frame_stride") or str(_DEFAULT_VLM_FRAME_STRIDE)
        try:
            frames_hint = sum(
                (count + int(stride) - 1) // int(stride)
                for count, _fps in (video_eval._frame_count(v.path()) for v in videos))
        except (ValueError, ZeroDivisionError):
            frames_hint = "?"
        choices = vlm_alerting.model_choices()
        selected = request.POST.get("vlm_model") or ""
        if not selected:
            cached = [m for m, ok in choices if ok]
            selected = str(cached[0].pk) if cached else ""
        return TemplateResponse(request, "admin/vlm/eval_vlm.html", {
            **base_context,
            "subject": f"{test_set.name} ({len(videos)} clip{'s' if len(videos) != 1 else ''})",
            "unit": "frame",
            "classes": classes,
            "vlm_choices": choices,
            "selected_vlm": selected,
            "vlm_prompt": request.POST.get("vlm_prompt")
                          or vlm_alerting.default_prompt(classes),
            "negation_aware": bool(request.POST.get("negation_aware")),
            "scored": scored,
            "yesno_prompt": yesno_prompt,
            "score_threshold": threshold_value,
            "frame_stride": stride,
            "frames_hint": frames_hint,
            **run_on_context(),
            "values": {"run_on": request.POST.get("run_on") or ""},
        })

    @staticmethod
    def _build_eval_run(request, test_set, model_source):
        """Validate the step-2 POST into an unsaved :class:`VideoEvalRun`;
        ``(run, None)`` or ``(None, message)``."""
        from training.node_actions import node_from_form

        node, error = node_from_form(request)
        if error:
            return None, error
        model_fields, error = inference_form.parse_model_source(request.POST, model_source)
        if error:
            return None, error
        knobs, error = inference_form.parse_pipeline_fields(request.POST)
        if error:
            return None, error

        frame_stride = _parse_positive_int(
            request.POST.get("frame_stride"), default=_DEFAULT_EVAL_FRAME_STRIDE)
        if frame_stride is None:
            return None, "Frame stride must be a positive integer."
        floor = _parse_float_in_range(
            request.POST.get("prediction_floor"), _DEFAULT_PREDICTION_FLOOR, 0.0, 1.0)
        if floor is None:
            return None, "Prediction floor must be between 0 and 1."
        if floor > knobs["score_threshold"]:
            return None, ("Prediction floor must not be above the score threshold — "
                          "the operating point has to be among the stored boxes.")
        from training.services import class_sync

        class_map, error = class_sync.parse_posted(request.POST, test_set.class_names())
        if error:
            return None, error

        run = VideoEvalRun(
            node=node,
            test_set=test_set,
            test_set_name_snapshot=test_set.name,
            model_source=model_source,
            frame_stride=frame_stride,
            prediction_floor=floor,
            class_map=class_map,
            **model_fields,
            **knobs,
        )
        try:
            run.sync_bundle()
        except ValueError as exc:
            return None, str(exc)
        run.model_label_snapshot = run.model_label()
        try:
            video_eval.build_payload(run)
        except RuntimeError as exc:
            return None, str(exc)
        # "auto" (the default): DeepStream whenever the run can go there.
        from videos.services import ds_eval

        wanted = request.POST.get("backend") or "auto"
        why_not = ds_eval.ineligible(run)
        if wanted == VideoEvalRun.DEEPSTREAM and why_not:
            return None, f"Cannot run on DeepStream: {why_not}."
        if wanted == "auto":
            wanted = VideoEvalRun.TRAINER_BACKEND if why_not else VideoEvalRun.DEEPSTREAM
        if wanted not in dict(VideoEvalRun.BACKEND_CHOICES):
            return None, "Unknown backend."
        run.backend = wanted
        return run, None


def _section(request, run, *others):
    """``(clip ids or None, stride or None, error)`` -- the section bar of the
    alerts and head-to-head pages: which clips (``clips`` / ``clip_q`` /
    ``clip_kind``, see ``video_analytics.clip_filter``) and at what frame
    stride (``stride``, see ``video_analytics.scored_at``) to score."""
    only, error = video_analytics.clip_filter(run, request.GET)
    if error:
        return None, None, error
    stride, error = video_analytics.parse_stride(request.GET)
    if error:
        return None, None, error
    error = video_analytics.stride_problem(stride, run, *others)
    if error:
        return None, None, error
    return only, stride, None


def _gt_choices(run) -> list[tuple[str, str]]:
    """``(value, label)`` for the alerts page's ground-truth picker: every
    annotator with synced tracks on the run's clips, then the hand-marked
    incidents when any of its clips is marked complete. When more than one
    source labelled the clips, every source at once comes first -- the default,
    as it is for the per-frame metrics (``scoring_annotator``): a source that
    labelled one clip must not become the whole run's truth by sorting first."""
    annotators = video_matches.labelled_annotators(run)
    choices = [(username, f"labels by {username}") for username in annotators]
    if len(annotators) > 1:
        choices.insert(0, (video_matches.ALL_SOURCES,
                           video_matches.annotator_label(video_matches.ALL_SOURCES)))
    if video_segments.run_marked_video_ids(run):
        choices.append((video_segments.SEGMENTS_GT, "marked incidents"))
    return choices


def _scoring_links(run) -> list[dict]:
    """``[{"label", "url"}]`` into Tag analytics for ``run``: one link, scored
    against every label source at once when more than one labelled its clips
    (the page's ``label_source`` tag slices them apart again)."""
    if not run.results:
        return []
    username = video_matches.scoring_annotator(run)
    if username is None:
        return []
    return [{"label": f"📊 tag analytics — {video_matches.annotator_label(username)}",
             "url": video_tag_analysis.analytics_url(run, username)}]


def _queue_video_syncs(projects) -> int:
    count = 0
    for project in projects:
        project.last_status = "queued"
        project.save(update_fields=["last_status"])
        _queue().enqueue(jobs.sync_video_annotation, project.pk)
        count += 1
    return count


@admin.register(VideoAnnotationProject)
class VideoAnnotationProjectAdmin(admin.ModelAdmin):
    """Test sets being labelled in Label Studio, one row per annotator. Rows are
    created by the test set's "Set up annotation in Label Studio…" action."""

    list_display = ["__str__", "test_set", "annotator", "ls_link", "status_badge",
                    "clips_labelled", "last_synced_at"]
    list_filter = ["test_set", "annotator", "last_status"]
    readonly_fields = [f.name for f in VideoAnnotationProject._meta.fields
                       if f.name != "sync_summary"] + ["ls_link", "summary_table"]
    exclude = ["sync_summary"]
    actions = ["sync", "resetup"]

    def has_add_permission(self, request):
        return False

    @admin.display(description="status", ordering="last_status")
    def status_badge(self, obj):
        return _job_status_badge(obj.last_status)

    @admin.display(description="Label Studio")
    def ls_link(self, obj):
        if obj.ls_project_id is None:
            return "—"
        return format_html('<a href="{}/projects/{}" target="_blank">open ↗</a>',
                           obj.annotator.ls_url.rstrip("/"), obj.ls_project_id)

    @admin.display(description="clips labelled")
    def clips_labelled(self, obj):
        if not obj.sync_summary:
            return "—"
        done = sum(1 for e in obj.sync_summary.values() if e.get("status") == "labelled")
        return f"{done} / {obj.test_set.videos.count()}"

    @admin.display(description="last sync")
    def summary_table(self, obj):
        if not obj.sync_summary:
            return "—"
        rows = []
        for entry in obj.sync_summary.values():
            notes = []
            if entry.get("unlabelled_tracks"):
                notes.append(f"{entry['unlabelled_tracks']} track(s) with no label dropped")
            if entry.get("unknown_classes"):
                notes.append("labels not in the set's classes: "
                             + ", ".join(entry["unknown_classes"]))
            rows.append(format_html(
                "<tr><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>",
                entry.get("name", ""), entry.get("status", ""),
                entry.get("tracks", "—"), entry.get("keyframes", "—"),
                entry.get("labelled_frames", "—"), "; ".join(notes) or "—"))
        return format_html(
            "<table><thead><tr><th>clip</th><th>status</th><th>tracks</th>"
            "<th>keyframes</th><th>frames with a box</th><th>notes</th></tr></thead>"
            "<tbody>{}</tbody></table>", mark_safe("".join(rows)))

    @admin.action(description="Sync from Label Studio")
    def sync(self, request, queryset):
        count = _queue_video_syncs(queryset.filter(ls_project_id__isnull=False))
        self.message_user(request, f"{count} sync job(s) queued.")

    @admin.action(description="Re-run setup (import clips added to the set)")
    def resetup(self, request, queryset):
        count = 0
        for project in queryset.exclude(stream_base_url=""):
            project.last_status = "queued"
            project.save(update_fields=["last_status"])
            _queue().enqueue(jobs.setup_video_annotation, project.pk,
                             project.stream_base_url)
            count += 1
        self.message_user(request, f"{count} setup job(s) queued.")


@admin.register(VideoEvalRun)
class VideoEvalRunAdmin(admin.ModelAdmin):
    """Read-only log of video evals — rows are only created by the test set's
    "Evaluate a model on this test set…" action."""

    list_display = ["__str__", "pipeline", "status_badge", "progress", "coverage",
                    "score_threshold", "frame_stride", "created_at", "analytics_link"]
    list_filter = ["status", "model_source", "pipeline", "test_set"]
    search_fields = ["test_set_name_snapshot", "model_label_snapshot",
                     "artifact_path", "bundle_path"]
    readonly_fields = [*(f.name for f in VideoEvalRun._meta.fields), "results_table",
                       "analytics_link", "scoring_links", "coverage"]
    exclude = ["results", "videos"]
    actions = ["watch_predictions", "compare_two_runs", "run_on_node", "stop_runs",
               "resume_runs", "top_up_runs"]

    @admin.action(description="Watch the model's boxes on the clips…")
    def watch_predictions(self, request, queryset):
        """Play the run's clips with every box the model stored drawn over
        them — a console page (``/app/video-evals/<pk>/watch``)."""
        if queryset.count() != 1:
            self.message_user(request, "Select exactly one video eval to watch.",
                              level=messages.WARNING)
            return None
        return redirect(reverse("admin:videos_videoevalrun_watch",
                                args=[queryset.first().pk]))

    def watch_view(self, request, pk):
        """The player lives only in the console; this classic URL forwards there."""
        return redirect(f"/app/video-evals/{int(pk)}/watch")

    @admin.action(description="Run on build node…")
    def run_on_node(self, request, queryset):
        """Score the selected run(s) again, on another machine's GPU: the clips and
        the model go to the node once, the frame loop runs there as one job, and the
        per-clip prediction files come back (``video_eval._run_on_node``)."""
        from training.node_actions import run_on_node

        def skip(run):
            if run.status not in VideoEvalRun.TERMINAL_STATUSES:
                return f"it is {run.status}"
            if not run.videos.exists():
                return "it has no clips"
            return None

        def enqueue(run, prev_job, _mode):
            from training.jobs import depends_on

            # A node run starts from scratch, so the last attempt's progress and
            # error would only mislead while this one waits its turn.
            run.status = VideoEvalRun.QUEUED
            run.frames_processed = 0
            run.errors_count = 0
            run.last_error = ""
            run.save(update_fields=["status", "frames_processed", "errors_count",
                                    "last_error"])
            return _queue().enqueue(jobs.run_video_eval, run.pk,
                                    depends_on=depends_on(prev_job),
                                    job_timeout=jobs.VIDEO_EVAL_JOB_TIMEOUT)

        return run_on_node(self, request, queryset, noun="video eval(s)",
                           enqueue=enqueue, skip=skip)

    def get_fields(self, request, obj=None):
        fields = [f for f in super().get_fields(request, obj)
                  if f not in ("results_table", "results", "analytics_link", "scoring_links")]
        return ["analytics_link", "scoring_links", "results_table", *fields]

    def has_add_permission(self, request):
        return False

    def get_actions(self, request):
        actions = super().get_actions(request)
        if "delete_selected" in actions:
            func, name, _desc = actions["delete_selected"]
            actions["delete_selected"] = (
                func, name, "Delete selected video evals (also deletes their predictions)",
            )
        return actions

    @admin.display(description="status", ordering="status")
    def status_badge(self, obj):
        return _job_status_badge(obj.status)

    @admin.display(description="frames")
    def progress(self, obj):
        if obj.frames_total:
            return f"{obj.frames_processed} / {obj.frames_total}"
        return obj.frames_processed or "—"

    @admin.display(description="set coverage")
    def coverage(self, obj):
        """Whether the run still covers its test set: clips added to the set
        since it was queued (or changed negative marks) make it stale; the
        "Score new test-set clips" action catches it up."""
        if not obj.test_set_id:
            return "—"
        stale = eval_topup.staleness(obj)
        if stale is None:
            return "current"
        return format_html('<b style="color:#f59e0b;">●</b> {}', eval_topup.describe(stale))

    @admin.display(description="per clip")
    def results_table(self, obj):
        """Per-clip summary at the operating threshold. On a negative clip every
        detection is a false alarm, so its rate is the headline; elsewhere it is
        only a count of frames the model fired on."""
        if not obj.results:
            return "—"
        rows = []
        for entry in obj.results.values():
            rate = entry.get("detection_frame_rate")
            per_class = ", ".join(
                f"{cls} {v['frames']}" for cls, v in entry.get("per_class", {}).items())
            rows.append(format_html(
                "<tr><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td>"
                "<td>{}</td><td>{}</td></tr>",
                entry.get("name", ""),
                "negative" if entry.get("negative") else "—",
                f"{entry['duration_s']:.1f} s" if entry.get("duration_s") else "—",
                entry.get("frames_scored", 0),
                entry.get("errors", 0),
                f"{entry.get('frames_with_detection', 0)}"
                + (f" ({rate:.1%})" if rate is not None else ""),
                per_class or "—",
            ))
        return format_html(
            "<table><thead><tr><th>clip</th><th>ground truth</th><th>duration</th>"
            "<th>frames scored</th><th>errors</th><th>frames with a detection</th>"
            "<th>by class (frames)</th></tr></thead><tbody>{}</tbody></table>",
            mark_safe("".join(rows)),
        )

    @admin.display(description="")
    def analytics_link(self, obj):
        if not obj.results:
            return "—"
        url = reverse("admin:videos_videoevalrun_analytics", args=[obj.pk])
        watch = reverse("admin:videos_videoevalrun_watch", args=[obj.pk])
        return format_html('<a class="button" href="{}">📈 alerts &amp; false alarms</a> '
                           '<a class="button" href="{}">▶ watch the boxes</a>', url, watch)

    @admin.display(description="per-frame accuracy")
    def scoring_links(self, obj):
        """One Tag analytics link per annotator whose tracked boxes cover any
        of this run's clips — the run scored against their labels."""
        links = _scoring_links(obj)
        if not links:
            return "— (label the test set in Label Studio and sync it)"
        return format_html_join(" ", '<a class="button" href="{}">{}</a>',
                                ((link["url"], link["label"]) for link in links))

    def get_urls(self):
        view = self.admin_site.admin_view
        custom = [
            path("<int:pk>/watch/", view(self.watch_view),
                 name="videos_videoevalrun_watch"),
            path("<int:pk>/analytics/", view(self.analytics_view),
                 name="videos_videoevalrun_analytics"),
            path("<int:pk>/analytics/data/", view(self.analytics_data_view),
                 name="videos_videoevalrun_analytics_data"),
            path("<int:pk>/analytics/rules/", view(self.analytics_rules_view),
                 name="videos_videoevalrun_analytics_rules"),
            path("<int:pk>/analytics/best/", view(self.analytics_best_view),
                 name="videos_videoevalrun_analytics_best"),
            path("<int:pk>/analytics/frames/", view(self.analytics_frames_view),
                 name="videos_videoevalrun_analytics_frames"),
            path("<int:pk>/analytics/timeline/", view(self.analytics_timeline_view),
                 name="videos_videoevalrun_analytics_timeline"),
            path("<int:pk>/analytics/thumb/", view(self.analytics_thumb_view),
                 name="videos_videoevalrun_analytics_thumb"),
            path("<int:pk>/analytics/tracker/", view(self.analytics_tracker_view),
                 name="videos_videoevalrun_analytics_tracker"),
            path("compare/", view(self.compare_view), name="videos_videoevalrun_compare"),
            path("compare/data/", view(self.compare_data_view),
                 name="videos_videoevalrun_compare_data"),
            path("compare/rules/", view(self.compare_rules_view),
                 name="videos_videoevalrun_compare_rules"),
            path("compare/best/", view(self.compare_best_view),
                 name="videos_videoevalrun_compare_best"),
        ]
        return custom + super().get_urls()

    def _run_or_404(self, pk):
        run = VideoEvalRun.objects.filter(pk=pk).first()
        if run is None:
            raise Http404("unknown video eval")
        return run

    def analytics_view(self, request, pk):
        """Alert events and false alarms under an adjustable rule — see
        :mod:`videos.services.video_analytics`. The page is a shell; every
        number comes from :meth:`analytics_data_view`, re-asked as the rule
        changes, so there is one implementation of the rule and it is tested."""
        run = self._run_or_404(pk)
        return TemplateResponse(request, "admin/videos/video_eval_analytics.html", {
            **self.admin_site.each_context(request),
            "title": f"Alerts & false alarms — {run}",
            "run": run,
            "data_url": reverse("admin:videos_videoevalrun_analytics_data", args=[pk]),
            "frames_url": reverse("admin:videos_videoevalrun_analytics_frames", args=[pk]),
            "thumb_url": reverse("admin:videos_videoevalrun_analytics_thumb", args=[pk]),
            "rules_url": reverse("admin:videos_videoevalrun_analytics_rules", args=[pk]),
            "default_variants": video_analytics.DEFAULT_VARIANTS,
            "stream_url": reverse("admin:videos_video_stream"),
            "change_url": reverse("admin:videos_videoevalrun_change", args=[pk]),
            "scoring_links": _scoring_links(run),
            "gt_choices": _gt_choices(run),
        })

    def analytics_data_view(self, request, pk):
        run = self._run_or_404(pk)
        rule, error = video_analytics.parse_rule(
            request.GET, default_conf=run.score_threshold)
        error = error or video_analytics.track_problem(run, rule)
        if error:
            return JsonResponse({"error": error}, status=400)
        gt = (request.GET.get("gt") or "").strip() or None
        if gt is not None and gt not in dict(_gt_choices(run)):
            return JsonResponse({"error": f"No ground truth {gt!r} for this run's clips."},
                                status=400)
        only, stride, error = _section(request, run)
        if error:
            return JsonResponse({"error": error}, status=400)
        # ``?timeline=0``: no per-clip timelines (most of the response on a big
        # set); the page asks analytics/timeline/ for the clip it opens.
        timelines = request.GET.get("timeline") != "0"
        with video_analytics.scored_at(stride, run) as (view,):
            return JsonResponse(video_analytics.report(view, rule, gt=gt, video_ids=only,
                                                       timelines=timelines))

    def analytics_timeline_view(self, request, pk):
        """One clip's confidence timeline and failed frames under the page's
        rule (class and size filters) and section stride."""
        run = self._run_or_404(pk)
        rule, error = video_analytics.parse_rule(
            request.GET, default_conf=run.score_threshold)
        error = error or video_analytics.track_problem(run, rule)
        if error:
            return JsonResponse({"error": error}, status=400)
        video_id = self._clip(request, run)
        stride, error = video_analytics.parse_stride(request.GET)
        error = error or video_analytics.stride_problem(stride, run)
        if error:
            return JsonResponse({"error": error}, status=400)
        with video_analytics.scored_at(stride, run) as (view,):
            return JsonResponse(video_analytics.clip_timeline(view, video_id, rule))

    def analytics_rules_view(self, request, pk):
        """The confidence sweep under several k-of-n / gap variants of the
        page's rule, for the rule comparison chart — asked separately because it
        costs a sweep per variant."""
        run = self._run_or_404(pk)
        rule, error = video_analytics.parse_rule(
            request.GET, default_conf=run.score_threshold)
        error = error or video_analytics.track_problem(run, rule)
        if error:
            return JsonResponse({"error": error}, status=400)
        variants, error = video_analytics.parse_variants(
            request.GET.get("variants", video_analytics.DEFAULT_VARIANTS), rule)
        if error:
            return JsonResponse({"error": error}, status=400)
        gt = (request.GET.get("gt") or "").strip() or None
        if gt is not None and gt not in dict(_gt_choices(run)):
            return JsonResponse({"error": f"No ground truth {gt!r} for this run's clips."},
                                status=400)
        only, stride, error = _section(request, run)
        if error:
            return JsonResponse({"error": error}, status=400)
        with video_analytics.scored_at(stride, run) as (view,):
            return JsonResponse(video_analytics.compare_rules(view, variants, gt=gt,
                                                              video_ids=only))

    def analytics_best_view(self, request, pk):
        """The best k-of-n and confidence for each goal the page measures
        (:func:`video_analytics.search_rules`), searched over every
        ``k ≤ n ≤ max_n`` under the page's gap, class and size filters.
        ``?max_per_hour=`` and ``?min_recall=`` set the goals' limits."""
        run = self._run_or_404(pk)
        rule, error = video_analytics.parse_rule(
            request.GET, default_conf=run.score_threshold)
        error = error or video_analytics.track_problem(run, rule)
        if error:
            return JsonResponse({"error": error}, status=400)
        gt = (request.GET.get("gt") or "").strip() or None
        if gt is not None and gt not in dict(_gt_choices(run)):
            return JsonResponse({"error": f"No ground truth {gt!r} for this run's clips."},
                                status=400)
        limits = {}
        for name, default, low, high in (
                ("max_n", video_analytics.SEARCH_MAX_N, 1, video_analytics.SEARCH_MAX_N_LIMIT),
                ("max_per_hour", video_analytics.SEARCH_MAX_PER_HOUR, 0.0, 1e6),
                ("min_recall", video_analytics.SEARCH_MIN_RECALL, 0.0, 1.0)):
            raw = (request.GET.get(name) or "").strip()
            try:
                value = (int(raw) if name == "max_n" else float(raw)) if raw else default
            except ValueError:
                value = None
            if value is None or not low <= value <= high:
                return JsonResponse({"error": f"{name} must be {low}–{high:g}."}, status=400)
            limits[name] = value
        only, stride, error = _section(request, run)
        if error:
            return JsonResponse({"error": error}, status=400)
        with video_analytics.scored_at(stride, run) as (view,):
            return JsonResponse(video_analytics.search_rules(view, rule, gt=gt,
                                                             video_ids=only, **limits))

    def _clip(self, request, run):
        try:
            video_id = int(request.GET.get("video") or "")
        except ValueError:
            raise Http404("unknown clip")
        if str(video_id) not in run.results:
            raise Http404("clip not in this run")
        if not video_eval.predictions_path(run, video_id).is_file():
            raise Http404("no predictions for this clip")
        return video_id

    def analytics_frames_view(self, request, pk):
        run = self._run_or_404(pk)
        return JsonResponse(video_analytics.frame_boxes(run, self._clip(request, run)))

    def analytics_tracker_view(self, request, pk):
        """The NvSORT config the run's DeepStream tracker ran with, as the YAML
        production's nvtracker loads (``ll-config-file``)."""
        from videos.services import ds_eval

        run = self._run_or_404(pk)
        text = ""
        config = video_eval.run_dir(run) / ".ds" / "tracker.yml"
        if config.is_file():
            text = config.read_text()
        text = text or ds_eval.tracker_yaml()
        if not text:
            raise Http404("no tracker config")
        response = HttpResponse(text, content_type="text/yaml")
        response["Content-Disposition"] = f'attachment; filename="nvsort-run{run.pk}.yml"'
        return response

    def analytics_thumb_view(self, request, pk):
        run = self._run_or_404(pk)
        video = Video.objects.filter(pk=self._clip(request, run)).first()
        if video is None or not video.exists():
            raise Http404("video file not found")
        rule, error = video_analytics.parse_rule(
            request.GET, default_conf=run.score_threshold)
        try:
            frame_index = int(request.GET.get("f") or "")
        except ValueError:
            frame_index = None
        if error or frame_index is None or frame_index < 0:
            return HttpResponse(error or "Invalid frame.", status=400)
        data = video_analytics.render_frame(run, video, frame_index, rule)
        if data is None:
            raise Http404("frame not readable")
        return HttpResponse(data, content_type="image/jpeg")

    # --------------------------------------------------------- head to head
    def _pair_or_404(self, request):
        runs = []
        for param in ("a", "b"):
            raw = request.GET.get(param) or ""
            run = VideoEvalRun.objects.filter(pk=raw).first() if raw.isdigit() else None
            if run is None:
                raise Http404(f"unknown video eval {raw!r}")
            runs.append(run)
        return runs

    @staticmethod
    def _shared_gt_choices(a, b) -> list[tuple[str, str]]:
        offered_b = dict(_gt_choices(b))
        return [(value, label) for value, label in _gt_choices(a) if value in offered_b]

    def compare_view(self, request):
        """Two runs over the same clips: ``?a=<pk>&b=<pk>``. A shell like the
        alerts page — every number comes from :meth:`compare_data_view`,
        re-asked as the rule changes."""
        a, b = self._pair_or_404(request)
        problems, warnings = video_compare.comparability(a, b)
        context = {
            **self.admin_site.each_context(request),
            "title": f"Head to head — {a.model_label()} vs {b.model_label()}",
            "a": a, "b": b, "problems": problems, "warnings": warnings,
            "data_url": reverse("admin:videos_videoevalrun_compare_data"),
            "swap_url": reverse("admin:videos_videoevalrun_compare") + "?"
                        + urlencode({"a": b.pk, "b": a.pk}),
            "analytics_a": reverse("admin:videos_videoevalrun_analytics", args=[a.pk]),
            "analytics_b": reverse("admin:videos_videoevalrun_analytics", args=[b.pk]),
            "gt_choices": [] if problems else self._shared_gt_choices(a, b),
            "common_clips": 0 if problems else len(video_compare.common_clips(a, b)),
        }
        return TemplateResponse(request, "admin/videos/video_eval_compare.html", context)

    def compare_data_view(self, request):
        a, b = self._pair_or_404(request)
        problems, _warnings = video_compare.comparability(a, b)
        if problems:
            return JsonResponse({"error": " ".join(problems)}, status=400)
        rule_a, rule_b, error = video_compare.rules_from(request.GET, a, b)
        if error:
            return JsonResponse({"error": error}, status=400)
        gt = (request.GET.get("gt") or "").strip() or None
        if gt is not None and gt not in dict(self._shared_gt_choices(a, b)):
            return JsonResponse(
                {"error": f"No ground truth {gt!r} shared by both runs' clips."}, status=400)
        only, stride, error = _section(request, a, b)
        if error:
            return JsonResponse({"error": error}, status=400)
        with video_analytics.scored_at(stride, a, b) as (va, vb):
            return JsonResponse(video_compare.compare(va, vb, rule_a, rule_b, gt, only=only))

    def compare_rules_view(self, request):
        """Both runs' confidence sweeps under several k-of-n / gap variants of
        the shared rule (``?variants=k/n, k/n@gap, …``), over their common clips
        — asked apart from :meth:`compare_data_view` because it costs a sweep
        per variant per run."""
        a, b = self._pair_or_404(request)
        problems, _warnings = video_compare.comparability(a, b)
        if problems:
            return JsonResponse({"error": " ".join(problems)}, status=400)
        rule_a, rule_b, error = video_compare.rules_from(request.GET, a, b)
        if error:
            return JsonResponse({"error": error}, status=400)
        gt = (request.GET.get("gt") or "").strip() or None
        if gt is not None and gt not in dict(self._shared_gt_choices(a, b)):
            return JsonResponse(
                {"error": f"No ground truth {gt!r} shared by both runs' clips."}, status=400)
        only, stride, error = _section(request, a, b)
        if error:
            return JsonResponse({"error": error}, status=400)
        with video_analytics.scored_at(stride, a, b) as (va, vb):
            out, error = video_compare.compare_rule_variants(
                va, vb, rule_a, rule_b,
                request.GET.get("variants", video_analytics.DEFAULT_VARIANTS), gt, only=only)
        if error:
            return JsonResponse({"error": error}, status=400)
        return JsonResponse(out)

    def compare_best_view(self, request):
        """Each run's best k-of-n and confidence with no false alarm, searched
        over every ``k ≤ n ≤ max_n`` (``?max_n=``, default 20) under the shared
        gap, class and size filters."""
        a, b = self._pair_or_404(request)
        problems, _warnings = video_compare.comparability(a, b)
        if problems:
            return JsonResponse({"error": " ".join(problems)}, status=400)
        rule_a, rule_b, error = video_compare.rules_from(request.GET, a, b)
        if error:
            return JsonResponse({"error": error}, status=400)
        gt = (request.GET.get("gt") or "").strip() or None
        if gt is not None and gt not in dict(self._shared_gt_choices(a, b)):
            return JsonResponse(
                {"error": f"No ground truth {gt!r} shared by both runs' clips."}, status=400)
        raw = (request.GET.get("max_n") or "").strip()
        if raw and (not raw.isdigit()
                    or not 1 <= int(raw) <= video_analytics.SEARCH_MAX_N_LIMIT):
            return JsonResponse(
                {"error": f"max_n must be 1–{video_analytics.SEARCH_MAX_N_LIMIT}."}, status=400)
        max_n = int(raw) if raw else video_analytics.SEARCH_MAX_N
        only, stride, error = _section(request, a, b)
        if error:
            return JsonResponse({"error": error}, status=400)
        with video_analytics.scored_at(stride, a, b) as (va, vb):
            return JsonResponse(video_compare.best_rules(va, vb, rule_a, rule_b, gt,
                                                         max_n=max_n, only=only))

    @admin.action(description="Compare two runs head to head (same clips)…")
    def compare_two_runs(self, request, queryset):
        runs = sorted(queryset, key=lambda run: (run.created_at, run.pk))
        if len(runs) != 2:
            self.message_user(
                request,
                f"Select exactly two video evals of the same clips ({len(runs)} selected).",
                level=messages.WARNING)
            return None
        a, b = runs
        problems, _warnings = video_compare.comparability(a, b)
        if problems:
            for problem in problems:
                self.message_user(request, problem, level=messages.ERROR)
            return None
        return HttpResponseRedirect(reverse("admin:videos_videoevalrun_compare") + "?"
                                    + urlencode({"a": a.pk, "b": b.pk}))

    @admin.action(description="Resume selected runs (keep finished clips)")
    def resume_runs(self, request, queryset):
        """Re-queue a stopped, failed or orphaned run (its worker restarted)
        keeping every clip it already finished; see ``video_eval.run_video_eval``.
        A node run sends the node only the clips not finished yet."""
        queued = 0
        for run in queryset:
            if run.status in (VideoEvalRun.QUEUED, VideoEvalRun.OK):
                self.message_user(request, f"#{run.pk}: it is {run.status}.",
                                  level=messages.WARNING)
                continue
            run.status = VideoEvalRun.QUEUED
            run.save(update_fields=["status"])
            recovery.forget(run.pk)
            _queue().enqueue(jobs.run_video_eval, run.pk, resume=True,
                             job_timeout=jobs.VIDEO_EVAL_JOB_TIMEOUT)
            queued += 1
        self.message_user(request, f"Resumed {queued} run(s).")

    @admin.action(description="Score new test-set clips (keep finished clips)")
    def top_up_runs(self, request, queryset):
        """Catch stale runs up with their test set: only the clips added to the
        set since a run was queued are scored, and the run's metrics then cover
        old and new clips together (``videos.services.eval_topup``)."""
        queued, current, skipped = _top_up(queryset)
        for pk, why in skipped:
            self.message_user(request, f"#{pk}: {why}.", level=messages.WARNING)
        self.message_user(request, _top_up_message(queued, current))

    @admin.action(description="Stop selected runs")
    def stop_runs(self, request, queryset):
        """Cooperative: the run checks every few frames and keeps what it scored."""
        updated = queryset.filter(
            status__in=[VideoEvalRun.QUEUED, VideoEvalRun.RUNNING],
        ).update(status=VideoEvalRun.CANCEL_REQUESTED)
        self.message_user(request, f"Stop requested for {updated} run(s).")
