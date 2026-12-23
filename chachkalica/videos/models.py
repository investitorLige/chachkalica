from pathlib import Path

from django.db import models

from fleet.services.paths import videos_root
from training import pipelines


class Video(models.Model):
    """A single video file living under the videos root (``data/videos`` by default).

    Like :class:`fleet.models.Dataset`, only metadata lives in the database — the
    bytes stay on disk at ``<videos_root>/<filename>``. A row is created either by
    importing an existing file already in the folder, or by pasting a link that a
    background job downloads into the folder (``status`` tracks that download).
    """

    PENDING = "pending"
    DOWNLOADING = "downloading"
    READY = "ready"
    ERROR = "error"
    STATUS_CHOICES = [
        (PENDING, "pending"),
        (DOWNLOADING, "downloading"),
        (READY, "ready"),
        (ERROR, "error"),
    ]

    name = models.CharField(
        max_length=255, unique=True,
        help_text="Display name (defaults to the file name without extension).",
    )
    filename = models.CharField(
        max_length=512, blank=True,
        help_text="File name under the videos root. Filled in by the download job.",
    )
    source_url = models.URLField(
        max_length=1024, blank=True,
        help_text="Link the video was downloaded from (empty for imported files).",
    )
    quality = models.CharField(
        max_length=16, blank=True,
        help_text="Requested max height for downloads (e.g. 1080), or blank for best.",
    )
    status = models.CharField(max_length=16, choices=STATUS_CHOICES, default=READY)
    last_error = models.TextField(blank=True)
    # The incident segments (VideoSegment) only count as ground truth once
    # someone says they are complete: until then an unmarked incident would read
    # as a false alarm, and "nobody has looked yet" as "nothing happened".
    incidents_marked = models.BooleanField(
        default=False, verbose_name="all incidents marked",
        help_text="Every incident in this clip has been marked as a segment, so video "
                  "evals may score alerts against them (stretches with no segment "
                  "count as quiet).",
    )

    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["-created_at", "name"]

    def __str__(self) -> str:
        return self.name

    def path(self) -> Path:
        """Absolute path to the video file on disk."""
        return videos_root() / self.filename

    def exists(self) -> bool:
        return bool(self.filename) and self.path().is_file()


class FrameExtractionJob(models.Model):
    """One "Extract frames…" run on a video, and the dataset it produced.

    A dedicated row per run (rather than fields on ``Video``) since a video can
    reasonably be re-extracted with different parameters, and ``Video.status``
    already means "download state." Mirrors the training app's per-run models:
    flip to ``running``, do the work, record ``ok``/``error``.
    """

    QUEUED = "queued"
    RUNNING = "running"
    OK = "ok"
    ERROR = "error"
    STATUS_CHOICES = [
        (QUEUED, "queued"),
        (RUNNING, "running"),
        (OK, "ok"),
        (ERROR, "error"),
    ]

    video = models.ForeignKey(Video, on_delete=models.CASCADE, related_name="extraction_jobs")
    dataset_name = models.CharField(
        max_length=255,
        help_text="Directory name the frames + classes.txt are written under (source root).",
    )
    every_n_frames = models.PositiveIntegerField(default=30, help_text="Save every Nth frame.")
    max_frames_per_video = models.PositiveIntegerField(
        null=True, blank=True, help_text="Optional cap on frames saved.",
    )
    image_ext = models.CharField(max_length=8, default=".jpg")
    classes_text = models.TextField(
        blank=True, help_text="One class per line; written verbatim to classes.txt.",
    )
    only_with_people = models.BooleanField(
        default=False,
        help_text="Discard frames with no person detected by the people-detector model.",
    )
    similarity_threshold = models.PositiveIntegerField(
        null=True, blank=True,
        help_text="Perceptual-hash Hamming distance (0-64) at or below which a frame is "
                  "dropped as a near-duplicate of the previously kept frame; blank disables dedup.",
    )

    status = models.CharField(max_length=16, choices=STATUS_CHOICES, default=QUEUED)
    last_error = models.TextField(blank=True)
    frames_extracted = models.PositiveIntegerField(null=True, blank=True)
    frames_dropped_similar = models.PositiveIntegerField(null=True, blank=True)
    frames_dropped_no_person = models.PositiveIntegerField(null=True, blank=True)
    dataset = models.ForeignKey(
        "fleet.Dataset", null=True, blank=True, on_delete=models.SET_NULL,
        related_name="extraction_jobs",
    )

    created_at = models.DateTimeField(auto_now_add=True)
    started_at = models.DateTimeField(null=True, blank=True)
    finished_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self) -> str:
        return f"{self.video.name} → {self.dataset_name}"


class RenderPreset(models.Model):
    """A saved marketing look, by name.

    The "Run model inference for marketing…" form has forty-odd style fields, and
    a batch of clips for the same deck wants the same forty-odd answers. The form
    already arrives carrying the last look used, which covers "do another one like
    that one"; a preset covers "we have three looks and I pick between them".

    Holds the *look* only, deliberately — not the model, pipeline or detector.
    Those come from the model's own recorded metadata (see
    ``training.services.pipeline_meta``), and a preset that overrode them would
    quietly undo that convention.

    Same shape as ``InferenceJob.render_style``: a whole style dict, validated
    through :func:`videos.services.render_style.normalize` when it is read back,
    so a preset saved by an older version of that module still loads.
    """

    name = models.CharField(
        max_length=120, unique=True,
        help_text="What this look is called in the preset dropdown.",
    )
    style = models.JSONField(
        default=dict,
        help_text="The style dict (see videos.services.render_style).",
    )

    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["name"]
        verbose_name = "Render preset"
        verbose_name_plural = "Render presets"

    def __str__(self) -> str:
        return self.name

    def summary(self) -> str:
        """The couple of choices that identify a look at a glance — same pair the
        Inferred videos list shows."""
        from videos.services import render_style

        style = render_style.normalize(self.style)
        return f"{style['box_style']} · {style['palette']}"


class InferenceJob(models.Model):
    """One "Run model inference…" run: a model applied frame-by-frame to a video,
    with detected boxes burned onto an annotated output video.

    Mirrors :class:`FrameExtractionJob` — a dedicated row per run (a video can
    reasonably be re-run against different models/thresholds), status lifecycle
    ``queued -> running -> ok``/``error``. The output video lives under
    ``<videos_root>/inferred/`` (see ``videos.services.inference.output_dir``),
    same "DB stores metadata, bytes stay on disk" convention as ``Video``.

    The model to run comes from one of three places (``model_source``): a
    catalogued :class:`training.TrainedModel` (its ``.pt`` checkpoint), an
    exported ``.onnx`` / ``.engine`` artifact sitting in the export output
    directory, addressed by ``artifact_path`` relative to it (see
    ``training.services.exports``), or an **infer bundle** under the bundle root,
    addressed by ``bundle_path`` (see ``training.services.bundles``). Neither
    exported artifacts nor bundles have a DB row of their own, hence
    ``trained_model`` is nullable.

    The remaining fields describe *how* frames reach the model: ``pipeline`` is
    ``"raw"`` (whole frame straight to the model) or a chachak pipeline that
    tiles the frame and/or crops around detected people, with that pipeline's
    detector/tiling knobs beside it. Mirrors
    :class:`eval_pipelines.models.PipelineEvalRun`'s field set, minus the
    dataset/metrics half.

    For a bundle those knobs are not the operator's to choose: a bundle ships the
    geometry its weights were tuned with, so the admin renders them read-only and
    :meth:`sync_bundle` re-derives them from the manifest on save.

    ``render_style`` is orthogonal to all of that: it is *how the result looks*,
    not what ran. Empty (the ordinary "Run model inference…" action) means the
    plain overlay; the "Run model inference for marketing…" action fills it with
    a full style dict (see :mod:`videos.services.render_style`). Kept as one JSON
    blob rather than thirty columns because nothing queries or filters on an
    individual knob — the row is the record of a look, read back whole by the
    renderer and by the form when a run is duplicated.
    """

    QUEUED = "queued"
    RUNNING = "running"
    OK = "ok"
    ERROR = "error"
    STATUS_CHOICES = [
        (QUEUED, "queued"),
        (RUNNING, "running"),
        (OK, "ok"),
        (ERROR, "error"),
    ]

    TRAINED = "trained"
    EXPORTED = "exported"
    BUNDLE = "bundle"
    MODEL_SOURCE_CHOICES = [
        (TRAINED, "trained model (.pt checkpoint)"),
        (EXPORTED, "exported artifact (ONNX / TensorRT)"),
        (BUNDLE, "infer bundle (self-contained pipeline directory)"),
    ]

    # "raw" is not a chachak pipeline — it means "no pipeline, feed the model the
    # whole frame", which is what this action did before pipelines were offered.
    RAW = "raw"
    PIPELINE_CHOICES = [
        (RAW, "raw — whole frame straight to the model"),
        *pipelines.PIPELINE_CHOICES,
    ]

    video = models.ForeignKey(Video, on_delete=models.CASCADE, related_name="inference_jobs")
    model_source = models.CharField(
        max_length=16, choices=MODEL_SOURCE_CHOICES, default=TRAINED,
        help_text="Where the model comes from: the trained-models catalogue, an "
                  "exported artifact in the export output directory, or a "
                  "self-contained infer bundle under the bundle root.",
    )
    trained_model = models.ForeignKey(
        "training.TrainedModel", null=True, blank=True,
        on_delete=models.CASCADE, related_name="video_inference_jobs",
        help_text="Set when model_source is 'trained'.",
    )
    artifact_path = models.CharField(
        max_length=1024, blank=True,
        help_text="Path of the exported .onnx/.engine relative to the export output "
                  "directory. Set when model_source is 'exported'.",
    )
    bundle_path = models.CharField(
        max_length=1024, blank=True,
        help_text="Path of the bundle directory relative to the bundle root. Set "
                  "when model_source is 'bundle'; the bundle's manifest supplies "
                  "the model, the detector and the whole pipeline geometry.",
    )
    score_threshold = models.FloatField(
        default=0.5, help_text="Detections below this confidence are dropped.",
    )

    pipeline = models.CharField(
        max_length=32, choices=PIPELINE_CHOICES, default=RAW,
        help_text="How each frame is presented to the model: whole ('raw'), tiled, "
                  "or cropped around detected people.",
    )
    detector_checkpoint = models.CharField(
        max_length=1024, blank=True,
        help_text="Person-detector checkpoint; required for people_detect_first / "
                  "batch_people (and any chain including them).",
    )
    detector_expand_ratio = models.FloatField(
        null=True, blank=True,
        verbose_name="Person-box expand ratio",
        help_text="Grow each detected person box by this fraction before cropping. "
                  "Blank = chachak's default. Match what the model was trained with.",
    )
    detector_min_box_size = models.FloatField(
        null=True, blank=True,
        verbose_name="Person-crop minimum size (px)",
        help_text="Grow person crops smaller than this many pixels rather than "
                  "dropping them. Blank = chachak's default. Used by "
                  "people_detect_first / batch_people.",
    )
    detector_min_person_box_area = models.FloatField(
        null=True, blank=True,
        verbose_name="Minimum person box area (px²)",
        help_text="Drop detected people whose box area (width × height, in square pixels) is under this, measured on the detector's own box — before the expand ratio pads it and before the minimum crop size grows it. Blank or 0 = keep every detected person. Normally carried over from the model's bundle rather than typed here; match what the model was trained with. Used by people_detect_first / batch_people.",
    )
    tile_size_px = models.PositiveIntegerField(
        null=True, blank=True,
        verbose_name="Tile size (pixels)",
        help_text="Fixed square tile size for batch_detect; overrides the tile "
                  "width/height percentages. Blank = percentage tiling.",
    )
    tile_width_pct = models.FloatField(
        null=True, blank=True,
        help_text="Tile width as a percent (0–100] of each frame's width. "
                  "Blank = chachak's default.",
    )
    tile_height_pct = models.FloatField(
        null=True, blank=True,
        help_text="Tile height as a percent (0–100] of each frame's height. "
                  "Blank = chachak's default.",
    )
    overlap = models.FloatField(
        null=True, blank=True,
        help_text="Fraction (0–1) by which adjacent tiles overlap. Blank = default.",
    )
    merge_nms_iou = models.FloatField(
        null=True, blank=True,
        verbose_name="merge_nms_iou_threshold",
        help_text="Class-aware NMS IoU used to merge predictions across tiles/crops. "
                  "Blank = chachak's default. Match what the model was trained with.",
    )
    chain = models.JSONField(
        default=list, blank=True,
        help_text="Ordered pipeline names for the 'chain' pipeline.",
    )
    frame_stride = models.PositiveIntegerField(
        default=1,
        help_text="Run inference every Nth frame; frames in between reuse the last "
                  "inferred boxes. Higher = faster, less temporally precise.",
    )
    render_style = models.JSONField(
        default=dict, blank=True,
        help_text="Look of the burned-in overlay, as written by the \"Run model "
                  "inference for marketing…\" action (see "
                  "videos.services.render_style). Empty = the plain overlay the "
                  "ordinary inference action draws.",
    )

    status = models.CharField(max_length=16, choices=STATUS_CHOICES, default=QUEUED)
    last_error = models.TextField(blank=True)
    output_filename = models.CharField(
        max_length=512, blank=True,
        help_text="File name under <videos_root>/inferred/ holding the annotated video.",
    )
    frames_total = models.PositiveIntegerField(null=True, blank=True)
    frames_processed = models.PositiveIntegerField(
        null=True, blank=True, help_text="Number of frames actually run through the model.",
    )

    created_at = models.DateTimeField(auto_now_add=True)
    started_at = models.DateTimeField(null=True, blank=True)
    finished_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ["-created_at"]
        verbose_name = "Inferred video"
        verbose_name_plural = "Inferred videos"

    def __str__(self) -> str:
        return f"{self.video.name} → {self.model_label()} [{self.pipeline}]"

    def is_marketing(self) -> bool:
        """Whether this run was configured for looks (the marketing action) as
        opposed to the plain overlay."""
        return bool(self.render_style)

    def model_label(self) -> str:
        """Human name of the model this job runs, whichever source it came from."""
        if self.model_source == self.EXPORTED:
            return self.artifact_path or "(no artifact)"
        if self.model_source == self.BUNDLE:
            return self.bundle_path or "(no bundle)"
        return self.trained_model.name if self.trained_model_id else "(deleted model)"

    def sync_bundle(self) -> dict | None:
        """Re-derive the pipeline fields from this job's bundle, if it has one.

        Bundle-sourced rows own no geometry of their own — see the class
        docstring. Returns the applied metadata, or ``None`` for the other two
        sources. Raises ``ValueError`` (``bundles.BundleError``) when the bundle
        can't be read.
        """
        if self.model_source != self.BUNDLE:
            return None
        from training.services import bundles

        return bundles.apply_defaults(self, self.bundle_path)

    def model_checkpoint(self) -> str:
        """Absolute path of the model artifact to run.

        Trained models carry a checkpoint path that may be project-relative (see
        ``TrainedModel.resolved_checkpoint_path``, which also falls back from a
        missing ``best.pt`` to a sibling ``last.pt``); exported artifacts resolve
        against the export output directory and bundles against the bundle root
        (both reject anything escaping their root). Raises ``ValueError`` when
        the job's model is missing or unusable.
        """
        if self.model_source == self.EXPORTED:
            from training.services import exports

            return str(exports.resolve(self.artifact_path))

        if self.model_source == self.BUNDLE:
            from training.services import bundles

            return str(bundles.model_artifact(self.bundle_path))

        if not self.trained_model_id:
            raise ValueError("Inference job has no trained model.")
        return str(self.trained_model.resolved_checkpoint_path())

    def output_path(self) -> Path:
        from videos.services.inference import output_dir

        return output_dir() / self.output_filename

    def output_exists(self) -> bool:
        return bool(self.output_filename) and self.output_path().is_file()


class MarketingVideo(InferenceJob):
    """Proxy for :class:`InferenceJob`, scoped to marketing renders.

    Same table, same fields, same behaviour — it exists purely so
    ``videos/admin.py`` can register a second ``ModelAdmin`` over the one table
    as its own "Marketing videos" tab (Django admin can't register a model
    twice otherwise). ``MarketingVideoAdmin`` filters its queryset to
    ``~Q(render_style={})`` (i.e. :meth:`InferenceJob.is_marketing`) and
    ``InferenceJobAdmin``'s own queryset excludes those rows, so a run appears
    in exactly one tab — same split as ``training.models.FineTuningRun``.
    """

    class Meta:
        proxy = True
        verbose_name = "Marketing video"
        verbose_name_plural = "Marketing videos"


class VideoSegment(models.Model):
    """One incident in a clip, marked by hand on a timeline: something of
    ``label`` is happening from ``start`` to ``end`` seconds.

    The cheap ground truth between "this clip is negative" and boxes tracked on
    every frame: it says *when*, not *where*, which is all an alert can be
    judged on. See ``videos.services.video_analytics`` (``gt=@segments``).
    """

    video = models.ForeignKey(Video, on_delete=models.CASCADE, related_name="segments")
    label = models.CharField(max_length=255)
    start = models.FloatField(help_text="Seconds from the start of the clip.")
    end = models.FloatField(help_text="Seconds from the start of the clip; after start.")
    note = models.CharField(max_length=512, blank=True)
    created_by = models.ForeignKey(
        "auth.User", on_delete=models.SET_NULL, null=True, blank=True, related_name="+")
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["video", "start", "end"]
        verbose_name = "Incident segment"
        verbose_name_plural = "Incident segments"
        constraints = [
            models.CheckConstraint(condition=models.Q(end__gt=models.F("start")),
                                   name="videosegment_end_after_start"),
            models.CheckConstraint(condition=models.Q(start__gte=0),
                                   name="videosegment_start_not_negative"),
        ]

    def __str__(self) -> str:
        return f"{self.video.name}: {self.label} {self.start:.1f}–{self.end:.1f} s"


class VideoTestSet(models.Model):
    """A named group of videos a model is tested against as one unit.

    The video-shaped counterpart of a test dataset: a :class:`VideoEvalRun`
    scores one model over every clip in a set, so "how does this model do on our
    footage" is one run and one page rather than a run per clip. Membership is
    read when a run is queued and snapshotted onto it (``VideoEvalRun.videos``),
    so editing a set afterwards never changes what a finished run measured.
    """

    name = models.CharField(max_length=255, unique=True)
    description = models.TextField(blank=True)
    videos = models.ManyToManyField(Video, blank=True, related_name="test_sets")
    # The cheapest ground truth there is: a clip known to hold nothing this
    # set's classes name, so every detection on it is a false alarm — a
    # false-alarm rate with no labelling at all. Per set, not per clip: a
    # crowd of people is a negative for a gun set and a positive for a person
    # set. Only members of ``videos`` count.
    negative_videos = models.ManyToManyField(
        Video, blank=True, related_name="negative_in_sets",
        verbose_name="negative videos",
        help_text="Clips of this set holding none of its classes: every detection "
                  "on them is a false alarm. Used by video evals to measure false "
                  "alarms per hour without any labels.",
    )
    classes_text = models.TextField(
        blank=True, verbose_name="classes",
        help_text="One class per line — the labels annotators track in these clips "
                  "when the set is labelled in Label Studio.",
    )

    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["name"]
        verbose_name = "Video test set"
        verbose_name_plural = "Video test sets"

    def __str__(self) -> str:
        return self.name

    def class_names(self) -> list[str]:
        return [line.strip() for line in self.classes_text.splitlines() if line.strip()]

    def negative_ids(self) -> set[int]:
        """Members of the set marked negative in it."""
        return set(self.negative_videos.filter(test_sets=self).values_list("pk", flat=True))


class VideoAnnotationProject(models.Model):
    """A test set labelled by one annotator: one Label Studio project in that
    annotator's container, one task per clip, boxes tracked through time.

    The video counterpart of :class:`fleet.models.Project`. Each clip's labels
    land in ``<videos root>/labels/<username>/<video pk>.json`` on sync (see
    :mod:`videos.services.video_labels`), as tracks with the keyframes the
    annotator set — the per-frame boxes are derived from those exactly the way
    Label Studio draws them.
    """

    test_set = models.ForeignKey(
        VideoTestSet, on_delete=models.CASCADE, related_name="annotation_projects")
    annotator = models.ForeignKey(
        "fleet.Annotator", on_delete=models.CASCADE, related_name="video_projects")
    ls_project_id = models.PositiveIntegerField(null=True, blank=True)
    title = models.CharField(max_length=512, blank=True)
    # Where the annotator's browser fetches the clips from: baked into every task
    # at import, so it is recorded here to say which host the tasks point at.
    stream_base_url = models.CharField(max_length=512, blank=True)

    last_status = models.CharField(max_length=32, blank=True)
    last_error = models.TextField(blank=True)
    last_run_at = models.DateTimeField(null=True, blank=True)
    last_synced_at = models.DateTimeField(null=True, blank=True)
    sync_summary = models.JSONField(
        default=dict, blank=True,
        help_text="Per clip, from the last sync: tracks, keyframes, labelled frames.",
    )

    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        unique_together = [("test_set", "annotator")]
        ordering = ["test_set__name", "annotator__username"]
        verbose_name = "Video annotation project"
        verbose_name_plural = "Video annotation projects"

    def __str__(self) -> str:
        return self.title or f"{self.test_set.name} (video) — {self.annotator.username}"

    def save(self, *args, **kwargs):
        if not self.title and self.test_set_id and self.annotator_id:
            self.title = f"{self.test_set.name} (video) — {self.annotator.username}"
        super().save(*args, **kwargs)


class VideoEvalRun(models.Model):
    """One model run over every clip of a :class:`VideoTestSet`, every
    prediction kept.

    What the match table is to a dataset eval, this is to video: the model is
    asked once, and everything after — false alarms per hour under an alert
    rule, per-frame metrics against dense labels, confidence sweeps — is scored
    offline from what it answered. So the run keeps every box down to
    ``prediction_floor`` rather than only those above the operating
    ``score_threshold``: the threshold is where a report *starts*, not a cut the
    data was taken through, and a sweep below it needs boxes below it on disk.

    Nothing is rendered. The product is one ``<video pk>.jsonl`` per clip under
    :func:`videos.services.video_eval.run_dir` (see that module for the format),
    plus a per-clip summary in ``results`` so the changelist and the run's page
    read without opening the files.

    The model + pipeline half is the field set every serving row carries
    (:class:`InferenceJob`, ``fleet.DatasetInferenceRun``,
    ``cameras.CameraInference``) and is fed to the same
    ``build_predict_payload``, so a clip is scored through exactly the geometry
    it would be served with.
    """

    QUEUED = "queued"
    RUNNING = "running"
    OK = "ok"
    ERROR = "error"
    CANCEL_REQUESTED = "cancel_requested"
    CANCELLED = "cancelled"
    STATUS_CHOICES = [
        (QUEUED, "queued"),
        (RUNNING, "running"),
        (OK, "ok"),
        (ERROR, "error"),
        (CANCEL_REQUESTED, "cancel requested"),
        (CANCELLED, "cancelled"),
    ]
    TERMINAL_STATUSES = frozenset({OK, ERROR, CANCELLED})

    TRAINED = InferenceJob.TRAINED
    EXPORTED = InferenceJob.EXPORTED
    BUNDLE = InferenceJob.BUNDLE
    #: A vision-language model used as an alerter: each sampled frame is asked
    #: about, and every class the answer names is stored as a full-frame box at
    #: confidence 1.0 (see ``video_eval._ask_vlm``), so the alerts page scores
    #: it like any detector.
    VLM = "vlm"
    MODEL_SOURCE_CHOICES = [*InferenceJob.MODEL_SOURCE_CHOICES,
                            (VLM, "VLM — alerting (the answer names a class → alert)")]
    RAW = InferenceJob.RAW
    PIPELINE_CHOICES = InferenceJob.PIPELINE_CHOICES

    test_set = models.ForeignKey(
        VideoTestSet, on_delete=models.SET_NULL, null=True, blank=True,
        related_name="eval_runs",
        help_text="For admin linking only — the name snapshot and the video list "
                  "below are what the run actually measured.",
    )
    test_set_name_snapshot = models.CharField(max_length=255, blank=True)
    videos = models.ManyToManyField(
        Video, blank=True, related_name="eval_runs",
        help_text="The clips this run covers, copied from the test set when it was "
                  "queued.",
    )
    negative_videos = models.ManyToManyField(
        Video, blank=True, related_name="negative_in_eval_runs",
        help_text="The clips the test set marked negative when the run was queued.",
    )

    model_source = models.CharField(
        max_length=16, choices=MODEL_SOURCE_CHOICES, default=TRAINED,
        help_text="Where the model comes from: the trained-models catalogue, an "
                  "exported artifact in the export output directory, or a "
                  "self-contained infer bundle under the bundle root.",
    )
    trained_model = models.ForeignKey(
        "training.TrainedModel", null=True, blank=True,
        on_delete=models.SET_NULL, related_name="video_eval_runs",
        help_text="Set when model_source is 'trained'.",
    )
    # Kept as text beside the FK so a finished run still says what it scored
    # after the catalogue entry, artifact or bundle behind it is gone.
    model_label_snapshot = models.CharField(max_length=512, blank=True)
    artifact_path = models.CharField(
        max_length=1024, blank=True,
        help_text="Path of the exported .onnx/.engine relative to the export output "
                  "directory. Set when model_source is 'exported'.",
    )
    bundle_path = models.CharField(
        max_length=1024, blank=True,
        help_text="Path of the bundle directory relative to the bundle root. Set "
                  "when model_source is 'bundle'; the bundle's manifest supplies "
                  "the model, the detector and the whole pipeline geometry.",
    )
    vlm_model = models.ForeignKey(
        "vlm.VlmModel", null=True, blank=True, on_delete=models.SET_NULL,
        related_name="video_eval_runs",
        help_text="Set when model_source is 'vlm'. For linking only — the config "
                  "snapshot is what the run calls.",
    )
    vlm_config_snapshot = models.JSONField(default=dict, blank=True)
    vlm_prompt = models.TextField(
        blank=True, help_text="The prompt every frame was asked with (VLM runs).")
    vlm_classes = models.JSONField(
        default=list, blank=True,
        help_text="Class names an answer alerts on (VLM runs): the test set's classes "
                  "when queued.",
    )
    vlm_scored = models.BooleanField(
        default=False,
        help_text="VLM runs: confidence-scored. Every class is asked as its own yes/no "
                  "question (vlm_prompt is the template) and P(yes) is the full-frame "
                  "box's confidence, so the run has a real confidence sweep. Off: "
                  "classes named in a free answer, at confidence 1.0.",
    )
    vlm_negation_aware = models.BooleanField(
        default=False,
        help_text="VLM runs: ignore a class name preceded by a negation (“no fire”) "
                  "rather than alerting on it.",
    )
    score_threshold = models.FloatField(
        default=0.5,
        help_text="Operating confidence: where reports start and what the summary "
                  "counts. Not a cut on what is stored — see prediction_floor.",
    )
    prediction_floor = models.FloatField(
        default=0.05,
        help_text="Lowest confidence kept on disk. Reports can sweep the confidence "
                  "down to here without re-running the model; lower keeps more of "
                  "the curve at the cost of larger prediction files.",
    )

    pipeline = models.CharField(
        max_length=32, choices=PIPELINE_CHOICES, default=RAW,
        help_text="How each frame is presented to the model: whole ('raw'), tiled, "
                  "or cropped around detected people.",
    )
    detector_checkpoint = models.CharField(
        max_length=1024, blank=True,
        help_text="Person-detector checkpoint; required for people_detect_first / "
                  "batch_people (and any chain including them).",
    )
    detector_expand_ratio = models.FloatField(
        null=True, blank=True,
        verbose_name="Person-box expand ratio",
        help_text="Grow each detected person box by this fraction before cropping. "
                  "Blank = chachak's default. Match what the model was trained with.",
    )
    detector_min_box_size = models.FloatField(
        null=True, blank=True,
        verbose_name="Person-crop minimum size (px)",
        help_text="Grow person crops smaller than this many pixels rather than "
                  "dropping them. Blank = chachak's default. Used by "
                  "people_detect_first / batch_people.",
    )
    detector_min_person_box_area = models.FloatField(
        null=True, blank=True,
        verbose_name="Minimum person box area (px²)",
        help_text="Drop detected people whose box area (width × height, in square pixels) is under this, measured on the detector's own box — before the expand ratio pads it and before the minimum crop size grows it. Blank or 0 = keep every detected person. Normally carried over from the model's bundle rather than typed here; match what the model was trained with. Used by people_detect_first / batch_people.",
    )
    tile_size_px = models.PositiveIntegerField(
        null=True, blank=True,
        verbose_name="Tile size (pixels)",
        help_text="Fixed square tile size for batch_detect; overrides the tile "
                  "width/height percentages. Blank = percentage tiling.",
    )
    tile_width_pct = models.FloatField(
        null=True, blank=True,
        help_text="Tile width as a percent (0–100] of each frame's width. "
                  "Blank = chachak's default.",
    )
    tile_height_pct = models.FloatField(
        null=True, blank=True,
        help_text="Tile height as a percent (0–100] of each frame's height. "
                  "Blank = chachak's default.",
    )
    overlap = models.FloatField(
        null=True, blank=True,
        help_text="Fraction (0–1) by which adjacent tiles overlap. Blank = default.",
    )
    merge_nms_iou = models.FloatField(
        null=True, blank=True,
        verbose_name="merge_nms_iou_threshold",
        help_text="Class-aware NMS IoU used to merge predictions across tiles/crops. "
                  "Blank = chachak's default. Match what the model was trained with.",
    )
    chain = models.JSONField(
        default=list, blank=True,
        help_text="Ordered pipeline names for the 'chain' pipeline.",
    )
    TRAINER_BACKEND = "trainer"
    DEEPSTREAM = "deepstream"
    BACKEND_CHOICES = [
        (DEEPSTREAM, "DeepStream (NVDEC + TensorRT via Triton + NvSORT tracker)"),
        (TRAINER_BACKEND, "trainer (PyTorch, frame by frame over HTTP)"),
    ]
    backend = models.CharField(
        max_length=16, choices=BACKEND_CHOICES, default=TRAINER_BACKEND,
        help_text="What scored the clips. DeepStream runs the model as production "
                  "will (TensorRT 10.16 engine in Triton, every frame decoded on the "
                  "GPU) and stores each box's NvSORT track id. Trained models on the raw, "
                  "people_detect_first and people_gate_full pipelines. "
                  "See videos/services/ds_eval.py.",
    )
    frame_stride = models.PositiveIntegerField(
        default=3,
        help_text="Run the model on every Nth frame. Standard: 3 — 10 detections a "
                  "second on a 30 fps clip, the rate production runs at; older runs "
                  "keep the stride they ran at. Unlike the rendered inference "
                  "action, skipped frames are not filled in — reports work on the "
                  "frames actually scored, at their true timestamps.",
    )
    class_map = models.JSONField(
        default=dict, blank=True,
        help_text="{test-set class: model class, or null to drop it} — applied to "
                  "the ground truth when scoring, so labels named differently from "
                  "the model's classes still score. Empty scores the test set's own "
                  "class names (training.services.class_sync).",
    )

    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default=QUEUED)
    # Where this runs. NULL = the local trainer. Set by the "Run on build node…"
    # action; the job ships inputs to the node, drives it with the trainer API,
    # and brings the outputs back here (training.services.compute).
    node = models.ForeignKey(
        "training.BuildNode", null=True, blank=True, on_delete=models.SET_NULL,
        related_name="+", help_text="Blank = the local trainer.",
    )
    last_error = models.TextField(blank=True)
    frames_total = models.PositiveIntegerField(
        null=True, blank=True,
        help_text="Frames this run will score across every clip (from the "
                  "containers' frame counts, so approximate for variable-rate video).",
    )
    frames_processed = models.PositiveIntegerField(default=0)
    errors_count = models.PositiveIntegerField(default=0)
    results = models.JSONField(
        default=dict, blank=True,
        help_text="Per-clip summary keyed by video pk — see "
                  "videos.services.video_eval.summarize_video.",
    )

    created_at = models.DateTimeField(auto_now_add=True)
    started_at = models.DateTimeField(null=True, blank=True)
    finished_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ["-created_at"]
        verbose_name = "Video eval"
        verbose_name_plural = "Video evals"

    def __str__(self) -> str:
        return (f"Video eval #{self.pk} — {self.model_label()} on "
                f"{self.test_set_name_snapshot or 'videos'}")

    def is_terminal(self) -> bool:
        return self.status in self.TERMINAL_STATUSES

    def snapshot_videos(self, videos, test_set=None) -> None:
        """Copy the clips and, from ``test_set``, which of them are negative —
        so editing the set later never changes what this run measured."""
        self.videos.set(videos)
        negatives = test_set.negative_ids() if test_set is not None else set()
        self.negative_videos.set([v for v in videos if v.pk in negatives])

    def model_label(self) -> str:
        """Human name of the model this run scores, whichever source it came from."""
        if self.model_label_snapshot:
            return self.model_label_snapshot
        if self.model_source == self.EXPORTED:
            return self.artifact_path or "(no artifact)"
        if self.model_source == self.BUNDLE:
            return self.bundle_path or "(no bundle)"
        if self.model_source == self.VLM:
            return self.vlm_model.name if self.vlm_model_id else "(deleted VLM)"
        return self.trained_model.name if self.trained_model_id else "(deleted model)"

    def sync_bundle(self) -> dict | None:
        """Re-derive the pipeline fields from this run's bundle, if it has one —
        same contract as :meth:`InferenceJob.sync_bundle`."""
        if self.model_source != self.BUNDLE:
            return None
        from training.services import bundles

        return bundles.apply_defaults(self, self.bundle_path)

    def model_checkpoint(self) -> str:
        """Absolute path of the model artifact to run — same resolution, and the
        same out-of-root refusals, as :meth:`InferenceJob.model_checkpoint`."""
        if self.model_source == self.EXPORTED:
            from training.services import exports

            return str(exports.resolve(self.artifact_path))

        if self.model_source == self.BUNDLE:
            from training.services import bundles

            return str(bundles.model_artifact(self.bundle_path))

        if self.model_source == self.VLM:
            raise ValueError("A VLM eval has no checkpoint — it calls the VLM backend.")

        if not self.trained_model_id:
            raise ValueError("Video eval has no trained model.")
        return str(self.trained_model.resolved_checkpoint_path())
