"""Synthetic image runs: batches the data engineer generates on another machine.

The images and their manifest live on the generation box, served read-only by a
build node there (``buildnode/synth.py``). These rows are a synced copy of each
run's manifest, so the console can list, slice and filter runs without asking
the node, plus the state that is ours alone: which frames were rejected and
where a migration put them. The manifest format is ``docs/synthetic-runs.md``.

Nothing here is authoritative about the run itself. A re-sync overwrites every
manifest-derived field; ``rejected`` and the migration fields survive it,
matched by frame id.
"""

from django.conf import settings
from django.db import models

from training.models import BuildNode


class SynthRun(models.Model):
    AVAILABLE = "available"
    NO_MANIFEST = "no_manifest"
    INVALID = "invalid"
    GONE = "gone"
    STATUS_CHOICES = [
        (AVAILABLE, "available"),
        (NO_MANIFEST, "no manifest yet"),
        (INVALID, "manifest has errors"),
        (GONE, "gone from the node"),
    ]

    node = models.ForeignKey(BuildNode, on_delete=models.PROTECT, related_name="synth_runs")
    folder = models.CharField(max_length=255, help_text="The run's folder on the node.")
    title = models.CharField(max_length=255, blank=True)
    created_on = models.DateTimeField(
        null=True, blank=True, help_text="When the run was made, from its manifest.")
    scenario = models.CharField(max_length=128, blank=True, db_index=True)
    round = models.IntegerField(null=True, blank=True)
    summary = models.TextField(blank=True)
    notes = models.TextField(blank=True)
    meta = models.JSONField(default=dict, blank=True, help_text="run.json, as delivered.")

    status = models.CharField(max_length=16, choices=STATUS_CHOICES, default=AVAILABLE)
    hidden = models.BooleanField(
        default=False, db_index=True,
        help_text="Removed from Chackalica's lists. The folder stays on the node, and the sync leaves it alone.")
    problems = models.JSONField(default=list, blank=True)
    digest = models.CharField(max_length=32, blank=True)
    image_count = models.PositiveIntegerField(default=0)

    # Counts, denormalized from the frames for the list and the trend.
    frame_count = models.PositiveIntegerField(default=0)
    missed = models.PositiveIntegerField(default=0)
    low = models.PositiveIntegerField(default=0)
    known = models.PositiveIntegerField(default=0)
    failed = models.PositiveIntegerField(default=0)
    known_at = models.FloatField(default=0.85)

    synced_at = models.DateTimeField(null=True, blank=True)
    first_seen_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_on", "-first_seen_at"]
        constraints = [
            models.UniqueConstraint(fields=["node", "folder"], name="synthgen_run_node_folder_unique"),
        ]
        verbose_name = "synthetic run"

    def __str__(self) -> str:
        return self.title or self.folder

    @property
    def scored(self) -> int:
        return self.missed + self.low + self.known

    @property
    def signal_pct(self) -> float | None:
        """Share of the scored frames the detector does not already know."""
        return round(100 * (self.missed + self.low) / self.scored, 1) if self.scored else None

    @property
    def miss_pct(self) -> float | None:
        return round(100 * self.missed / self.scored, 1) if self.scored else None


class SynthFrame(models.Model):
    MISSED = "missed"
    LOW = "low"
    KNOWN = "known"
    FAILED = "failed"
    UNSCORED = "unscored"
    BUCKET_CHOICES = [
        (MISSED, "missed"),
        (LOW, "found, low score"),
        (KNOWN, "already known"),
        (FAILED, "generation failed"),
        (UNSCORED, "not scored yet"),
    ]

    run = models.ForeignKey(SynthRun, on_delete=models.CASCADE, related_name="frames")
    key = models.CharField(max_length=255, help_text="The frame's id in the manifest.")
    file = models.CharField(max_length=512, help_text="Path inside the run folder.")
    index = models.PositiveIntegerField(default=0, help_text="Position in frames.jsonl.")
    attrs = models.JSONField(default=dict, blank=True)
    metrics = models.JSONField(default=dict, blank=True)
    detections = models.JSONField(default=list, blank=True)
    labels = models.JSONField(default=list, blank=True)
    score = models.FloatField(null=True, blank=True)
    bucket = models.CharField(max_length=8, choices=BUCKET_CHOICES, db_index=True)
    width = models.PositiveIntegerField(null=True, blank=True)
    height = models.PositiveIntegerField(null=True, blank=True)
    prompt = models.TextField(blank=True)
    seed = models.BigIntegerField(null=True, blank=True)
    extra = models.JSONField(default=dict, blank=True)

    # Ours, kept across re-syncs.
    rejected = models.BooleanField(
        default=False, help_text="Left out of migrations: a bad generation, a wrong weapon…")
    migrated_dataset = models.CharField(max_length=255, blank=True)
    migrated_image = models.CharField(max_length=512, blank=True)

    class Meta:
        ordering = ["run", "index"]
        constraints = [
            models.UniqueConstraint(fields=["run", "key"], name="synthgen_frame_run_key_unique"),
        ]
        verbose_name = "synthetic frame"

    def __str__(self) -> str:
        return f"{self.run} · {self.key}"


class SynthMigration(models.Model):
    """One copy of a run's frames into a dataset on this box."""

    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    STATUS_CHOICES = [(QUEUED, "queued"), (RUNNING, "running"), (DONE, "done"), (FAILED, "failed")]

    run = models.ForeignKey(SynthRun, on_delete=models.CASCADE, related_name="migrations")
    dataset_name = models.CharField(max_length=255)
    new_dataset = models.BooleanField(default=True)
    class_name = models.CharField(
        max_length=64, default="gun", help_text="The dataset class the boxes are written as.")
    buckets = models.JSONField(default=list, help_text="Which buckets were copied.")
    frame_ids = models.JSONField(
        default=list, blank=True, help_text="Exactly these frames, when chosen by hand.")
    prelabel = models.BooleanField(
        default=True, help_text="Write detector boxes (or known labels) as starting labels.")
    export = models.JSONField(
        null=True, blank=True,
        help_text="Camera-style degradation applied to each image (synthgen/services/degrade.py); "
                  "empty = the clean render is copied.")
    status = models.CharField(max_length=8, choices=STATUS_CHOICES, default=QUEUED)
    copied = models.PositiveIntegerField(default=0)
    labelled = models.PositiveIntegerField(default=0)
    unlabelled = models.PositiveIntegerField(default=0)
    error = models.TextField(blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    finished_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ["-created_at"]
        verbose_name = "synthetic migration"

    def __str__(self) -> str:
        return f"{self.run} → {self.dataset_name}"


class SynthJob(models.Model):
    """A generation or a scoring launched from the console on a generation box.

    The node queues it in its spool, and ``chk_runner.py`` on that machine runs the
    engineer's script with ``params`` (``docs/synthetic-runs.md``, "Launching from
    Chackalica"). The state here is a copy of what the runner reports, refreshed
    while someone watches the job or the list.
    """

    GENERATE = "generate"
    SCORE = "score"
    TRAIN = "train"
    KIND_CHOICES = [(GENERATE, "generation"), (SCORE, "scoring"), (TRAIN, "LoRA training")]

    STAGING = "staging"      # ours only: a training's images are being uploaded to the node
    QUEUED = "queued"        # on the node, waiting for the runner
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"
    LOST = "lost"            # the node no longer knows the job
    STATUS_CHOICES = [(STAGING, "staging"), (QUEUED, "queued"), (RUNNING, "running"), (DONE, "done"), (FAILED, "failed"),
                      (CANCELLED, "cancelled"), (LOST, "lost")]
    ACTIVE = (QUEUED, RUNNING)

    kind = models.CharField(max_length=8, choices=KIND_CHOICES, db_index=True)
    node = models.ForeignKey(BuildNode, on_delete=models.PROTECT, related_name="synth_jobs")
    job_id = models.CharField(max_length=64, unique=True, help_text="The job's id on the node.")
    folder = models.CharField(
        max_length=255, help_text="The run folder: written by a generation, read by a scoring.")
    title = models.CharField(max_length=255, blank=True)
    run = models.ForeignKey(
        SynthRun, null=True, blank=True, on_delete=models.SET_NULL, related_name="jobs",
        help_text="The run it made (generation, once synced) or scored.")
    params = models.JSONField(default=dict, help_text="Exactly what was sent to the script.")
    frame_count = models.PositiveIntegerField(default=0)

    status = models.CharField(max_length=10, choices=STATUS_CHOICES, default=QUEUED, db_index=True)
    progress = models.JSONField(default=dict, blank=True)
    exit_code = models.IntegerField(null=True, blank=True)
    error = models.TextField(blank=True)
    log_tail = models.TextField(blank=True)
    result = models.JSONField(
        default=dict, blank=True,
        help_text="What the script reported when it finished (a training: the LoRA file it wrote).")
    cancel_requested = models.BooleanField(default=False)

    created_at = models.DateTimeField(auto_now_add=True)
    started_at = models.DateTimeField(null=True, blank=True)
    finished_at = models.DateTimeField(null=True, blank=True)
    refreshed_at = models.DateTimeField(null=True, blank=True)
    synced = models.BooleanField(default=False, help_text="The run was re-synced after the job ended.")

    class Meta:
        ordering = ["-created_at"]
        verbose_name = "synthetic job"

    def __str__(self) -> str:
        return f"{self.get_kind_display()} {self.title or self.folder}"

    @property
    def active(self) -> bool:
        return self.status in self.ACTIVE


class GenerationJobManager(models.Manager):
    def get_queryset(self):
        return super().get_queryset().filter(kind=SynthJob.GENERATE)


class ScoringJobManager(models.Manager):
    def get_queryset(self):
        return super().get_queryset().filter(kind=SynthJob.SCORE)


class TrainingJobManager(models.Manager):
    def get_queryset(self):
        return super().get_queryset().filter(kind=SynthJob.TRAIN)


class GenerationJob(SynthJob):
    """The console's "Generate" list."""

    objects = GenerationJobManager()

    class Meta:
        proxy = True
        verbose_name = "generation"


class ScoringJob(SynthJob):
    """The console's "Score" list."""

    objects = ScoringJobManager()

    class Meta:
        proxy = True
        verbose_name = "scoring"


class McpToken(models.Model):
    """A bearer token for the synthetic-runs MCP endpoint (``/mcp/synth``).

    Only the SHA-256 of the token is stored; ``manage.py synth_mcp_token`` prints
    the token once. The endpoint acts as ``user`` and serves the synth tools only,
    so a token can't reach anything else in Chackalica.
    """

    user = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name="synth_mcp_tokens")
    name = models.CharField(max_length=128, help_text="Who or what holds it, e.g. 'alice laptop'.")
    digest = models.CharField(max_length=64, unique=True)
    prefix = models.CharField(max_length=12, help_text="The token's first characters, to tell tokens apart.")
    created_at = models.DateTimeField(auto_now_add=True)
    last_used_at = models.DateTimeField(null=True, blank=True)
    revoked = models.BooleanField(default=False)

    class Meta:
        ordering = ["-created_at"]
        verbose_name = "synthetic MCP token"

    def __str__(self) -> str:
        return f"{self.name} ({self.prefix}…)"


class TrainingJob(SynthJob):
    objects = TrainingJobManager()

    class Meta:
        proxy = True
        verbose_name = "LoRA training"
