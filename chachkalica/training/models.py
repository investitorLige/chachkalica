"""Training & eval configs as first-class models.

These mirror the YAML schema consumed by the ``friendy_chachkalica`` trainer
(``friendy_chachkalica``): an :class:`Experiment` is one
``ExperimentConfig`` minus the dataset/model lists, which live as the
:class:`ExperimentDataset` and :class:`ExperimentModel` child rows. There is no
dataset *splitting* — friendy_chachkalica assigns whole datasets to roles, so one
Django :class:`~fleet.models.Dataset` maps to exactly one YAML dataset entry and
a run only picks roles + architectures.

This module is the config surface only. Generating the YAML lives in
``training.services.config_gen``; actually *executing* a run against the
friendy_chachkalica service (and ingesting metrics) is a later phase — a
:class:`TrainingRun` here records the generated config and its eventual status.
"""

from django.core.validators import MinValueValidator
from django.db import models

from fleet.models import Annotator, Dataset
from training import pipelines

# Defaults lifted from friendy_chachkalica's configs/config_reference.yaml so the
# generated YAML matches a hand-written one field-for-field.
DEFAULT_IOU_THRESHOLDS = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]


DEFAULT_PERSON_DETECTOR_CHECKPOINT = "models/people/dfine/detector.engine"


def default_iou_thresholds() -> list[float]:
    return list(DEFAULT_IOU_THRESHOLDS)


class TrainingSettings(models.Model):
    """Singleton row holding training-wide defaults (mirrors FleetSettings)."""

    configs_root = models.CharField(
        max_length=512, default="data/training/configs",
        help_text="Where generated experiment YAMLs are written "
                  "(relative to the project root or absolute).",
    )
    runs_root = models.CharField(
        max_length=512, default="data/training/runs",
        help_text="Shared output root; each run's output_dir is runs_root/<name>-<id>.",
    )
    exports_root = models.CharField(
        max_length=512, default="data/training/runs/exports",
        help_text="Where exported inference artifacts (.onnx / .engine) are written. "
                  "Prefilled as the output directory by the ONNX/TensorRT export "
                  "actions, and scanned recursively to offer exported models for "
                  "video inference. Point this at an existing directory (e.g. "
                  "data/training/runs) to pick up artifacts exported before this "
                  "setting existed.",
    )
    bundles_root = models.CharField(
        max_length=512, default="data/bundles",
        help_text="Where infer bundles live — the self-contained directories "
                  "chachak's bundle export writes (pipeline.json + models/ + a "
                  "vendored runtime). Scanned recursively to offer bundles for "
                  "video and camera inference, so a bundle copied in from another "
                  "machine shows up in those dropdowns.",
    )
    default_device = models.CharField(
        max_length=16,
        choices=[("auto", "auto"), ("cuda", "cuda"), ("cpu", "cpu")],
        default="auto",
    )
    service_base_url = models.CharField(
        max_length=512, default="http://localhost:8200",
        help_text="Base URL of the friendy_chachkalica training service "
                  "(unused until the execution phase).",
    )

    # --- GPU pool (training.services.scheduler) --------------------------------
    pool_use_local_gpu = models.BooleanField(
        default=True, verbose_name="use this box's GPU",
        help_text="Let the GPU pool schedule trainings and evals on this machine's own "
                  "GPU. Turn off to keep it free for labelling, SAM, VLM and cameras — "
                  "jobs then only go to build nodes (a job pinned to this box waits).",
    )
    pool_prefer_remote = models.BooleanField(
        default=True, verbose_name="prefer build nodes",
        help_text="When a build node and this box are both free, send the job to the "
                  "build node, so this box stays responsive.",
    )
    pool_paused = models.BooleanField(
        default=False, verbose_name="pause dispatching",
        help_text="Stop starting new pool jobs. Running jobs carry on; queued jobs wait.",
    )
    pool_node_lost_after_s = models.PositiveIntegerField(
        default=120, validators=[MinValueValidator(30)],
        verbose_name="node lost after (s)",
        help_text="How long a machine may stop answering mid-job before its job is "
                  "treated as lost and resumed elsewhere from its last checkpoint.",
    )

    class Meta:
        verbose_name = "Training settings"
        verbose_name_plural = "Training settings"

    def __str__(self) -> str:
        return "Training settings"

    def save(self, *args, **kwargs):
        self.pk = 1  # enforce a single row
        super().save(*args, **kwargs)

    def delete(self, *args, **kwargs):  # never delete the singleton
        pass

    @classmethod
    def load(cls) -> "TrainingSettings":
        obj, _ = cls.objects.get_or_create(pk=1)
        return obj


class Experiment(models.Model):
    """A reusable training+eval configuration (one friendy_chachkalica experiment).

    The dataset roster (train/val/test) and the model architectures to compare
    live as child rows; everything else — training hyperparameters and the
    evaluation settings — are columns here.
    """

    OPTIMIZER_CHOICES = [("adamw", "adamw"), ("adam", "adam"), ("sgd", "sgd")]
    # Values are what the trainer's training.best_metric accepts; a "+" joins
    # metrics whose AVERAGE is tracked (config_gen splits on it).
    BEST_METRIC_CHOICES = [
        ("map50", "map50"),
        ("map50_95", "map50_95"),
        ("precision", "precision"),
        ("recall", "recall"),
        ("f1", "f1"),
        ("f1+map50", "f1+map50 (average of both)"),
    ]
    SCHEDULER_CHOICES = [
        ("none", "none"),
        ("step", "step"),
        ("multistep", "multistep"),
        ("cosine", "cosine"),
        ("exponential", "exponential"),
    ]
    DEVICE_CHOICES = [("auto", "auto"), ("cuda", "cuda"), ("cpu", "cpu")]

    name = models.CharField(
        max_length=128, unique=True,
        help_text="Experiment name; also the YAML 'name' and output dir prefix.",
    )
    description = models.TextField(blank=True)

    # --- training ---
    epochs = models.PositiveIntegerField(default=100)
    batch_size = models.PositiveIntegerField(default=4)
    num_workers = models.PositiveIntegerField(default=4)
    device = models.CharField(max_length=16, choices=DEVICE_CHOICES, default="auto")
    seed = models.IntegerField(default=42)
    amp = models.BooleanField(default=False, help_text="Automatic mixed precision.")
    gradient_clip_norm = models.FloatField(
        null=True, blank=True, default=1.0,
        help_text="Max gradient L2 norm (clipping). Stabilizes transformer detectors "
                  "(RT-DETR / RF-DETR) against diverging to NaN loss; lower toward 0.1 "
                  "if a model still diverges on epoch 1. Blank = no clipping.",
    )
    early_stopping_patience = models.PositiveIntegerField(
        null=True, blank=True,
        help_text="Stop a model's training after this many scored epochs with no "
                  "best-metric improvement (the best checkpoint is kept). Blank = "
                  "train all epochs. Needs a val dataset.",
    )
    best_metric = models.CharField(
        max_length=32, choices=BEST_METRIC_CHOICES, default="map50",
        help_text="Validation metric that selects each run's best checkpoint and "
                  "drives early stopping. precision/recall/f1 are computed at the "
                  "eval score threshold; f1+map50 tracks the average of both.",
    )
    val_interval = models.PositiveIntegerField(
        default=1,
        help_text="Run validation every N epochs (the final epoch always validates). "
                  "1 = every epoch. Early-stopping patience counts scored epochs only, "
                  "so patience 3 with interval 5 spans 15 train epochs.",
    )

    optimizer_name = models.CharField(max_length=16, choices=OPTIMIZER_CHOICES, default="adamw")
    lr = models.FloatField(default=0.0001)
    weight_decay = models.FloatField(default=0.0001)
    optimizer_params = models.JSONField(
        default=dict, blank=True,
        help_text="Extra kwargs passed to the torch optimizer (e.g. momentum for sgd).",
    )

    scheduler_name = models.CharField(max_length=16, choices=SCHEDULER_CHOICES, default="none")
    scheduler_params = models.JSONField(
        default=dict, blank=True,
        help_text="Scheduler kwargs, e.g. {\"step_size\": 30, \"gamma\": 0.1}.",
    )

    # --- Recipe from RT-DETR (see the rtdetr_gun arch); all but multi_scale work for any arch ---
    backbone_lr_mult = models.FloatField(
        null=True, blank=True,
        validators=[MinValueValidator(0.0)],
        verbose_name="backbone lr multiplier",
        help_text="Train parameters whose name contains 'backbone' at lr × this. "
                  "RT-DETR's recipe uses 0.1 so the pretrained backbone moves "
                  "slowly while the encoder/decoder adapt. Blank = same lr everywhere.",
    )
    warmup_steps = models.PositiveIntegerField(
        default=0,
        help_text="Linear LR warmup over this many optimizer steps (from 0.001× to "
                  "1×). RT-DETR uses 2000. 0 = off.",
    )
    ema_decay = models.FloatField(
        null=True, blank=True,
        verbose_name="EMA decay",
        help_text="Keep an exponential moving average of the weights (RT-DETR uses "
                  "0.9999). Validation, best.pt and exports use the averaged weights, "
                  "which are smoother and usually score higher. Blank = off.",
    )
    multi_scale = models.BooleanField(
        default=False,
        verbose_name="multi-scale training",
        help_text="Stretch each training batch to a random square side from "
                  "480–800 px (RT-DETR's BatchRandomResize) instead of the fixed "
                  "input size; eval stays at the fixed size. Only rtdetr / "
                  "rtdetr_gun support it — other archs ignore it with a warning.",
    )
    aug_stop_epoch = models.PositiveIntegerField(
        null=True, blank=True,
        verbose_name="strong-augmentation stop epoch",
        help_text="From this epoch on, switch off photometric, zoom-out and IoU-crop "
                  "augmentations and multi-scale, so the last epochs train on the "
                  "real image distribution (RT-DETRv2 stops at 117 of 120, i.e. "
                  "~3 epochs before the end). Blank = keep them to the end.",
    )

    # --- evaluation ---
    eval_batch_size = models.PositiveIntegerField(default=4)
    eval_num_workers = models.PositiveIntegerField(default=4)
    eval_score_threshold = models.FloatField(
        default=0.25,
        help_text="Operating-point confidence threshold used for precision, recall, and F1 "
                  "during per-epoch validation. map50/map50_95 are unaffected — they're always "
                  "computed at a fixed low threshold (0.001) so mAP can sweep the full "
                  "precision-recall curve.",
    )
    eval_operating_nms_threshold = models.FloatField(
        verbose_name="operating_nms_iou_threshold",
        null=True, blank=True,
        help_text="Class-aware NMS IoU applied to val/test precision/recall/F1 and the "
                  "confusion matrix only — mAP always stays NMS-free. Dedupes the NMS-free "
                  "DETR models; effectively a no-op for YOLOX (its predictions are already "
                  "NMS'd at 0.45). A model's own NMS threshold overrides this. Blank = off.",
    )
    iou_thresholds = models.JSONField(default=default_iou_thresholds, blank=True)

    # --- train / eval pipeline (chachak) ---
    # When set, the model is trained, validated, and tested through this chachak
    # pipeline — one consistent image representation across all three phases: the
    # train loop applies the same transform (tiling, or person-cropping via the
    # detector) as eval. Blank = plain full-frame training/eval.
    pipeline = models.CharField(
        max_length=32, choices=pipelines.PIPELINE_CHOICES, blank=True,
        help_text="Run train, val, and test through this chachak pipeline. Training "
                  "applies the same transform as eval (tile the frame, or crop around "
                  "detected people). Blank = plain full-frame training and eval.",
    )
    detector_checkpoint = models.CharField(
        max_length=1024, blank=True, default=DEFAULT_PERSON_DETECTOR_CHECKPOINT,
        help_text="Person-detector checkpoint (.pt, .onnx, or .engine); required for people_detect_first / "
                  "batch_people (and any chain that includes them). Runs at train, "
                  "val, and test: it selects the person crops the model is trained "
                  "and evaluated on. Objects outside every detected person crop are "
                  "not seen during training. TensorRT person engines automatically resize "
                  "oversized frames while preserving aspect ratio; the default engine has a "
                  "1280-pixel maximum side.",
    )
    detector_expand_ratio = models.FloatField(
        default=0.10,
        validators=[MinValueValidator(0.0)],
        verbose_name="Person-box expand ratio",
        help_text="Grow each detected person box by this fraction before cropping, to "
                  "avoid clipping objects that sit at or just past the person's edge "
                  "(e.g. a hard hat above the head). 0.10 = +10% on width and height "
                  "(5% per side); 0 crops the detector box exactly. Applied identically "
                  "at train, val, and test. Larger values pull in more context but risk "
                  "dragging neighbouring people/clutter back into the crop. Only used by "
                  "people_detect_first / batch_people.",
    )
    detector_min_box_size = models.FloatField(
        default=224.0,
        validators=[MinValueValidator(0.0)],
        verbose_name="Person-crop minimum size (px)",
        help_text="Any side of a person crop under this many pixels is grown to the "
                  "floor — real neighbouring frame pixels first, bilinear upscale only "
                  "if the frame itself is smaller — instead of the person being "
                  "dropped, so distant CCTV subjects still reach the model. Sides "
                  "already at or over the floor are left alone. Keep it above "
                  "32·√num_queries or DETR-style models crash on topk; 224 clears the "
                  "25 queries used here. 0 disables.",
    )
    # The one detector floor that *discards* people. `detector_min_box_size`
    # above is its opposite: a side floor that rescues a small crop by growing
    # it. Kept as a checkbox plus a value rather than "0 means off" because the
    # two states are operationally different decisions — "I have not thought
    # about this" and "I deliberately want every person, however tiny" — and an
    # operator who unticks the box should get their number back when they
    # retick it rather than having had it zeroed.
    detector_drop_small_person_boxes = models.BooleanField(
        default=False,
        verbose_name="Drop the ones below",
        help_text="Discard detected people whose box is smaller than the minimum "
                  "area beside this. Off = every detected person is cropped and "
                  "kept, however small.",
    )
    detector_min_person_box_area = models.FloatField(
        default=0.0,
        validators=[MinValueValidator(0.0)],
        verbose_name="Minimum person box area (px²)",
        help_text="Area floor in square pixels, measured on the person box the "
                  "detector actually returned — before the expand ratio pads it "
                  "and before the minimum crop size grows it, so neither can push "
                  "a box back over the line. Width × height, not side length: a "
                  "person seen edge-on is narrow but tall and still worth "
                  "cropping, while a box small on both axes carries no usable "
                  "detail. 64×64 = 4096 is a reasonable starting point for CCTV. "
                  "Applied identically at train, val, test and serving, so the "
                  "model is never trained on people it will not be shown. Only "
                  "takes effect when 'Drop the ones below' is ticked; only used "
                  "by people_detect_first / batch_people.",
    )
    full_frame_fallback = models.BooleanField(
        default=False,
        verbose_name="Keep personless frames whole (train only)",
        help_text="Training split only. A frame where the person detector finds no "
                  "one is kept as one whole-frame sample with all its labels, instead "
                  "of being dropped. A frame with at least one person still gives "
                  "only its person crops — labels outside every crop are discarded, "
                  "never added again as a whole frame. Off = today's behavior "
                  "(personless frames are dropped). Only used by people_detect_first.",
    )
    tile_size_px = models.PositiveIntegerField(
        null=True,
        blank=True,
        validators=[MinValueValidator(1)],
        verbose_name="Tile size (pixels)",
        help_text=(
            "Fixed square source-image tile size used by batch_detect. Set this to the "
            "'trained @' resolution shown beside the selected pretrained weights when "
            "you want to preserve that model's native pixel scale. For example, 560 "
            "produces 560×560 tiles. When set, this overrides Tile width % and Tile "
            "height %. Full-size windows are shifted flush to the right/bottom edge "
            "where possible; only an image smaller than this size is zero-padded on "
            "the right/bottom, with no stretching or upscaling. The saved value is used "
            "consistently for training, validation, and pipeline inference. For RF-DETR, "
            "keep the model Input resolution equal to this value. If an experiment "
            "contains models with different native resolutions, choose one common tile "
            "size deliberately or use separate experiments. Blank keeps the legacy "
            "percentage-based tiling behavior."
        ),
    )
    tile_width_pct = models.FloatField(
        null=True, blank=True,
        help_text="Tile width as a percent (0–100] of each image's width. Blank = "
                  "chachak's default.",
    )
    tile_height_pct = models.FloatField(
        null=True, blank=True,
        help_text="Tile height as a percent (0–100] of each image's height. Blank = "
                  "chachak's default.",
    )
    overlap = models.FloatField(
        null=True, blank=True,
        help_text="Fraction (0–1) by which adjacent tiles overlap. Blank = default.",
    )
    merge_nms_iou = models.FloatField(
        verbose_name="merge_nms_iou_threshold",
        null=True, blank=True,
        help_text="Class-aware NMS IoU used to merge predictions across tiles/crops. "
                  "Blank = chachak's default.",
    )
    chain = models.JSONField(
        default=list, blank=True,
        help_text="Ordered pipeline names for the 'chain' pipeline.",
    )

    # --- fine-tuning provenance ---
    # Set only by TrainedModelAdmin.fine_tune, which builds one of these (plus its
    # dataset/model rows) instead of an operator filling out the fields by hand.
    # editable=False keeps both out of the ordinary Experiment add/change form —
    # this is bookkeeping the action writes, not something to hand-edit — and out
    # of ExperimentAdmin's list (see ExperimentAdmin.get_queryset), so the
    # Experiments tab stays about hand-built configs.
    is_finetune = models.BooleanField(default=False, editable=False)
    finetune_source = models.ForeignKey(
        "TrainedModel", on_delete=models.SET_NULL, null=True, blank=True,
        editable=False, related_name="finetune_experiments",
        help_text="The trained model this experiment fine-tunes, when is_finetune.",
    )

    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["name"]

    def __str__(self) -> str:
        return self.name


class ExperimentDataset(models.Model):
    """One dataset assigned a role in an experiment (a YAML dataset entry).

    ``train`` may repeat (it is friendy_chachkalica's comparison axis); ``val``
    is at most one. ``test`` may repeat too: every test dataset gets its own
    post-training eval, grouped so Tag analytics compares them (see
    ``training.services.test_sets``). ``label_source`` picks which on-disk labels
    folder feeds this dataset for this run.
    """

    TRAIN = "train"
    VAL = "val"
    TEST = "test"
    ROLE_CHOICES = [(TRAIN, "train"), (VAL, "val"), (TEST, "test")]

    SOURCE = "source"        # data/source/<name>/labels
    ANNOTATOR = "annotator"  # data/target/<name>/<annotator>
    EXPLICIT = "explicit"    # an arbitrary absolute path
    NONE = "none"            # prediction-only run; no ground truth
    LABEL_SOURCE_CHOICES = [
        (SOURCE, "source labels"),
        (ANNOTATOR, "annotator output"),
        (EXPLICIT, "explicit path"),
        (NONE, "no label source (prediction only)"),
    ]

    experiment = models.ForeignKey(Experiment, on_delete=models.CASCADE, related_name="datasets")
    dataset = models.ForeignKey(Dataset, on_delete=models.PROTECT, related_name="+")
    role = models.CharField(max_length=8, choices=ROLE_CHOICES, default=TRAIN)
    label_source = models.CharField(max_length=16, choices=LABEL_SOURCE_CHOICES, default=SOURCE)
    annotator = models.ForeignKey(
        Annotator, on_delete=models.PROTECT, null=True, blank=True, related_name="+",
        help_text="Required when label source is 'annotator output'.",
    )
    explicit_labels_path = models.CharField(
        max_length=1024, blank=True,
        help_text="Required when label source is 'explicit path'.",
    )

    # --- train-time augmentations (train role only) ---
    # Each checkbox enables one augmentation; its fraction is how much of the
    # dataset gets that augmentation per epoch (0-1). Emitted into the YAML as
    # the dataset's `augmentation` block, consumed by friendy_chachkalica.
    aug_hflip = models.BooleanField(
        default=False, verbose_name="hflip",
        help_text="Randomly mirror images (and their boxes) horizontally during "
                  "training. Applied on the fly, replacing the original for that "
                  "epoch — the dataset does not get bigger. Train datasets only.",
    )
    aug_hflip_fraction = models.FloatField(
        default=0.5, verbose_name="hflip fraction",
        help_text="Chance (0-1) each image is flipped in a given epoch; 0.5 means "
                  "about half the images, a different random half every epoch.",
    )
    aug_scale_crop = models.BooleanField(
        default=False, verbose_name="scale+crop",
        help_text="Randomly crop a 60-100% window and scale it back up; boxes are "
                  "clipped/dropped at crop edges. Applied on the fly, replacing the "
                  "original for that epoch — the dataset does not get bigger. "
                  "Train datasets only.",
    )
    aug_scale_crop_fraction = models.FloatField(
        default=0.5, verbose_name="scale+crop fraction",
        help_text="Chance (0-1) each image is scale-cropped in a given epoch; 0.5 "
                  "means about half the images, a different random half every epoch.",
    )
    # RT-DETR's "strong" augmentations, applied before hflip/scale+crop and
    # switched off from the experiment's aug_stop_epoch on.
    aug_photometric = models.BooleanField(
        default=False, verbose_name="photometric",
        help_text="Random brightness, contrast, saturation and hue changes (each "
                  "50% likely), so the model does not depend on one camera's "
                  "colours or lighting. Train datasets only.",
    )
    aug_photometric_fraction = models.FloatField(
        default=0.5, verbose_name="photometric fraction",
        help_text="Chance (0-1) each image is colour-distorted in a given epoch. "
                  "RT-DETR uses 0.5 (v2) to 0.8 (v1).",
    )
    aug_zoom_out = models.BooleanField(
        default=False, verbose_name="zoom-out",
        help_text="Shrink the image into a random spot of a grey canvas up to 4× "
                  "its size: objects get up to 4× smaller, which teaches distant / "
                  "small objects. Train datasets only.",
    )
    aug_zoom_out_fraction = models.FloatField(
        default=0.5, verbose_name="zoom-out fraction",
        help_text="Chance (0-1) each image is zoomed out in a given epoch. RT-DETR "
                  "uses 0.5.",
    )
    aug_iou_crop = models.BooleanField(
        default=False, verbose_name="IoU crop",
        help_text="SSD-style random crop (30-100% per side) that keeps at least one "
                  "object; boxes whose centre falls outside are dropped. Train "
                  "datasets only.",
    )
    aug_iou_crop_fraction = models.FloatField(
        default=0.8, verbose_name="IoU crop fraction",
        help_text="Chance (0-1) each image is IoU-cropped in a given epoch. RT-DETR "
                  "uses 0.8.",
    )

    class Meta:
        ordering = ["id"]  # the order rows were added

    # Every augmentation checkbox; each has a "<field>_fraction" sibling.
    AUG_FIELDS = ("aug_hflip", "aug_scale_crop", "aug_photometric", "aug_zoom_out", "aug_iou_crop")

    def __str__(self) -> str:
        return f"{self.dataset.name} [{self.role}]"

    def clean(self):
        from django.core.exceptions import ValidationError

        if self.label_source == self.ANNOTATOR and self.annotator_id is None:
            raise ValidationError({"annotator": "Pick an annotator for 'annotator output'."})
        if self.label_source == self.EXPLICIT and not self.explicit_labels_path.strip():
            raise ValidationError({"explicit_labels_path": "Provide a path for 'explicit path'."})

        enabled_augs = [field for field in self.AUG_FIELDS if getattr(self, field)]
        if self.role != self.TRAIN and enabled_augs:
            raise ValidationError(
                {enabled_augs[0]: "Augmentations only apply to train datasets — untick "
                                  "it or set the role to train."}
            )
        for field in self.AUG_FIELDS:
            enabled, fraction_field = getattr(self, field), f"{field}_fraction"
            fraction = getattr(self, fraction_field)
            if enabled and not (fraction is not None and 0 < fraction <= 1):
                raise ValidationError(
                    {fraction_field: "Enter a fraction between 0 (exclusive) and 1."}
                )


class ExperimentModel(models.Model):
    """One model architecture to train within an experiment (a YAML model entry).

    Every model is paired with every train dataset, so listing several here
    fans out into several friendy_chachkalica runs.
    """

    RETINANET = "retinanet"
    YOLOX = "yolox"
    RTDETR = "rtdetr"
    RTDETR_GUN = "rtdetr_gun"
    RFDETR = "rfdetr"
    FASTERRCNN = "fasterrcnn"
    ECDET = "ecdet"
    DFINE = "dfine"
    ARCH_CHOICES = [
        (RETINANET, "retinanet"),
        (YOLOX, "yolox"),
        (RTDETR, "rtdetr"),
        (RTDETR_GUN, "rtdetr_gun"),
        (RFDETR, "rfdetr"),
        (FASTERRCNN, "fasterrcnn"),
        (ECDET, "ecdet"),
        (DFINE, "dfine"),
    ]

    experiment = models.ForeignKey(Experiment, on_delete=models.CASCADE, related_name="models")
    arch = models.CharField(max_length=32, choices=ARCH_CHOICES, default=RETINANET)
    num_classes = models.PositiveIntegerField(
        null=True, blank=True,
        help_text="Leave empty for auto — resolved per train dataset from its "
                  "classes.txt. Only set this to override the class count.",
    )
    pretrained = models.BooleanField(
        default=False,
        help_text="Start from the architecture's published (COCO) pretrained weights "
                  "instead of random init — adds weights=true to the generated config. "
                  "An explicit 'weights' in params overrides this.",
    )
    params = models.JSONField(
        default=dict, blank=True,
        help_text="Architecture kwargs, e.g. {\"variant\": \"resnet50_fpn_v2\", "
                  "\"weights_backbone\": \"DEFAULT\"}.",
    )

    class Meta:
        ordering = ["id"]  # the order rows were added

    def __str__(self) -> str:
        return self.arch


class TrainingRun(models.Model):
    """One generated/executed run of an experiment.

    Phase 1 only generates the config and records it. Execution against the
    friendy_chachkalica service (status transitions, results ingest) is a later
    phase; the status/timestamp/results fields are here to receive it.
    """

    CREATED = "created"
    QUEUED = "queued"
    # Two-stage people_detect_first runs (pipelines.CROP_REVIEW_PIPELINES): the
    # trainer only builds the person-crop cache (CROPPING), then the run waits
    # (AWAITING_REVIEW) until an operator approves the crops in admin, which
    # queues the actual training.
    CROPPING = "cropping"
    AWAITING_REVIEW = "awaiting_review"
    RUNNING = "running"
    PAUSED = "paused"
    OK = "ok"
    ERROR = "error"
    STATUS_CHOICES = [
        (CREATED, "created"),
        (QUEUED, "queued"),
        (CROPPING, "cropping"),
        (AWAITING_REVIEW, "awaiting review"),
        (RUNNING, "running"),
        (PAUSED, "paused"),
        (OK, "ok"),
        (ERROR, "error"),
    ]

    experiment = models.ForeignKey(
        Experiment, on_delete=models.SET_NULL, null=True, blank=True, related_name="runs"
    )
    status = models.CharField(max_length=16, choices=STATUS_CHOICES, default=CREATED)
    config_yaml_path = models.CharField(max_length=1024, blank=True)
    output_dir = models.CharField(max_length=1024, blank=True)
    # Where this runs. NULL = the local trainer. Set by the "Run on build node…"
    # action; the job ships inputs to the node, drives it with the trainer API,
    # and brings the outputs back here (training.services.compute).
    node = models.ForeignKey(
        "training.BuildNode", null=True, blank=True, on_delete=models.SET_NULL,
        related_name="+", help_text="Blank = the local trainer.",
    )
    last_error = models.TextField(blank=True)
    started_at = models.DateTimeField(null=True, blank=True)
    finished_at = models.DateTimeField(null=True, blank=True)
    # Set when an operator approves this run's person crops (CROP_REVIEW_PIPELINES
    # only). A launch with this unset runs the crop stage and stops at
    # AWAITING_REVIEW; resume/extend keep it, so they go straight to training.
    crops_approved_at = models.DateTimeField(null=True, blank=True)
    results = models.JSONField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self) -> str:
        name = self.experiment.name if self.experiment else "(deleted experiment)"
        return f"Run #{self.pk} — {name}"


class FineTuningRun(TrainingRun):
    """Proxy for :class:`TrainingRun`, scoped to fine-tune runs.

    Same table, same fields, same behaviour — it exists purely so
    ``training/admin.py`` can register a second ``ModelAdmin`` over the one
    table as its own "Fine-tuning runs" tab (Django admin can't register a model
    twice otherwise). ``FineTuningRunAdmin`` filters its queryset to
    ``experiment__is_finetune=True`` and ``TrainingRunAdmin``'s own queryset
    excludes those rows, so a run appears in exactly one tab.
    """

    class Meta:
        proxy = True
        verbose_name = "Fine-tuning run"
        verbose_name_plural = "Fine-tuning runs"


class RunResult(models.Model):
    """One friendy_chachkalica internal run (a train-dataset × model pairing).

    A single :class:`TrainingRun` fans out into several of these — friendy_chachkalica
    pairs every train dataset with every model. Rows are populated by
    ``training.services.ingest`` after a run finishes, by joining the trainer's
    ``results.yaml`` (training) with ``val_results.yaml``/``test_results.yaml``
    (metrics), keyed by the internal ``run_name``.
    """

    run = models.ForeignKey(TrainingRun, on_delete=models.CASCADE, related_name="run_results")
    run_name = models.CharField(max_length=255)
    run_index = models.IntegerField(null=True, blank=True)
    model_arch = models.CharField(max_length=32, blank=True)
    train_dataset_name = models.CharField(max_length=255, blank=True)

    best_epoch = models.IntegerField(null=True, blank=True)
    best_loss = models.FloatField(null=True, blank=True)
    run_dir = models.CharField(max_length=1024, blank=True)
    best_checkpoint = models.CharField(max_length=1024, blank=True)
    last_checkpoint = models.CharField(max_length=1024, blank=True)

    # The trainer's error string for a model that failed to train (results.yaml
    # entries with an "error" key). Empty for successful runs.
    error = models.TextField(blank=True, default="")

    val_metrics = models.JSONField(null=True, blank=True)
    test_metrics = models.JSONField(null=True, blank=True)

    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["run_index", "id"]
        unique_together = [("run", "run_name")]

    def __str__(self) -> str:
        return self.run_name

    @property
    def primary_metrics(self) -> dict | None:
        """Best metrics to surface: test if present, else val."""
        return self.test_metrics or self.val_metrics

    def metric(self, key: str):
        m = self.primary_metrics
        return m.get(key) if isinstance(m, dict) else None


class TrainedModel(models.Model):
    """A catalogued trained model — the 'Models' tab.

    Usually promoted from a :class:`RunResult` (its ``best.pt``), capturing the
    architecture, checkpoint path, class space, and a metrics snapshot so it can
    later be evaluated against new datasets independently of the training run.
    """

    DEV = "dev"
    STAGING = "staging"
    PRODUCTION = "production"
    ARCHIVED = "archived"
    STAGE_CHOICES = [
        (DEV, "dev"),
        (STAGING, "staging"),
        (PRODUCTION, "production"),
        (ARCHIVED, "archived"),
    ]

    name = models.CharField(max_length=128, unique=True)
    description = models.TextField(blank=True)
    stage = models.CharField(max_length=16, choices=STAGE_CHOICES, default=DEV)

    arch = models.CharField(max_length=32)
    checkpoint_path = models.CharField(max_length=1024)
    num_classes = models.PositiveIntegerField(null=True, blank=True)
    classes = models.JSONField(
        default=list, blank=True,
        help_text="Class names (ordered) the model predicts; needed to build eval configs.",
    )
    metrics = models.JSONField(
        null=True, blank=True, help_text="Metrics snapshot at promotion time.",
    )
    pipeline_metadata = models.JSONField(
        default=dict, blank=True,
        help_text="Frozen record of the chachak pipeline this model was trained "
                  "through — the geometry it must be served with (see "
                  "training.services.pipeline_meta). Written at promotion time and "
                  "copied beside every ONNX/TensorRT export, so every action that "
                  "runs this model prefills itself from one record instead of "
                  "asking for the parameters again.",
    )

    source_run_result = models.ForeignKey(
        RunResult, on_delete=models.SET_NULL, null=True, blank=True, related_name="trained_models",
    )
    parent_model = models.ForeignKey(
        "self", on_delete=models.SET_NULL, null=True, blank=True, related_name="finetuned_children",
        help_text="The trained model this one was fine-tuned from, if any — set "
                  "automatically by the 'Fine-tune model…' action.",
    )

    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["name"]

    def __str__(self) -> str:
        return self.name

    def resolved_checkpoint_path(self):
        """Absolute path to this model's checkpoint file, project-relative or not.

        ``checkpoint_path`` is usually already the best available one — promotion
        prefers ``best.pt`` and only falls back to ``last.pt`` when a run had no
        val dataset to score a best epoch against (see
        ``training.services.promote``). But that choice is frozen at promotion
        time, and a ``best.pt`` recorded then can stop existing later — pruned to
        save disk, or a run whose val dataset was dropped after the fact — while
        a sibling ``last.pt`` in the same run dir still does. When that happens,
        fall back to it here instead of failing every action that runs this
        model. Existence isn't checked otherwise — callers still see a missing
        path they should report as such.
        """
        from pathlib import Path

        from django.conf import settings

        raw = (self.checkpoint_path or "").strip()
        if not raw:
            raise ValueError(f"{self.name}: no checkpoint path to run.")
        path = Path(raw)
        if not path.is_absolute():
            path = Path(settings.BASE_DIR) / path
        if path.name == "best.pt" and not path.exists():
            fallback = path.with_name("last.pt")
            if fallback.exists():
                return fallback
        return path


class ExportRun(models.Model):
    """One queued ONNX/TensorRT/``.pt`` export of a single checkpoint (best or last).

    Covers the whole per-checkpoint pipeline the admin export actions drive —
    primary export, pipeline sidecar, and (best-effort) infer bundle — as one
    row, so ``training.jobs.run_export_onnx``/``run_export_trt``/
    ``run_export_pt_bundle`` can run it on the ``django_rq`` worker instead of
    blocking the admin request (see ``TrainedModelAdmin.export_onnx``/
    ``export_trt``/``export_pt_bundle``). A ``kind="pt"`` row is the odd one out:
    it doesn't call the trainer service at all (pure file I/O against the
    checkpoint already on the shared filesystem), so ``precision``/``input_hw``/
    ``node`` stay blank/null for it, same as they do for an ONNX row.
    """

    ONNX = "onnx"
    TRT = "trt"
    PT = "pt"
    # A DeepStream/Triton bundle for the VMS team: the engine store's engine for
    # this checkpoint (the one DeepStream video evals run) plus nvinferserver,
    # parser and tracker configs, packaged by the ds-eval service
    # (deepstream/dsrunner/bundle.py, ``jobs.run_export_triton_bundle``).
    TRITON = "triton"
    KIND_CHOICES = [(ONNX, "onnx"), (TRT, "trt"), (PT, "pt"), (TRITON, "triton")]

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

    model = models.ForeignKey(TrainedModel, on_delete=models.CASCADE, related_name="export_runs")
    kind = models.CharField(max_length=8, choices=KIND_CHOICES)
    checkpoint_label = models.CharField(max_length=16)  # "best" / "last"
    checkpoint_path = models.CharField(max_length=1024)
    output_path = models.CharField(max_length=1024)  # planned onnx_path / engine_path

    # TensorRT-only knobs (blank/null for an ONNX row).
    precision = models.CharField(max_length=8, blank=True)
    input_hw = models.JSONField(null=True, blank=True)  # [H, W] or null (dynamic profile)
    # Ship the GPU-only infer_gpu.py entrypoint in the bundle this export produces, next
    # to the ordinary infer.py. False on every historical row, which is exactly what those
    # bundles hold.
    gpu_infer = models.BooleanField(default=False)

    # TensorRT batch profile: min=opt=max=1 on every historical row, which is exactly
    # what those engines were built with. A fixed-batch build sets all three equal;
    # a variable build sets min_batch=1 and opt_batch=max_batch (matching the same
    # min-1/max-N convention chachak.bundle_export already uses). Local builds only —
    # a remote build node's bundle assembles its own batch config from the pipeline
    # request (chachak's infer_batch_size), not from these; see jobs._remote_spec.
    min_batch = models.PositiveIntegerField(default=1)
    opt_batch = models.PositiveIntegerField(default=1)
    max_batch = models.PositiveIntegerField(default=1)

    # Where the build ran. NULL means the local trainer — the only possibility
    # before build nodes existed, so every historical row reads correctly. A row
    # with a node was built remotely by ``jobs.run_export_remote``, which produces
    # a whole bundle rather than a loose artifact; see ``docs/build-nodes.md``.
    node = models.ForeignKey(
        # String reference: BuildNode is declared below this class.
        "BuildNode", null=True, blank=True, on_delete=models.SET_NULL,
        related_name="export_runs",
        help_text="Blank = built on the local trainer.",
    )
    # The node's own id for the build, kept so an operator can go read its log or
    # clean up a scratch dir by hand after a failure.
    remote_build_id = models.CharField(max_length=64, blank=True)

    # Kind-specific settings with no column of their own. Triton bundles:
    # {"model_name", "interval", "threshold"} (max_batch is the column above).
    options = models.JSONField(default=dict, blank=True)

    status = models.CharField(max_length=16, choices=STATUS_CHOICES, default=QUEUED)
    result = models.JSONField(null=True, blank=True)  # runner.export_onnx/export_trt's return dict
    bundle_dir = models.CharField(max_length=1024, blank=True)
    bundle_error = models.TextField(blank=True)  # a bundle failure doesn't fail the export
    last_error = models.TextField(blank=True)

    started_at = models.DateTimeField(null=True, blank=True)
    finished_at = models.DateTimeField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self) -> str:
        return f"{self.get_kind_display()} export #{self.pk} — {self.model.name}"


class BuildNode(models.Model):
    """One remote machine that can compile TensorRT engines on its own GPU.

    A TensorRT engine only deserializes on the GPU model and TensorRT version that
    built it, so an engine this box builds runs nowhere else. A build node is the
    answer: a slim service (``buildnode/`` at the repo root) deployed on the target
    machine, which takes an already-exported ONNX and hands back a finished infer
    bundle compiled for *its* hardware. See ``docs/build-nodes.md``.

    Unlike the trainer — a single address in an env var (``runner.base_url``) —
    there can be many of these, so they are rows. Everything below ``token`` is a
    cached snapshot of the node's ``/health``, refreshed by the admin's ping
    action; nothing here is authoritative about the node, it is just the last
    thing it said about itself.
    """

    ACTIVE = "active"
    RETIRED = "retired"
    STATUS_CHOICES = [(ACTIVE, "active"), (RETIRED, "retired")]

    OK = "ok"
    ERROR = "error"
    UNKNOWN = "unknown"
    HEALTH_CHOICES = [(OK, "ok"), (ERROR, "error"), (UNKNOWN, "unknown")]

    name = models.SlugField(
        max_length=64, unique=True, blank=True,
        help_text="Short identifier, also the directory bundles from this node are "
                  "filed under inside the bundle root. Leave blank to name it after "
                  "its address.",
    )
    base_url = models.CharField(
        max_length=512, verbose_name="address",
        help_text="The node machine's IP (e.g. 192.0.2.40) or full URL. A bare IP "
                  "means http://<ip>:8300.",
    )
    token = models.CharField(
        max_length=128, blank=True,
        help_text="Leave blank for a node installed from buildnode/make_blob.sh — it "
                  "carries this box's shared token (data/buildnode/node_token). "
                  "Otherwise it must equal the BUILDNODE_TOKEN the node was started "
                  "with; the node is authoritative, this is a copy.",
    )
    status = models.CharField(max_length=16, choices=STATUS_CHOICES, default=ACTIVE)
    in_gpu_pool = models.BooleanField(
        default=True, verbose_name="in GPU pool",
        help_text="Let the GPU pool schedule trainings and evals here. Turn off for a "
                  "machine whose GPU belongs to someone else's work, such as the image-"
                  "generation box: it can still build engines, serve synthetic runs and "
                  "take jobs pinned to it by hand.",
    )
    notes = models.TextField(blank=True)

    # --- last /health snapshot ------------------------------------------------
    # Denormalized out of last_health so they can be listed, sorted and filtered
    # in the changelist; last_health keeps the whole body, including any field a
    # newer node reports that this app does not know about yet.
    gpu_name = models.CharField(max_length=128, blank=True)
    compute_capability = models.CharField(max_length=16, blank=True)
    tensorrt_version = models.CharField(max_length=32, blank=True)
    driver_version = models.CharField(max_length=32, blank=True)
    last_health = models.JSONField(null=True, blank=True)
    last_status = models.CharField(max_length=16, choices=HEALTH_CHOICES, default=UNKNOWN)
    last_error = models.TextField(blank=True)
    last_seen_at = models.DateTimeField(
        null=True, blank=True, help_text="Last time the node answered a ping successfully.")
    last_checked_at = models.DateTimeField(
        null=True, blank=True, help_text="Last time a ping was attempted, successful or not.")

    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["name"]

    def __str__(self) -> str:
        return f"{self.name} ({self.gpu_name})" if self.gpu_name else self.name

    @property
    def api_url(self) -> str:
        return self.base_url.rstrip("/")

    DEFAULT_PORT = 8300

    @classmethod
    def normalize_address(cls, value: str) -> str:
        """``10.0.0.5`` -> ``http://10.0.0.5:8300``; a full URL is kept as typed."""
        value = (value or "").strip().rstrip("/")
        if not value:
            return value
        if "://" not in value:
            value = f"http://{value}"
        scheme, _, rest = value.partition("://")
        host, slash, path = rest.partition("/")
        if ":" not in host.split("]")[-1]:
            host = f"{host}:{cls.DEFAULT_PORT}"
        return f"{scheme}://{host}{slash}{path}".rstrip("/")

    @property
    def host(self) -> str:
        rest = self.api_url.partition("://")[2]
        return rest.split("/")[0].rsplit(":", 1)[0]

    @property
    def can_compute(self) -> bool:
        """Whether the node said it can train/evaluate (a full node), not just build."""
        return bool(((self.last_health or {}).get("compute") or {}).get("enabled"))

    def save(self, *args, **kwargs):
        from django.utils.text import slugify

        self.base_url = self.normalize_address(self.base_url)
        if not self.name:
            base = slugify(self.host.replace(".", "-")) or "node"
            name, n = base, 2
            while BuildNode.objects.filter(name=name).exclude(pk=self.pk).exists():
                name, n = f"{base}-{n}", n + 1
            self.name = name
        super().save(*args, **kwargs)


class GpuJob(models.Model):
    """One unit of GPU work in the pool: a training run, an eval or a pipeline eval.

    ``training.services.scheduler`` owns these. A job waits ``pending`` until the
    dispatcher finds it a free GPU (this box or a build node — a
    :class:`GpuAssignment`), runs as ``training.scheduler_jobs.run_gpu_job`` on the
    ``gpu`` RQ queue, and ends ``done`` / ``failed`` / ``cancelled``. Postgres is the
    source of truth: an RQ job or a trainer process can vanish (a worker restart, a
    machine reset) and the scheduler rebuilds what was lost from these rows —
    re-attaching to a run that is still going, or resuming it from its last
    checkpoint on whatever GPU is free.
    """

    TRAIN = "train"
    EVAL = "eval"
    PIPELINE_EVAL = "pipeline_eval"
    KIND_CHOICES = [(TRAIN, "training"), (EVAL, "eval"), (PIPELINE_EVAL, "pipeline eval")]

    PENDING = "pending"
    STARTING = "starting"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"
    STATUS_CHOICES = [
        (PENDING, "pending"),
        (STARTING, "starting"),
        (RUNNING, "running"),
        (DONE, "done"),
        (FAILED, "failed"),
        (CANCELLED, "cancelled"),
    ]
    ACTIVE_STATUSES = (PENDING, STARTING, RUNNING)
    LIVE_STATUSES = (STARTING, RUNNING)

    content_type = models.ForeignKey(
        "contenttypes.ContentType", on_delete=models.CASCADE, related_name="+")
    object_id = models.PositiveBigIntegerField()
    kind = models.CharField(max_length=16, choices=KIND_CHOICES)
    resume = models.BooleanField(
        default=False, help_text="Training only: continue from the run's last.pt.")
    status = models.CharField(max_length=16, choices=STATUS_CHOICES, default=PENDING)
    priority = models.IntegerField(
        default=0, help_text="Higher runs first; ties go to the job queued earliest.")

    # --- placement -----------------------------------------------------------
    gpus_min = models.PositiveSmallIntegerField(default=1)
    gpus_max = models.PositiveSmallIntegerField(default=1)
    min_vram_gb = models.PositiveSmallIntegerField(
        null=True, blank=True, help_text="Only GPUs with at least this much memory.")
    pinned_node = models.ForeignKey(
        BuildNode, null=True, blank=True, on_delete=models.SET_NULL, related_name="+",
        help_text="Run only on this build node.")
    pin_local = models.BooleanField(default=False, help_text="Run only on this box.")
    prefer_node = models.ForeignKey(
        BuildNode, null=True, blank=True, on_delete=models.SET_NULL, related_name="+",
        help_text="Use this node when it is free (its caches are warm), else any GPU.")

    # --- recovery ------------------------------------------------------------
    attempts = models.PositiveSmallIntegerField(
        default=0, help_text="Automatic retries after a failure (out of GPU memory).")
    max_attempts = models.PositiveSmallIntegerField(default=1)
    resets = models.PositiveSmallIntegerField(
        default=0, help_text="Times the job lost its machine and was resumed elsewhere.")
    max_resets = models.PositiveSmallIntegerField(default=5)
    not_before = models.DateTimeField(
        null=True, blank=True, help_text="Not dispatched before this (back-off).")
    #: Phase 3 (multi-GPU): the batch the job trains at, kept across regroups.
    target_effective_batch = models.PositiveIntegerField(null=True, blank=True)
    current_world = models.PositiveSmallIntegerField(default=0)

    # --- execution -----------------------------------------------------------
    rq_job_id = models.CharField(max_length=64, blank=True)
    #: Whichever worker currently drives the job owns this token; a stale owner
    #: (one that was presumed dead and replaced) cannot finish the job.
    lease = models.CharField(max_length=36, blank=True)
    heartbeat_at = models.DateTimeField(null=True, blank=True)
    last_error = models.TextField(blank=True)
    events = models.JSONField(default=list, blank=True)

    created_at = models.DateTimeField(auto_now_add=True)
    started_at = models.DateTimeField(null=True, blank=True)
    finished_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ["-created_at"]
        verbose_name = "GPU job"
        verbose_name_plural = "GPU jobs"
        indexes = [
            models.Index(fields=["status", "-priority", "created_at"]),
            models.Index(fields=["content_type", "object_id"]),
        ]

    def __str__(self) -> str:
        return f"GPU job #{self.pk} — {self.get_kind_display()} #{self.object_id}"

    @property
    def target(self):
        """The run/eval row this job drives, or None once it has been deleted."""
        model = self.content_type.model_class()
        if model is None:
            return None
        return model.objects.filter(pk=self.object_id).first()

    @property
    def is_active(self) -> bool:
        return self.status in self.ACTIVE_STATUSES

    def log(self, event: str, **data) -> None:
        """Append to :attr:`events` (not saved). Kept short: the last 200 entries."""
        from django.utils import timezone

        self.events = [*(self.events or []), {"t": timezone.now().isoformat(),
                                               "event": event, **data}][-200:]


class GpuAssignment(models.Model):
    """One GPU given to a :class:`GpuJob` — this box (``node`` null) or a build node.

    ``active`` assignments are the pool's occupancy: the partial unique constraint
    on ``slot_key`` makes handing one GPU to two jobs impossible at the database
    level, whatever races the dispatcher loses. ``boot_id`` is the machine's boot
    id when the job started there; a different one later means it reset.
    """

    LOCAL = "local"

    job = models.ForeignKey(GpuJob, on_delete=models.CASCADE, related_name="assignments")
    node = models.ForeignKey(
        BuildNode, null=True, blank=True, on_delete=models.SET_NULL, related_name="+")
    slot_key = models.CharField(max_length=32, help_text='"local" or "node:<pk>".')
    slot_name = models.CharField(max_length=128, blank=True)
    rank = models.PositiveSmallIntegerField(default=0)
    active = models.BooleanField(default=True)
    vram_mb = models.PositiveIntegerField(null=True, blank=True)
    boot_id = models.CharField(max_length=64, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    released_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ["-created_at"]
        constraints = [
            models.UniqueConstraint(
                fields=["slot_key"], condition=models.Q(active=True),
                name="gpu_one_active_job_per_slot",
            ),
        ]

    def __str__(self) -> str:
        return f"{self.slot_name or self.slot_key} → job #{self.job_id}"

    @staticmethod
    def key_for(node) -> str:
        return GpuAssignment.LOCAL if node is None else f"node:{node.pk}"


class EvaluatedModelSource(models.Model):
    """Which model an eval scores: a catalogued ``.pt``, an exported artifact, or
    a bundle.

    Shared by :class:`EvalRun` and :class:`~eval_pipelines.models.PipelineEvalRun`
    because an eval is an eval whichever of the three it ran — the same metrics,
    the same comparison page, the same tag analytics. It carries the same three
    columns (and the same vocabulary) every *serving* row already carries
    (:class:`videos.models.InferenceJob`, :class:`fleet.models.DatasetInferenceRun`,
    :class:`cameras.models.CameraInference`); see
    :mod:`training.services.inference_form`, which is the copy the forms read.

    Why an eval needs them at all: a ``.pt``'s mAP is not the deployed model's
    mAP. Export quantizes, an EfficientNMS plugin replaces the framework's NMS,
    and a bundle pins a geometry — each a place accuracy can move. Scoring the
    artifact that ships is the only way to know it didn't.
    """

    TRAINED = "trained"
    EXPORTED = "exported"
    BUNDLE = "bundle"
    MODEL_SOURCE_CHOICES = [
        (TRAINED, "trained model (.pt checkpoint)"),
        (EXPORTED, "exported artifact (ONNX / TensorRT)"),
        (BUNDLE, "infer bundle (self-contained pipeline directory)"),
    ]

    model_source = models.CharField(
        max_length=16, choices=MODEL_SOURCE_CHOICES, default=TRAINED,
        help_text="Where the evaluated model comes from: the trained-models "
                  "catalogue, an exported artifact under the export output "
                  "directory, or a self-contained infer bundle.",
    )
    artifact_path = models.CharField(
        max_length=1024, blank=True,
        help_text="Path of the exported .onnx/.engine relative to the export output "
                  "directory. Set when model_source is 'exported'.",
    )
    bundle_path = models.CharField(
        max_length=1024, blank=True,
        help_text="Path of the bundle directory relative to the bundle root. Set when "
                  "model_source is 'bundle'; the bundle's manifest supplies the model, "
                  "the detector and the whole pipeline geometry.",
    )
    class_map = models.JSONField(
        default=dict, blank=True,
        help_text="Optional {dataset class name: model class name} translation applied "
                  "to the ground truth before scoring. A name mapped to null/\"\" is "
                  "dropped from the eval entirely. Empty (the default) scores the "
                  "dataset's classes exactly as they are — which only produces a "
                  "number when the model shares their names.",
    )
    # Kept as text beside the FK so a finished eval still says what it scored
    # after the catalogue entry, artifact or bundle behind it is gone — and so a
    # changelist of artifact evals is readable without resolving paths.
    model_label_snapshot = models.CharField(max_length=512, blank=True)
    # Shared by the evals one request queued against several test datasets at
    # once -- one row per dataset, so each stays an ordinary eval, and this is
    # what lets Tag analytics put them side by side. Null for a lone eval. See
    # training.services.test_sets.
    test_group = models.UUIDField(null=True, blank=True, editable=False, db_index=True)
    # What the ground truth looked like when the eval read it -- see
    # training.services.label_fingerprint. Blank for evals older than the
    # field, whose staleness is unknown.
    labels_fingerprint = models.CharField(max_length=40, blank=True, editable=False)

    class Meta:
        abstract = True

    def model_label(self) -> str:
        """Human name of the model this eval scored, whichever source it came from."""
        if self.model_label_snapshot:
            return self.model_label_snapshot
        if self.model_source == self.EXPORTED:
            return self.artifact_path or "(no artifact)"
        if self.model_source == self.BUNDLE:
            return self.bundle_path or "(no bundle)"
        if self.trained_model_id:
            return self.trained_model.name
        return "(deleted model)"

    def model_arch(self) -> str:
        """Architecture label for the comparison page's header row.

        Only a catalogued model records one; an artifact's arch lives in its
        ``.meta.json`` and a bundle's in its manifest, neither of which is worth
        opening to fill a table cell — the format is the useful distinction
        there, and it is what the label already shows.
        """
        if self.trained_model_id:
            return self.trained_model.arch
        return dict(self.MODEL_SOURCE_CHOICES).get(self.model_source, self.model_source)

    def model_checkpoint(self) -> str:
        """Absolute path of the model artifact to evaluate.

        Same resolution, and the same out-of-root refusals, as
        :meth:`fleet.models.DatasetInferenceRun.model_checkpoint` — a bundle
        resolves to the model *inside* it, and its geometry comes separately from
        the manifest (see :meth:`sync_bundle`). Raises ``ValueError`` when the
        model is missing or unusable.
        """
        if self.model_source == self.EXPORTED:
            from training.services import exports

            return str(exports.resolve(self.artifact_path))

        if self.model_source == self.BUNDLE:
            from training.services import bundles

            return str(bundles.model_artifact(self.bundle_path))

        if not self.trained_model_id:
            raise ValueError("Eval has no trained model.")
        if not self.trained_model.checkpoint_path:
            raise ValueError(f"{self.trained_model.name}: no checkpoint path to evaluate.")
        return str(self.trained_model.resolved_checkpoint_path())

    def prediction_class_names(self) -> list:
        """The class space this eval's saved predictions are indexed in.

        Only needed for the two after-the-fact services that re-read those
        predictions — "promote to labels" and the match-table rebuild — which
        otherwise read a checkpoint for it. An artifact has no checkpoint to
        read, so its ``.meta.json`` class map is sent instead; ``[]`` means
        "read it from the checkpoint", which is what a trained-model eval does.
        """
        if self.model_source == self.EXPORTED:
            from training.services import exports

            return exports.read_class_names(self.artifact_path)
        if self.model_source == self.BUNDLE:
            from training.services import bundles

            return bundles.read_class_names(self.bundle_path)
        return []

    def sync_bundle(self):
        """Re-derive the pipeline fields from this eval's bundle, if it has one.

        Bundle-sourced rows own no geometry of their own — the manifest does;
        shares the contract (and the service) of
        :meth:`videos.models.InferenceJob.sync_bundle`. A base
        :class:`EvalRun` has no geometry fields to write, so this is a no-op
        there and only :class:`~eval_pipelines.models.PipelineEvalRun` really
        uses it.
        """
        if self.model_source != self.BUNDLE:
            return None
        from training.services import bundles

        return bundles.apply_defaults(self, self.bundle_path)


class EvalRun(EvaluatedModelSource):
    """One standalone evaluation of a model against a dataset.

    Mirrors :class:`TrainingRun`: the admin action writes an eval request YAML
    and enqueues a job that drives the trainer service's /eval endpoint, then
    ingests the resulting metrics back here.

    The model is usually a catalogued :class:`TrainedModel` (the Models tab's
    "Evaluate…"), but does not have to be — see :class:`EvaluatedModelSource`
    for the other two, which arrive from the Datasets tab's "Evaluate…".
    """

    CREATED = "created"
    QUEUED = "queued"
    RUNNING = "running"
    OK = "ok"
    ERROR = "error"
    STATUS_CHOICES = [
        (CREATED, "created"),
        (QUEUED, "queued"),
        (RUNNING, "running"),
        (OK, "ok"),
        (ERROR, "error"),
    ]

    # Reuse the label-source vocabulary from ExperimentDataset.
    SOURCE = ExperimentDataset.SOURCE
    ANNOTATOR = ExperimentDataset.ANNOTATOR
    EXPLICIT = ExperimentDataset.EXPLICIT
    NONE = ExperimentDataset.NONE

    # Null for an eval of an exported artifact or a bundle, which no catalogue
    # entry need stand behind (one copied in from another machine has none).
    trained_model = models.ForeignKey(
        TrainedModel, on_delete=models.CASCADE, related_name="eval_runs",
        null=True, blank=True,
    )
    # Extra models combined with `trained_model` into one merged evaluation —
    # see TrainedModelAdmin.evaluate. Empty for an ordinary single-model eval.
    combined_models = models.ManyToManyField(TrainedModel, blank=True, related_name="+")
    dataset = models.ForeignKey(Dataset, on_delete=models.PROTECT, related_name="+")
    label_source = models.CharField(
        max_length=16,
        choices=ExperimentDataset.LABEL_SOURCE_CHOICES,
        default=ExperimentDataset.SOURCE,
    )
    annotator = models.ForeignKey(
        Annotator, on_delete=models.PROTECT, null=True, blank=True, related_name="+"
    )
    explicit_labels_path = models.CharField(max_length=1024, blank=True)
    map_score_threshold = models.FloatField(
        default=0.001,
        help_text="Minimum prediction confidence kept for AP/mAP. Keep this low so mAP can "
                  "sweep the precision-recall curve.",
    )
    score_threshold = models.FloatField(
        default=0.25,
        help_text="Operating-point confidence threshold used for precision, recall, F1, "
                  "prediction counts, and the confusion matrix.",
    )

    status = models.CharField(max_length=16, choices=STATUS_CHOICES, default=CREATED)
    request_yaml_path = models.CharField(max_length=1024, blank=True)
    output_dir = models.CharField(max_length=1024, blank=True)
    metrics = models.JSONField(null=True, blank=True)
    # Where this runs. NULL = the local trainer. Set by the "Run on build node…"
    # action; the job ships inputs to the node, drives it with the trainer API,
    # and brings the outputs back here (training.services.compute).
    node = models.ForeignKey(
        "training.BuildNode", null=True, blank=True, on_delete=models.SET_NULL,
        related_name="+", help_text="Blank = the local trainer.",
    )
    last_error = models.TextField(blank=True)
    started_at = models.DateTimeField(null=True, blank=True)
    finished_at = models.DateTimeField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self) -> str:
        return f"Eval #{self.pk} — {self._models_label()} on {self.dataset.name}"

    def _models_label(self) -> str:
        names = [self.model_label(), *(m.name for m in self.combined_models.all())]
        return " + ".join(names)

    @property
    def is_combined(self) -> bool:
        return self.pk is not None and self.combined_models.exists()

    def all_models(self) -> list:
        """The catalogue entries behind this eval — empty for an artifact/bundle one."""
        first = [self.trained_model] if self.trained_model_id else []
        return [*first, *self.combined_models.all()]

    def metric(self, key: str):
        return self.metrics.get(key) if isinstance(self.metrics, dict) else None


class Engine(models.Model):
    """A TensorRT engine in the DeepStream/Triton model repository under the
    export root (``<exports_root>/triton/model_repository/<name>/``).

    Built by the ``ds-eval`` service the first time a video eval runs a trained
    checkpoint on DeepStream, then reused by every later eval of that same
    checkpoint file (the name carries the file's stamp). Each use moves
    ``last_used_at``; the daily sweep (``training.services.engines.sweep``)
    deletes engines unused for the retention period, files included, and the
    next eval that needs one builds it again. Deleting a row deletes its files.
    """

    name = models.CharField(max_length=128, unique=True,
                            help_text="The Triton model name (its directory in the repository).")
    trained_model = models.ForeignKey(
        TrainedModel, null=True, blank=True, on_delete=models.SET_NULL, related_name="engines",
        help_text="The checkpoint it was built from. Blank: that model was deleted.")
    arch = models.CharField(max_length=64, blank=True)
    precision = models.CharField(max_length=16, blank=True)
    tensorrt_version = models.CharField(max_length=32, blank=True)
    max_batch = models.PositiveIntegerField(default=1)
    input_size = models.PositiveIntegerField(null=True, blank=True)
    classes = models.JSONField(default=dict, blank=True)
    path = models.CharField(max_length=1024, help_text="The engine's model directory.")
    source_onnx = models.CharField(max_length=1024, blank=True,
                                   help_text="The trainer's ONNX export it was compiled from.")
    size_bytes = models.BigIntegerField(default=0)
    build_seconds = models.FloatField(null=True, blank=True)
    meta = models.JSONField(default=dict, blank=True, help_text="The build's ds_meta.json.")
    built_at = models.DateTimeField()
    last_used_at = models.DateTimeField()
    use_count = models.PositiveIntegerField(default=0)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-last_used_at"]

    def __str__(self) -> str:
        return self.name
