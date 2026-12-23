from dataclasses import dataclass, field
from math import fsum
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    images: Path
    labels: Optional[Path]
    classes: Dict[int, str]
    role: str
    weight: float = 1.0
    # Per-augmentation fraction of samples to augment each epoch, e.g.
    # {"hflip": 0.5, "scale_crop": 0.3}. Only honored for role="train".
    augmentation: Dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class ModelConfig:
    name: str
    num_classes: int | str
    params: Dict[str, Any] = field(default_factory=dict)
    init_checkpoint: Optional[Path] = None


@dataclass(frozen=True)
class OptimizerConfig:
    name: str = "adamw"
    lr: float = 0.0001
    weight_decay: float = 0.0001
    # LR multiplier for parameters whose name contains "backbone" (RT-DETR's
    # recipe trains the pretrained backbone at 0.1x). None = same lr everywhere.
    backbone_lr_mult: Optional[float] = None
    params: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SchedulerConfig:
    name: Optional[str] = None
    params: Dict[str, Any] = field(default_factory=dict)


GRAD_COMPRESSION_CHOICES = ("bf16", "fp16", "powersgd", "none")
LR_SCALE_CHOICES = ("sqrt", "linear", "none")


@dataclass(frozen=True)
class DDPConfig:
    """Multi-GPU training (a torchrun launch; ignored on one GPU except for
    ``target_effective_batch`` and ``lr_scale``, which also apply to plain
    gradient accumulation)."""

    # How gradients cross the network. bf16 halves the bytes and keeps fp32's
    # range (fp16 can overflow under AMP's loss scaling); PowerSGD sends a
    # low-rank approximation, a few MB instead of the full gradient.
    grad_compression: str = "bf16"
    powersgd_rank: int = 4
    # PowerSGD only compresses after this many synced steps (plain allreduce
    # before, while gradients are still large and noisy). Must be > 1.
    powersgd_start_iter: int = 100
    bucket_cap_mb: int = 25
    # LR multiplier from effective batch / training.batch_size: its square
    # root, the ratio itself, or nothing.
    lr_scale: str = "sqrt"
    # Images per optimizer step (batch_size x accumulate x GPUs). When set,
    # accumulate_steps is derived from it, so a resume on more or fewer GPUs
    # keeps the same training math. None = use training.accumulate_steps.
    target_effective_batch: Optional[int] = None
    # Escape hatch for a model whose training forward leaves some parameters
    # without a gradient (DDP then errors at the next step). Costs speed.
    find_unused_parameters: bool = False


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 100
    batch_size: int = 4
    num_workers: int = 4
    device: str = "auto"
    seed: Optional[int] = None
    amp: bool = False
    gradient_clip_norm: Optional[float] = None
    early_stopping_patience: Optional[int] = None
    # Val metric(s) that select best.pt (see BEST_METRIC_CHOICES). More than
    # one entry means their average is tracked, e.g. ("f1", "map50").
    best_metric: tuple = ("map50",)
    # Opt-in: recall at a fixed false-alarm rate on the val set (see
    # ml/selection_metrics.py), e.g. {"positive_prefixes": ["snimci_0812_07__"],
    # "fp_per_image": 0.05}. Enables best_metric recall_at_fppi /
    # site_recall_at_fppi. None = off, val metrics unchanged.
    selection: Optional[Dict[str, Any]] = None
    # Run validation every N epochs (the final epoch always validates).
    val_interval: int = 1
    # Exponential moving average of the weights (RT-DETR uses 0.9999). Val,
    # best.pt and exports use the EMA weights. None = off.
    ema_decay: Optional[float] = None
    # Linear LR warmup over this many optimizer steps, from 0.001x. 0 = off.
    warmup_steps: int = 0
    # Square sides one is drawn from per training batch (RT-DETR's
    # BatchRandomResize). Only adapters with set_train_scales honor it.
    multi_scale: Optional[tuple] = None
    # From this epoch on, the strong augmentations (photometric, zoom_out,
    # iou_crop) and multi_scale are switched off so the model settles on the
    # real image distribution (RT-DETRv2's stop_epoch policy). None = never.
    aug_stop_epoch: Optional[int] = None
    # Also checkpoint mid-epoch, at most this many minutes apart, so a machine
    # that resets (or a pause) costs at most this much training: the shuffle
    # order becomes a function of (seed, epoch) and a resume skips exactly the
    # samples already trained on. None = per-epoch checkpoints only.
    checkpoint_minutes: Optional[float] = None
    # One optimizer step per this many loader batches (gradient accumulation).
    # Overridden by ddp.target_effective_batch when that is set.
    accumulate_steps: int = 1
    ddp: DDPConfig = field(default_factory=DDPConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)


@dataclass(frozen=True)
class EvaluationConfig:
    batch_size: Optional[int] = None
    num_workers: Optional[int] = None
    score_threshold: float = 0.001
    map_score_threshold: Optional[float] = None
    # Legacy global NMS applied to ALL predictions before ANY metric — this
    # prunes the low-confidence tail mAP integrates over, so prefer
    # operating_nms_threshold below and leave this null.
    nms_threshold: Optional[float] = None
    # Class-aware NMS IoU applied ONLY to the operating-point metrics
    # (precision/recall/F1, per-class, confusion matrix). mAP stays NMS-free.
    # A model entry's own nms_threshold param overrides this per run.
    operating_nms_threshold: Optional[float] = None
    iou_thresholds: List[float] = field(
        default_factory=lambda: [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
    )


@dataclass(frozen=True)
class TilingSpec:
    # Blank knobs are None so chachak's own defaults apply downstream.
    tile_size_px: Optional[int] = None
    tile_width_pct: Optional[float] = None
    tile_height_pct: Optional[float] = None
    overlap: Optional[float] = None


@dataclass(frozen=True)
class PipelineSpec:
    """A chachak pipeline attached to the experiment (train/val/test).

    Present only when the experiment YAML has a top-level ``pipeline`` block.
    ``name`` is one of chachak's pipeline names (batch_detect, ...). The knobs
    mirror the chachak request; anything left None falls back to chachak's
    defaults when the pipeline is built.
    """

    name: str
    detector_checkpoint: Optional[Path] = None
    # Fraction to grow each detected person box before cropping (0.10 = +10% on
    # each of width and height, i.e. 5% per side), clipped to the frame. None
    # falls back to chachak's default (0.0 = crop the detector box exactly).
    detector_expand_ratio: Optional[float] = None
    # Floor (pixels) a detected person crop is grown/padded up to before it
    # reaches the model. None falls back to chachak's default (0.0 = no floor).
    detector_min_box_size: Optional[float] = None
    # Area floor (square pixels) on the *raw* detected person box: anything
    # smaller is dropped before cropping, so the model is neither trained on nor
    # served crops of people too small to carry signal. Measured before
    # `detector_expand_ratio` and `detector_min_box_size`, so neither can lift a
    # box back over the line. None falls back to chachak's default (0.0 = off).
    detector_min_person_box_area: Optional[float] = None
    tiling: TilingSpec = field(default_factory=TilingSpec)
    chain: List[str] = field(default_factory=list)
    merge_nms_iou: Optional[float] = None
    # Person-crop pipelines, train split only: a frame where the detector finds
    # no person is kept as one whole-frame sample (all its labels) instead of
    # being dropped. A frame with at least one person still yields only its
    # person crops — labels outside every crop are discarded, never doubled up
    # with a whole-frame copy. Off = today's behavior (personless frames dropped).
    full_frame_fallback: bool = False


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    train_datasets: List[DatasetConfig]
    models: List[ModelConfig]
    output_dir: Path
    val_dataset: Optional[DatasetConfig] = None
    test_dataset: Optional[DatasetConfig] = None
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    pipeline: Optional[PipelineSpec] = None
    raw: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ExperimentRun:
    index: int
    train_dataset: DatasetConfig
    model: ModelConfig
    model_index: int
    val_dataset: Optional[DatasetConfig] = None
    test_dataset: Optional[DatasetConfig] = None
    pipeline: Optional["PipelineSpec"] = None

    @property
    def name(self) -> str:
        parts = [
            f"{self.index:02d}",
            _slug(self.train_dataset.name),
            f"{self.model_index:02d}",
            self.model.name,
        ]
        variant = self.model.params.get("variant")
        if variant:
            parts.append(str(variant).replace("/", "-"))
        return "-".join(parts)


def load_config(config_path: str | Path) -> ExperimentConfig:
    config_path = Path(config_path).resolve()
    print(f"[config] Loading experiment config: {config_path}")
    with open(config_path) as file:
        raw = yaml.safe_load(file) or {}

    if not isinstance(raw, dict):
        raise ValueError("Experiment config must be a YAML mapping")

    base_dir = config_path.parent
    name = _require_str(raw, "name")
    output_dir = _resolve_path(raw.get("output_dir", f"runs/{name}"), base_dir)

    datasets_raw = _require_mapping(raw, "datasets")
    train_datasets = _parse_dataset_list(datasets_raw.get("train"), base_dir, "datasets.train", role="train")
    val_dataset = _parse_optional_dataset(datasets_raw.get("val"), base_dir, "datasets.val", role="val")
    test_dataset = _parse_optional_dataset(datasets_raw.get("test"), base_dir, "datasets.test", role="test")

    models = _parse_models(_require_list(raw, "models"), base_dir)
    training = _parse_training(raw.get("training", {}))
    evaluation = _parse_evaluation(raw.get("evaluation", {}))
    pipeline = _parse_pipeline(raw.get("pipeline"), base_dir)

    config = ExperimentConfig(
        name=name,
        train_datasets=train_datasets,
        val_dataset=val_dataset,
        test_dataset=test_dataset,
        models=models,
        output_dir=output_dir,
        training=training,
        evaluation=evaluation,
        pipeline=pipeline,
        raw=raw,
    )
    print(
        "[config] Loaded "
        f"name={config.name} train_datasets={len(config.train_datasets)} "
        f"models={len(config.models)} val={config.val_dataset is not None} "
        f"test={config.test_dataset is not None} "
        f"pipeline={config.pipeline.name if config.pipeline else None} "
        f"output_dir={config.output_dir}"
    )
    return config


def build_experiment_runs(config: ExperimentConfig) -> List[ExperimentRun]:
    runs = []
    for train_dataset_config in config.train_datasets:
        for model_index, model_config in enumerate(config.models):
            runs.append(
                ExperimentRun(
                    index=len(runs),
                    train_dataset=train_dataset_config,
                    model=_resolve_model_for_dataset(model_config, train_dataset_config),
                    model_index=model_index,
                    val_dataset=config.val_dataset,
                    test_dataset=config.test_dataset,
                    pipeline=config.pipeline,
                )
            )
    print(f"[config] Expanded experiment matrix to {len(runs)} run(s)")
    for run in runs:
        print(
            f"[config] Run {run.index}: train={run.train_dataset.name} "
            f"model={run.model.name} num_classes={run.model.num_classes}"
        )
    return runs


def _resolve_model_for_dataset(model_config: ModelConfig, dataset_config: DatasetConfig) -> ModelConfig:
    if model_config.num_classes != "auto":
        return model_config
    return ModelConfig(
        name=model_config.name,
        num_classes=len(dataset_config.classes),
        params=dict(model_config.params),
        init_checkpoint=model_config.init_checkpoint,
    )


def _parse_dataset_list(value: Any, base_dir: Path, field_name: str, role: str) -> List[DatasetConfig]:
    if value is None:
        raise ValueError(f"Missing required field: {field_name}")

    entries = value if isinstance(value, list) else [value]
    if not entries:
        raise ValueError(f"{field_name} must contain at least one dataset")

    return [
        _parse_dataset(entry, base_dir, f"{field_name}[{index}]", role=role)
        for index, entry in enumerate(entries)
    ]


def _parse_optional_dataset(value: Any, base_dir: Path, field_name: str, role: str) -> Optional[DatasetConfig]:
    if value is None:
        return None
    return _parse_dataset(value, base_dir, field_name, role=role)


def _parse_dataset(value: Any, base_dir: Path, field_name: str, role: str) -> DatasetConfig:
    if not isinstance(value, dict):
        raise ValueError(f"{field_name} must be a mapping")

    images_path = _resolve_path(_require_value(value, "images", field_name), base_dir)
    labels_path = _resolve_path(_require_value(value, "labels", field_name), base_dir)
    classes = _parse_classes(_require_value(value, "classes", field_name), field_name)
    if not classes:
        raise ValueError(f"{field_name}.classes must contain at least one class")

    weight = float(value.get("weight", 1.0))
    if weight <= 0:
        raise ValueError(f"{field_name}.weight must be greater than 0")

    augmentation = _parse_augmentation(value.get("augmentation"), field_name, role)

    name = str(value.get("name") or images_path.stem)
    print(
        f"[config] Dataset {field_name}: name={name} role={role} "
        f"images={images_path} labels={labels_path} classes={len(classes)} "
        f"augmentation={augmentation or '{}'}"
    )
    return DatasetConfig(
        name=name,
        images=images_path,
        labels=labels_path,
        classes=classes,
        role=role,
        weight=weight,
        augmentation=augmentation,
    )


AUGMENTATION_KEYS = (
    "hflip", "scale_crop", "photometric", "zoom_out", "iou_crop",
    # CCTV degradations (opt-in, see data.TrainAugmentations): motion/defocus
    # blur, low-resolution + JPEG compression, night/IR grayscale + noise.
    "blur", "compression", "night",
    # NVR codecs, wide-angle barrel distortion and a high tilted-down mount.
    "hevc", "h264", "fisheye", "perspective",
)

# The "strong" subset switched off from training.aug_stop_epoch on.
STRONG_AUGMENTATION_KEYS = (
    "photometric", "zoom_out", "iou_crop", "blur", "compression", "night",
    "hevc", "h264", "fisheye", "perspective",
)

# Keys of the per-epoch val mAP summary that training.best_metric may name.
# All are higher-is-better; precision/recall/f1 are computed at the operating
# score threshold, not at each class's best confidence.
BEST_METRIC_CHOICES = ("map50", "map50_95", "precision", "recall", "f1")
# Only available when training.selection is set.
SELECTION_METRIC_CHOICES = ("recall_at_fppi", "site_recall_at_fppi")


def _parse_augmentation(value: Any, field_name: str, role: str) -> Dict[str, float]:
    """Validate a dataset's optional ``augmentation`` mapping.

    Each entry is ``<name>: <fraction>`` — the fraction of samples the
    augmentation is applied to each epoch. Only train datasets are augmented,
    so declaring it elsewhere is rejected rather than silently ignored.
    """
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"{field_name}.augmentation must be a mapping")
    if role != "train":
        raise ValueError(
            f"{field_name}.augmentation is only supported for train datasets (role={role})"
        )

    augmentation: Dict[str, float] = {}
    for key, fraction in value.items():
        if key not in AUGMENTATION_KEYS:
            raise ValueError(
                f"{field_name}.augmentation.{key} is not a known augmentation "
                f"(supported: {', '.join(AUGMENTATION_KEYS)})"
            )
        try:
            fraction = float(fraction)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{field_name}.augmentation.{key} must be a number") from exc
        if not 0.0 <= fraction <= 1.0:
            raise ValueError(f"{field_name}.augmentation.{key} must be between 0 and 1")
        if fraction > 0:
            augmentation[key] = fraction
    if "h264" in augmentation:
        codec_probability = fsum(augmentation.get(codec, 0.0) for codec in ("h264", "hevc", "compression"))
        if codec_probability > 1.0:
            raise ValueError(f"{field_name}.augmentation h264, hevc and compression must sum to at most 1")
    return augmentation


def _parse_classes(value: Any, field_name: str) -> Dict[int, str]:
    if isinstance(value, list):
        return {index: str(class_name) for index, class_name in enumerate(value)}
    if isinstance(value, dict):
        return {int(class_id): str(class_name) for class_id, class_name in value.items()}
    raise ValueError(f"{field_name}.classes must be a list or mapping")


def _parse_num_classes(value: Any, field_name: str) -> int | str:
    if isinstance(value, str) and value.lower() == "auto":
        return "auto"

    try:
        num_classes = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name}.num_classes must be a positive integer or 'auto'") from exc

    if num_classes <= 0:
        raise ValueError(f"{field_name}.num_classes must be greater than 0")
    return num_classes


def _parse_models(value: List[Any], base_dir: Path) -> List[ModelConfig]:
    if not value:
        raise ValueError("models must contain at least one model")

    models = []
    for index, entry in enumerate(value):
        field_name = f"models[{index}]"
        if isinstance(entry, str):
            raise ValueError(f"{field_name} must include at least name and num_classes")
        if not isinstance(entry, dict):
            raise ValueError(f"{field_name} must be a mapping")

        params = dict(entry)
        name = str(params.pop("name", ""))
        if not name:
            raise ValueError(f"Missing required field: {field_name}.name")

        if "num_classes" not in params:
            raise ValueError(f"Missing required field: {field_name}.num_classes")
        num_classes = _parse_num_classes(params.pop("num_classes"), field_name)

        model_params = params.pop("params", {})
        if model_params is None:
            model_params = {}
        if not isinstance(model_params, dict):
            raise ValueError(f"{field_name}.params must be a mapping")
        model_params = {**params, **model_params}

        init_checkpoint = model_params.pop("init_checkpoint", None)
        if init_checkpoint is not None:
            init_checkpoint = _resolve_path(init_checkpoint, base_dir)

        models.append(
            ModelConfig(
                name=name,
                num_classes=num_classes,
                params=model_params,
                init_checkpoint=init_checkpoint,
            )
        )

    return models


def _parse_training(value: Any) -> TrainingConfig:
    if value is None:
        value = {}
    if not isinstance(value, dict):
        raise ValueError("training must be a mapping")

    optimizer = _parse_optimizer(value.get("optimizer", {}))
    scheduler = _parse_scheduler(value.get("scheduler", {}))

    epochs = int(value.get("epochs", 100))
    batch_size = int(value.get("batch_size", 4))
    num_workers = int(value.get("num_workers", 4))
    if epochs <= 0:
        raise ValueError("training.epochs must be greater than 0")
    if batch_size <= 0:
        raise ValueError("training.batch_size must be greater than 0")
    if num_workers < 0:
        raise ValueError("training.num_workers cannot be negative")

    gradient_clip_norm = value.get("gradient_clip_norm")
    if gradient_clip_norm is not None:
        gradient_clip_norm = float(gradient_clip_norm)
        if gradient_clip_norm <= 0:
            raise ValueError("training.gradient_clip_norm must be greater than 0")

    early_stopping_patience = value.get("early_stopping_patience")
    if early_stopping_patience is not None:
        early_stopping_patience = int(early_stopping_patience)
        if early_stopping_patience <= 0:
            raise ValueError("training.early_stopping_patience must be greater than 0")

    seed = value.get("seed")
    if seed is not None:
        seed = int(seed)

    best_metric = _parse_best_metric(value.get("best_metric"))

    val_interval = int(value.get("val_interval", 1))
    if val_interval <= 0:
        raise ValueError("training.val_interval must be greater than 0")

    ema_decay = value.get("ema_decay")
    if ema_decay is not None:
        ema_decay = float(ema_decay)
        if not 0.0 < ema_decay < 1.0:
            raise ValueError("training.ema_decay must be between 0 and 1 (exclusive)")

    warmup_steps = int(value.get("warmup_steps") or 0)
    if warmup_steps < 0:
        raise ValueError("training.warmup_steps cannot be negative")

    multi_scale = value.get("multi_scale")
    if multi_scale is not None:
        if not isinstance(multi_scale, (list, tuple)) or not multi_scale:
            raise ValueError("training.multi_scale must be a non-empty list of sizes")
        multi_scale = tuple(int(side) for side in multi_scale)
        if any(side <= 0 for side in multi_scale):
            raise ValueError("training.multi_scale sizes must be positive")

    aug_stop_epoch = value.get("aug_stop_epoch")
    if aug_stop_epoch is not None:
        aug_stop_epoch = int(aug_stop_epoch)
        if aug_stop_epoch <= 0:
            raise ValueError("training.aug_stop_epoch must be greater than 0")

    checkpoint_minutes = value.get("checkpoint_minutes")
    if checkpoint_minutes is not None:
        checkpoint_minutes = float(checkpoint_minutes)
        if checkpoint_minutes <= 0:
            raise ValueError("training.checkpoint_minutes must be greater than 0")

    accumulate_steps = int(value.get("accumulate_steps", 1))
    if accumulate_steps <= 0:
        raise ValueError("training.accumulate_steps must be greater than 0")

    selection = _parse_selection(value.get("selection"))
    if selection is None and any(m in SELECTION_METRIC_CHOICES for m in best_metric):
        raise ValueError(
            "training.best_metric recall_at_fppi / site_recall_at_fppi need training.selection")

    return TrainingConfig(
        epochs=epochs,
        batch_size=batch_size,
        num_workers=num_workers,
        device=str(value.get("device", "auto")),
        seed=seed,
        amp=bool(value.get("amp", False)),
        gradient_clip_norm=gradient_clip_norm,
        early_stopping_patience=early_stopping_patience,
        best_metric=best_metric,
        selection=selection,
        val_interval=val_interval,
        ema_decay=ema_decay,
        warmup_steps=warmup_steps,
        multi_scale=multi_scale,
        aug_stop_epoch=aug_stop_epoch,
        checkpoint_minutes=checkpoint_minutes,
        accumulate_steps=accumulate_steps,
        ddp=_parse_ddp(value.get("ddp")),
        optimizer=optimizer,
        scheduler=scheduler,
    )


def _parse_ddp(value: Any) -> DDPConfig:
    if value is None:
        return DDPConfig()
    if not isinstance(value, dict):
        raise ValueError("training.ddp must be a mapping")
    defaults = DDPConfig()

    def choice(key: str, choices: tuple) -> str:
        picked = str(value.get(key, getattr(defaults, key))).lower()
        if picked not in choices:
            raise ValueError(f"training.ddp.{key} must be one of {', '.join(choices)}")
        return picked

    def positive_int(key: str, minimum: int = 1) -> int:
        number = int(value.get(key, getattr(defaults, key)))
        if number < minimum:
            raise ValueError(f"training.ddp.{key} must be at least {minimum}")
        return number

    target = value.get("target_effective_batch")
    if target is not None:
        target = int(target)
        if target <= 0:
            raise ValueError("training.ddp.target_effective_batch must be greater than 0")
    return DDPConfig(
        grad_compression=choice("grad_compression", GRAD_COMPRESSION_CHOICES),
        powersgd_rank=positive_int("powersgd_rank"),
        powersgd_start_iter=positive_int("powersgd_start_iter", minimum=2),
        bucket_cap_mb=positive_int("bucket_cap_mb"),
        lr_scale=choice("lr_scale", LR_SCALE_CHOICES),
        target_effective_batch=target,
        find_unused_parameters=bool(value.get("find_unused_parameters", False)),
    )


def _parse_selection(value: Any) -> Optional[Dict[str, Any]]:
    """training.selection: settings of the recall-at-fixed-false-alarm metrics."""
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("training.selection must be a mapping")
    fp_per_image = float(value.get("fp_per_image", 0.05))
    if fp_per_image < 0:
        raise ValueError("training.selection.fp_per_image must be >= 0")
    iou_threshold = float(value.get("iou_threshold", 0.5))
    if not 0 < iou_threshold <= 1:
        raise ValueError("training.selection.iou_threshold must be in (0, 1]")
    prefixes = value.get("positive_prefixes") or []
    if isinstance(prefixes, str):
        prefixes = [prefixes]
    return {
        "fp_per_image": fp_per_image,
        "iou_threshold": iou_threshold,
        "positive_prefixes": [str(p) for p in prefixes],
    }


def _parse_best_metric(value: Any) -> tuple:
    """training.best_metric: one metric name or a list whose average is tracked."""
    if value is None:
        return ("map50",)

    entries = value if isinstance(value, list) else [value]
    if not entries:
        raise ValueError("training.best_metric must name at least one metric")

    metrics: List[str] = []
    for entry in entries:
        metric = str(entry).lower()
        if metric not in BEST_METRIC_CHOICES + SELECTION_METRIC_CHOICES:
            raise ValueError(
                f"training.best_metric {entry!r} is not a known val metric "
                f"(supported: {', '.join(BEST_METRIC_CHOICES)})"
            )
        if metric not in metrics:
            metrics.append(metric)
    return tuple(metrics)


def _parse_optimizer(value: Any) -> OptimizerConfig:
    if value is None:
        value = {}
    if isinstance(value, str):
        return OptimizerConfig(name=value)
    if not isinstance(value, dict):
        raise ValueError("training.optimizer must be a string or mapping")

    params = dict(value)
    name = str(params.pop("name", "adamw"))
    lr = float(params.pop("lr", 0.0001))
    weight_decay = float(params.pop("weight_decay", 0.0001))
    if lr <= 0:
        raise ValueError("training.optimizer.lr must be greater than 0")
    if weight_decay < 0:
        raise ValueError("training.optimizer.weight_decay cannot be negative")
    backbone_lr_mult = params.pop("backbone_lr_mult", None)
    if backbone_lr_mult is not None:
        backbone_lr_mult = float(backbone_lr_mult)
        if backbone_lr_mult <= 0:
            raise ValueError("training.optimizer.backbone_lr_mult must be greater than 0")

    extra_params = params.pop("params", {})
    if extra_params is None:
        extra_params = {}
    if not isinstance(extra_params, dict):
        raise ValueError("training.optimizer.params must be a mapping")

    return OptimizerConfig(
        name=name,
        lr=lr,
        weight_decay=weight_decay,
        backbone_lr_mult=backbone_lr_mult,
        params={**params, **extra_params},
    )


def _parse_scheduler(value: Any) -> SchedulerConfig:
    if value is None or value is False:
        return SchedulerConfig()
    if isinstance(value, str):
        return SchedulerConfig(name=value)
    if not isinstance(value, dict):
        raise ValueError("training.scheduler must be a string, mapping, false, or null")

    params = dict(value)
    name = params.pop("name", None)
    extra_params = params.pop("params", {})
    if extra_params is None:
        extra_params = {}
    if not isinstance(extra_params, dict):
        raise ValueError("training.scheduler.params must be a mapping")

    return SchedulerConfig(
        name=None if name is None else str(name),
        params={**params, **extra_params},
    )


def _parse_evaluation(value: Any) -> EvaluationConfig:
    if value is None:
        value = {}
    if not isinstance(value, dict):
        raise ValueError("evaluation must be a mapping")

    batch_size = value.get("batch_size")
    if batch_size is not None:
        batch_size = int(batch_size)
        if batch_size <= 0:
            raise ValueError("evaluation.batch_size must be greater than 0")

    num_workers = value.get("num_workers")
    if num_workers is not None:
        num_workers = int(num_workers)
        if num_workers < 0:
            raise ValueError("evaluation.num_workers cannot be negative")

    score_threshold = float(value.get("score_threshold", 0.001))
    if score_threshold < 0 or score_threshold > 1:
        raise ValueError("evaluation.score_threshold must be between 0 and 1")

    raw_map_score_threshold = value.get("map_score_threshold")
    map_score_threshold = None if raw_map_score_threshold is None else float(raw_map_score_threshold)
    if map_score_threshold is not None and (map_score_threshold < 0 or map_score_threshold > 1):
        raise ValueError("evaluation.map_score_threshold must be between 0 and 1")

    raw_nms_threshold = value.get("nms_threshold")
    nms_threshold = None if raw_nms_threshold is None else float(raw_nms_threshold)
    if nms_threshold is not None and (nms_threshold <= 0 or nms_threshold > 1):
        raise ValueError("evaluation.nms_threshold must be in (0, 1] or null")

    raw_operating_nms = value.get("operating_nms_threshold")
    operating_nms_threshold = None if raw_operating_nms is None else float(raw_operating_nms)
    if operating_nms_threshold is not None and (
        operating_nms_threshold <= 0 or operating_nms_threshold > 1
    ):
        raise ValueError("evaluation.operating_nms_threshold must be in (0, 1] or null")

    iou_thresholds = value.get(
        "iou_thresholds",
        [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95],
    )
    if not isinstance(iou_thresholds, list) or not iou_thresholds:
        raise ValueError("evaluation.iou_thresholds must be a non-empty list")
    iou_thresholds = [float(threshold) for threshold in iou_thresholds]
    for threshold in iou_thresholds:
        if threshold <= 0 or threshold > 1:
            raise ValueError("evaluation.iou_thresholds values must be in (0, 1]")

    return EvaluationConfig(
        batch_size=batch_size,
        num_workers=num_workers,
        score_threshold=score_threshold,
        map_score_threshold=map_score_threshold,
        nms_threshold=nms_threshold,
        operating_nms_threshold=operating_nms_threshold,
        iou_thresholds=iou_thresholds,
    )


# Mirror of chachak.config.PIPELINE_NAMES; kept local so parsing the config does
# not import chachak (which imports friendy back).
PIPELINE_NAMES = ("batch_detect", "people_detect_first", "batch_people", "chain")


def _parse_pipeline(value: Any, base_dir: Path) -> Optional[PipelineSpec]:
    """Parse the optional top-level ``pipeline`` block.

    Returns ``None`` when absent (plain full-frame training/eval). Only the knobs
    present in the YAML are set; the rest stay ``None`` so chachak's defaults
    apply when the pipeline is built.
    """
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("pipeline must be a mapping")

    name = _require_str(value, "name")
    if name not in PIPELINE_NAMES:
        raise ValueError(f"pipeline.name must be one of {PIPELINE_NAMES}")

    detector_raw = value.get("detector") or {}
    if not isinstance(detector_raw, dict):
        raise ValueError("pipeline.detector must be a mapping")
    detector_checkpoint = detector_raw.get("checkpoint")
    if detector_checkpoint is not None:
        detector_checkpoint = _resolve_path(detector_checkpoint, base_dir)
    detector_expand_ratio = detector_raw.get("expand_ratio")
    if detector_expand_ratio is not None:
        detector_expand_ratio = float(detector_expand_ratio)
        if detector_expand_ratio < 0:
            raise ValueError("pipeline.detector.expand_ratio must be >= 0")
    detector_min_box_size = detector_raw.get("min_box_size")
    if detector_min_box_size is not None:
        detector_min_box_size = float(detector_min_box_size)
        if detector_min_box_size < 0:
            raise ValueError("pipeline.detector.min_box_size must be >= 0")
    detector_min_person_box_area = detector_raw.get("min_person_box_area")
    if detector_min_person_box_area is not None:
        detector_min_person_box_area = float(detector_min_person_box_area)
        if detector_min_person_box_area < 0:
            raise ValueError("pipeline.detector.min_person_box_area must be >= 0")

    tiling_raw = value.get("tiling") or {}
    if not isinstance(tiling_raw, dict):
        raise ValueError("pipeline.tiling must be a mapping")

    def _opt_float(raw: Any, field_name: str) -> Optional[float]:
        if raw is None:
            return None
        return float(raw)

    tile_size_px = tiling_raw.get("tile_size_px")
    if tile_size_px is not None:
        tile_size_px = int(tile_size_px)
        if tile_size_px <= 0:
            raise ValueError("pipeline.tiling.tile_size_px must be greater than 0")

    tiling = TilingSpec(
        tile_size_px=tile_size_px,
        tile_width_pct=_opt_float(tiling_raw.get("tile_width_pct"), "tile_width_pct"),
        tile_height_pct=_opt_float(tiling_raw.get("tile_height_pct"), "tile_height_pct"),
        overlap=_opt_float(tiling_raw.get("overlap"), "overlap"),
    )

    chain = value.get("chain") or []
    if not isinstance(chain, list):
        raise ValueError("pipeline.chain must be a list")
    chain = [str(entry) for entry in chain]

    merge_nms_iou = value.get("merge_nms_iou")
    if merge_nms_iou is not None:
        merge_nms_iou = float(merge_nms_iou)

    return PipelineSpec(
        name=name,
        detector_checkpoint=detector_checkpoint,
        detector_expand_ratio=detector_expand_ratio,
        detector_min_box_size=detector_min_box_size,
        detector_min_person_box_area=detector_min_person_box_area,
        tiling=tiling,
        chain=chain,
        merge_nms_iou=merge_nms_iou,
        full_frame_fallback=bool(value.get("full_frame_fallback", False)),
    )


def _resolve_path(value: Any, base_dir: Path) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = base_dir / path
    return path.resolve()


def _require_mapping(raw: Dict[str, Any], key: str) -> Dict[str, Any]:
    value = _require_value(raw, key, key)
    if not isinstance(value, dict):
        raise ValueError(f"{key} must be a mapping")
    return value


def _require_list(raw: Dict[str, Any], key: str) -> List[Any]:
    value = _require_value(raw, key, key)
    if not isinstance(value, list):
        raise ValueError(f"{key} must be a list")
    return value


def _require_str(raw: Dict[str, Any], key: str) -> str:
    value = _require_value(raw, key, key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{key} must be a non-empty string")
    return value


def _require_value(raw: Dict[str, Any], key: str, field_name: str) -> Any:
    if key not in raw or raw[key] is None:
        raise ValueError(f"Missing required field: {field_name}.{key}")
    return raw[key]


def _slug(value: str) -> str:
    return str(value).strip().replace("/", "-").replace(" ", "-")
