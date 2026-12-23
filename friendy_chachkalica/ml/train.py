import argparse
import dataclasses
import hashlib
import json
import math
import os
import random
import shutil
import signal
import tempfile
import threading
import time
import traceback
from collections.abc import Mapping
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch
import yaml
from torch.utils.data import DataLoader

try:
    from ..config import DatasetConfig, ExperimentConfig, ExperimentRun, ModelConfig, build_experiment_runs, load_config
    from ..data import (
        ResumableSampler, build_eval_dataloader, build_train_dataloader, set_strong_augmentations,
    )
    from ..device import resolve_device
    from ..metrics import (
        HARD_IMAGE_METRIC,
        HARD_IMAGE_METRIC_DESCRIPTION,
        evaluate_detection,
        hard_images_top_k,
        match_table,
        select_hard_images,
    )
    from ..input_geometry import ScaleCache, full_frame_view
    from ..postprocess import apply_class_aware_nms
    from ..registry import build_model
    from . import distributed
    from . import eval_reuse
    from . import selection_metrics
except ImportError:
    import sys

    sys.path.append(str(Path(__file__).resolve().parent.parent))
    from config import DatasetConfig, ExperimentConfig, ExperimentRun, ModelConfig, build_experiment_runs, load_config
    from data import (
        ResumableSampler, build_eval_dataloader, build_train_dataloader, set_strong_augmentations,
    )
    from device import resolve_device
    from metrics import (
        HARD_IMAGE_METRIC,
        HARD_IMAGE_METRIC_DESCRIPTION,
        evaluate_detection,
        hard_images_top_k,
        match_table,
        select_hard_images,
    )
    from input_geometry import ScaleCache, full_frame_view
    from postprocess import apply_class_aware_nms
    from registry import build_model
    from ml import distributed
    from ml import eval_reuse
    from ml import selection_metrics

try:
    from ..preprocess.crop_cache import build_crop_cache
    from ..preprocess.cropping import crop_batch
    from ..preprocess.tiling import tile_batch
except ImportError:
    from preprocess.crop_cache import build_crop_cache
    from preprocess.cropping import crop_batch
    from preprocess.tiling import tile_batch

# Pipelines the model can be *trained through* — each has a training-time
# analogue that turns a full frame into the same sub-frames the model is
# validated/served on:
#   * batch_detect            -> tile the frame                 (tiling.tile_batch)
#   * people_detect_first     -> crop around detected people    (cropping.crop_batch)
#   * batch_people            -> tile, detect people, then crop (cropping.crop_batch)
# The crop pipelines run the person detector at train time too, so training sees
# the exact person crops inference produces. Keep this in sync with
# chachkalica.training.pipelines.TRAINABLE_PIPELINES.
_TRAINABLE_PIPELINES = {"batch_detect", "people_detect_first", "batch_people"}


class ExperimentTrainingError(RuntimeError):
    """Raised after all requested runs finish when one or more failed."""

    def __init__(
        self,
        failures: List[Dict[str, Any]],
        results: List[Dict[str, Any]],
        results_path: Path,
    ) -> None:
        self.failures = failures
        self.results = results
        self.results_path = results_path
        names = ", ".join(str(item.get("run_name", item.get("run_index"))) for item in failures)
        super().__init__(
            f"{len(failures)} training run(s) failed ({names}); details: {results_path}"
        )


def _ensure_chachak_importable() -> None:
    """Put the repo root on sys.path so ``import chachak`` resolves in-process.

    chachak lives at ``<repo_root>/chachak`` and shares this torch/CUDA env.
    Mirrors ``service._ensure_chachak_importable``.
    """
    import sys

    root = str(Path(__file__).resolve().parent.parent.parent)
    if root not in sys.path:
        sys.path.insert(0, root)


def _pipeline_needs_detector(spec: Any) -> bool:
    if spec.name in {"people_detect_first", "batch_people"}:
        return True
    if spec.name == "chain":
        return any(c in {"people_detect_first", "batch_people"} for c in spec.chain)
    return False


def _chunk_ranges(n: int, micro_bs: int, avoid_singleton: bool) -> List[Tuple[int, int]]:
    """Split ``n`` samples into ``(start, end)`` micro-batches of size ``micro_bs``.

    Person-crop pipelines run the frozen person detector per frame, so the
    number of crops in an expanded batch is unpredictable and can leave a
    trailing chunk of exactly 1 sample -- BatchNorm (e.g. YOLOX's backbone)
    cannot train on a single sample and raises. When ``avoid_singleton`` is set,
    that trailing singleton is merged into the previous chunk instead, or the
    step is skipped entirely if the whole batch is just 1 sample. Tiling
    pipelines produce a deterministic tile count and don't need this.
    """
    if n == 0 or (avoid_singleton and n == 1):
        return []
    bounds = [(start, min(start + micro_bs, n)) for start in range(0, n, micro_bs)]
    if avoid_singleton and len(bounds) > 1 and bounds[-1][1] - bounds[-1][0] == 1:
        (prev_start, _), (_, end) = bounds[-2], bounds[-1]
        bounds[-2:] = [(prev_start, end)]
    return bounds


def _transform_train_batch(
    images: List[torch.Tensor],
    targets: List[Dict[str, Any]],
    config: ExperimentConfig,
    pipeline: Any,
):
    """Apply a trainable pipeline's train-time transform to one loader batch.

    Tiling pipelines tile each frame; person-crop pipelines crop around detected
    people (running the frozen detector held by ``pipeline``). Both expand one
    frame into several sub-frame samples with re-mapped targets. Assumes
    ``config.pipeline.name`` is in :data:`_TRAINABLE_PIPELINES`.
    """
    if _pipeline_needs_detector(config.pipeline):
        if pipeline is None:
            raise ValueError(
                f"pipeline '{config.pipeline.name}' crops around detected people "
                "at train time but no detector pipeline was built"
            )
        return crop_batch(images, targets, pipeline)
    return tile_batch(images, targets, config.pipeline.tiling)


def build_run_pipeline(
    adapter: Any,
    config: ExperimentConfig,
    device: torch.device,
    box_cache: Optional[Dict[Any, Any]] = None,
):
    """Build a chachak pipeline wrapping the *live* in-memory ``adapter``, or None.

    Returns ``None`` when the experiment has no pipeline configured. Used for
    val/test inference (``process_batch``) so metrics reflect the same pipeline
    the model will be served through — no checkpoint reload, the pipeline holds
    the live adapter by reference so it always predicts with current weights.
    Detector pipelines load their person detector from disk once here.

    ``box_cache``, when given, is shared across every pipeline this call
    produces (and, by the caller, across every model stage in the run): a
    per-image-id cache of detected person boxes so the frozen detector isn't
    re-run for an image it's already seen (see ``chachak.pipeline.Pipeline``).
    Also used with ``adapter=None`` purely to run the detector for
    :func:`crop_cache.build_crop_cache`'s one-time precompute pass — the
    person-box side of a pipeline never touches ``model_adapter``.
    """
    spec = config.pipeline
    if spec is None:
        return None

    _ensure_chachak_importable()
    from chachak.config import pipeline_config_from_dict
    from chachak.detector import load_detector
    from chachak.registry import build_pipeline

    # chachak's PipelineConfig requires model_checkpoint/images/labels/classes/
    # output_dir, but process_batch touches none of them (no dataloader; classes
    # come from the live adapter). Placeholders mirror the predict endpoint.
    raw: Dict[str, Any] = {
        "pipeline": spec.name,
        "model_checkpoint": ".",
        "images": ".",
        "labels": ".",
        "output_dir": ".",
        "classes": ["_"],
        "device": str(device),
        "infer_batch_size": config.evaluation.batch_size or config.training.batch_size,
        # Keep the low-confidence tail so mAP can sweep the PR curve, matching
        # _predict_with_config's score_threshold handling.
        "score_threshold": config.evaluation.score_threshold,
    }
    if config.evaluation.map_score_threshold is not None:
        raw["map_score_threshold"] = config.evaluation.map_score_threshold
    if spec.detector_checkpoint is not None:
        detector_raw: Dict[str, Any] = {"checkpoint": str(spec.detector_checkpoint)}
        if spec.detector_expand_ratio is not None:
            detector_raw["expand_ratio"] = spec.detector_expand_ratio
        if spec.detector_min_box_size is not None:
            detector_raw["min_box_size"] = spec.detector_min_box_size
        if spec.detector_min_person_box_area is not None:
            detector_raw["min_person_box_area"] = spec.detector_min_person_box_area
        raw["detector"] = detector_raw
    tiling: Dict[str, Any] = {}
    if spec.tiling.tile_size_px is not None:
        tiling["tile_size_px"] = spec.tiling.tile_size_px
    if spec.tiling.tile_width_pct is not None:
        tiling["tile_width_pct"] = spec.tiling.tile_width_pct
    if spec.tiling.tile_height_pct is not None:
        tiling["tile_height_pct"] = spec.tiling.tile_height_pct
    if spec.tiling.overlap is not None:
        tiling["overlap"] = spec.tiling.overlap
    if tiling:
        raw["tiling"] = tiling
    if spec.merge_nms_iou is not None:
        raw["merge_nms_iou"] = spec.merge_nms_iou
    if spec.chain:
        raw["chain"] = list(spec.chain)

    pipeline_config = pipeline_config_from_dict(raw, Path(__file__).resolve().parent.parent)

    detector = None
    if _pipeline_needs_detector(spec):
        detector = load_detector(
            pipeline_config.detector.checkpoint,
            device,
            person_class_name=pipeline_config.detector.person_class_name,
            person_class_id=pipeline_config.detector.person_class_id,
            score_threshold=pipeline_config.detector.score_threshold,
            batch_size=pipeline_config.infer_batch_size,
        )
    return build_pipeline(pipeline_config, adapter, device, detector, box_cache=box_cache)


def resolve_operating_nms_threshold(
    config: ExperimentConfig,
    model_config: Any,
) -> Optional[float]:
    """NMS IoU for the operating-point val/test metrics of one run.

    A model entry's own ``nms_threshold`` param wins (for yolox that is also its
    internal predict-time NMS, so re-applying it is a no-op; for the DETRs it
    exists purely for this), falling back to the experiment-wide
    ``evaluation.operating_nms_threshold``. None disables it — mAP is never
    affected either way.
    """
    value = (getattr(model_config, "params", None) or {}).get("nms_threshold")
    if value is None:
        value = config.evaluation.operating_nms_threshold
    return None if value is None else float(value)


def _best_metric_name(config: ExperimentConfig) -> str:
    """Identifier of what best-checkpoint selection tracks, e.g. ``val_map50``
    or ``val_f1+map50`` (an average of both).

    Stamped into checkpoints so a resume can tell whether a stored best_score
    is comparable (older checkpoints tracked val loss, where lower was better,
    or a different metric selection).
    """
    return "val_" + "+".join(config.training.best_metric)


def _best_metric_score(
    config: ExperimentConfig,
    val_map_summary: Optional[Dict[str, Any]],
) -> Optional[float]:
    """The configured selection score for one epoch: the named val metric, or
    the mean when several are configured. All choices are higher-is-better."""
    if val_map_summary is None:
        return None
    values = [val_map_summary.get(metric) for metric in config.training.best_metric]
    if any(value is None for value in values):
        return None
    return float(sum(values)) / len(values)


class TrainingStopped(BaseException):
    """The trainer was asked to stop (SIGTERM — a pause, or the GPU pool moving
    the run) and saved a mid-epoch checkpoint first. A BaseException so the
    per-run ``except Exception`` in :func:`train_experiment` does not swallow it
    and carry on with the next run."""


class TrainingRegroup(TrainingStopped):
    """SIGUSR1: the GPU pool wants to relaunch the run on a different set of
    GPUs. Checkpointed like a stop; ``run.py`` exits with
    :data:`REGROUP_EXIT_CODE` so the orchestrator can tell it from a failure."""


#: The exit code of a run that stopped to be relaunched on other GPUs.
REGROUP_EXIT_CODE = 75
#: Beside results.yaml: why the trainer exited, for the service to report.
#: torchrun turns any worker exit code into its own 1, so the code alone is lost.
EXIT_REASON_FILENAME = "exit_reason.json"

#: Set by SIGTERM when mid-epoch checkpoints are on: the epoch loop checkpoints
#: after the batch in hand and stops.
_STOP = threading.Event()
#: Set by SIGUSR1: like _STOP, but the run exits to be regrouped.
_REGROUP = threading.Event()
_SIGNAL_PID = {"pid": None}


def _request_stop(signum, frame):  # noqa: ARG001
    print("[train] Stop requested: checkpointing after the current batch", flush=True)
    _STOP.set()


def _request_regroup(signum, frame):  # noqa: ARG001
    if os.getpid() != _SIGNAL_PID["pid"]:
        return  # a dataloader worker forked from the trainer: not its business
    print("[train] Regroup requested: checkpointing after the current optimizer step",
          flush=True)
    _REGROUP.set()


def _raise_if_asked_to_stop(done: int) -> None:
    if _STOP.is_set():
        raise TrainingStopped(f"stopped after {done} batch(es)")
    if _REGROUP.is_set():
        raise TrainingRegroup(f"stopped to regroup after {done} batch(es)")


def write_exit_reason(output_dir: Path, reason: str, code: int) -> None:
    """Record why this trainer exited (see :data:`EXIT_REASON_FILENAME`)."""
    try:
        _atomic_write_json(Path(output_dir) / EXIT_REASON_FILENAME, {
            "reason": reason, "code": code, "rank": distributed.rank(), "at": time.time(),
        })
    except OSError as exc:
        print(f"[train] WARNING: could not write {EXIT_REASON_FILENAME}: {exc}", flush=True)


@dataclasses.dataclass(frozen=True)
class StepPlan:
    """How loader batches become optimizer steps for one run.

    One optimizer step covers ``accumulate_steps`` loader batches on each of
    ``world`` GPUs: ``effective_batch`` images, ``scale`` times what one step
    covered before. With ``scale == 1`` (one GPU, no accumulation) nothing
    about the training loop changes.
    """

    batch_size: int
    accumulate_steps: int = 1
    world: int = 1

    @property
    def scale(self) -> int:
        return self.accumulate_steps * self.world

    @property
    def effective_batch(self) -> int:
        return self.batch_size * self.scale

    @property
    def windowed(self) -> bool:
        return self.scale > 1


def plan_steps(config: ExperimentConfig, world: int = 1) -> StepPlan:
    """``ddp.target_effective_batch`` fixes the images per step whatever the
    number of GPUs, so a resume on fewer or more of them keeps the same math;
    without it, ``training.accumulate_steps`` is used as is."""
    training = config.training
    target = training.ddp.target_effective_batch
    if target is not None:
        accumulate = max(1, int(target / (training.batch_size * world) + 0.5))
    else:
        accumulate = training.accumulate_steps
    return StepPlan(batch_size=training.batch_size, accumulate_steps=accumulate, world=world)


def _lr_factor(config: ExperimentConfig, plan: StepPlan) -> float:
    rule = config.training.ddp.lr_scale
    if rule == "sqrt":
        return math.sqrt(plan.scale)
    if rule == "linear":
        return float(plan.scale)
    return 1.0


#: ModelEMA's ramp, in optimizer steps of one batch_size each.
_EMA_WARMUPS = 2000


def _config_for_plan(config: ExperimentConfig, plan: StepPlan) -> ExperimentConfig:
    """The config one run trains with when a step covers ``plan.scale`` batches:
    lr scaled by ``ddp.lr_scale``, and warmup and the EMA decay converted so
    they span the same number of images as before. Unchanged for scale 1."""
    if not plan.windowed:
        return config
    training = config.training
    optimizer = dataclasses.replace(
        training.optimizer, lr=training.optimizer.lr * _lr_factor(config, plan))
    warmup_steps = math.ceil(training.warmup_steps / plan.scale) if training.warmup_steps else 0
    # One EMA update per step now averages in `scale` batches' worth of
    # training, so the same horizon in images needs decay ** scale.
    ema_decay = training.ema_decay ** plan.scale if training.ema_decay is not None else None
    training = dataclasses.replace(
        training, optimizer=optimizer, warmup_steps=warmup_steps, ema_decay=ema_decay)
    return dataclasses.replace(config, training=training)


def _ema_warmups(plan: StepPlan) -> int:
    return max(1, round(_EMA_WARMUPS / plan.scale))


def train_from_config(
    config_path: str | Path,
    evaluate_after_train: bool = True,
    resume: bool = False,
) -> List[Dict[str, Any]]:
    """Train every model declared in one Friendy Chachkalica YAML config."""
    print(f"[train] Starting from config: {config_path}")
    config = load_config(config_path)
    return train_experiment(
        config,
        evaluate_after_train=evaluate_after_train,
        resume=resume,
    )


def train_experiment(
    config: ExperimentConfig,
    evaluate_after_train: bool = True,
    resume: bool = False,
) -> List[Dict[str, Any]]:
    # Under a multi-GPU torchrun launch, join the group first: the device and
    # every rank-0-only decision below depend on it. A no-op otherwise.
    is_ddp = distributed.setup()
    main = distributed.is_main()
    if config.training.seed is not None:
        # Each rank its own stream (augmentations, multi-scale picks); the
        # weights still start identical, DDP broadcasts rank 0's.
        seed = config.training.seed + distributed.rank()
        print(f"[train] Setting random seed: {seed}")
        _set_seed(seed)

    device = resolve_device(config.training.device)
    print(f"[train] Using device: {device}")
    if ((config.training.checkpoint_minutes or is_ddp)
            and threading.current_thread() is threading.main_thread()):
        # Checkpoint-and-stop on SIGTERM instead of dying mid-batch: a pause (or
        # the pool moving the run) then loses nothing. SIGUSR1 does the same and
        # exits to be relaunched on another set of GPUs.
        _SIGNAL_PID["pid"] = os.getpid()
        signal.signal(signal.SIGTERM, _request_stop)
        signal.signal(signal.SIGUSR1, _request_regroup)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[train] Output directory: {config.output_dir}")
    if main:
        _write_yaml(config.output_dir / "config.resolved.yaml", _to_builtin(config))
        print(f"[train] Wrote resolved config: {config.output_dir / 'config.resolved.yaml'}")

    train_loaders: Dict[tuple, DataLoader] = {}
    eval_loaders: Dict[tuple, DataLoader] = {}
    results = []
    runs = build_experiment_runs(config)
    results_path = config.output_dir / "results.yaml"
    print(f"[train] Training {len(runs)} run(s) (resume={resume})")

    # Person-crop pipelines (people_detect_first/batch_people) run a *frozen*
    # detector, so its output for a given image never changes across epochs or
    # across the model stages this experiment trains (e.g. a rtdetr stage then
    # a yolox stage on the same data). Precompute those crops once instead of
    # re-running the detector every batch of every epoch. ``crop_pipeline``
    # (adapter=None: only its detector/box-finding side is ever exercised)
    # does the precompute pass; ``box_cache`` is then also handed to every
    # stage's own eval_pipeline (see train_model), so val-mAP/test prediction
    # — which must keep working on full frames, see train_model's docstring —
    # skip the detector too after their first hit instead of only train/val-loss.
    box_cache: Dict[Any, Any] = {}
    crop_pipeline = None
    materialized_datasets: Dict[tuple, DatasetConfig] = {}
    crops_materialized = config.pipeline is not None and _pipeline_needs_detector(config.pipeline)
    if crops_materialized:
        print(
            f"[train] Precomputing person crops once for pipeline={config.pipeline.name} "
            "(frozen detector output is reused across every epoch and model stage)"
        )
        crop_pipeline = build_run_pipeline(None, config, device, box_cache=box_cache)

    finished = False
    try:
        for run in runs:
            completed = _completed_result(config.output_dir / run.name) if resume else None
            if resume and is_ddp:
                # Every rank must skip the same runs; result.yaml may exist on
                # one node only (rank 0's), so any rank having it decides.
                completed = next((found for found in distributed.all_gather_obj(completed)
                                  if found is not None), None)
            if completed is not None:
                print(f"[train] Run {run.name} already complete, skipping "
                      f"(found {completed[0]})")
                results.append(completed[1])
                if main:
                    _write_yaml(results_path, _to_builtin(results))
                continue

            train_dataset_for_loader = _materialize_crops_on_each_node(
                config, run.train_dataset, crop_pipeline, device, materialized_datasets
            )
            train_loader = _get_train_loader(config, train_dataset_for_loader, train_loaders)
            val_loader = _get_eval_loader(config, run.val_dataset, eval_loaders)
            test_loader = _get_eval_loader(config, run.test_dataset, eval_loaders)

            # val_loss_loader only exists (non-None) when crops are actually
            # materialized — train_model treats a None here as "fall back to
            # val_loader with the original live-transform auto-detection",
            # which must stay exactly today's behavior for tiling/no-pipeline
            # experiments (val_loader would otherwise get reused as-is here too,
            # which is correct data but would wrongly flip apply_transform off).
            val_loss_loader = None
            if crops_materialized:
                val_dataset_for_loss = _materialize_crops_on_each_node(
                    config, run.val_dataset, crop_pipeline, device, materialized_datasets
                )
                val_loss_loader = _get_eval_loader(config, val_dataset_for_loss, eval_loaders)

            try:
                result = train_model(
                    config=config,
                    run=run,
                    train_loader=train_loader,
                    val_loader=val_loader,
                    test_loader=test_loader,
                    device=device,
                    evaluate_after_train=False,
                    resume=resume,
                    val_loss_loader=val_loss_loader,
                    box_cache=box_cache,
                    crops_materialized=crops_materialized,
                )
            except Exception as exc:
                if is_ddp:
                    # The other ranks are blocked on this one; carrying on with
                    # the next run here would desync every collective after it.
                    raise
                print(f"[train] Run {run.name} FAILED: {exc}")
                traceback.print_exc()
                result = {
                    "run_index": run.index,
                    "run_name": run.name,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            results.append(result)
            if main:
                _write_yaml(results_path, _to_builtin(results))

        _raise_if_training_failed(results, results_path)

        if evaluate_after_train and main:
            _evaluate_all_runs_after_train(config)

        finished = True
        return results
    finally:
        # Only a training-time optimization, never a deliverable artifact —
        # clear it once the run is done so it doesn't linger on disk. A
        # graceful "Kill run gracefully" already removes it for free (it's
        # nested under output_dir, which that action rmtree's wholesale); this
        # covers the normal-completion / early-stop / raised-error paths that
        # don't go through that teardown.
        # A stopped or regrouped run resumes on it. Under DDP each node holds
        # its own copy; it goes only once every rank is done with it, and never
        # on an error (a barrier there could wait on a rank that is gone).
        keep = _STOP.is_set() or _REGROUP.is_set()
        if crops_materialized and not keep and (not is_ddp or finished):
            if is_ddp:
                distributed.barrier()
            if distributed.local_rank() == 0 or not is_ddp:
                cache_dir = config.output_dir / _PERSON_CROPS_CACHE_DIRNAME
                shutil.rmtree(cache_dir, ignore_errors=True)
                print(f"[train] Cleared precomputed person-crop cache: {cache_dir}")


def _completed_result(run_dir: Path) -> Optional[Tuple[str, Dict[str, Any]]]:
    """``(path, result)`` of a run that already finished, or None. Ranks > 0 of
    a DDP run keep their copy under ``.replica`` (see :func:`_own_path`)."""
    for path in (run_dir / "result.yaml", run_dir / _REPLICA_DIRNAME / "result.yaml"):
        if path.exists():
            return str(path), _read_yaml(path)
    return None


def _materialize_crops_on_each_node(
    config: ExperimentConfig,
    dataset_config: Optional[DatasetConfig],
    crop_pipeline: Any,
    device: torch.device,
    materialized: Dict[tuple, DatasetConfig],
) -> Optional[DatasetConfig]:
    """:func:`_materialize_crops_if_needed`, built once per machine under DDP.

    DDP expects the crops to be prebuilt (and copied to every node). If they
    are not, local rank 0 builds them while the other ranks wait on the long
    timeout group; the cache's ``.done`` marker then makes their own call a
    plain lookup.
    """
    if not distributed.is_active() or dataset_config is None or crop_pipeline is None:
        return _materialize_crops_if_needed(
            config, dataset_config, crop_pipeline, device, materialized)
    if distributed.local_rank() == 0:
        cache_dir = (config.output_dir / _PERSON_CROPS_CACHE_DIRNAME / dataset_config.role
                     / _crop_cache_dir_name(dataset_config))
        if not (cache_dir / ".done").exists():
            print(f"[train] WARNING: DDP run without prebuilt crops for {dataset_config.name}: "
                  "building them now while the other ranks wait", flush=True)
        result = _materialize_crops_if_needed(
            config, dataset_config, crop_pipeline, device, materialized)
    distributed.barrier()
    if distributed.local_rank() != 0:
        result = _materialize_crops_if_needed(
            config, dataset_config, crop_pipeline, device, materialized)
    return result


def _raise_if_training_failed(
    results: List[Dict[str, Any]],
    results_path: Path,
) -> None:
    failures = [result for result in results if result.get("error") is not None]
    if failures:
        print(
            f"[train] Experiment FAILED: {len(failures)}/{len(results)} run(s) failed; "
            f"details written to {results_path}"
        )
        raise ExperimentTrainingError(failures, results, results_path)


def _evaluate_all_runs_after_train(config: ExperimentConfig) -> None:
    """Run the val/test evaluation phase across every run from its saved checkpoints.

    This is the consolidated "testing phase": it covers every run uniformly,
    including runs that were skipped by --resume because they were already
    trained. Evaluation reads each run's best/last checkpoint, so no retraining
    happens here.
    """
    if config.val_dataset is None and config.test_dataset is None:
        print("[train] No val/test dataset configured; skipping post-train evaluation")
        return

    # Imported lazily: val.py imports predict_dataset from this module, so a
    # top-level import here would be circular.
    try:
        from .val import val_experiment
    except ImportError:
        from ml.val import val_experiment

    checkpoint = "best" if config.val_dataset is not None else "last"
    print(f"[train] Post-train evaluation phase start (checkpoint={checkpoint})")
    if config.val_dataset is not None:
        print("[train] Evaluating val split for all runs")
        val_experiment(config, split="val", checkpoint=checkpoint)
    if config.test_dataset is not None:
        print("[train] Evaluating test split for all runs")
        val_experiment(config, split="test", checkpoint=checkpoint)
    print("[train] Post-train evaluation phase done")


# Person-crop pipelines get their crops precomputed once per run into this
# subdirectory of the run's output_dir (see _materialize_crops_if_needed).
# Living inside output_dir means the existing whole-output_dir teardown
# ("Kill run gracefully" -> cleanup.remove_run_artifacts) already force-clears
# it for free; train_experiment additionally clears it on normal completion
# (see the try/finally around the run loop below).
_PERSON_CROPS_CACHE_DIRNAME = "_person_crops_cache"


# Written by precompute_person_crops (the crop-only first stage of a person-crop
# training run) once every dataset's crops are on disk; Django reads it to move
# the run to "awaiting review". Lists each cached dataset's directory.
CROPS_READY_FILENAME = "crops_ready.json"


def precompute_person_crops(config: ExperimentConfig) -> Dict[str, Any]:
    """Stage one of a reviewed person-crop run: build the crop caches and stop.

    Runs exactly the precompute pass :func:`train_experiment` would (same cache
    directories, same ``.done`` markers), for every train dataset and the
    val-loss dataset, then writes ``crops_ready.json`` and returns without
    training. Unlike ``train_experiment`` it leaves the cache on disk — that is
    the deliverable — so the operator can review it, and the later training
    launch picks it straight back up instead of re-running the detector.
    """
    if config.pipeline is None or not _pipeline_needs_detector(config.pipeline):
        raise ValueError("crop-only mode needs a person-crop pipeline (people_detect_first/batch_people)")
    device = resolve_device(config.training.device)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    cache_root = config.output_dir / _PERSON_CROPS_CACHE_DIRNAME
    ready_path = cache_root / CROPS_READY_FILENAME
    ready_path.unlink(missing_ok=True)

    print(
        f"[crops] Crop-only stage for pipeline={config.pipeline.name} "
        f"full_frame_fallback={config.pipeline.full_frame_fallback} -> {cache_root}"
    )
    crop_pipeline = build_run_pipeline(None, config, device, box_cache={})
    materialized: Dict[tuple, DatasetConfig] = {}
    datasets = []
    for run in build_experiment_runs(config):
        for dataset_config in (run.train_dataset, run.val_dataset):
            if dataset_config is None or _dataset_cache_key(dataset_config) in materialized:
                continue
            _materialize_crops_if_needed(config, dataset_config, crop_pipeline, device, materialized)
            dir_name = _crop_cache_dir_name(dataset_config)
            datasets.append({
                "role": dataset_config.role,
                "name": dataset_config.name,
                "dir_name": dir_name,
                "dir": str(cache_root / dataset_config.role / dir_name),
            })

    summary = {"pipeline": config.pipeline.name, "datasets": datasets}
    ready_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[crops] Crop-only stage done: {len(datasets)} dataset(s) cached -> {ready_path}")
    return summary


def _materialize_crops_if_needed(
    config: ExperimentConfig,
    dataset_config: Optional[DatasetConfig],
    crop_pipeline: Any,
    device: torch.device,
    materialized: Dict[tuple, DatasetConfig],
) -> Optional[DatasetConfig]:
    """Swap in a precomputed-crops ``DatasetConfig`` for a loss-only consumer.

    No-op (returns ``dataset_config`` unchanged) when there's no dataset or no
    person-crop pipeline in play. Memoized on the *original* dataset's cache
    key, so datasets shared across model stages (the common case: one
    experiment training several architectures on the same data) only get
    cropped once per run, not once per stage.
    """
    if dataset_config is None or crop_pipeline is None:
        return dataset_config
    cache_key = _dataset_cache_key(dataset_config)
    cached = materialized.get(cache_key)
    if cached is not None:
        return cached
    cache_dir = (
        config.output_dir / _PERSON_CROPS_CACHE_DIRNAME / dataset_config.role
        / _crop_cache_dir_name(dataset_config)
    )
    # Whole-frame fallback for personless frames is a train-split-only knob:
    # val loss stays on person crops only, comparable to how the model is served.
    full_frame_fallback = bool(
        config.pipeline is not None
        and config.pipeline.full_frame_fallback
        and dataset_config.role == "train"
    )
    result = build_crop_cache(
        dataset_config, crop_pipeline, device, cache_dir, full_frame_fallback=full_frame_fallback
    )
    materialized[cache_key] = result
    return result


def _crop_cache_dir_name(dataset_config: DatasetConfig) -> str:
    """``<name>__<hash of images+labels paths>``: one cache directory per source.

    The same dataset can be listed twice with different labels (say source vs
    an annotator's, to compare them). Keyed on the name alone, the second entry
    would find the first one's ``.done`` and silently train on its labels.
    """
    source = f"{dataset_config.images}\n{dataset_config.labels}"
    return f"{dataset_config.name}__{hashlib.sha1(source.encode()).hexdigest()[:8]}"


def _get_train_loader(
    config: ExperimentConfig,
    dataset_config: DatasetConfig,
    cache: Dict[tuple, DataLoader],
) -> DataLoader:
    cache_key = _dataset_cache_key(dataset_config)
    loader = cache.get(cache_key)
    if loader is None:
        print(f"[train] Creating train loader for dataset={dataset_config.name}")
        loader = build_train_dataloader(config, dataset_config)
        cache[cache_key] = loader
    else:
        print(f"[train] Reusing train loader for dataset={dataset_config.name}")
    return loader


def _get_eval_loader(
    config: ExperimentConfig,
    dataset_config: Optional[DatasetConfig],
    cache: Dict[tuple, DataLoader],
) -> Optional[DataLoader]:
    if dataset_config is None:
        return None

    cache_key = _dataset_cache_key(dataset_config)
    loader = cache.get(cache_key)
    if loader is None:
        print(f"[train] Creating eval loader for dataset={dataset_config.name} role={dataset_config.role}")
        loader = build_eval_dataloader(dataset_config, config)
        cache[cache_key] = loader
    else:
        print(f"[train] Reusing eval loader for dataset={dataset_config.name} role={dataset_config.role}")
    return loader


_WARM_START_STRUCTURAL_PARAMS = {
    "retinanet": ("variant",),
    "fasterrcnn": ("variant",),
    "yolox": ("variant",),
    "rfdetr": ("variant", "resolution"),
    # RT-DETR's repository id selects the model topology (r18/r50/v1/v2).
    "rtdetr": ("weights",),
    "rtdetr_gun": ("weights",),
    # Same reasoning as rtdetr: D-FINE's repo id selects the size (nano through
    # xlarge) and dataset (coco/obj365/obj2coco) — its own backbone_config, not
    # a separate variant kwarg.
    "dfine": ("weights",),
    # ECDet's variant picks the backbone/encoder/decoder widths, and
    # input_max_size is structural too: ECTransformer pre-generates its anchors
    # from eval_spatial_size at build time, so the same weights at a different
    # canvas is a differently-shaped model, not a resize.
    "ecdet": ("variant", "input_max_size"),
}


def _read_initial_checkpoint(
    checkpoint_path: Path,
    expected_model_name: str,
) -> Dict[str, Any]:
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Warm-start checkpoint not found: {checkpoint_path}")

    state = torch.load(checkpoint_path, map_location="cpu")
    if not isinstance(state, Mapping) or not isinstance(
        state.get("model_state_dict"), Mapping
    ):
        raise ValueError(
            f"{checkpoint_path} is not a Friendy training checkpoint "
            "(missing model_state_dict)."
        )

    checkpoint_model_name = state.get("model_name")
    if checkpoint_model_name != expected_model_name:
        raise ValueError(
            f"Warm-start architecture mismatch: checkpoint is "
            f"{checkpoint_model_name!r}, requested model is {expected_model_name!r}."
        )
    return dict(state)


def _warm_start_build_params(
    model_config: ModelConfig,
    checkpoint_state: Dict[str, Any],
) -> Dict[str, Any]:
    source_config = checkpoint_state.get("model_config") or {}
    source_params = dict(source_config.get("params") or {})
    current_params = dict(model_config.params)

    for key in _WARM_START_STRUCTURAL_PARAMS.get(model_config.name, ()):
        source_value = source_params.get(key)
        current_value = current_params.get(key)
        if (
            source_value is not None
            and current_value is not None
            and source_value != current_value
        ):
            raise ValueError(
                f"Warm-start {model_config.name} parameter mismatch for {key!r}: "
                f"checkpoint uses {source_value!r}, current model requests "
                f"{current_value!r}."
            )

    build_params = {**source_params, **current_params}
    if model_config.name not in ("rtdetr", "rtdetr_gun", "dfine"):
        # These architectures select topology independently of weights. Build
        # without another download, then restore the Friendy checkpoint below.
        build_params["weights"] = False
    return build_params


def _load_warm_start_state(
    model: torch.nn.Module,
    checkpoint_state: Dict[str, Any],
    checkpoint_path: Path,
) -> None:
    source_state = checkpoint_state["model_state_dict"]
    model_state = model.state_dict()
    compatible = {
        key: value
        for key, value in source_state.items()
        if key in model_state
        and torch.is_tensor(value)
        and value.shape == model_state[key].shape
    }
    loaded_parameters = sum(model_state[key].numel() for key in compatible)
    total_parameters = sum(value.numel() for value in model_state.values())
    coverage = loaded_parameters / max(1, total_parameters)
    if not compatible or coverage < 0.5:
        raise ValueError(
            f"Warm-start checkpoint {checkpoint_path} is not sufficiently compatible: "
            f"{len(compatible)}/{len(model_state)} tensors, "
            f"{coverage:.1%} of parameters."
        )

    model.load_state_dict(compatible, strict=False)
    reinitialized = len(model_state) - len(compatible)
    print(
        f"[train] Warm-start loaded {len(compatible)}/{len(model_state)} tensors "
        f"({coverage:.1%} of parameters) from {checkpoint_path}; "
        f"reinitialized {reinitialized} task-specific/incompatible tensor(s)."
    )


def train_model(
    config: ExperimentConfig,
    run: ExperimentRun,
    train_loader: DataLoader,
    val_loader: Optional[DataLoader],
    test_loader: Optional[DataLoader],
    device: torch.device,
    evaluate_after_train: bool = True,
    resume: bool = False,
    val_loss_loader: Optional[DataLoader] = None,
    box_cache: Optional[Dict[Any, Any]] = None,
    crops_materialized: bool = False,
) -> Dict[str, Any]:
    model_config = run.model
    train_dataset_config = run.train_dataset
    run_name = run.name
    run_dir = config.output_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"[train] Run {run.index} start: name={run_name} model={model_config.name} "
        f"num_classes={model_config.num_classes} train_dataset={train_dataset_config.name}"
    )
    print(f"[train] Run directory: {run_dir}")

    initial_state = None
    build_params = dict(model_config.params)
    if model_config.init_checkpoint is not None:
        print(f"[train] Reading warm-start checkpoint: {model_config.init_checkpoint}")
        initial_state = _read_initial_checkpoint(
            model_config.init_checkpoint,
            expected_model_name=model_config.name,
        )
        build_params = _warm_start_build_params(model_config, initial_state)

    effective_model_config = ModelConfig(
        name=model_config.name,
        num_classes=model_config.num_classes,
        params=build_params,
    )
    print(f"[train] Building model adapter: {model_config.name}")
    adapter = build_model(
        model_config.name,
        num_classes=model_config.num_classes,
        **build_params,
    )
    if initial_state is not None:
        _load_warm_start_state(
            adapter.model,
            initial_state,
            model_config.init_checkpoint,
        )
    adapter.to(device)
    print(f"[train] Model moved to device: {device}")

    world = distributed.world()
    main = distributed.is_main()
    plan = plan_steps(config, world)
    config = _config_for_plan(config, plan)
    if plan.windowed:
        print(
            f"[train] Effective batch {plan.effective_batch} = batch_size {plan.batch_size} "
            f"x accumulate {plan.accumulate_steps} x {world} GPU(s): lr={config.training.optimizer.lr:g} "
            f"(lr_scale={config.training.ddp.lr_scale}) warmup_steps={config.training.warmup_steps} "
            f"ema_decay={config.training.ema_decay}"
        )
    ddp_model = None
    full_sync = False
    if world > 1:
        ddp_model = _wrap_ddp(adapter, device, config.training.ddp)
        # Different GPU models can round reductions differently, so their
        # copies of the weights may drift apart; those get re-synced each epoch.
        full_sync = len(set(distributed.all_gather_obj(_device_name(device)))) > 1
        print(f"[train] DDP: rank {distributed.rank()}/{world} "
              f"compression={config.training.ddp.grad_compression} "
              f"bucket_cap_mb={config.training.ddp.bucket_cap_mb} "
              f"weights_resync_each_epoch={full_sync}")

    optimizer = build_optimizer(adapter.model.named_parameters(), config)
    scheduler = build_scheduler(optimizer, config)
    scaler = _build_grad_scaler(config, device, adapter)
    ema = None
    if config.training.ema_decay is not None:
        ema = (ModelEMA(adapter.model, config.training.ema_decay, warmups=_ema_warmups(plan))
               if plan.windowed else ModelEMA(adapter.model, config.training.ema_decay))
    step_state = {"global_step": 0}
    print(
        f"[train] Optimizer={config.training.optimizer.name} lr={config.training.optimizer.lr} "
        f"backbone_lr_mult={config.training.optimizer.backbone_lr_mult} "
        f"scheduler={config.training.scheduler.name} amp={scaler is not None} "
        f"ema_decay={config.training.ema_decay} warmup_steps={config.training.warmup_steps} "
        f"multi_scale={config.training.multi_scale} aug_stop_epoch={config.training.aug_stop_epoch}"
    )
    if config.training.multi_scale and not hasattr(adapter, "set_train_scales"):
        print(
            f"[train] WARNING: training.multi_scale is set but {model_config.name} "
            "does not support it; training at its fixed input size."
        )

    history = []
    best_score = None
    best_epoch = None
    epochs_without_improvement = 0
    start_epoch = 1
    best_metric_name = _best_metric_name(config)
    val_interval = config.training.val_interval
    operating_nms_threshold = resolve_operating_nms_threshold(config, model_config)
    print(
        f"[train] Best-checkpoint selection metric: {best_metric_name} "
        f"(val_interval={val_interval} operating_nms_threshold={operating_nms_threshold})"
    )

    # When the experiment has a pipeline, val (and post-train test) inference is
    # routed through it. The pipeline wraps the live adapter by reference, so it
    # always predicts with the current epoch's weights.
    # Ranks > 0 never validate, and under DDP they train on prebuilt crops, so
    # they skip loading the person detector a second time.
    live_crops = (config.pipeline is not None and _pipeline_needs_detector(config.pipeline)
                  and not crops_materialized)
    eval_pipeline = (build_run_pipeline(adapter, config, device, box_cache=box_cache)
                     if main or live_crops else None)
    if eval_pipeline is not None:
        print(f"[train] Val/test inference routed through chachak pipeline: {config.pipeline.name}")
        if config.pipeline.name in _TRAINABLE_PIPELINES:
            if _pipeline_needs_detector(config.pipeline):
                if crops_materialized:
                    print(
                        "[train] Training on precomputed person crops: the person "
                        "detector ran once for this run (not per epoch); "
                        "ground-truth objects outside every detected person crop "
                        "are still not seen (detector recall bounds train too)."
                    )
                else:
                    print(
                        "[train] Training on person crops: the person detector runs "
                        "each batch and ground-truth objects outside every detected "
                        "person crop are not seen (detector recall bounds train too)."
                    )
            else:
                print("[train] Training on tiled frames.")

    resume_partial = None
    sampler_seed = None
    if not resume:
        resume_path, state = None, None
    elif world > 1:
        resume_path, state = _agree_resume_checkpoint(run_dir)
    else:
        resume_path, state = _load_resume_checkpoint(run_dir, device)
    if state is not None:
        print(f"[train] Resuming run {run_name} from checkpoint: {resume_path}")
        saved_batch = state.get("effective_batch")
        if saved_batch is not None and int(saved_batch) != plan.effective_batch:
            print(f"[train] WARNING: the checkpoint trained with an effective batch of "
                  f"{saved_batch}, this launch uses {plan.effective_batch} "
                  "(set training.ddp.target_effective_batch to keep it fixed)")
        # With EMA on, model_state_dict holds the EMA weights (what val, best.pt
        # and exports use); the raw training weights ride alongside.
        if state.get("raw_model_state_dict") is not None:
            adapter.model.load_state_dict(state["raw_model_state_dict"])
            if ema is not None:
                ema.load(state["model_state_dict"], state.get("ema_updates", 0))
        else:
            adapter.model.load_state_dict(state["model_state_dict"])
            if ema is not None:
                # Checkpoint predates EMA (or had it off): start the average here.
                ema.load(adapter.model.state_dict(), 0)
        step_state["global_step"] = int(state.get("global_step") or 0)
        if state.get("optimizer_state_dict") is not None:
            optimizer.load_state_dict(state["optimizer_state_dict"])
            # load_state_dict restores every param group verbatim, including
            # 'lr' — silently undoing a bumped config.training.optimizer.lr
            # (e.g. from the "Extend run" admin action). Reassert it now that
            # the checkpoint is loaded.
            for group in optimizer.param_groups:
                group["lr"] = config.training.optimizer.lr * group.get("lr_mult", 1.0)
        if scheduler is not None and state.get("scheduler_state_dict") is not None:
            scheduler.load_state_dict(state["scheduler_state_dict"])
            # Same problem for the scheduler: its state_dict is just its whole
            # __dict__, so this also restores base_lrs and, for a cosine
            # schedule, T_max — re-snapping both to the run's *original*
            # lr/epoch horizon and undoing an extend. Resync from the
            # just-rebuilt config.
            scheduler.base_lrs = [
                config.training.optimizer.lr * group.get("lr_mult", 1.0)
                for group in optimizer.param_groups
            ]
            if hasattr(scheduler, "T_max"):
                scheduler.T_max = config.training.epochs
        if scaler is not None and state.get("scaler_state_dict") is not None:
            scaler.load_state_dict(state["scaler_state_dict"])
        history = list(state.get("history") or [])
        best_score = state.get("best_score")
        best_epoch = _best_epoch_from_history(history)
        if best_score is not None and state.get("best_metric") != best_metric_name:
            # Scores on different metrics aren't comparable (older checkpoints
            # even tracked val loss, where lower was better), so a stale best
            # would never — or wrongly — be beaten.
            print(
                f"[train] Resume: checkpoint tracked best_score on a different "
                f"metric ({state.get('best_metric')!r}), now selecting on "
                f"{best_metric_name}; restarting best-model tracking"
            )
            best_score = None
            best_epoch = None
        # Restore the early-stopping counter, otherwise a resumed run gets up
        # to `patience` extra epochs before stopping.
        epochs_without_improvement = _epochs_since_best(history, best_epoch)
        start_epoch = int(state.get("epoch", 0)) + 1
        sampler_seed = state.get("sampler_seed")
        partial = state.get("partial_epoch")
        if partial and int(partial.get("epoch", 0)) == start_epoch:
            resume_partial = partial
            print(f"[train] Resuming mid-epoch {start_epoch}: "
                  f"{partial.get('batches_done')} batch(es) of it already trained")
        print(
            f"[train] Resumed run {run_name} at epoch {start_epoch}/{config.training.epochs} "
            f"(best_score={best_score} best_epoch={best_epoch} "
            f"epochs_without_improvement={epochs_without_improvement})"
        )

    # Mid-epoch checkpoints (training.checkpoint_minutes): the loader's order is
    # a function of (seed, epoch), so a resume can skip what was trained on.
    # Under DDP the same sampler shards that order across the ranks.
    sampler = getattr(train_loader, "sampler", None)
    if not isinstance(sampler, ResumableSampler):
        sampler = None
    checkpoint_every_s = None
    if sampler is not None:
        if sampler_seed is None:
            sampler_seed = (config.training.seed if config.training.seed is not None
                            else random.SystemRandom().randrange(1 << 31))
        # Every rank must shuffle alike, or the shards overlap.
        sampler_seed = distributed.broadcast_obj(sampler_seed)
        sampler.seed = int(sampler_seed)
        # Loaders are shared between runs: keep the shard current.
        sampler.rank, sampler.world = distributed.rank(), world
        if config.training.checkpoint_minutes:
            checkpoint_every_s = float(config.training.checkpoint_minutes) * 60.0
            print(f"[train] Mid-epoch checkpoints every {config.training.checkpoint_minutes:g} min "
                  f"(shuffle seed {sampler.seed})")

    # Where this epoch's progress started: samples_done counts positions of the
    # epoch's global order, batches_done this rank's own batches.
    epoch_base = {"batches": 0, "samples": 0}
    last_path = _own_path(run_dir, "last.pt")

    def sync_from_main(full: bool) -> None:
        if world > 1:
            _sync_from_main(adapter.model, ema, params=full)

    def save_partial(epoch: int, batches_done: int, sums: Dict[str, Any],
                     collective: bool = False) -> None:
        """last.pt mid-epoch: everything as of the last finished batch (the last
        optimizer step, when accumulating). ``collective``: every rank is here
        at the same step, so rank 0's buffers can be shared first."""
        if collective:
            sync_from_main(full_sync)
        samples_done = (epoch_base["samples"]
                        + (batches_done - epoch_base["batches"]) * train_loader.batch_size * world)
        swap = _ema_weights(adapter.model, ema)
        raw = swap.__enter__()
        try:
            save_checkpoint({
                "epoch": epoch - 1,  # the last *finished* epoch; a resume restarts at `epoch`
                "model_name": model_config.name,
                "model_config": _to_builtin(effective_model_config),
                "init_checkpoint": (str(model_config.init_checkpoint)
                                    if model_config.init_checkpoint else None),
                "train_dataset": _to_builtin(train_dataset_config),
                "model_state_dict": adapter.model.state_dict(),
                "raw_model_state_dict": raw,
                "ema_updates": ema.updates if ema is not None else None,
                "global_step": step_state["global_step"],
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
                "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
                "best_score": best_score,
                "best_metric": best_metric_name,
                "history": history,
                "sampler_seed": sampler_seed,
                "effective_batch": plan.effective_batch,
                "world_size": world,
                "partial_epoch": {
                    "epoch": epoch,
                    "batches_done": batches_done,
                    "samples_done": samples_done,
                    "sums": sums,
                    "rng": _rng_state(),
                },
            }, last_path, keep_previous=True)
        finally:
            swap.__exit__(None, None, None)
        print(f"[train] Saved mid-epoch checkpoint: epoch {epoch}, {batches_done} batch(es), "
              f"{samples_done} sample(s) -> {last_path}", flush=True)

    for epoch in range(start_epoch, config.training.epochs + 1):
        print(f"[train] Run {run_name} epoch {epoch}/{config.training.epochs} start")
        _apply_augmentation_policy(adapter, train_loader, config, epoch)
        partial_now = resume_partial if epoch == start_epoch else None
        epoch_base["batches"] = int((partial_now or {}).get("batches_done") or 0)
        epoch_base["samples"] = int((partial_now or {}).get("samples_done") or 0)
        if sampler is not None:
            sampler.set_epoch(epoch, start=epoch_base["samples"])
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        epoch_stats: Dict[str, Any] = {}
        epoch_started = time.perf_counter()
        train_summary = train_one_epoch(
            adapter=adapter,
            loader=train_loader,
            optimizer=optimizer,
            scaler=scaler,
            config=config,
            device=device,
            pipeline=eval_pipeline,
            apply_transform=(False if crops_materialized else None),
            ema=ema,
            step_state=step_state,
            checkpoint_every_s=checkpoint_every_s,
            on_checkpoint=((lambda done, sums, collective=False, _epoch=epoch:
                            save_partial(_epoch, done, sums, collective))
                           if sampler is not None else None),
            resume_from=partial_now,
            plan=plan,
            ddp_model=ddp_model,
            stats_out=epoch_stats,
        )
        epoch_seconds = time.perf_counter() - epoch_started
        # Images this launch trained on this epoch (all ranks), for throughput:
        # a resumed epoch's earlier part is in the loss sums but not in the time.
        session_images = epoch_stats.get("session_images")
        if session_images is None:
            resumed_images = int(((partial_now or {}).get("sums") or {}).get("total_images") or 0)
            session_images = int(train_summary.get("num_images") or 0) - resumed_images
        peak_vram_mb = (int(torch.cuda.max_memory_allocated(device) // (1024 * 1024))
                        if device.type == "cuda" else None)
        # Rank 0 validates and its checkpoint is the run's: every rank takes its
        # BatchNorm statistics (and, across GPU models, its weights) first.
        sync_from_main(full_sync)
        # Val, checkpoint selection and the saved model_state_dict all use the
        # EMA weights when EMA is on; the raw weights are swapped back after.
        ema_swap = _ema_weights(adapter.model, ema)
        raw_state = ema_swap.__enter__()

        val_summary = None
        val_map_summary = None
        val_started = time.perf_counter()
        # Validation runs every `val_interval` epochs; the final epoch always
        # validates so the run ends with a scored epoch (and thus a best.pt).
        # Under DDP only rank 0 validates, on the raw model; the other ranks wait
        # for its decision on the long-timeout group.
        run_val = main and val_loader is not None and (
            epoch % val_interval == 0 or epoch == config.training.epochs
        )
        if main and val_loader is not None and not run_val:
            print(
                f"[train] Run {run_name} epoch {epoch}: skipping validation "
                f"(val_interval={val_interval})"
            )
        if run_val:
            print(f"[train] Run {run_name} epoch {epoch}: evaluating validation loss")
            # evaluate_loss only ever needs crop images + crop-local targets (no
            # merge back to full-frame coordinates), so it can read the
            # precomputed crop cache when there is one; evaluate_map below
            # cannot (it needs full frames to merge per-crop predictions back
            # for scoring) and always uses the original val_loader.
            loss_loader = val_loss_loader if val_loss_loader is not None else val_loader
            val_summary = evaluate_loss(
                adapter,
                loss_loader,
                device,
                config=config,
                source_classes=run.val_dataset.classes if run.val_dataset is not None else None,
                model_classes=train_dataset_config.classes,
                pipeline=eval_pipeline,
                apply_transform=(False if val_loss_loader is not None else None),
            )
            print(f"[train] Run {run_name} epoch {epoch}: evaluating validation mAP")
            val_map_summary = evaluate_map(
                adapter,
                val_loader,
                device,
                config=config,
                hard_images_path=run_dir / "val_predictions.pt",
                prediction_classes=train_dataset_config.classes,
                target_classes=(
                    run.val_dataset.classes
                    if run.val_dataset is not None
                    else train_dataset_config.classes
                ),
                operating_nms_threshold=operating_nms_threshold,
                pipeline=eval_pipeline,
            )
        val_seconds = time.perf_counter() - val_started

        if scheduler is not None:
            scheduler.step()

        # The best checkpoint is selected on the configured val metric(s)
        # (training.best_metric, higher is better; several are averaged), not
        # val loss: the summed loss mixes objectness/cls/box terms and
        # routinely diverges from detection quality.
        score = _best_metric_score(config, val_map_summary)
        is_best = score is not None and (best_score is None or score > best_score)
        if is_best:
            best_score = score
            best_epoch = epoch
        if score is not None:
            epochs_without_improvement = 0 if is_best else epochs_without_improvement + 1
        # Early stopping: once the best metric hasn't improved for `patience`
        # *scored* epochs (val_interval > 1 skips epochs without scoring them),
        # stop — the best.pt checkpoint already holds the best epoch, so
        # continuing just overfits. Only active when a val set produced a score.
        patience = config.training.early_stopping_patience
        stop = patience is not None and score is not None and epochs_without_improvement >= patience

        epoch_summary = {
            "epoch": epoch,
            "train": train_summary,
            "val": val_summary,
            # Compact subset only: the full metrics dict (per_class etc.) would
            # bloat history.yaml and every checkpoint.
            "val_map": _compact_map_summary(val_map_summary),
            # What checkpoint selection tracked this epoch, so progress
            # displays can label the score without knowing the config.
            "best_metric": best_metric_name,
            "best_metric_score": score,
            "lr": _current_lr(optimizer),
            "is_best": is_best,
            # What this run needs on a GPU; the pool uses it to place a re-run.
            "peak_vram_mb": peak_vram_mb,
            # Throughput, for comparing GPU counts / accumulation / compression.
            "epoch_seconds": round(epoch_seconds, 3),
            "val_seconds": round(val_seconds, 3),
            "images_per_sec": (round(session_images / epoch_seconds, 3)
                               if epoch_seconds > 0 else None),
            "effective_batch": plan.effective_batch,
            "world_size": world,
            "sync_wait_share": epoch_stats.get("sync_wait_share"),
        }
        if world > 1:
            # Rank 0's verdict, so every rank checkpoints the same state and
            # stops together. The others wait here through its validation.
            decision = distributed.broadcast_obj({
                "summary": epoch_summary, "best_score": best_score, "best_epoch": best_epoch,
                "epochs_without_improvement": epochs_without_improvement, "stop": stop,
            } if main else None)
            epoch_summary = decision["summary"]
            best_score = decision["best_score"]
            best_epoch = decision["best_epoch"]
            epochs_without_improvement = decision["epochs_without_improvement"]
            stop = decision["stop"]
            score = epoch_summary["best_metric_score"]
            is_best = epoch_summary["is_best"]
        history.append(epoch_summary)

        checkpoint = {
            "epoch": epoch,
            "model_name": model_config.name,
            "model_config": _to_builtin(effective_model_config),
            "init_checkpoint": str(model_config.init_checkpoint) if model_config.init_checkpoint else None,
            "train_dataset": _to_builtin(train_dataset_config),
            "model_state_dict": adapter.model.state_dict(),
            "raw_model_state_dict": raw_state,
            "ema_updates": ema.updates if ema is not None else None,
            "global_step": step_state["global_step"],
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
            "best_score": best_score,
            "best_metric": best_metric_name,
            "history": history,
            "sampler_seed": sampler_seed,
            "effective_batch": plan.effective_batch,
            "world_size": world,
            "partial_epoch": None,
        }
        save_checkpoint(checkpoint, last_path, keep_previous=True)
        print(f"[train] Saved checkpoint: {last_path}")
        if is_best and main:
            # best.pt is a deployable/eval artifact: only the selected weights.
            best_checkpoint = {**checkpoint, "raw_model_state_dict": None}
            save_checkpoint(best_checkpoint, run_dir / "best.pt")
            print(f"[train] Saved new best checkpoint: {run_dir / 'best.pt'}")
        ema_swap.__exit__(None, None, None)

        if main:
            _write_yaml(run_dir / "history.yaml", _to_builtin(history))
        print(
            f"[train] Run {run_name} epoch {epoch} done: "
            f"train_loss={train_summary.get('loss')} "
            f"val_loss={val_summary.get('loss') if val_summary else None} "
            f"val_map50={val_map_summary.get('map50') if val_map_summary else None} "
            f"val_map50_95={val_map_summary.get('map50_95') if val_map_summary else None} "
            f"{best_metric_name}={score} "
            f"lr={_current_lr(optimizer)} best={is_best} "
            f"epoch_seconds={epoch_summary['epoch_seconds']} "
            f"images_per_sec={epoch_summary['images_per_sec']}"
        )

        if stop:
            print(
                f"[train] Run {run_name} early stopping at epoch {epoch}: no val "
                f"improvement for {epochs_without_improvement} scored epoch(s) "
                f"(best epoch {best_epoch}, best {best_metric_name}={best_score})"
            )
            break

    if evaluate_after_train and test_loader is not None and main:
        print(f"[train] Run {run_name}: running post-train test prediction")
        best_checkpoint = run_dir / "best.pt"
        if val_loader is not None and best_checkpoint.exists():
            print(f"[train] Loading best checkpoint for test: {best_checkpoint}")
            state = torch.load(best_checkpoint, map_location=device)
            adapter.model.load_state_dict(state["model_state_dict"])
        elif ema is not None:
            adapter.model.load_state_dict(ema.shadow)
        prediction_path = run_dir / "test_predictions.pt"
        test_metrics = predict_dataset(
            adapter,
            test_loader,
            device,
            prediction_path,
            config,
            num_classes=model_config.num_classes,
            prediction_classes=train_dataset_config.classes,
            target_classes=run.test_dataset.classes if run.test_dataset is not None else None,
            eval_classes=run.test_dataset.classes if run.test_dataset is not None else None,
            operating_nms_threshold=operating_nms_threshold,
            pipeline=eval_pipeline,
        )
    else:
        prediction_path = None
        test_metrics = None

    result = {
        "run_index": run.index,
        "model": model_config.name,
        "model_num_classes": model_config.num_classes,
        "train_dataset": train_dataset_config.name,
        "train_dataset_images": str(train_dataset_config.images),
        "train_dataset_labels": str(train_dataset_config.labels),
        "train_dataset_role": train_dataset_config.role,
        "run_name": run_name,
        "run_dir": str(run_dir),
        "init_checkpoint": str(model_config.init_checkpoint) if model_config.init_checkpoint else None,
        "best_epoch": best_epoch,
        "best_metric": best_metric_name,
        "best_score": best_score,
        "best_loss": _val_loss_at_epoch(history, best_epoch),
        "last_epoch": history[-1]["epoch"] if history else config.training.epochs,
        "last_train_loss": history[-1]["train"]["loss"] if history else None,
        "last_val_loss": history[-1]["val"]["loss"] if history and history[-1]["val"] else None,
        "best_checkpoint": str(run_dir / "best.pt") if best_epoch is not None else None,
        "last_checkpoint": str(run_dir / "last.pt"),
        "test_predictions": str(prediction_path) if prediction_path is not None else None,
        "test_metrics": test_metrics,
    }
    result_path = _own_path(run_dir, "result.yaml")
    _write_yaml(result_path, _to_builtin(result))
    print(f"[train] Run {run_name} complete: result={result_path}")
    return result


def train_one_epoch(
    adapter: Any,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: Optional[torch.amp.GradScaler],
    config: ExperimentConfig,
    device: torch.device,
    pipeline: Any = None,
    apply_transform: Optional[bool] = None,
    ema: Optional["ModelEMA"] = None,
    step_state: Optional[Dict[str, int]] = None,
    checkpoint_every_s: Optional[float] = None,
    on_checkpoint=None,
    resume_from: Optional[Dict[str, Any]] = None,
    plan: Optional[StepPlan] = None,
    ddp_model: Any = None,
    stats_out: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """One pass over ``loader``.

    ``on_checkpoint(batches_done, sums)`` (mid-epoch checkpoints): called at most
    every ``checkpoint_every_s`` between batches, and once more before stopping
    on SIGTERM (:class:`TrainingStopped`). ``resume_from`` is the
    ``partial_epoch`` of the checkpoint being resumed: its running sums carry on
    (the loader already skips the batches it covered).

    With a windowed ``plan`` (gradient accumulation and/or DDP through
    ``ddp_model``) the epoch runs in :func:`_train_windows` instead; without
    one, every micro-chunk is its own optimizer step, as it always was.
    """
    adapter.train()
    if step_state is None:
        step_state = {"global_step": 0}
    if plan is not None and plan.windowed:
        return _train_windows(
            adapter, loader, optimizer, scaler, config, device, pipeline, apply_transform,
            ema, step_state, checkpoint_every_s, on_checkpoint, resume_from, plan,
            ddp_model, stats_out if stats_out is not None else {},
        )
    warmup_steps = config.training.warmup_steps
    total_loss = 0.0
    total_images = 0
    loss_totals: Dict[str, float] = {}
    batches_done = 0
    if resume_from:
        sums = resume_from.get("sums") or {}
        total_loss = float(sums.get("total_loss") or 0.0)
        total_images = int(sums.get("total_images") or 0)
        loss_totals = dict(sums.get("loss_totals") or {})
        batches_done = int(resume_from.get("batches_done") or 0)
        _restore_rng(resume_from.get("rng"))
    last_save = time.monotonic()

    def sums_now() -> Dict[str, Any]:
        return {"total_loss": total_loss, "total_images": total_images,
                "loss_totals": dict(loss_totals)}

    transform, needs_detector, micro_bs = _chunking(config, apply_transform)

    batches = _batches(loader)
    try:
        for images, targets in batches:
            total_loss, total_images = _train_batch(
                adapter, images, targets, optimizer, scaler, config, device, pipeline,
                transform, needs_detector, micro_bs, ema, step_state, warmup_steps,
                total_loss, total_images, loss_totals,
            )
            batches_done += 1
            _raise_if_asked_to_stop(batches_done)
            if (on_checkpoint is not None and checkpoint_every_s
                    and time.monotonic() - last_save >= checkpoint_every_s):
                on_checkpoint(batches_done, sums_now())
                last_save = time.monotonic()
    except TrainingStopped:
        if on_checkpoint is not None:
            on_checkpoint(batches_done, sums_now())
        raise
    finally:
        batches.close()

    return _summarize_losses(total_loss, total_images, loss_totals)


def _chunking(config: ExperimentConfig, apply_transform: Optional[bool]):
    """``(transform, needs_detector, micro_bs)`` for a training epoch.

    A trainable pipeline turns each frame into several sub-frame samples
    (tiles, or person crops), so a loader batch expands into more (smaller)
    samples than batch_size. We re-chunk the expanded samples back into
    batch_size micro-batches to keep per-step memory in line with
    untransformed training. ``apply_transform`` lets a caller override the
    auto-detected default — used when ``loader`` already yields precomputed
    person crops (see crop_cache.build_crop_cache), so the loop doesn't crop
    them a second time.
    """
    if apply_transform is None:
        transform = config.pipeline is not None and config.pipeline.name in _TRAINABLE_PIPELINES
    else:
        transform = apply_transform
    needs_detector = config.pipeline is not None and _pipeline_needs_detector(config.pipeline)
    return transform, needs_detector, max(1, config.training.batch_size)


def _batches(loader):
    """``loader``'s batches; a loader that dies because the trainer is being
    stopped ends the epoch as a stop.

    Closing the generator (the epoch loops do, however they end) takes the
    loader's workers down at once. Train loader workers ignore SIGTERM (see
    ``data._train_worker_init``), so left to the traceback that still holds
    this generator they would only be reaped at interpreter exit, where they
    hold the process up until something SIGKILLs it.
    """
    iterator = iter(loader)
    try:
        while True:
            try:
                batch = next(iterator)
            except StopIteration:
                return
            except Exception:
                if _STOP.is_set():
                    raise TrainingStopped("stopped while loading a batch")
                raise
            yield batch
    finally:
        shutdown = getattr(iterator, "_shutdown_workers", None)
        if shutdown is not None:
            shutdown()


def _train_batch(adapter, images, targets, optimizer, scaler, config, device, pipeline,
                 transform, needs_detector, micro_bs, ema, step_state, warmup_steps,
                 total_loss, total_images, loss_totals):
    """Train on one loader batch, each micro-chunk its own optimizer step.
    Returns the updated ``(total_loss, total_images)``; ``loss_totals`` in place."""
    images, targets = _move_batch_to_device(images, targets, device)

    if transform:
        images, targets = _transform_train_batch(images, targets, config, pipeline)
        if not images:
            return total_loss, total_images  # nothing to train on (all background)

    for start, end in _chunk_ranges(len(images), micro_bs, avoid_singleton=needs_detector):
        chunk_images = images[start:end]
        chunk_targets = targets[start:end]
        optimizer.zero_grad(set_to_none=True)

        with _autocast_context(config, device, adapter):
            loss, loss_items = adapter.training_step(chunk_images, chunk_targets)

        _require_finite_loss(
            loss,
            loss_items,
            phase="training",
        )

        if scaler is not None:
            scaler.scale(loss).backward()
            if config.training.gradient_clip_norm is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    adapter.model.parameters(),
                    config.training.gradient_clip_norm,
                )
            with _warmup_lr(optimizer, step_state["global_step"], warmup_steps):
                scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if config.training.gradient_clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(
                    adapter.model.parameters(),
                    config.training.gradient_clip_norm,
                )
            with _warmup_lr(optimizer, step_state["global_step"], warmup_steps):
                optimizer.step()
        step_state["global_step"] += 1
        if ema is not None:
            ema.update(adapter.model)

        batch_size = len(chunk_images)
        total_loss += float(loss.detach().cpu()) * batch_size
        total_images += batch_size
        _accumulate_losses(loss_totals, loss_items, batch_size)

    return total_loss, total_images


def _train_windows(adapter, loader, optimizer, scaler, config, device, pipeline, apply_transform,
                   ema, step_state, checkpoint_every_s, on_checkpoint, resume_from,
                   plan: StepPlan, ddp_model, stats: Dict[str, Any]) -> Dict[str, Any]:
    """One epoch in which each optimizer step spans a window of
    ``plan.accumulate_steps`` loader batches on each of ``plan.world`` ranks.

    * Every chunk's backward runs under ``no_sync`` except the window's last,
      whose backward allreduces the accumulated gradients (DDP overlaps it with
      that backward). Without DDP there is nothing to sync.
    * Gradients accumulate as sums of per-chunk mean losses and become the mean
      over every chunk of every rank at the step, once the window's chunk count
      is known (tiling and crop filtering make it vary per batch and per rank,
      so it isn't before): "scale the loss by 1/(chunks in window)", applied
      after the fact and across ranks.
    * A rank whose window ends without a synced backward (its last batch had
      nothing to train on) runs one zero-weight synced backward on a cached
      chunk, so every rank still joins the allreduce.
    * The window end is the only point where the ranks agree on anything: the
      chunk counts, a stop or regroup request on any rank and rank 0's
      checkpoint clock travel in one small allreduce. Checkpoints and stops
      therefore always land on an optimizer step, on every rank at once.

    Under DDP the loss sums returned (and checkpointed) are the whole group's.
    """
    distributed_on = ddp_model is not None
    main = distributed.is_main()
    warmup_steps = config.training.warmup_steps
    transform, needs_detector, micro_bs = _chunking(config, apply_transform)
    sums: Dict[str, Any] = {"total_loss": 0.0, "total_images": 0, "loss_totals": {}}
    batches_done = 0
    if resume_from:
        batches_done = int(resume_from.get("batches_done") or 0)
        if main:  # the saved sums cover every rank: one rank carries them on
            saved = resume_from.get("sums") or {}
            sums = {"total_loss": float(saved.get("total_loss") or 0.0),
                    "total_images": int(saved.get("total_images") or 0),
                    "loss_totals": dict(saved.get("loss_totals") or {})}
        if not distributed_on:  # rank 0's RNG would make every rank augment alike
            _restore_rng(resume_from.get("rng"))

    timing = _SyncTiming(device) if distributed_on else None
    total = len(loader)
    seen = 0
    cached: List[Any] = [None]
    window_batches = 0
    window_chunks = 0
    synced = False
    session_images = 0
    boundary = (batches_done, _copy_sums(sums))
    last_save = time.monotonic()
    started = time.perf_counter()
    saved_at_stop = False
    optimizer.zero_grad(set_to_none=True)

    batches = _batches(loader)
    try:
        for images, targets in batches:
            seen += 1
            window_batches += 1
            closes = window_batches == plan.accumulate_steps or seen == total
            images, targets = _move_batch_to_device(images, targets, device)
            if transform:
                images, targets = _transform_train_batch(images, targets, config, pipeline)
            ranges = _chunk_ranges(len(images), micro_bs, avoid_singleton=needs_detector)
            for index, (start, end) in enumerate(ranges):
                sync = closes and index == len(ranges) - 1
                chunk = (images[start:end], targets[start:end])
                loss, loss_items = _window_chunk(
                    adapter, ddp_model, chunk, scaler, config, device, sync, timing)
                cached[0] = chunk
                synced = synced or sync
                window_chunks += 1
                count = end - start
                sums["total_loss"] += float(loss.detach().cpu()) * count
                sums["total_images"] += count
                _accumulate_losses(sums["loss_totals"], loss_items, count)
                session_images += count
            batches_done += 1
            if not closes:
                continue

            if distributed_on and not synced:
                _window_chunk(adapter, ddp_model, cached[0] or _blank_chunk(device), scaler,
                              config, device, True, timing, weight=0.0)
            due = (on_checkpoint is not None and checkpoint_every_s is not None
                   and time.monotonic() - last_save >= checkpoint_every_s)
            flags = [float(_STOP.is_set()), float(_REGROUP.is_set()),
                     float(due and main), float(window_chunks)]
            if distributed_on:
                agreed_at = time.perf_counter()
                flags = distributed.all_reduce_sum(flags)
                timing.agree_seconds += time.perf_counter() - agreed_at
            stop, regroup, due = flags[0] > 0, flags[1] > 0, flags[2] > 0
            step_chunks = int(round(flags[3]))
            if step_chunks:
                _window_step(adapter, optimizer, scaler, config, ema, step_state, warmup_steps,
                             grad_factor=plan.world / step_chunks)
            else:
                optimizer.zero_grad(set_to_none=True)  # nothing anywhere: no step
            window_batches = window_chunks = 0
            synced = False
            boundary = (batches_done, _copy_sums(sums))

            if (stop or regroup or due) and on_checkpoint is not None:
                on_checkpoint(batches_done, _group_sums(sums, distributed_on), collective=True)
                last_save = time.monotonic()
                saved_at_stop = stop or regroup
            if stop:
                raise TrainingStopped(f"stopped after {batches_done} batch(es)")
            if regroup:
                raise TrainingRegroup(f"stopped to regroup after {batches_done} batch(es)")
    except TrainingStopped:
        # A stop that did not come through the window-end agreement (this rank's
        # loader died to the signal): save as of the last optimizer step, on
        # this rank alone. Its loss sums are then only this rank's share.
        if not saved_at_stop and on_checkpoint is not None:
            on_checkpoint(boundary[0], boundary[1])
        raise
    finally:
        batches.close()

    elapsed = time.perf_counter() - started
    if distributed_on:
        wait = timing.wait_seconds()
        parts = distributed.all_gather_obj({
            "sums": sums, "images": session_images,
            "share": (wait / elapsed) if wait is not None and elapsed > 0 else None,
        })
        sums = _add_sums(part["sums"] for part in parts)
        session_images = sum(part["images"] for part in parts)
        shares = [part["share"] for part in parts if part["share"] is not None]
        stats["sync_wait_share"] = round(sum(shares) / len(shares), 4) if shares else None
        stats["sync"] = timing.describe()
    stats["session_images"] = session_images
    return _summarize_losses(sums["total_loss"], sums["total_images"], sums["loss_totals"])


def _window_chunk(adapter, ddp_model, chunk, scaler, config, device, sync, timing,
                  weight: Optional[float] = None):
    """Forward and backward of one chunk of a window; ``(loss, loss_items)``.

    DDP decides at forward time whether the backward will allreduce, so the
    whole chunk runs under ``no_sync`` unless it closes the window. The forward
    goes through the DDP wrapper (``adapter.forward_module``) only here, never
    during validation. ``weight=0.0``: a backward that adds nothing, only there
    to join the window's allreduce.
    """
    images, targets = chunk
    context = ddp_model.no_sync() if ddp_model is not None and not sync else nullcontext()
    with context:
        adapter.forward_module = ddp_model
        try:
            with _autocast_context(config, device, adapter):
                loss, loss_items = adapter.training_step(images, targets)
        finally:
            adapter.forward_module = None
        _require_finite_loss(loss, loss_items, phase="training")
        backward_loss = loss if weight is None else loss * weight
        if timing is not None:
            timing.drain()
            started = time.perf_counter()
        if scaler is not None:
            scaler.scale(backward_loss).backward()
        else:
            backward_loss.backward()
        if timing is not None:
            timing.drain()
            timing.add(sync, time.perf_counter() - started)
    return loss, loss_items


def _blank_chunk(device: torch.device):
    """Two empty frames: the stand-in for a zero-weight backward when this rank
    has not trained on a single chunk yet. Two, because BatchNorm cannot train
    on a batch of one."""
    images = [torch.zeros((3, 64, 64), device=device) for _ in range(2)]
    targets = [{"boxes": torch.zeros((0, 4), device=device),
                "labels": torch.zeros((0,), dtype=torch.long, device=device)}
               for _ in range(2)]
    return images, targets


def _window_step(adapter, optimizer, scaler, config, ema, step_state, warmup_steps,
                 grad_factor: float) -> None:
    """The optimizer step that closes a window. ``grad_factor`` turns the
    accumulated gradient (a sum over this window's chunks, averaged over the
    ranks by DDP) into the mean over every chunk of every rank."""
    if grad_factor != 1.0:
        grads = [param.grad for param in adapter.model.parameters() if param.grad is not None]
        if grads:
            torch._foreach_mul_(grads, grad_factor)
    clip = config.training.gradient_clip_norm
    if scaler is not None:
        if clip is not None:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(adapter.model.parameters(), clip)
        with _warmup_lr(optimizer, step_state["global_step"], warmup_steps):
            scaler.step(optimizer)
        scaler.update()
    else:
        if clip is not None:
            torch.nn.utils.clip_grad_norm_(adapter.model.parameters(), clip)
        with _warmup_lr(optimizer, step_state["global_step"], warmup_steps):
            optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    step_state["global_step"] += 1
    if ema is not None:
        ema.update(adapter.model)


class _SyncTiming:
    """Where a DDP epoch's time goes. Backward passes are timed with the GPU
    drained before and after, split into local (``no_sync``) and synced ones;
    the window-end agreement also absorbs any wait for a slower rank."""

    def __init__(self, device: torch.device):
        self.device = device
        self.local_seconds = 0.0
        self.local_count = 0
        self.synced_seconds = 0.0
        self.synced_count = 0
        self.agree_seconds = 0.0

    def drain(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def add(self, synced: bool, seconds: float) -> None:
        if synced:
            self.synced_seconds += seconds
            self.synced_count += 1
        else:
            self.local_seconds += seconds
            self.local_count += 1

    def wait_seconds(self) -> Optional[float]:
        """Time spent on synchronization: what the synced backwards took beyond
        a local one, plus the window-end agreement. Unknown when there was no
        local backward to compare with (accumulate_steps 1, no tiling)."""
        if not self.local_count:
            return None
        excess = self.synced_seconds - self.synced_count * self.local_seconds / self.local_count
        return max(0.0, excess) + self.agree_seconds

    def describe(self) -> Dict[str, Any]:
        return {
            "local_backward_s": round(self.local_seconds, 3), "local_backwards": self.local_count,
            "synced_backward_s": round(self.synced_seconds, 3),
            "synced_backwards": self.synced_count, "agree_s": round(self.agree_seconds, 3),
        }


def _copy_sums(sums: Dict[str, Any]) -> Dict[str, Any]:
    return {"total_loss": sums["total_loss"], "total_images": sums["total_images"],
            "loss_totals": dict(sums["loss_totals"])}


def _add_sums(parts) -> Dict[str, Any]:
    total: Dict[str, Any] = {"total_loss": 0.0, "total_images": 0, "loss_totals": {}}
    for part in parts:
        total["total_loss"] += part["total_loss"]
        total["total_images"] += part["total_images"]
        for name, value in part["loss_totals"].items():
            total["loss_totals"][name] = total["loss_totals"].get(name, 0.0) + value
    return total


def _group_sums(sums: Dict[str, Any], distributed_on: bool) -> Dict[str, Any]:
    """The whole group's loss sums (a collective under DDP)."""
    if not distributed_on:
        return _copy_sums(sums)
    return _add_sums(distributed.all_gather_obj(sums))


def _wrap_ddp(adapter: Any, device: torch.device, ddp_config: Any):
    """The DDP wrapper around ``adapter.model``, which itself stays the raw module.

    No SyncBatchNorm (it would sync on every forward and undo the accumulation
    on 1 GbE) and no buffer broadcast per forward: each rank keeps its own
    batch statistics, and rank 0's are copied over where all ranks checkpoint.
    """
    from torch.nn.parallel import DistributedDataParallel

    # Model builds can take very different times per machine (weight
    # downloads): line up on the long-timeout group before the first NCCL op.
    distributed.barrier()
    module = DistributedDataParallel(
        adapter.model,
        device_ids=[device.index] if device.type == "cuda" else None,
        broadcast_buffers=False,
        gradient_as_bucket_view=True,
        find_unused_parameters=ddp_config.find_unused_parameters,
        bucket_cap_mb=ddp_config.bucket_cap_mb,
    )
    compression = ddp_config.grad_compression
    if compression != "none":
        from torch.distributed.algorithms.ddp_comm_hooks import default_hooks, powerSGD_hook

        if compression == "bf16":
            module.register_comm_hook(None, default_hooks.bf16_compress_hook)
        elif compression == "fp16":
            module.register_comm_hook(None, default_hooks.fp16_compress_hook)
        else:
            state = powerSGD_hook.PowerSGDState(
                process_group=None,
                matrix_approximation_rank=ddp_config.powersgd_rank,
                start_powerSGD_iter=ddp_config.powersgd_start_iter,
            )
            module.register_comm_hook(state, powerSGD_hook.powerSGD_hook)
    return module


def _sync_from_main(model: torch.nn.Module, ema: Optional["ModelEMA"], *, params: bool) -> None:
    """Give every rank rank 0's BatchNorm statistics (DDP runs with
    ``broadcast_buffers=False``, so each rank keeps its own) and, with
    ``params``, its weights and EMA too. Called where all ranks checkpoint
    together, so every replica holds rank 0's state."""
    param_names = {name for name, _ in model.named_parameters()}
    tensors = [value for key, value in model.state_dict(keep_vars=True).items()
               if params or key not in param_names]
    if ema is not None:
        tensors += [value for key, value in ema.shadow.items()
                    if params or key not in param_names]
    distributed.broadcast_tensors(tensors)


def _device_name(device: torch.device) -> str:
    return torch.cuda.get_device_name(device) if device.type == "cuda" else device.type


#: Ranks > 0 of a DDP run keep their copy of last.pt and result.yaml here.
_REPLICA_DIRNAME = ".replica"


def _own_path(run_dir: Path, name: str) -> Path:
    """Rank 0 writes the run's files. Every other DDP rank keeps a replica of its
    checkpoint (identical: DDP keeps weights, optimizer state and EMA in step)
    under ``.replica`` on its own disk, so whichever machine survives a reset
    can carry the run on without a download."""
    return run_dir / name if distributed.is_main() else run_dir / _REPLICA_DIRNAME / name


@torch.no_grad()
def evaluate_loss(
    adapter: Any,
    loader: DataLoader,
    device: torch.device,
    config: ExperimentConfig,
    source_classes: Optional[Dict[int, str]] = None,
    model_classes: Optional[Dict[int, str]] = None,
    pipeline: Any = None,
    apply_transform: Optional[bool] = None,
) -> Dict[str, Any]:
    total_loss = 0.0
    total_images = 0
    loss_totals: Dict[str, float] = {}

    if apply_transform is None:
        transform = config.pipeline is not None and config.pipeline.name in _TRAINABLE_PIPELINES
    else:
        transform = apply_transform
    needs_detector = config.pipeline is not None and _pipeline_needs_detector(config.pipeline)
    micro_bs = max(1, config.evaluation.batch_size or config.training.batch_size)

    for images, targets in loader:
        images, targets = _move_batch_to_device(images, targets, device)
        targets = _remap_targets_to_model_classes(targets, source_classes, model_classes)
        if transform:
            images, targets = _transform_train_batch(images, targets, config, pipeline)
            if not images:
                continue

        for start, end in _chunk_ranges(len(images), micro_bs, avoid_singleton=needs_detector):
            chunk_images = images[start:end]
            chunk_targets = targets[start:end]
            loss_step = getattr(adapter, "validation_step", adapter.training_step)
            with _autocast_context(config, device, adapter):
                loss, loss_items = loss_step(chunk_images, chunk_targets)
            _require_finite_loss(
                loss,
                loss_items,
                phase="validation",
            )
            batch_size = len(chunk_images)
            total_loss += float(loss.detach().cpu()) * batch_size
            total_images += batch_size
            _accumulate_losses(loss_totals, loss_items, batch_size)

    return _summarize_losses(total_loss, total_images, loss_totals)


@torch.no_grad()
def evaluate_map(
    adapter: Any,
    loader: DataLoader,
    device: torch.device,
    config: ExperimentConfig,
    hard_images_path: Optional[str | Path] = None,
    prediction_classes: Optional[Dict[int, str]] = None,
    target_classes: Optional[Dict[int, str]] = None,
    operating_nms_threshold: Optional[float] = None,
    pipeline: Any = None,
) -> Dict[str, Any]:
    """Predict over a loader and compute detection metrics.

    Used for per-epoch validation so best-checkpoint selection and early
    stopping can track val mAP instead of val loss. When ``hard_images_path`` is
    supplied, it also refreshes the live ``val_hard_images.json`` viewer artifact.
    Predictions are remapped by class name onto ``target_classes``, mirroring
    ``predict_dataset``.
    """
    was_training = adapter.model.training
    adapter.eval()
    all_predictions = []
    all_targets = []
    records = []
    try:
        for images, targets in loader:
            images, targets = _move_batch_to_device(images, targets, device)
            predictions = _predict_with_config(
                adapter, images, config, pipeline=pipeline, targets=targets
            )
            _require_prediction_batch(images, targets, predictions, phase="validation")
            predictions = _apply_eval_nms(predictions, config)
            for target, prediction in zip(targets, predictions):
                prediction = prediction.detach().cpu()
                target_cpu = _target_to_cpu(target)
                all_predictions.append(prediction)
                all_targets.append(target_cpu)
                records.append(
                    {
                        "image_path": target.get("image_path"),
                        "label_path": target.get("label_path"),
                        "orig_size": _cpu_value(target.get("orig_size")),
                    }
                )
    finally:
        adapter.train(was_training)

    metrics = evaluate_detection(
        all_predictions,
        all_targets,
        iou_thresholds=config.evaluation.iou_thresholds,
        score_threshold=config.evaluation.score_threshold,
        map_score_threshold=config.evaluation.map_score_threshold,
        prediction_classes=prediction_classes,
        target_classes=target_classes,
        eval_classes=target_classes,
        operating_nms_threshold=operating_nms_threshold,
    )
    if config.training.selection:
        selection = selection_metrics.compute_selection_metrics(
            all_predictions,
            all_targets,
            [record.get("image_path") for record in records],
            config.training.selection,
            score_floor=config.evaluation.map_score_threshold or 0.001,
            operating_nms_threshold=operating_nms_threshold,
        )
        metrics.update(selection)
        print(f"[train] Selection metrics: {selection}")
    _print_eval_map_debug(
        metrics,
        all_predictions,
        all_targets,
        prediction_classes=prediction_classes,
        target_classes=target_classes,
    )
    if hard_images_path is not None:
        _write_hard_images(
            hard_images_path,
            all_predictions,
            all_targets,
            records,
            config=config,
            prediction_classes=prediction_classes,
            target_classes=target_classes,
            eval_classes=target_classes,
            operating_nms_threshold=operating_nms_threshold,
        )
    return metrics


@torch.no_grad()
def predict_dataset(
    adapter: Any,
    loader: DataLoader,
    device: torch.device,
    output_path: str | Path,
    config: Optional[ExperimentConfig] = None,
    num_classes: Optional[int] = None,
    prediction_classes: Optional[Dict[int, str]] = None,
    target_classes: Optional[Dict[int, str]] = None,
    eval_classes: Optional[Dict[int, str]] = None,
    operating_nms_threshold: Optional[float] = None,
    pipeline: Any = None,
    compute_metrics: bool = True,
    hard_images_top_k_fraction: Optional[float] = None,
    reuse: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Predict every image ``loader`` yields, save the records, and score them.

    ``reuse`` (``{image filename: earlier record}``, see :mod:`ml.eval_reuse`)
    lets a re-run skip the model for images already predicted: their stored
    predictions stand in, while targets are still read fresh from the loader so
    scoring is against today's labels. Ignored with a ``pipeline`` (its views
    are per-run state).
    """
    if pipeline is not None:
        reuse = None
    reused_count = 0
    adapter.eval()
    records = []
    all_predictions = []
    all_targets = []
    started_at = datetime.now(timezone.utc)
    start_perf = time.perf_counter()
    print(f"[train] Predicting dataset to: {output_path} (started {started_at.isoformat(timespec='seconds')})")
    scales = ScaleCache(adapter)
    for batch_index, (images, targets) in enumerate(loader, start=1):
        stored = [eval_reuse.lookup(reuse, target) for target in targets]
        todo = [i for i, prediction in enumerate(stored) if prediction is None]
        images, targets = _move_batch_to_device(images, targets, device)
        if pipeline is not None:
            pipeline.last_views = None
        predictions = list(stored)
        if todo:
            sub_images = [images[i] for i in todo]
            sub_targets = [targets[i] for i in todo]
            fresh = _predict_with_config(
                adapter, sub_images, config, pipeline=pipeline, targets=sub_targets
            )
            _require_prediction_batch(sub_images, sub_targets, fresh, phase="evaluation")
            fresh = _apply_eval_nms(fresh, config)
            for i, prediction in zip(todo, fresh):
                predictions[i] = prediction
        reused_count += len(images) - len(todo)
        print(f"[train] Predicted batch {batch_index}: images={len(images)}"
              + (f" reused={len(images) - len(todo)}" if reuse else ""))
        # What the model was shown of each frame and at what scale (see
        # input_geometry): the pipeline's tiles/crops, or the whole frame.
        if pipeline is not None:
            batch_views = getattr(pipeline, "last_views", None) or [None] * len(images)
        else:
            batch_views = [full_frame_view(scales, *image.shape[-2:]) for image in images]
        for target, prediction, views in zip(targets, predictions, batch_views):
            prediction = prediction.detach().cpu()
            target_cpu = _target_to_cpu(target)
            all_predictions.append(prediction)
            all_targets.append(target_cpu)
            records.append(
                {
                    "image_path": target.get("image_path"),
                    "label_path": target.get("label_path"),
                    "orig_size": _cpu_value(target.get("orig_size")),
                    "predictions": prediction,
                    "views": views,
                }
            )
    torch.save(records, output_path)
    print(f"[train] Saved predictions: {output_path} records={len(records)}"
          + (f" (reused {reused_count}, predicted {len(records) - reused_count})" if reuse else ""))
    reuse_stats = ({"reused_images": reused_count,
                    "predicted_images": len(records) - reused_count} if reuse else {})

    if not compute_metrics:
        return {
            "prediction_only": True,
            "evaluated_at": started_at.isoformat(timespec="seconds"),
            "eval_seconds": round(time.perf_counter() - start_perf, 3),
            **reuse_stats,
        }

    metrics = evaluate_detection(
        all_predictions,
        all_targets,
        iou_thresholds=config.evaluation.iou_thresholds if config is not None else None,
        score_threshold=config.evaluation.score_threshold if config is not None else 0.001,
        map_score_threshold=config.evaluation.map_score_threshold if config is not None else None,
        num_classes=num_classes,
        prediction_classes=prediction_classes,
        target_classes=target_classes,
        eval_classes=eval_classes,
        operating_nms_threshold=operating_nms_threshold,
    )
    # Stamp the run with wall-clock timing so downstream tooling can show when the
    # eval ran and how long it took, alongside the quality metrics.
    metrics["evaluated_at"] = started_at.isoformat(timespec="seconds")
    metrics["eval_seconds"] = round(time.perf_counter() - start_perf, 3)
    metrics.update(reuse_stats)
    print(
        f"[train] Metrics: map50={metrics.get('map50')} "
        f"map50_95={metrics.get('map50_95')} precision={metrics.get('precision')} "
        f"recall={metrics.get('recall')} eval_seconds={metrics.get('eval_seconds')}"
    )

    _write_hard_images(
        output_path,
        all_predictions,
        all_targets,
        records,
        config=config,
        prediction_classes=prediction_classes,
        target_classes=target_classes,
        eval_classes=eval_classes,
        operating_nms_threshold=operating_nms_threshold,
        top_k_fraction=hard_images_top_k_fraction,
    )
    _write_match_table(
        output_path,
        all_predictions,
        all_targets,
        records,
        config=config,
        num_classes=num_classes,
        prediction_classes=prediction_classes,
        target_classes=target_classes,
        eval_classes=eval_classes,
        operating_nms_threshold=operating_nms_threshold,
    )
    return metrics


def _write_hard_images(
    predictions_path: str | Path,
    all_predictions: List[torch.Tensor],
    all_targets: List[Dict[str, Any]],
    records: List[Dict[str, Any]],
    *,
    config: Optional[ExperimentConfig],
    prediction_classes: Optional[Dict[int, str]],
    target_classes: Optional[Dict[int, str]],
    eval_classes: Optional[Dict[int, str]],
    operating_nms_threshold: Optional[float] = None,
    top_k: int = 50,
    top_k_fraction: Optional[float] = None,
    iou_threshold: float = 0.5,
    score_threshold: Optional[float] = None,
    max_display_predictions: int = 20,
) -> None:
    """Persist the hardest images alongside the predictions file.

    Writes ``<split>_hard_images.json`` next to ``<split>_predictions.pt`` (self-contained:
    image paths + normalized boxes + class names), which the admin viewer renders. Guarded so
    a split with no ground truth is skipped and any failure never sinks the eval that already
    produced its metrics. Ranking uses the deployed operating confidence and NMS;
    AP's low-confidence collection floor remains exclusive to AP integration.

    How many images to keep: ``top_k_fraction`` (e.g. 0.10 for "worst 10%"), when
    given, wins over the fixed ``top_k`` count — see ``metrics.hard_images_top_k``.
    """
    if not all_targets or not any(int(target['labels'].numel()) for target in all_targets):
        print("[train] Skipping hard-images artifact: no ground-truth labels in split")
        return

    resolved_top_k = hard_images_top_k(
        len(all_targets), top_k=None if top_k_fraction is not None else top_k,
        fraction=top_k_fraction or 0.0,
    )

    if score_threshold is None:
        score_threshold = (
            config.evaluation.score_threshold
            if config is not None
            else 0.25
        )

    predictions_path = Path(predictions_path)
    if predictions_path.name.endswith("_predictions.pt"):
        out_name = predictions_path.name[: -len("_predictions.pt")] + "_hard_images.json"
    else:
        out_name = predictions_path.stem + "_hard_images.json"
    output_path = predictions_path.with_name(out_name)

    try:
        ranking_predictions = [
            apply_class_aware_nms(prediction, operating_nms_threshold)
            for prediction in all_predictions
        ]
        images = select_hard_images(
            ranking_predictions,
            all_targets,
            records,
            top_k=resolved_top_k,
            iou_threshold=iou_threshold,
            score_threshold=score_threshold,
            prediction_classes=prediction_classes,
            target_classes=target_classes,
            eval_classes=eval_classes,
            max_display_predictions=max_display_predictions,
        )
        payload = {
            "metric": HARD_IMAGE_METRIC,
            "metric_description": HARD_IMAGE_METRIC_DESCRIPTION,
            "iou_threshold": float(iou_threshold),
            "score_threshold": float(score_threshold),
            "operating_nms_threshold": (
                None if operating_nms_threshold is None else float(operating_nms_threshold)
            ),
            "max_display_predictions": int(max_display_predictions),
            "top_k": int(resolved_top_k),
            "top_k_fraction": top_k_fraction,
            "num_images_ranked": len(all_targets),
            "images": images,
        }
        _atomic_write_json(output_path, payload)
        print(f"[train] Saved hard images: {output_path} count={len(images)}")
    except Exception as exc:  # noqa: BLE001 - artifact is best-effort; never break the eval
        print(f"[train] WARNING: failed to write hard images ({output_path}): {exc}")


MATCH_TABLE_SUFFIX = "_matches.json"


def match_table_path(predictions_path: str | Path) -> Path:
    """``<split>_matches.json`` beside ``<split>_predictions.pt``.

    Same naming rule as the hard-images artifact, so an eval directory reads as
    one family: ``eval_predictions.pt`` / ``eval_hard_images.json`` /
    ``eval_matches.json``, and a chachak pipeline's ``predictions.pt`` gets
    ``predictions_matches.json``.
    """
    predictions_path = Path(predictions_path)
    if predictions_path.name.endswith("_predictions.pt"):
        stem = predictions_path.name[: -len("_predictions.pt")]
    else:
        stem = predictions_path.stem
    return predictions_path.with_name(stem + MATCH_TABLE_SUFFIX)


def _write_match_table(
    predictions_path: str | Path,
    all_predictions: List[torch.Tensor],
    all_targets: List[Dict[str, Any]],
    records: List[Dict[str, Any]],
    *,
    config: Optional[ExperimentConfig],
    num_classes: Optional[int] = None,
    prediction_classes: Optional[Dict[int, str]],
    target_classes: Optional[Dict[int, str]],
    eval_classes: Optional[Dict[int, str]],
    operating_nms_threshold: Optional[float] = None,
    iou_thresholds: Optional[List[float]] = None,
    score_threshold: Optional[float] = None,
    map_score_threshold: Optional[float] = None,
    image_views: Optional[List[Any]] = None,
) -> None:
    """Persist the per-detection match outcomes next to the predictions file.

    The artifact that makes sliced analytics possible: per-tag, per-class or
    per-anything metrics are computed from this table instead of from a second
    inference pass (see ``metrics.match_table``). Best-effort and last, exactly
    like the hard-images artifact — an eval that produced its metrics must not
    fail over an analytics extra.

    The arguments are forwarded verbatim from the same call that produced the
    headline metrics, so the table describes *that* evaluation. A consumer can
    therefore check itself: re-scoring the unfiltered table has to reproduce the
    stored map50, and if it doesn't, the consumer is wrong.
    """
    if not all_targets or not any(int(target['labels'].numel()) for target in all_targets):
        print("[train] Skipping match table: no ground-truth labels in split")
        return

    # Explicit thresholds win over the config's, for callers that have no
    # ExperimentConfig to hand (chachak's pipelines) — the same fallback
    # _write_hard_images uses. They must be whatever the accompanying
    # evaluate_detection call was given, or the table describes a different
    # evaluation than the metrics beside it.
    if iou_thresholds is None and config is not None:
        iou_thresholds = config.evaluation.iou_thresholds
    if score_threshold is None:
        score_threshold = config.evaluation.score_threshold if config is not None else 0.001
    if map_score_threshold is None and config is not None:
        map_score_threshold = config.evaluation.map_score_threshold

    output_path = match_table_path(predictions_path)
    try:
        table = match_table(
            all_predictions,
            all_targets,
            iou_thresholds=iou_thresholds,
            score_threshold=score_threshold,
            map_score_threshold=map_score_threshold,
            num_classes=num_classes,
            prediction_classes=prediction_classes,
            target_classes=target_classes,
            eval_classes=eval_classes,
            operating_nms_threshold=operating_nms_threshold,
            image_names=[record.get("image_path") for record in records],
            image_views=(image_views if image_views is not None
                         else [record.get("views") for record in records]),
        )
        _atomic_write_json(output_path, table)
        print(
            f"[train] Saved match table: {output_path} "
            f"gt={len(table['gt']['image'])} pred={len(table['pred']['image'])}"
        )
    except Exception as exc:  # noqa: BLE001 - artifact is best-effort; never break the eval
        print(f"[train] WARNING: failed to write match table ({output_path}): {exc}")


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    """Publish JSON atomically so live readers never observe a partial epoch."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            json.dump(payload, file, indent=2)
            file.write(chr(10))
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def _print_eval_map_debug(
    metrics: Dict[str, Any],
    predictions: List[torch.Tensor],
    targets: List[Dict[str, Any]],
    *,
    prediction_classes: Optional[Dict[int, str]],
    target_classes: Optional[Dict[int, str]],
) -> None:
    raw_predictions = int(sum(prediction.shape[0] for prediction in predictions if prediction is not None))
    max_score = None
    score_parts = [prediction[:, 4].detach().cpu() for prediction in predictions if prediction is not None and prediction.numel()]
    if score_parts:
        max_score = round(float(torch.cat(score_parts).max().item()), 4)
    target_count = int(sum(int(target["labels"].numel()) for target in targets))
    pred_names = {str(name) for name in (prediction_classes or {}).values()}
    target_names = {str(name) for name in (target_classes or {}).values()}
    common_names = sorted(pred_names & target_names)
    print(
        "[train] Val mAP debug: "
        f"raw_predictions={raw_predictions} "
        f"operating_predictions={metrics.get('num_predictions')} "
        f"targets={target_count} max_score={max_score} "
        f"eval_classes_with_gt={metrics.get('num_eval_classes_with_gt')}/"
        f"{metrics.get('num_eval_classes')} "
        f"class_name_overlap={len(common_names)}"
    )
    if prediction_classes is not None and target_classes is not None and len(common_names) < len(target_names):
        missing = sorted(target_names - pred_names)
        if missing:
            print(f"[train] Val mAP debug: target classes not predicted by this model: {missing}")


def _require_prediction_batch(images, targets, predictions, *, phase: str) -> None:
    image_count = len(images)
    target_count = len(targets)
    prediction_count = -1 if predictions is None else len(predictions)
    if image_count != target_count or prediction_count != image_count:
        raise RuntimeError(
            f"{phase} batch cardinality mismatch: images={image_count} "
            f"targets={target_count} predictions={prediction_count}"
        )


def _apply_eval_nms(
    predictions: List[torch.Tensor],
    config: Optional[ExperimentConfig],
) -> List[torch.Tensor]:
    threshold = None if config is None else config.evaluation.nms_threshold
    return [apply_class_aware_nms(prediction, threshold) for prediction in predictions]


def _predict_with_config(
    adapter: Any,
    images: List[torch.Tensor],
    config: Optional[ExperimentConfig],
    pipeline: Any = None,
    targets: Optional[List[Dict[str, Any]]] = None,
) -> List[torch.Tensor]:
    # When a chachak pipeline is attached, inference runs through it (tiling /
    # crop-around-people etc.) instead of a plain full-frame forward. It returns
    # one full-frame-normalized (N, 6) Friendy tensor per image — the same shape
    # adapter.predict yields — and already merges tile/crop duplicates.
    if pipeline is not None:
        return pipeline.process_batch(images, targets)

    if config is None:
        return adapter.predict(images)

    threshold = config.evaluation.map_score_threshold
    if threshold is None:
        threshold = config.evaluation.score_threshold
    return adapter.predict(images, score_threshold=threshold)


def build_optimizer(
    parameters: Iterable[Any],
    config: ExperimentConfig,
) -> torch.optim.Optimizer:
    """``parameters`` is ``model.parameters()`` or ``model.named_parameters()``;
    names are needed for ``optimizer.backbone_lr_mult``. Every param group
    carries an ``lr_mult`` so resume/extend can re-derive its lr."""
    optimizer_config = config.training.optimizer
    name = optimizer_config.name.lower()
    params = _optimizer_param_groups(list(parameters), optimizer_config)
    kwargs = dict(optimizer_config.params)

    if name == "adamw":
        return torch.optim.AdamW(
            params,
            lr=optimizer_config.lr,
            weight_decay=optimizer_config.weight_decay,
            **kwargs,
        )
    if name == "adam":
        return torch.optim.Adam(
            params,
            lr=optimizer_config.lr,
            weight_decay=optimizer_config.weight_decay,
            **kwargs,
        )
    if name == "sgd":
        kwargs.setdefault("momentum", 0.9)
        return torch.optim.SGD(
            params,
            lr=optimizer_config.lr,
            weight_decay=optimizer_config.weight_decay,
            **kwargs,
        )

    raise ValueError(f"Unsupported optimizer: {optimizer_config.name}")


def _optimizer_param_groups(parameters: List[Any], optimizer_config) -> List[Dict[str, Any]]:
    """Split params into [rest, backbone] groups when backbone_lr_mult is set.

    The rest goes first so ``_current_lr`` (group 0) keeps reporting the head
    lr. Without a multiplier, or without names, it is one group as before.
    """
    named = [item for item in parameters if isinstance(item, tuple)]
    plain = [item[1] if isinstance(item, tuple) else item for item in parameters]
    mult = optimizer_config.backbone_lr_mult
    if mult is None or mult == 1.0 or len(named) != len(parameters):
        if mult not in (None, 1.0):
            print("[train] WARNING: backbone_lr_mult needs named parameters; ignoring it.")
        return [{"params": plain, "lr_mult": 1.0}]

    backbone = [param for param_name, param in named if "backbone" in param_name]
    rest = [param for param_name, param in named if "backbone" not in param_name]
    if not backbone:
        print("[train] WARNING: backbone_lr_mult set but no parameter name contains 'backbone'.")
        return [{"params": plain, "lr_mult": 1.0}]
    print(
        f"[train] backbone_lr_mult={mult}: {len(backbone)} backbone tensors at "
        f"lr*{mult}, {len(rest)} other tensors at lr"
    )
    return [
        {"params": rest, "lr_mult": 1.0},
        {"params": backbone, "lr": optimizer_config.lr * mult, "lr_mult": mult},
    ]


@contextmanager
def _warmup_lr(optimizer: torch.optim.Optimizer, step: int, warmup_steps: int):
    """Scale every group's lr by the linear warmup factor for one step.

    Applied around the step and undone right after, so the epoch scheduler
    keeps owning the base lr (Paddle's LinearWarmup, start_factor 0.001).
    """
    if warmup_steps <= 0 or step >= warmup_steps:
        yield
        return
    factor = 0.001 + (1.0 - 0.001) * step / warmup_steps
    saved = [group["lr"] for group in optimizer.param_groups]
    for group in optimizer.param_groups:
        group["lr"] = group["lr"] * factor
    try:
        yield
    finally:
        for group, lr in zip(optimizer.param_groups, saved):
            group["lr"] = lr


class ModelEMA:
    """Exponential moving average of a model's state (RT-DETR's ModelEMA).

    The effective decay ramps up as ``decay * (1 - exp(-updates / warmups))``
    so the average follows the fast-moving early weights instead of being
    anchored to the initialization. Non-float buffers are copied as is.
    """

    def __init__(self, model: torch.nn.Module, decay: float, warmups: int = _EMA_WARMUPS):
        self.decay = decay
        self.warmups = warmups
        self.updates = 0
        self.shadow = {
            key: value.detach().clone() for key, value in model.state_dict().items()
        }

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        self.updates += 1
        decay = self.decay * (1.0 - math.exp(-self.updates / self.warmups))
        for key, value in model.state_dict().items():
            shadow = self.shadow[key]
            if value.dtype.is_floating_point:
                shadow.mul_(decay).add_(value.detach(), alpha=1.0 - decay)
            else:
                shadow.copy_(value)

    def load(self, state_dict: Mapping, updates: int) -> None:
        for key, value in state_dict.items():
            if key in self.shadow:
                self.shadow[key].copy_(value)
        self.updates = int(updates or 0)


class _ema_weights:
    """Swap a model to its EMA weights; ``__enter__`` returns the raw weights
    (``None`` when EMA is off, so the checkpoint field stays empty)."""

    def __init__(self, model: torch.nn.Module, ema: Optional[ModelEMA]):
        self.model = model
        self.ema = ema
        self.raw = None

    def __enter__(self):
        if self.ema is None:
            return None
        self.raw = {
            key: value.detach().clone() for key, value in self.model.state_dict().items()
        }
        self.model.load_state_dict(self.ema.shadow)
        return self.raw

    def __exit__(self, *exc):
        if self.raw is not None:
            self.model.load_state_dict(self.raw)
            self.raw = None
        return False


def _apply_augmentation_policy(adapter: Any, train_loader: DataLoader, config: ExperimentConfig, epoch: int) -> None:
    """Strong augmentations + multi-scale on until training.aug_stop_epoch."""
    stop = config.training.aug_stop_epoch
    strong = stop is None or epoch < stop
    found = set_strong_augmentations(train_loader, strong)
    if stop is not None and epoch == stop and found:
        print(f"[train] Epoch {epoch}: strong augmentations (photometric/zoom_out/iou_crop) off")
    if config.training.multi_scale and hasattr(adapter, "set_train_scales"):
        adapter.set_train_scales(config.training.multi_scale if strong else None)
        if stop is not None and epoch == stop:
            print(f"[train] Epoch {epoch}: multi-scale off, training at the fixed input size")


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    config: ExperimentConfig,
) -> Optional[torch.optim.lr_scheduler.LRScheduler]:
    scheduler_config = config.training.scheduler
    if scheduler_config.name is None:
        return None

    name = scheduler_config.name.lower()
    kwargs = dict(scheduler_config.params)
    if name in {"step", "step_lr", "steplr"}:
        kwargs.setdefault("step_size", 30)
        kwargs.setdefault("gamma", 0.1)
        return torch.optim.lr_scheduler.StepLR(optimizer, **kwargs)
    if name in {"multistep", "multi_step", "multi_step_lr", "multisteplr"}:
        kwargs.setdefault("milestones", [60, 80])
        kwargs.setdefault("gamma", 0.1)
        return torch.optim.lr_scheduler.MultiStepLR(optimizer, **kwargs)
    if name in {"cosine", "cosine_annealing", "cosine_annealing_lr"}:
        kwargs.setdefault("T_max", config.training.epochs)
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, **kwargs)
    if name in {"exponential", "exponential_lr"}:
        kwargs.setdefault("gamma", 0.95)
        return torch.optim.lr_scheduler.ExponentialLR(optimizer, **kwargs)

    raise ValueError(f"Unsupported scheduler: {scheduler_config.name}")


def save_checkpoint(checkpoint: Dict[str, Any], path: str | Path, *,
                    keep_previous: bool = False) -> None:
    """Write ``checkpoint`` atomically: a machine that resets mid-write never
    leaves a truncated file behind. ``keep_previous``: the file it replaces
    survives as ``<stem>.prev<suffix>`` — what a resume falls back on."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    with open(partial, "wb") as handle:
        torch.save(checkpoint, handle)
        handle.flush()
        os.fsync(handle.fileno())
    if keep_previous and path.exists():
        os.replace(path, _previous_path(path))
    os.replace(partial, path)
    _fsync_dir(path.parent)


def _previous_path(path: Path) -> Path:
    return path.with_name(f"{path.stem}.prev{path.suffix}")


def _fsync_dir(directory: Path) -> None:
    try:
        fd = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _load_resume_checkpoint(run_dir: Path, device) -> Tuple[Optional[Path], Optional[dict]]:
    """The checkpoint a resume starts from: the newest readable one, by
    :func:`_checkpoint_key`, among ``last.pt``, ``last.prev.pt`` and their DDP
    replicas under ``.replica``. ``last.prev.pt`` covers a crash between the two
    renames or a ``last.pt`` damaged some other way; a replica, a machine that
    was rank > 0 in the group before. ``(None, None)`` when there is none."""
    last = run_dir / "last.pt"
    replica = run_dir / _REPLICA_DIRNAME / "last.pt"
    found = []
    for order, candidate in enumerate((last, replica, _previous_path(last),
                                       _previous_path(replica))):
        if not candidate.exists():
            continue
        try:  # mmap: reads the small pickle, not the weights
            key = _checkpoint_key(torch.load(candidate, map_location="cpu", mmap=True))
        except Exception as exc:  # noqa: BLE001 - try the older one
            print(f"[train] WARNING: cannot read checkpoint {candidate}: {exc}")
            continue
        found.append((key, -order, candidate))
    for _key, _order, candidate in sorted(found, reverse=True):
        try:
            return candidate, torch.load(candidate, map_location=device)
        except Exception as exc:  # noqa: BLE001 - try the older one
            print(f"[train] WARNING: cannot read checkpoint {candidate}: {exc}")
    return None, None


def _checkpoint_key(state: Mapping) -> Tuple[int, int]:
    """How far a checkpoint got: ``(finished epochs, samples done of the next)``."""
    partial = state.get("partial_epoch") or {}
    return int(state.get("epoch") or 0), int(partial.get("samples_done") or 0)


def _agree_resume_checkpoint(run_dir: Path) -> Tuple[Any, Optional[dict]]:
    """Under DDP every rank must resume from the same state, and the machines
    may hold different ones (a machine that rejoins the run has an older
    replica). Each rank reads its own newest checkpoint, the newest by
    :func:`_checkpoint_key` wins, and a rank holding it sends it to the ones
    that don't: a few seconds on 1 GbE, and no copy of the files beforehand."""
    path, state = _load_resume_checkpoint(run_dir, torch.device("cpu"))
    key = _checkpoint_key(state) if state is not None else None
    keys = distributed.all_gather_obj(key)
    held = [found for found in keys if found is not None]
    if not held:
        return None, None
    newest = max(held)
    holders = [rank for rank, found in enumerate(keys) if found == newest]
    if len(holders) < len(keys):
        source = holders[0]
        received = distributed.broadcast_obj(
            state if distributed.rank() == source else None, src=source)
        if key != newest:
            print(f"[train] Resume: this rank had checkpoint {key}, taking the newest "
                  f"{newest} from rank {source}", flush=True)
            path, state = f"rank {source}'s newest checkpoint", received
    return path, state


def _rng_state() -> Dict[str, Any]:
    state = {"python": random.getstate(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng(state: Optional[Dict[str, Any]]) -> None:
    """Best effort: a resume on another GPU (or another count of them) keeps
    whatever cannot be restored at its fresh state."""
    if not state:
        return
    try:
        random.setstate(state["python"])
        torch.set_rng_state(state["torch"])
        if "cuda" in state and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["cuda"])
    except Exception as exc:  # noqa: BLE001
        print(f"[train] Note: RNG state not restored ({exc})")


def _move_batch_to_device(
    images: List[torch.Tensor],
    targets: List[Dict[str, Any]],
    device: torch.device,
) -> tuple[List[torch.Tensor], List[Dict[str, Any]]]:
    moved_images = [image.to(device, non_blocking=True) for image in images]
    moved_targets = []
    for target in targets:
        moved_targets.append(
            {
                key: value.to(device, non_blocking=True) if hasattr(value, "to") else value
                for key, value in target.items()
            }
        )
    return moved_images, moved_targets


def _remap_targets_to_model_classes(
    targets: List[Dict[str, Any]],
    source_classes: Optional[Dict[int, str]],
    model_classes: Optional[Dict[int, str]],
) -> List[Dict[str, Any]]:
    if source_classes is None or model_classes is None:
        return targets

    model_name_to_id = {str(name): int(class_id) for class_id, name in model_classes.items()}
    source_to_model_id = {
        int(source_id): model_name_to_id[str(source_name)]
        for source_id, source_name in source_classes.items()
        if str(source_name) in model_name_to_id
    }

    return [
        _remap_target_to_model_classes(target, source_to_model_id)
        for target in targets
    ]


def _remap_target_to_model_classes(
    target: Dict[str, Any],
    source_to_model_id: Dict[int, int],
) -> Dict[str, Any]:
    labels = target["labels"].long()
    if labels.numel() == 0:
        return target

    remapped_labels = torch.full_like(labels, fill_value=-1)
    for source_id, model_id in source_to_model_id.items():
        remapped_labels[labels == source_id] = int(model_id)

    keep = remapped_labels >= 0
    remapped_target = dict(target)
    remapped_target["labels"] = remapped_labels[keep]
    remapped_target["boxes"] = target["boxes"][keep]

    if "area" in target and torch.is_tensor(target["area"]):
        remapped_target["area"] = target["area"][keep]
    if "iscrowd" in target and torch.is_tensor(target["iscrowd"]):
        remapped_target["iscrowd"] = target["iscrowd"][keep]

    return remapped_target


def _dataset_cache_key(dataset_config: DatasetConfig) -> tuple:
    return (
        dataset_config.name,
        str(dataset_config.images),
        str(dataset_config.labels),
        dataset_config.role,
        tuple(sorted((dataset_config.augmentation or {}).items())),
    )


def _set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _build_grad_scaler(
    config: ExperimentConfig,
    device: torch.device,
    adapter: Any,
) -> Optional[torch.amp.GradScaler]:
    if not _amp_enabled(config, device, adapter):
        return None
    return torch.amp.GradScaler("cuda")


def _autocast_context(config: ExperimentConfig, device: torch.device, adapter: Any):
    enabled = _amp_enabled(config, device, adapter)
    return torch.amp.autocast(device_type=device.type, enabled=enabled)


def _amp_enabled(config: ExperimentConfig, device: torch.device, adapter: Any) -> bool:
    return (
        config.training.amp
        and device.type == "cuda"
        and getattr(adapter, "supports_amp", True)
    )


def _require_finite_loss(
    loss: torch.Tensor,
    loss_items: Dict[str, torch.Tensor],
    phase: str,
) -> None:
    if not torch.is_tensor(loss) or loss.numel() != 1:
        raise TypeError(
            f"{phase} loss must be a scalar tensor, got {type(loss).__name__} "
            f"with shape {getattr(loss, 'shape', None)}"
        )
    if bool(torch.isfinite(loss.detach()).all()):
        return

    nonfinite_items = [
        name
        for name, value in loss_items.items()
        if torch.is_tensor(value) and not bool(torch.isfinite(value.detach()).all())
    ]
    detail = f"; non-finite components: {', '.join(nonfinite_items)}" if nonfinite_items else ""
    raise FloatingPointError(f"Non-finite {phase} loss: {loss.detach().cpu().item()}{detail}")


def _accumulate_losses(
    loss_totals: Dict[str, float],
    loss_items: Dict[str, torch.Tensor],
    batch_size: int,
) -> None:
    for name, value in loss_items.items():
        if not torch.is_tensor(value):
            continue
        loss_totals[name] = loss_totals.get(name, 0.0) + float(value.detach().cpu()) * batch_size


def _summarize_losses(
    total_loss: float,
    total_images: int,
    loss_totals: Dict[str, float],
) -> Dict[str, Any]:
    if total_images == 0:
        return {"loss": None, "num_images": 0, "loss_items": {}}
    return {
        "loss": total_loss / total_images,
        "num_images": total_images,
        "loss_items": {
            name: value / total_images
            for name, value in sorted(loss_totals.items())
        },
    }


def _current_lr(optimizer: torch.optim.Optimizer) -> float:
    return float(optimizer.param_groups[0]["lr"])


def _write_yaml(path: str | Path, value: Any) -> None:
    """Atomic, like :func:`save_checkpoint`: a reader (or a reset) never sees
    half a file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    with open(partial, "w") as file:
        yaml.safe_dump(value, file, sort_keys=False)
        file.flush()
        os.fsync(file.fileno())
    os.replace(partial, path)


def _read_yaml(path: str | Path) -> Any:
    with open(path) as file:
        return yaml.safe_load(file)


def _best_epoch_from_history(history: List[Dict[str, Any]]) -> Optional[int]:
    best_epoch = None
    for entry in history:
        if entry.get("is_best"):
            best_epoch = entry.get("epoch", best_epoch)
    return best_epoch


def _epochs_since_best(history: List[Dict[str, Any]], best_epoch: Optional[int]) -> int:
    """Scored epochs after ``best_epoch`` — the resumed early-stopping counter."""
    if best_epoch is None:
        return 0
    return sum(
        1
        for entry in history
        if (entry.get("val_map") or entry.get("val")) is not None
        and entry.get("epoch", 0) > best_epoch
    )


def _val_loss_at_epoch(history: List[Dict[str, Any]], epoch: Optional[int]) -> Optional[float]:
    if epoch is None:
        return None
    for entry in history:
        if entry.get("epoch") == epoch and entry.get("val"):
            return entry["val"].get("loss")
    return None


def _compact_map_summary(metrics: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if metrics is None:
        return None
    keys = ("map50", "map50_95", "precision", "recall", "f1", "f1_confidence", "num_targets")
    compact = {key: metrics.get(key) for key in keys}
    # Only present with training.selection (ml/selection_metrics.py).
    for key in ("recall_at_fppi", "site_recall_at_fppi", "fppi_threshold"):
        if key in metrics:
            compact[key] = metrics[key]
    return compact


def _to_builtin(value: Any) -> Any:
    if is_dataclass(value):
        return _to_builtin(asdict(value))
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {key: _to_builtin(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_builtin(item) for item in value]
    return value


def _target_to_cpu(target: Dict[str, Any]) -> Dict[str, Any]:
    return {
        key: _cpu_value(value)
        for key, value in target.items()
    }


def _cpu_value(value: Any) -> Any:
    if torch.is_tensor(value):
        return value.detach().cpu()
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Friendy Chachkalica models from YAML config")
    parser.add_argument("config", help="Path to experiment YAML config")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip runs with a complete result.yaml and continue any run with a last.pt checkpoint from its next epoch",
    )
    args = parser.parse_args()
    results = train_from_config(args.config, resume=args.resume)
    print(yaml.safe_dump(_to_builtin(results), sort_keys=False))
    distributed.cleanup()


if __name__ == "__main__":
    main()
