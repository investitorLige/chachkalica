"""Child processes that own the trainer service's in-request GPU work.

A CUDA context, once a process creates one, stays until that process exits:
``torch.cuda.empty_cache()`` hands back the allocator's blocks but never the
context itself (~500 MB on the 4090). Training, eval and pipelines already run
as subprocesses for exactly that reason; this module does the same for the
endpoints that used to touch CUDA inside the uvicorn process:

* ``serve`` — the warm model behind ``/predict_image``. One worker serves one
  ``_predict_key``; a different key replaces the worker, and ``/unload_predict``
  or the idle reaper end it, giving the GPU back to exactly nothing.
* ``run_once`` — one TensorRT engine build (``/export_trt``) or bundle export
  (``/export_bundle``, which can compile an engine too), in a process that
  exits when the call does.

``serve`` protocol over the pipe, one message each way per image:

* in:  ``(image_path, stage_timings)``, or ``None`` to exit. ``image_path``
  may be a *list* of paths (``/predict_images``): they go through the model as
  one batch and ``boxes`` comes back as one list per path, in order.
* out: ``("ok", boxes, classes, total_ms, stages)``, or ``("refused", message,
  exiting)`` (a ValueError: the request is wrong, answered as HTTP 400) /
  ``("error", message, exiting)``. A failed load replies with ``exiting=True``
  and exits, so its context goes with it.
"""

from __future__ import annotations

import faulthandler
import logging
import sys
import time
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent


def _build_predict_runtime(req, device) -> dict:
    """Load the model (raw adapter or full chachak pipeline) for ``req``."""
    from chachak.config import pipeline_config_from_dict
    from chachak.infer import load_checkpoint_adapter
    from chachak.run import build_pipeline_runtime

    if req.pipeline == "raw":
        adapter, info = load_checkpoint_adapter(req.model_checkpoint, device)
        return {"kind": "raw", "obj": adapter, "info": info}

    # chachak's PipelineConfig requires images/labels/output_dir/classes, but the
    # single-image predict path never touches the dataloader and reads class
    # names from the checkpoint — so these are harmless placeholders.
    raw = {
        "pipeline": req.pipeline,
        "model_checkpoint": req.model_checkpoint,
        "images": ".",
        "labels": ".",
        "output_dir": ".",
        "classes": ["_"],
        "device": req.device,
    }
    if req.score_threshold is not None:
        raw["score_threshold"] = req.score_threshold
    if req.detector_checkpoint:
        detector: dict = {"checkpoint": req.detector_checkpoint}
        if req.detector_expand_ratio is not None:
            detector["expand_ratio"] = req.detector_expand_ratio
        if req.detector_min_box_size is not None:
            detector["min_box_size"] = req.detector_min_box_size
        if req.detector_min_person_box_area is not None:
            detector["min_person_box_area"] = req.detector_min_person_box_area
        raw["detector"] = detector
    tiling: dict = {}
    if req.tile_size_px:
        tiling["tile_size_px"] = req.tile_size_px
    if req.tile_width_pct:
        tiling["tile_width_pct"] = req.tile_width_pct
    if req.tile_height_pct:
        tiling["tile_height_pct"] = req.tile_height_pct
    if req.overlap is not None:
        tiling["overlap"] = req.overlap
    if tiling:
        raw["tiling"] = tiling
    if req.merge_nms_iou is not None:
        raw["merge_nms_iou"] = req.merge_nms_iou
    if req.chain:
        raw["chain"] = list(req.chain)

    config = pipeline_config_from_dict(raw, HERE.parent)
    pipeline, info = build_pipeline_runtime(config, device)
    return {"kind": "pipeline", "obj": pipeline, "info": info}


def serve(conn, req_dict: dict) -> None:
    faulthandler.enable()
    logging.basicConfig(level=logging.INFO)
    log = logging.getLogger("fc.predict")
    root = str(HERE.parent)
    if root not in sys.path:
        sys.path.insert(0, root)

    from chachak._friendy import resolve_device
    from chachak.preview import (array_to_tensor, decode_rgb, predict_many, predict_one,
                                 predict_one_raw)

    req = SimpleNamespace(**req_dict)
    try:
        device = resolve_device(req.device)
        entry = _build_predict_runtime(req, device)
    except ValueError as exc:
        log.warning("predict model load rejected: %s", exc)
        conn.send(("refused", str(exc), True))
        return
    except Exception as exc:  # noqa: BLE001
        log.exception("predict model load failed: %s", exc)
        conn.send(("error", f"{type(exc).__name__}: {exc}", True))
        return
    log.info("predict worker loaded %s (%s) on %s",
             req.model_checkpoint, req.pipeline, device)
    predict = predict_one_raw if entry["kind"] == "raw" else predict_one

    while True:
        try:
            msg = conn.recv()
        except EOFError:  # the service went away
            return
        if msg is None:
            return
        image_path, stage_timings = msg
        if isinstance(image_path, (list, tuple)):
            try:
                started = time.perf_counter()
                images = [array_to_tensor(decode_rgb(p), device) for p in image_path]
                boxes = predict_many(entry["kind"], entry["obj"], entry["info"], images,
                                     req.score_threshold)
                total_ms = (time.perf_counter() - started) * 1000.0
            except ValueError as exc:
                conn.send(("refused", str(exc), False))
                continue
            except Exception as exc:  # noqa: BLE001
                log.exception("batch predict failed: %s", exc)
                conn.send(("error", f"{type(exc).__name__}: {exc}", False))
                continue
            conn.send(("ok", boxes, entry["info"].get("train_classes", {}), total_ms, None))
            continue
        try:
            # Timed around the call itself, once the runtime is warm — so a
            # caller measuring frame cost gets the frame and not the model load.
            # The last thing every path does is move predictions to the host,
            # which synchronizes.
            stages: dict = {} if stage_timings else None
            started = time.perf_counter()
            boxes = predict(entry["obj"], entry["info"], Path(image_path),
                            device, req.score_threshold, timings=stages)
            total_ms = (time.perf_counter() - started) * 1000.0
        except ValueError as exc:
            conn.send(("refused", str(exc), False))
            continue
        except Exception as exc:  # noqa: BLE001
            log.exception("predict failed: %s", exc)
            conn.send(("error", f"{type(exc).__name__}: {exc}", False))
            continue
        conn.send(("ok", boxes, entry["info"].get("train_classes", {}), total_ms, stages))


def build_trt(*args, **kwargs) -> str:
    from ml.trt_export.cli import build_engine

    return str(build_engine(*args, **kwargs))


def export_bundle(request: dict, output_dir: str, **kwargs) -> tuple:
    from chachak.bundle_export.cli import export_bundle_for_config
    from chachak.config import pipeline_config_from_dict

    config = pipeline_config_from_dict(dict(request), HERE.parent)
    bundle_dir = export_bundle_for_config(config, output_dir, **kwargs)
    return str(bundle_dir), str(config.model_checkpoint)


def run_once(conn, name: str, args: tuple, kwargs: dict) -> None:
    """Run ``globals()[name](*args, **kwargs)``, send back how it went, then exit.

    Replies ``("ok", result)``, ``("refused", message)`` (ValueError,
    FileNotFoundError, SystemExit — the request is wrong: HTTP 400),
    ``("unavailable", message)`` (TensorRT not installed: 501) or
    ``("error", message)``.
    """
    faulthandler.enable()
    logging.basicConfig(level=logging.INFO)
    root = str(HERE.parent)
    if root not in sys.path:
        sys.path.insert(0, root)
    try:
        conn.send(("ok", globals()[name](*args, **kwargs)))
    except (ValueError, FileNotFoundError, SystemExit) as exc:
        conn.send(("refused", str(exc)))
    except ModuleNotFoundError as exc:  # tensorrt not installed in this env
        conn.send(("unavailable", str(exc)))
    except Exception as exc:  # noqa: BLE001
        logging.getLogger("fc.export").exception("%s failed: %s", name, exc)
        conn.send(("error", f"{type(exc).__name__}: {exc}"))
