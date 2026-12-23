"""HTTP client for the friendy_chachkalica trainer service.

The trainer runs in its own torch/CUDA environment behind the small FastAPI
service (``friendy_chachkalica/service.py``). We talk to it over HTTP, pointing it at
config YAMLs we wrote to the shared filesystem and reading back run liveness.
"""

import os

import requests

from training.models import TrainingSettings

TIMEOUT = 30


def base_url(ts: TrainingSettings | None = None) -> str:
    # In the unified docker-compose stack the trainer is reachable by its
    # service name; TRAINING_SERVICE_URL lets the deployment override the DB
    # setting without an admin edit. Falls back to TrainingSettings otherwise.
    env_url = os.getenv("TRAINING_SERVICE_URL")
    if env_url:
        return env_url.rstrip("/")
    ts = ts or TrainingSettings.load()
    return ts.service_base_url.rstrip("/")


def _target(obj=None, ts: TrainingSettings | None = None) -> tuple[str, dict]:
    """``(base url, headers)`` for the trainer that owns ``obj``.

    A run/eval with a ``node`` runs on that build node: a full node forwards the
    trainer's own job API under ``/fc`` (``buildnode/compute.py``), so every call
    below — launch, poll, stop — works the same there; only the address and the
    node's bearer token differ. Everything else is the local trainer.
    """
    node = getattr(obj, "node", None) if obj is not None else None
    if node is not None:
        from training.services.buildnode import _headers

        return f"{node.api_url}/fc", _headers(node)
    return base_url(ts), {}


def health(ts: TrainingSettings | None = None, timeout: float = TIMEOUT) -> dict:
    resp = requests.get(f"{base_url(ts)}/health", timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def launch(run, resume: bool = False, crop_only: bool = False,
           ts: TrainingSettings | None = None) -> dict:
    """Ask the service to start training ``run`` from its generated config.

    ``crop_only`` runs just the person-crop stage (``run.py --crop-only``): the
    trainer builds the crop cache under ``output_dir`` and exits without
    training, so the crops can be reviewed first (see ``services.crop_review``).
    """
    payload = {"run_id": run.pk, "config_path": run.config_yaml_path, "resume": resume}
    if crop_only:
        payload["crop_only"] = True
    url, headers = _target(run, ts)
    resp = requests.post(f"{url}/train", json=payload, headers=headers, timeout=TIMEOUT)
    resp.raise_for_status()
    return resp.json()


def fetch_status(run, ts: TrainingSettings | None = None) -> dict:
    """Return the service's view of ``run``.

    A 404 means the service has no record (e.g. it was restarted) — reported as
    ``{"status": "unknown"}`` so the caller can fall back to the shared
    filesystem (a finished run leaves run_summary.yaml behind).
    """
    url, headers = _target(run, ts)
    resp = requests.get(f"{url}/runs/{run.pk}", headers=headers, timeout=TIMEOUT)
    if resp.status_code == 404:
        return {"status": "unknown"}
    resp.raise_for_status()
    return resp.json()


def stop(run, grace: float = 25.0, ts: TrainingSettings | None = None) -> dict:
    """Ask the service to gracefully stop ``run``'s training process.

    ``grace`` is how long the trainer gets between SIGTERM and SIGKILL: enough to
    finish the batch in hand and write a mid-epoch checkpoint, so a pause loses
    nothing.

    A 404 means the service has no record of the run (never launched, or the
    service was restarted) — reported as ``{"status": "unknown"}`` so a kill can
    proceed to clean up the DB/filesystem regardless.
    """
    url, headers = _target(run, ts)
    resp = requests.post(
        f"{url}/runs/{run.pk}/stop", params={"grace": grace}, headers=headers, timeout=TIMEOUT
    )
    if resp.status_code == 404:
        return {"status": "unknown"}
    resp.raise_for_status()
    return resp.json()


def launch_eval(eval_run, ts: TrainingSettings | None = None) -> dict:
    """Ask the service to evaluate a trained model from its generated request."""
    payload = {"eval_id": eval_run.pk, "request_path": eval_run.request_yaml_path}
    url, headers = _target(eval_run, ts)
    resp = requests.post(f"{url}/eval", json=payload, headers=headers, timeout=TIMEOUT)
    resp.raise_for_status()
    return resp.json()


def fetch_eval_status(eval_run, ts: TrainingSettings | None = None) -> dict:
    url, headers = _target(eval_run, ts)
    resp = requests.get(f"{url}/evals/{eval_run.pk}", headers=headers, timeout=TIMEOUT)
    if resp.status_code == 404:
        return {"status": "unknown"}
    resp.raise_for_status()
    return resp.json()


def launch_measures(run_id: int, request_path: str) -> dict:
    """Start a box-measure pass (person size, posture) in the trainer."""
    response = requests.post(
        f"{base_url()}/measures",
        json={"measures_id": run_id, "request_path": str(request_path)},
        timeout=TIMEOUT,
    )
    response.raise_for_status()
    return response.json()


def fetch_measures_status(run_id: int) -> dict:
    response = requests.get(f"{base_url()}/measures/{run_id}", timeout=TIMEOUT)
    if response.status_code == 404:
        return {"status": "unknown"}
    response.raise_for_status()
    return response.json()


def launch_pipeline(pe, ts: TrainingSettings | None = None) -> dict:
    """Ask the service to run a chachak pipeline eval from its generated request."""
    payload = {"pipeline_id": pe.pk, "request_path": pe.request_yaml_path}
    url, headers = _target(pe, ts)
    resp = requests.post(f"{url}/pipeline", json=payload, headers=headers, timeout=TIMEOUT)
    resp.raise_for_status()
    return resp.json()


def fetch_pipeline_status(pe, ts: TrainingSettings | None = None) -> dict:
    url, headers = _target(pe, ts)
    resp = requests.get(f"{url}/pipelines/{pe.pk}", headers=headers, timeout=TIMEOUT)
    if resp.status_code == 404:
        return {"status": "unknown"}
    resp.raise_for_status()
    return resp.json()


def launch_video_eval(run, request_path: str) -> dict:
    """Start a video eval's frame loop as one job — build nodes only (a local video
    eval calls /predict_image per frame from the worker; see videos.services.video_eval)."""
    url, headers = _target(run)
    resp = requests.post(f"{url}/video_eval",
                         json={"video_eval_id": run.pk, "request_path": str(request_path)},
                         headers=headers, timeout=TIMEOUT)
    resp.raise_for_status()
    return resp.json()


def fetch_video_eval_status(run) -> dict:
    url, headers = _target(run)
    resp = requests.get(f"{url}/video_evals/{run.pk}", headers=headers, timeout=TIMEOUT)
    if resp.status_code == 404:
        return {"status": "unknown"}
    resp.raise_for_status()
    return resp.json()


def stop_video_eval(run) -> dict:
    url, headers = _target(run)
    resp = requests.post(f"{url}/video_evals/{run.pk}/stop", headers=headers, timeout=TIMEOUT)
    if resp.status_code == 404:
        return {"status": "unknown"}
    resp.raise_for_status()
    return resp.json()


# First predict call for a model loads it into GPU memory; allow well past the
# short module TIMEOUT. Warm calls return in well under a second.
PREDICT_TIMEOUT = 180


def predict_image(payload: dict, ts: TrainingSettings | None = None) -> dict:
    """Run one image through a trained model synchronously; return
    ``{boxes, classes, timings}``.

    Used by the interactive model preview, video/camera inference and the dataset
    inference runs — the service keeps the model warm, so only the first request
    per model/pipeline pays the load cost.

    ``timings`` is what the trainer measured around its own inference call:
    ``total_ms`` always, plus a ``load_ms``/``infer_ms``/``format_ms`` split when
    the payload asks for it (``stage_timings: True``; it costs a GPU sync per
    stage boundary, so it is opt-in). **The key is absent on an older trainer
    service** — a caller that reports speed must fall back to its own clock and
    say which one it used, rather than presenting a round trip as the model's
    frame time.
    """
    resp = requests.post(
        f"{base_url(ts)}/predict_image", json=payload, timeout=PREDICT_TIMEOUT)
    if resp.status_code >= 400:
        detail = resp.text
        try:
            body = resp.json()
        except ValueError:
            body = None
        if isinstance(body, dict) and body.get("detail"):
            detail = str(body["detail"])
        raise RuntimeError(
            f"trainer /predict_image returned HTTP {resp.status_code}: {detail}"
        )
    return resp.json()


def predict_images(payload: dict, image_paths: list[str],
                   ts: TrainingSettings | None = None) -> list[list[dict]]:
    """Run a batch of images through the warm model; one box list per image.

    ``payload`` is the ``/predict_image`` body minus ``image_path``. The trainer
    decodes each file exactly as ``/predict_image`` would and sends them through
    the model together (the local video eval's frame batches).
    """
    body = {k: v for k, v in payload.items() if k != "image_path"}
    resp = requests.post(f"{base_url(ts)}/predict_images",
                         json={**body, "image_paths": list(image_paths)},
                         timeout=PREDICT_TIMEOUT)
    if resp.status_code >= 400:
        detail = resp.text
        try:
            body = resp.json()
        except ValueError:
            body = None
        if isinstance(body, dict) and body.get("detail"):
            detail = str(body["detail"])
        raise RuntimeError(
            f"trainer /predict_images returned HTTP {resp.status_code}: {detail}")
    boxes = resp.json().get("boxes") or []
    if len(boxes) != len(image_paths):
        raise RuntimeError(f"trainer /predict_images answered {len(boxes)} of "
                           f"{len(image_paths)} images")
    return boxes


# Promoting predictions to labels reads a predictions.pt + a checkpoint and writes
# YOLO .txt files — file work, but a large predictions set is not instant.
PROMOTE_TIMEOUT = 600


def promote_labels(payload: dict, ts: TrainingSettings | None = None) -> dict:
    """Write a run's predictions into a dataset's source labels via the trainer.

    Synchronous (like ``export_onnx``): the trainer reads the ``*_predictions.pt``
    in its own torch env, remaps classes by name, backs up existing labels, and
    writes the new ``labels/*.txt`` on the shared filesystem, returning a summary.
    """
    resp = requests.post(
        f"{base_url(ts)}/promote_labels", json=payload, timeout=PROMOTE_TIMEOUT)
    if resp.status_code >= 400:
        detail = resp.text
        try:
            body = resp.json()
        except ValueError:
            body = None
        if isinstance(body, dict) and body.get("detail"):
            detail = str(body["detail"])
        raise RuntimeError(
            f"trainer /promote_labels returned HTTP {resp.status_code}: {detail}"
        )
    return resp.json()


def build_match_table(payload: dict, ts: TrainingSettings | None = None) -> dict:
    """Rebuild an eval's match table in the trainer, from predictions it already has.

    Synchronous like ``promote_labels`` and for the same reason: the trainer
    torch.loads the ``*_predictions.pt`` and re-reads the label files, but
    loads no model and touches no GPU, so it does not queue behind a training
    job. Shares ``PROMOTE_TIMEOUT`` — both are bounded by reading one large
    predictions file off the shared filesystem.
    """
    resp = requests.post(
        f"{base_url(ts)}/match_table", json=payload, timeout=PROMOTE_TIMEOUT)
    if resp.status_code >= 400:
        detail = resp.text
        try:
            body = resp.json()
        except ValueError:
            body = None
        if isinstance(body, dict) and body.get("detail"):
            detail = str(body["detail"])
        raise RuntimeError(
            f"trainer /match_table returned HTTP {resp.status_code}: {detail}"
        )
    return resp.json()


# A checkpoint_info call only torch.loads the checkpoint (no model build, no
# export) — cheap, but still a shared-filesystem read, so give it a bit more
# than the short module TIMEOUT rather than reusing EXPORT_TIMEOUT.
INSPECT_TIMEOUT = 60


def inspect_checkpoint(checkpoint_path, ts: TrainingSettings | None = None) -> dict:
    """``{"arch", "trained_size", "fp16_trusted", "batch_aware"}`` for a
    checkpoint, without exporting anything.

    ``trained_size`` is ``[H, W]`` or ``None`` (Faster R-CNN/RetinaNet train at
    variable input size, so there is no single size to report). Used to prefill
    the export forms' static input size.

    ``fp16_trusted`` is False for an arch whose fp16 engine does not reproduce its
    fp32 output (currently ecdet). ``build_engine`` already floors ``auto`` to fp32
    for those, but the TRT export form names a precision explicitly and so bypasses
    that floor — this flag is what lets the form default to fp32 instead. Callers
    should treat a missing key as True: an older trainer service does not send it.

    ``batch_aware`` is False for an arch whose engine only ever decodes correctly
    at batch 1 (its exported graph carries no real batch axis). The TRT export
    form uses it to decide whether to offer a batch profile above 1 at all.
    Callers should treat a missing key as False: an older trainer service does
    not send it, and assuming batch-safety it never claimed would be the wrong
    direction to guess.
    """
    payload = {"checkpoint_path": str(checkpoint_path)}
    resp = requests.post(
        f"{base_url(ts)}/checkpoint_info", json=payload, timeout=INSPECT_TIMEOUT)
    if resp.status_code >= 400:
        detail = resp.text
        try:
            body = resp.json()
        except ValueError:
            body = None
        if isinstance(body, dict) and body.get("detail"):
            detail = str(body["detail"])
        raise RuntimeError(
            f"trainer /checkpoint_info returned HTTP {resp.status_code}: {detail}"
        )
    return resp.json()


# ONNX export rebuilds the model and traces it — well past the short module
# TIMEOUT, especially for the DETR-family archs.
EXPORT_TIMEOUT = 600


def export_onnx(checkpoint_path, onnx_path, ts: TrainingSettings | None = None) -> dict:
    """Export one ``.pt`` to ``onnx_path`` + ``.meta.json`` via the trainer service.

    Returns ``{"onnx_path", "meta_path"}`` (the paths the service actually wrote).
    Synchronous: the service traces the model in its own torch env and returns
    once the files are on the shared filesystem.
    """
    payload = {"checkpoint_path": str(checkpoint_path), "onnx_path": str(onnx_path)}
    resp = requests.post(
        f"{base_url(ts)}/export_onnx", json=payload, timeout=EXPORT_TIMEOUT)
    if resp.status_code >= 400:
        detail = resp.text
        try:
            body = resp.json()
        except ValueError:
            body = None
        if isinstance(body, dict) and body.get("detail"):
            detail = str(body["detail"])
        raise RuntimeError(
            f"trainer /export_onnx returned HTTP {resp.status_code}: {detail}"
        )
    return resp.json()


def export_trt_onnx(checkpoint_path, onnx_path, ts: TrainingSettings | None = None) -> dict:
    """Export one ``.pt`` as a TensorRT-READY ONNX via the trainer service.

    Returns ``{"onnx_path", "meta_path", "arch", "prepared"}``. ``prepared`` is
    True when the arch needed its baked NMS replaced with an ``EfficientNMS_TRT``
    node (yolox, retinanet, fasterrcnn) and False when its standard export already
    compiles (rtdetr, rfdetr, ecdet, dfine) — the remote build passes that flag through so
    the node knows which kind of graph it received.

    This is what makes an EfficientNMS arch buildable on a remote node at all: the
    re-export runs off the torch model, so it can only happen here. CPU-only, like
    :func:`export_onnx` — it shares that timeout and does not touch the GPU.
    """
    payload = {"checkpoint_path": str(checkpoint_path), "onnx_path": str(onnx_path)}
    resp = requests.post(
        f"{base_url(ts)}/export_trt_onnx", json=payload, timeout=EXPORT_TIMEOUT)
    if resp.status_code >= 400:
        detail = resp.text
        try:
            body = resp.json()
        except ValueError:
            body = None
        if isinstance(body, dict) and body.get("detail"):
            detail = str(body["detail"])
        raise RuntimeError(
            f"trainer /export_trt_onnx returned HTTP {resp.status_code}: {detail}"
        )
    return resp.json()


# Building a TensorRT engine (optimize + compile the ONNX graph for the GPU) can
# take several minutes — well past the ONNX export timeout.
TRT_BUILD_TIMEOUT = 1800


def export_trt(
    checkpoint_path, engine_path, precision: str = "fp16",
    input_hw: tuple[int, int] | None = None,
    min_batch: int = 1, opt_batch: int = 1, max_batch: int = 1,
    ts: TrainingSettings | None = None,
) -> dict:
    """Build a TensorRT engine from one ``.pt`` via the trainer service.

    Returns ``{"engine_path", "meta_path", "provenance_path", "precision"}`` — the
    ``precision`` is what the engine ACTUALLY built at (an fp16 request can fall back to
    fp32). Synchronous: the service ensures the ONNX exists, compiles the engine on the
    GPU in its own env, and returns once the files are on the shared filesystem. Unlike
    ``export_onnx``, this uses the GPU and contends with active training.

    ``input_hw`` (H, W), when given, pins a STATIC engine profile (min==opt==max) — the
    way to get FP16 on Faster R-CNN, whose graph only compiles FP16 at a fixed size.

    ``min_batch``/``opt_batch``/``max_batch`` default to 1 (today's behavior). Passing
    ``max_batch > 1`` for an arch that isn't batch-aware (see ``inspect_checkpoint``'s
    ``batch_aware`` flag) makes the service's ``build_engine`` call raise — it is not
    silently clamped here, so the caller sees why the build was rejected.
    """
    payload = {
        "checkpoint_path": str(checkpoint_path),
        "engine_path": str(engine_path),
        "precision": str(precision),
        "min_batch": int(min_batch),
        "opt_batch": int(opt_batch),
        "max_batch": int(max_batch),
    }
    if input_hw is not None:
        payload["input_hw"] = [int(input_hw[0]), int(input_hw[1])]
    resp = requests.post(
        f"{base_url(ts)}/export_trt", json=payload, timeout=TRT_BUILD_TIMEOUT)
    if resp.status_code >= 400:
        detail = resp.text
        try:
            body = resp.json()
        except ValueError:
            body = None
        if isinstance(body, dict) and body.get("detail"):
            detail = str(body["detail"])
        raise RuntimeError(
            f"trainer /export_trt returned HTTP {resp.status_code}: {detail}"
        )
    return resp.json()


# Bundling can export the person detector from scratch (an ONNX trace, maybe
# also a TRT build) on top of assembling the manifest/runtime/infer.py, so it
# gets the wider of the two export timeouts.
BUNDLE_TIMEOUT = TRT_BUILD_TIMEOUT


def export_bundle(
    request: dict, output_dir, *,
    fmt: str = "onnx", conf: float | None = None, precision: str = "auto",
    overwrite: bool = True, gpu_infer: bool = False,
    ts: TrainingSettings | None = None,
) -> dict:
    """Bundle an already-exported artifact as a self-contained pipeline.

    ``request`` is a chachak pipeline request dict (see
    ``chachak.bundle_export.cli.ExportBundleRequest``'s docstring in the
    trainer service) with ``model_checkpoint`` pointing at the artifact just
    exported by :func:`export_onnx` / :func:`export_trt`. Returns
    ``{"bundle_dir": ...}``. Synchronous, like the other export calls.
    """
    payload = {
        "request": request,
        "output_dir": str(output_dir),
        "fmt": fmt,
        "conf": conf,
        "precision": precision,
        "overwrite": overwrite,
        "gpu_infer": gpu_infer,
    }
    resp = requests.post(
        f"{base_url(ts)}/export_bundle", json=payload, timeout=BUNDLE_TIMEOUT)
    if resp.status_code >= 400:
        detail = resp.text
        try:
            body = resp.json()
        except ValueError:
            body = None
        if isinstance(body, dict) and body.get("detail"):
            detail = str(body["detail"])
        raise RuntimeError(
            f"trainer /export_bundle returned HTTP {resp.status_code}: {detail}"
        )
    return resp.json()


def launch_benchmark(benchmark, ts: TrainingSettings | None = None) -> dict:
    """Ask the service to benchmark one exported bundle.

    Asynchronous, unlike the export calls: a sweep with warmup plus three timing
    passes and a stage pass per cell runs for minutes, so the trainer tracks it as a
    subprocess and :mod:`benchmarks.jobs` polls it — the same shape as ``/train``.

    ``benchmark`` is a ``benchmarks.models.BundleBenchmark``; it is passed rather than
    unpacked so the payload stays in one place next to the endpoint's request model.
    """
    payload = {
        "benchmark_id": benchmark.pk,
        "bundle_dir": str(benchmark.absolute_bundle_dir()),
        "images": benchmark.resolved_images_path(),
        "output_dir": benchmark.output_dir or benchmark.resolved_output_dir(),
        "max_images": benchmark.max_images or None,
        "batch_sizes": benchmark.batch_sizes,
        "concurrency": benchmark.concurrency,
        "warmup": benchmark.warmup,
        "calls": benchmark.calls,
        "min_duration_s": benchmark.min_duration_s,
        "measure_stages": benchmark.measure_stages,
        "skip_bare_model": benchmark.skip_bare_model,
        "profile_nsys": benchmark.profile_nsys,
        "fmt": benchmark.fmt or None,
    }
    resp = requests.post(f"{base_url(ts)}/benchmark_bundle", json=payload, timeout=TIMEOUT)
    if resp.status_code >= 400:
        detail = resp.text
        try:
            body = resp.json()
        except ValueError:
            body = None
        if isinstance(body, dict) and body.get("detail"):
            detail = str(body["detail"])
        raise RuntimeError(
            f"trainer /benchmark_bundle returned HTTP {resp.status_code}: {detail}"
        )
    return resp.json()


def fetch_benchmark_status(benchmark, ts: TrainingSettings | None = None) -> dict:
    """The service's view of a benchmark run.

    A 404 means the service has no record — it was restarted mid-run — reported as
    ``{"status": "unknown"}`` so the poller can fall back to looking for the result
    file on the shared mount rather than hanging at "running" forever.
    """
    resp = requests.get(f"{base_url(ts)}/benchmarks/{benchmark.pk}", timeout=TIMEOUT)
    if resp.status_code == 404:
        return {"status": "unknown"}
    resp.raise_for_status()
    return resp.json()


def stop_benchmark(benchmark, grace: float = 10.0,
                   ts: TrainingSettings | None = None) -> dict:
    resp = requests.post(
        f"{base_url(ts)}/benchmarks/{benchmark.pk}/stop",
        params={"grace": grace}, timeout=TIMEOUT,
    )
    if resp.status_code == 404:
        return {"status": "unknown"}
    resp.raise_for_status()
    return resp.json()
