"""Synchronous single-image inference for the interactive model preview.

The Django admin's "Preview model on selected dataset" viewer flips through a
dataset one image at a time and needs the model's predictions on *that* image
right now — not a batch eval job. These helpers run one image through either a
chachak pipeline or the raw adapter and return plain box dicts (normalized
center-xywh, ready to draw on a browser canvas). Class names come from the
checkpoint's training class space, exactly like the batch path.

Both entry points optionally *time themselves*: pass a dict as ``timings`` and
they fill in ``load_ms`` / ``infer_ms`` / ``format_ms`` for that one call. This
is what lets the dataset-inference runs in the Django admin report the model's
own frame cost rather than an HTTP round trip — see the ``/predict_image``
endpoint, which passes one through. Timing is opt-in because attributing stages
means synchronizing the GPU at each boundary, which perturbs what it measures;
with no dict passed, not a single sync is added.
"""

import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import torch

try:
    from .infer import _adapter_max_batch, predict_adapter
except ImportError:  # run as a flat script
    from infer import _adapter_max_batch, predict_adapter


def _sync(device) -> None:
    """Wait for the GPU to actually finish, so a stage time is not a queue time.

    A CUDA launch is asynchronous: without this, ``load_ms`` would measure how
    long it took to *enqueue* the copy and ``infer_ms`` would absorb it. Only
    called from the timing path (see the module docstring) — a no-op on CPU.
    """
    if torch.cuda.is_available() and "cuda" in str(getattr(device, "type", device)):
        torch.cuda.synchronize()


@contextmanager
def _stage(timings: Optional[Dict[str, float]], name: str, device):
    """Record ``name`` in ``timings`` (milliseconds), or do nothing at all."""
    if timings is None:
        yield
        return
    started = time.perf_counter()
    try:
        yield
    finally:
        _sync(device)
        timings[name] = (time.perf_counter() - started) * 1000.0


def _load_image_tensor(image_path: Union[str, Path], device) -> torch.Tensor:
    """Load an image into the CHW float[0,1] RGB tensor the adapters expect.

    Matches ``friendy_chachkalica/data.py`` so preview inference sees pixels
    identical to training/eval — but the permute/scale run *after* the transfer,
    so the copy carries uint8 instead of float32. A quarter of the bytes (25 MB
    rather than 100 MB for a 4K frame) and the per-pixel divide lands on the GPU
    instead of costing ~50 ms of host time.

    Bit-identical to doing it host-side, but only because the divisor is a tensor:
    uint8 -> float32 is exact (every uint8 is representable), and dividing by a
    tensor selects the correctly-rounded division kernel. Dividing by the plain
    literal ``255.0`` would not be — on CUDA torch lowers ``tensor / python_scalar``
    into a multiply by the reciprocal, and 1/255 is not representable in float32, so
    a handful of pixels come back one ULP off and detections can shift with them.
    ``trt_infer.postprocess_torch._divisors`` exists for the same reason.

    The returned tensor keeps the same non-contiguous CHW view of an HWC buffer the
    host-side version produced, since ``.float()`` preserves the input's strides.
    """
    return array_to_tensor(decode_rgb(image_path), device)


def decode_rgb(source) -> "np.ndarray":
    """An image file, or its encoded bytes, as the writable HWC uint8 RGB array
    :func:`_load_image_tensor` uploads.

    One decoder for both on purpose: the video evals encode each frame to a JPEG
    *in memory* and decode it here, which yields the very pixels writing that
    JPEG to disk and reading it back would — PIL is the decoder either way, and
    a file and its bytes decode identically. That is what keeps a batched,
    in-memory run bit-comparable with a per-frame, on-disk one. Thread-safe and
    GIL-releasing, so a pool of threads can decode frames while the GPU works.
    """
    import io

    import numpy as np
    from PIL import Image

    if isinstance(source, (bytes, bytearray, memoryview)):
        source = io.BytesIO(source)
    image = Image.open(source).convert("RGB")
    # .copy(): PIL exposes a read-only buffer, and torch.from_numpy needs a
    # writable one.
    return np.asarray(image).copy()


def array_to_tensor(array, device) -> torch.Tensor:
    """HWC uint8 RGB -> CHW float[0,1] on ``device``; see :func:`_load_image_tensor`."""
    tensor = torch.from_numpy(array).to(device)
    scale = torch.tensor(255.0, dtype=torch.float32, device=tensor.device)
    return tensor.permute(2, 0, 1).float() / scale


def _to_box_dicts(
    predictions: torch.Tensor,
    class_map: Optional[Dict[int, str]],
    keypoints: Optional[Any] = None,
) -> List[Dict[str, Any]]:
    """Turn a Friendy ``(N, 6)`` tensor into JSON-friendly box dicts.

    Columns are ``[x_center, y_center, width, height, confidence, class_id]``,
    all normalized to the frame (see ``friendy_chachkalica/formats.py``).

    ``keypoints``, when a pose arch supplied one, is an ``[N, K, 3]`` array of
    ``x, y, score`` joints row-matched to those predictions and normalized to
    the same frame — so box ``i`` gets a ``keypoints`` key holding *its*
    person's joints, in the same units as its own ``cx/cy/w/h``. The key is
    absent, not empty, for every model that has no joints: a consumer tells
    "this model does not do keypoints" from "it found nobody" by whether the key
    is there.
    """
    class_map = class_map or {}
    joints = None
    if keypoints is not None:
        joints = [person.tolist() if hasattr(person, "tolist") else list(person)
                  for person in keypoints]
    boxes: List[Dict[str, Any]] = []
    for index, row in enumerate(predictions.detach().cpu().tolist()):
        cx, cy, w, h, conf, class_id = row[:6]
        class_id = int(class_id)
        box = {
            "cx": cx,
            "cy": cy,
            "w": w,
            "h": h,
            "confidence": conf,
            "class_id": class_id,
            "class_name": class_map.get(class_id, str(class_id)),
        }
        # Guarded on the row count rather than trusted: the two come from one
        # threshold mask and should never disagree, and if they ever did, a
        # skeleton drawn on the wrong person is worse than no skeleton.
        if joints is not None and len(joints) == predictions.shape[0]:
            box["keypoints"] = joints[index]
        boxes.append(box)
    return boxes


def _predict_with_keypoints(adapter, image, score_threshold):
    """``(predictions, keypoints|None)`` for one image from any adapter.

    ``with_keypoints`` is an opt-in the ONNX and TensorRT adapters grew for pose
    archs; a trained-torch adapter (and any older one) has never heard of it.
    Asked of the signature rather than discovered by catching ``TypeError`` off
    the call, which is what ``predict_adapter`` does for ``score_threshold``: a
    ``TypeError`` raised *inside* an adapter that does support the keyword would
    be indistinguishable from one raised by rejecting it, and the fallback would
    then quietly re-run the model and drop the joints instead of failing.
    """
    import inspect

    try:
        supported = "with_keypoints" in inspect.signature(adapter.predict).parameters
    except (TypeError, ValueError):  # a callable without an introspectable signature
        supported = False
    if not supported:
        return predict_adapter(adapter, [image], score_threshold)[0], None
    return adapter.predict(
        [image], score_threshold=score_threshold, with_keypoints=True)[0]


def predict_one(
    pipeline,
    info: Dict[str, Any],
    image_path: Union[str, Path],
    device,
    score_threshold: Optional[float] = None,
    timings: Optional[Dict[str, float]] = None,
) -> List[Dict[str, Any]]:
    """Run one image through a built chachak ``pipeline`` and return box dicts.

    ``process_batch`` ignores its ``targets`` argument for inference (every
    concrete pipeline uses only the images), so a single empty target is passed.

    Pass a dict as ``timings`` to have the three stages timed into it; see the
    module docstring for why that is opt-in.
    """
    with _stage(timings, "load_ms", device):
        image = _load_image_tensor(image_path, device)
    with _stage(timings, "infer_ms", device):
        predictions = pipeline.process_batch([image], [{}])[0]
        if score_threshold is not None and predictions.numel():
            predictions = predictions[predictions[:, 4] >= score_threshold]
    with _stage(timings, "format_ms", device):
        boxes = _to_box_dicts(predictions, info.get("train_classes"))
    return boxes


def predict_one_raw(
    adapter,
    info: Dict[str, Any],
    image_path: Union[str, Path],
    device,
    score_threshold: Optional[float] = None,
    timings: Optional[Dict[str, float]] = None,
) -> List[Dict[str, Any]]:
    """Run one image directly through the raw ``adapter`` (no pipeline).

    Takes the same optional ``timings`` dict as :func:`predict_one`.

    A pose arch's joints come back on the boxes here (see
    :func:`_predict_with_keypoints`), which is the whole reason a raw bundle of
    one can be rendered as a skeleton. Only this entry point: the pipeline path
    tiles and crops and merges, and a keypoint array remapped through all of
    that is a question nobody has needed answered — a pose model runs whole-frame
    ``raw`` because that is what it is for.
    """
    with _stage(timings, "load_ms", device):
        image = _load_image_tensor(image_path, device)
    with _stage(timings, "infer_ms", device):
        predictions, keypoints = _predict_with_keypoints(
            adapter, image, score_threshold)
    with _stage(timings, "format_ms", device):
        boxes = _to_box_dicts(predictions, info.get("train_classes"), keypoints)
    return boxes


def _supports_keypoints(adapter) -> bool:
    import inspect

    try:
        return "with_keypoints" in inspect.signature(adapter.predict).parameters
    except (TypeError, ValueError):
        return False


def predict_many(
    kind: str,
    runtime,
    info: Dict[str, Any],
    images: List[torch.Tensor],
    score_threshold: Optional[float] = None,
) -> List[List[Dict[str, Any]]]:
    """Run several images in one go; one box-dict list per image, in order.

    The batched form of :func:`predict_one` (``kind == "pipeline"``) and
    :func:`predict_one_raw` (``kind == "raw"``) for callers that score a stream
    of frames — the video evals. Same boxes per image, same keypoint rule; the
    images ride through the model together instead of one call each. A raw
    adapter is fed at most its own ceiling per call (a TensorRT engine built
    with a batch-1 profile still works, one engine call per image — see
    ``infer._adapter_max_batch``); a pipeline chunks its tiles/crops itself by
    ``infer_batch_size``.
    """
    if not images:
        return []
    classes = info.get("train_classes")
    if kind != "raw":
        predictions = runtime.process_batch(list(images), [{} for _ in images])
        out = []
        for preds in predictions:
            if score_threshold is not None and preds.numel():
                preds = preds[preds[:, 4] >= score_threshold]
            out.append(_to_box_dicts(preds, classes))
        return out

    cap = _adapter_max_batch(runtime) or len(images)
    keypoints = _supports_keypoints(runtime)
    out = []
    for start in range(0, len(images), cap):
        chunk = list(images[start:start + cap])
        if keypoints:
            for preds, joints in runtime.predict(
                    chunk, score_threshold=score_threshold, with_keypoints=True):
                out.append(_to_box_dicts(preds, classes, joints))
        else:
            for preds in predict_adapter(runtime, chunk, score_threshold):
                out.append(_to_box_dicts(preds, classes))
    return out
