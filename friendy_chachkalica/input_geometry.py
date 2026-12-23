"""How big a frame region is once it reaches the model: its *views*.

A 36-pixel pistol in a 1920x1080 frame is a 12-pixel pistol to a model that
letterboxes to 640, and a 30-pixel one to the same model run on a person crop.
What a detector can resolve is decided by the pixels it is given, not by the
pixels on disk, so "recall against box size" read off the source frame is a
curve of the wrong variable whenever the eval resizes, tiles or crops.

So an eval records, per image, every region the model was actually run on and
the scale it was resized by:

    [x0, y0, x1, y1, sx, sy]

``x0..y1`` in the frame's own pixels; ``sx``/``sy`` take one frame pixel to
model-input pixels along each axis (they differ under a stretch resize). A
plain full-frame eval has one view, the whole frame. A tiling pipeline has one
per tile, a person-crop pipeline one per crop, and a frame with no crops has
none -- which is itself the finding "this box was never shown to the model".

The scale is asked of the adapter rather than re-derived here, because every
architecture resizes differently (letterbox, stretch, longest-side cap,
torchvision's min/max side) and a second copy of those rules would drift from
the first. An adapter that cannot say returns ``None``, and the eval records no
views at all rather than a guessed one.
"""

from __future__ import annotations

from typing import Any, Optional

import torch


def _probe_resize(adapter: Any, height: int, width: int) -> Optional[tuple[float, float]]:
    """``(sy, sx)`` from the adapter's own ``_resize_image_with_scale``.

    Run on a ``meta`` tensor: it carries a shape and no storage, so the
    interpolation is shape arithmetic and costs nothing however large the
    frame. A CPU tensor is the fallback for an adapter whose resize touches
    something meta tensors cannot do.
    """
    resize = getattr(adapter, "_resize_image_with_scale", None)
    if resize is None:
        return None
    for device in ("meta", "cpu"):
        try:
            _resized, scale_y, scale_x = resize(torch.empty((3, height, width), device=device))
            return float(scale_y), float(scale_x)
        except Exception:  # noqa: BLE001 - an unprobeable adapter just records no views
            continue
    return None


def _rcnn_scale(adapter: Any, height: int, width: int) -> Optional[tuple[float, float]]:
    """torchvision's GeneralizedRCNNTransform: short side to ``min_size``,
    capped so the long side stays within ``max_size`` -- the one scale
    ``_resize_image_and_masks`` computes in eval mode."""
    transform = getattr(getattr(adapter, "model", None), "transform", None)
    if transform is None or not hasattr(transform, "min_size"):
        return None
    min_size = float(transform.min_size[-1])
    max_size = float(transform.max_size)
    short, long = float(min(height, width)), float(max(height, width))
    if short <= 0:
        return None
    scale = min(min_size / short, max_size / long)
    return scale, scale


def _plan_scale(adapter: Any, height: int, width: int) -> Optional[tuple[float, float]]:
    """An exported model's scale, from the same plan its preprocessing runs."""
    meta = getattr(adapter, "meta", None)
    if meta is None or not hasattr(meta, "input"):
        return None
    try:
        from onnx_infer.preprocess import plan_preprocess
    except ImportError:
        return None
    plan = plan_preprocess(int(height), int(width), meta)
    return float(plan.transform.scale_y), float(plan.transform.scale_x)


def input_scale(adapter: Any, height: int, width: int) -> Optional[tuple[float, float]]:
    """``(sy, sx)``: model-input pixels per source pixel for a ``height x width``
    input, or ``None`` when this adapter cannot say.

    An adapter may define ``input_scale(height, width)`` itself; that wins.
    """
    if height <= 0 or width <= 0:
        return None
    own = getattr(adapter, "input_scale", None)
    if callable(own):
        try:
            scale = own(int(height), int(width))
        except Exception:  # noqa: BLE001
            scale = None
        return None if scale is None else (float(scale[0]), float(scale[1]))
    for probe in (_probe_resize, _rcnn_scale, _plan_scale):
        scale = probe(adapter, int(height), int(width))
        if scale is not None:
            return scale
    return None


class ScaleCache:
    """:func:`input_scale` memoized per input size.

    A dataset has a handful of frame sizes and a crop pipeline a few hundred
    crop sizes; probing each once is the whole cost.
    """

    def __init__(self, adapter: Any) -> None:
        self.adapter = adapter
        self._known: dict[tuple[int, int], Optional[tuple[float, float]]] = {}

    def __call__(self, height: int, width: int) -> Optional[tuple[float, float]]:
        key = (int(height), int(width))
        if key not in self._known:
            self._known[key] = input_scale(self.adapter, *key)
        return self._known[key]


def full_frame_view(scales: ScaleCache, height: int, width: int) -> Optional[list]:
    """The one view of a plain full-frame forward pass, or ``None``."""
    scale = scales(height, width)
    if scale is None:
        return None
    scale_y, scale_x = scale
    return [[0.0, 0.0, float(width), float(height), round(scale_x, 6), round(scale_y, 6)]]


def region_view(scales: ScaleCache, offset, region_wh, tensor_hw) -> Optional[list]:
    """One tile's or crop's view.

    ``region_wh`` is the region's extent in frame pixels; ``tensor_hw`` the
    size of the tensor actually handed to the model, which differs when a crop
    was upscaled to a minimum size first. The two resizes compose.
    """
    region_w, region_h = float(region_wh[0]), float(region_wh[1])
    tensor_h, tensor_w = int(tensor_hw[0]), int(tensor_hw[1])
    if region_w <= 0 or region_h <= 0:
        return None
    scale = scales(tensor_h, tensor_w)
    if scale is None:
        return None
    scale_y, scale_x = scale
    x0, y0 = float(offset[0]), float(offset[1])
    return [x0, y0, x0 + region_w, y0 + region_h,
            round(scale_x * tensor_w / region_w, 6),
            round(scale_y * tensor_h / region_h, 6)]
