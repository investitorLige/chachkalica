"""Crop a training batch for person-crop pipelines (people_detect_first, batch_people).

When an experiment attaches a person-crop pipeline, the model is trained on the
same person crops it is validated/tested on: a person detector locates people in
each full frame, each person box is expanded and cropped, and the frame's
ground-truth boxes are re-mapped into every crop's local coordinates so each crop
becomes an independent training sample. Loss is then computed per crop inside the
adapter's ``training_step`` (the same differentiable path tiling uses).

The crop *windows* are produced by the chachak pipeline itself
(:meth:`chachak.pipeline.Pipeline.crop_regions`) — the exact code path used at
inference — so training and serving see identical crops. Re-mapping the
*targets* into those windows lives here because inference never needs it (the
eval pipeline predicts per crop and merges detections back to the frame; it does
not split labels).

Consequence worth noting: ground-truth objects that fall outside every detected
person crop are never presented to the model at train time. This mirrors
inference, where such objects are equally unreachable — the person detector's
recall is the ceiling for both regimes — but it does mean a person-crop pipeline
cannot learn objects the detector never frames.

``full_frame_fallback`` (the experiment's ``pipeline.full_frame_fallback``,
train split only) relaxes that for one case: a frame where the detector finds
*no* person at all is kept as a single whole-frame sample carrying all of its
labels, instead of contributing nothing. A frame with at least one person is
never doubled up with a whole-frame copy — it yields its person crops only, and
any labels outside every crop are discarded (the crops themselves are still
kept, labelled or not, as hard negatives).
"""

from typing import Any, Dict, Iterator, List, NamedTuple, Tuple

import torch

try:
    from .window_targets import remap_target_to_window
except ImportError:  # run as a flat script
    from window_targets import remap_target_to_window

# A cropped box is kept only if at least this fraction of its original area falls
# inside the person crop. Matches tiling's floor (tiling._MIN_VISIBLE_FRACTION)
# so both train-time transforms treat edge slivers identically.
_MIN_VISIBLE_FRACTION = 0.1


def _rescale_target_to_crop(
    target: Dict[str, Any], crop: torch.Tensor, crop_w: int, crop_h: int
) -> Dict[str, Any]:
    """Put ``target``'s boxes in the crop *tensor's* pixel space.

    ``pipeline.crop_regions`` reports every region's size in **frame** pixels, on
    purpose: that is the geometry both it and ``crop_cache`` remap by, and it must
    not track a resize. But a crop under ``detector.min_box_size`` whose frame is
    smaller than the floor is bilinearly upscaled
    (``chachak.boxes.upscale_crop_to_min_size``), so for that one case the tensor is
    larger than the region it covers — and ``remap_target_to_window`` has just
    written absolute boxes in region pixels. Training consumes both together (the
    torchvision archs read target boxes as pixels of the tensor they're given;
    ``RTDETRAdapter`` derives its own scale from the tensor's shape), so the boxes
    have to follow the tensor. A no-op when no upscale happened, which is the norm.
    """
    tensor_h, tensor_w = int(crop.shape[-2]), int(crop.shape[-1])
    if (tensor_w, tensor_h) == (crop_w, crop_h):
        return target

    scale_x, scale_y = tensor_w / crop_w, tensor_h / crop_h
    boxes = target["boxes"]
    scaled = boxes.clone()
    scaled[:, [0, 2]] *= scale_x
    scaled[:, [1, 3]] *= scale_y

    rescaled = dict(target)
    rescaled["boxes"] = scaled
    rescaled["area"] = (scaled[:, 2] - scaled[:, 0]) * (scaled[:, 3] - scaled[:, 1])
    orig_size = target.get("orig_size")
    if orig_size is not None:
        rescaled["orig_size"] = torch.tensor(
            [tensor_h, tensor_w], dtype=orig_size.dtype, device=orig_size.device
        )
    return rescaled


class FrameRegion(NamedTuple):
    """One training sample cut from a frame, plus where it came from."""

    crop: torch.Tensor
    target: Dict[str, Any]
    offset: Tuple[int, int]
    crop_size: Tuple[int, int]
    full_frame: bool


class FrameCrops(NamedTuple):
    """Everything one source frame contributed to a crop pass.

    ``person_boxes`` counts the detector's person regions (before any were
    skipped for holding only an object sliver); ``labels_dropped`` counts the
    frame's ground-truth boxes that made it into no sample at all — outside
    every person crop, or the whole frame's labels when it had no person and
    no fallback was asked for.
    """

    source_target: Dict[str, Any]
    frame_size: Tuple[int, int]
    person_boxes: int
    labels_total: int
    labels_dropped: int
    regions: List[FrameRegion]


def _label_count(target: Dict[str, Any]) -> int:
    boxes = target.get("boxes")
    return 0 if boxes is None else int(boxes.shape[0])


def _labels_outside_windows(
    target: Dict[str, Any], windows: List[Tuple[int, int, int, int]]
) -> int:
    """How many of ``target``'s boxes no window shows enough of to keep.

    Uses the same visibility floor as :func:`remap_target_to_window`, so a box
    counted here is exactly one that appears in no crop's target.
    """
    boxes = target.get("boxes")
    if boxes is None or boxes.numel() == 0:
        return 0
    if not windows:
        return int(boxes.shape[0])
    boxes = boxes.float()
    area = ((boxes[:, 2] - boxes[:, 0]).clamp(min=0)
            * (boxes[:, 3] - boxes[:, 1]).clamp(min=0)).clamp(min=1e-6)
    covered = torch.zeros(boxes.shape[0], dtype=torch.bool, device=boxes.device)
    for x0, y0, win_w, win_h in windows:
        inter_w = (boxes[:, 2].clamp(max=x0 + win_w) - boxes[:, 0].clamp(min=x0)).clamp(min=0)
        inter_h = (boxes[:, 3].clamp(max=y0 + win_h) - boxes[:, 1].clamp(min=y0)).clamp(min=0)
        covered |= (inter_w * inter_h / area) >= _MIN_VISIBLE_FRACTION
    return int((~covered).sum())


def crop_frames(
    images: List[torch.Tensor],
    targets: List[Dict[str, Any]],
    pipeline: Any,
    full_frame_fallback: bool = False,
) -> Iterator[FrameCrops]:
    """Yield one :class:`FrameCrops` per frame in a batch.

    The per-frame view behind :func:`crop_batch_regions`, for callers that also
    want to know what each frame lost (``crop_cache`` reports it so a run's
    crops can be reviewed before training). See the module docstring for
    ``full_frame_fallback``.
    """
    image_ids = [target.get("image_path") for target in targets]
    with torch.no_grad():
        regions_per_frame = pipeline.crop_regions(images, image_ids=image_ids)

    for image, regions, target in zip(images, regions_per_frame, targets):
        frame_w, frame_h = int(image.shape[-1]), int(image.shape[-2])
        labels_total = _label_count(target)

        if not regions and full_frame_fallback:
            whole = FrameRegion(image, target, (0, 0), (frame_w, frame_h), True)
            yield FrameCrops(target, (frame_w, frame_h), 0, labels_total, 0, [whole])
            continue

        kept: List[FrameRegion] = []
        windows: List[Tuple[int, int, int, int]] = []
        for crop, (x0, y0), (crop_w, crop_h) in regions:
            windows.append((x0, y0, crop_w, crop_h))
            new_target = remap_target_to_window(
                target, x0, y0, crop_w, crop_h, _MIN_VISIBLE_FRACTION
            )
            if new_target is None:
                continue
            new_target = _rescale_target_to_crop(new_target, crop, crop_w, crop_h)
            # `crop_size` stays the *frame*-pixel region — normalized coordinates are
            # what gets remapped back onto the frame, and those are invariant under
            # the upscale `_rescale_target_to_crop` just followed.
            kept.append(FrameRegion(crop, new_target, (x0, y0), (crop_w, crop_h), False))
        yield FrameCrops(
            target, (frame_w, frame_h), len(regions), labels_total,
            _labels_outside_windows(target, windows), kept,
        )


def crop_batch_regions(
    images: List[torch.Tensor],
    targets: List[Dict[str, Any]],
    pipeline: Any,
    full_frame_fallback: bool = False,
) -> Iterator[Tuple[torch.Tensor, Dict[str, Any], Dict[str, Any], Tuple[int, int], Tuple[int, int], Tuple[int, int]]]:
    """Yield one tuple per surviving person-crop region in a batch:
    ``(crop_chw, crop_target, source_target, offset_xy, crop_size, frame_size)``.

    ``crop_target`` is the frame's target re-mapped into the crop's local
    coordinates (:func:`window_targets.remap_target_to_window`) and then put in the
    crop tensor's own pixel space (:func:`_rescale_target_to_crop`, a no-op unless
    the crop was upscaled to clear the min-size floor); ``source_target``
    is the original, un-remapped frame target (carries ``image_path`` etc.).
    ``offset_xy``/``crop_size``/``frame_size`` are pixel geometry in the *source*
    frame — the exact bookkeeping needed to later remap a crop's boxes back onto
    the full frame (see ``crop_cache.remap_crop_boxes_to_frame``). Frames with no
    detected people yield nothing (or, with ``full_frame_fallback``, the whole
    frame as one region at offset ``(0, 0)``); crops containing only a tiny clipped object
    sliver are skipped, matching :func:`remap_target_to_window`'s own rule.

    Shared by :func:`crop_batch` (training/eval, which only needs the flat
    image/target lists) and :func:`crop_cache.build_crop_cache` (which also needs
    the geometry, to write a manifest for later full-frame remapping).
    """
    for frame in crop_frames(images, targets, pipeline, full_frame_fallback):
        for region in frame.regions:
            yield (region.crop, region.target, frame.source_target,
                   region.offset, region.crop_size, frame.frame_size)


def crop_batch(
    images: List[torch.Tensor],
    targets: List[Dict[str, Any]],
    pipeline: Any,
) -> Tuple[List[torch.Tensor], List[Dict[str, Any]]]:
    """Expand a batch of full frames into per-person-crop ``(image, target)`` samples.

    Person crops come from ``pipeline.crop_regions`` (run under ``no_grad``: it
    only forwards the frozen person detector, never the trained model), and each
    frame's targets are re-mapped per crop by
    :func:`window_targets.remap_target_to_window`. Frames with no detected people
    contribute nothing; crops containing only tiny clipped object slivers are
    ignored, while person crops with no ground-truth object are retained as
    background negatives. Returns flat lists suitable for feeding to an adapter's
    ``training_step`` (optionally re-chunked into micro-batches by the caller).
    """
    crop_images: List[torch.Tensor] = []
    crop_targets: List[Dict[str, Any]] = []
    for crop, new_target, _source_target, _offset, _crop_size, _frame_size in crop_batch_regions(
        images, targets, pipeline
    ):
        crop_images.append(crop)
        crop_targets.append(new_target)
    return crop_images, crop_targets
