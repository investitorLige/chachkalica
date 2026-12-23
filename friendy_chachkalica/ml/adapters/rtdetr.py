import os
from dataclasses import dataclass
from typing import Any, Optional

import torch
import torch.nn.functional as F

try:
    from ...formats import clip_xyxy, xyxy_prediction_to_friendy, xyxy_to_xywhn
except ImportError:
    from formats import clip_xyxy, xyxy_prediction_to_friendy, xyxy_to_xywhn

try:
    from .train_forward import TrainForwardMixin
except ImportError:
    from ml.adapters.train_forward import TrainForwardMixin


DEFAULT_RTDETR_WEIGHTS = "PekingU/rtdetr_r50vd"

# rtdetr_gun: RT-DETR r18vd "R18B" from labt1/GunDetection-RTDETR (Bustamante &
# Gutierrez, CLEI 2024), converted from its Paddle2ONNX export to an HF
# checkpoint (see models/rtdetr_gun_B/SOURCE.md). Mounted read-only into the
# trainer at /app/models.
DEFAULT_RTDETR_GUN_WEIGHTS = os.environ.get(
    "RTDETR_GUN_WEIGHTS", "/app/models/rtdetr_gun_B"
)


@dataclass
class RTDETRAdapter(TrainForwardMixin):
    model: torch.nn.Module
    image_processor: Any
    num_classes: int
    score_threshold: float = 0.5
    # NOT applied in predict() — DETRs are set-based and run NMS-free. The
    # trainer reads this as the IoU for the operating-point val/test metrics
    # (precision/recall/F1/confusion); see train.resolve_operating_nms_threshold.
    nms_threshold: Optional[float] = None
    image_mean: tuple = (0.485, 0.456, 0.406)
    image_std: tuple = (0.229, 0.224, 0.225)
    input_max_size: Optional[int] = 640
    input_size_multiple: int = 32
    name: str = "rtdetr"
    # HF RT-DETR overflows to NaN under fp16 autocast (decoder + GIoU loss),
    # so the trainer must always run this adapter in full precision.
    supports_amp: bool = False
    # Multi-scale training (RT-DETR's BatchRandomResize): when set, each
    # training batch is stretched onto a square side drawn from these sizes
    # instead of the fixed canvas. Eval/predict always use the fixed canvas.
    # The trainer sets/clears this (see train.py's training.multi_scale).
    train_scales: Optional[tuple] = None

    def to(self, device):
        self.model.to(device)
        return self

    def train(self, mode: bool = True):
        self.model.train(mode)
        return self

    def eval(self):
        self.model.eval()
        return self

    def set_train_scales(self, scales):
        """Enable (a sequence of square sides) or disable (``None``) multi-scale
        training. Sides are rounded up to ``input_size_multiple``."""
        if not scales:
            self.train_scales = None
            return
        self.train_scales = tuple(
            _ceil_to_multiple(int(side), self.input_size_multiple) for side in scales
        )

    def training_step(self, images, targets):
        self.model.train()
        canvas_size = None
        if self.train_scales:
            pick = int(torch.randint(len(self.train_scales), (1,)).item())
            canvas_size = self.train_scales[pick]
        images, targets = self._resize_training_inputs(images, targets, canvas_size=canvas_size)
        batch = self._prepare_batch(images, canvas_size=canvas_size)
        labels = self._prepare_labels(targets, batch["pixel_values"].shape[-2:])
        outputs = self._train_forward(**batch, labels=labels)
        losses = (
            dict(outputs.loss_dict)
            if outputs.loss_dict is not None
            else {"loss": outputs.loss}
        )
        return outputs.loss, losses

    def validation_step(self, images, targets):
        was_training = self.model.training
        self.model.eval()
        try:
            images, targets = self._resize_training_inputs(images, targets)
            batch = self._prepare_batch(images)
            labels = self._prepare_labels(targets, batch["pixel_values"].shape[-2:])
            outputs = self.model(**batch, labels=labels)
            losses = (
                dict(outputs.loss_dict)
                if outputs.loss_dict is not None
                else {"loss": outputs.loss}
            )
            return outputs.loss, losses
        finally:
            self.model.train(was_training)

    @torch.no_grad()
    def predict(self, images, score_threshold: Optional[float] = None):
        self.model.eval()
        resized_images = []
        scales = []
        for image in images:
            resized_image, scale_y, scale_x = self._resize_image_with_scale(image)
            resized_images.append(resized_image)
            scales.append((scale_y, scale_x))
        batch = self._prepare_batch(resized_images)
        outputs = self.model(**batch)
        # post_process_object_detection multiplies the normalized boxes by
        # target_sizes with no pad offset, so hand it the model input's own
        # HxW to get model-input pixels, then undo the per-axis resize to land
        # back in original-image pixels. On the normal (stretched, unpadded)
        # path that is exactly `normalized * original size` — which is what
        # keeps the exported graph's ``box_coords: "input_normalized"``
        # contract true — while the resize-disabled path, whose input is padded
        # up to input_size_multiple, stays correct instead of reading the pad
        # as image content.
        input_height, input_width = batch["pixel_values"].shape[-2:]
        target_sizes = torch.tensor(
            [[input_height, input_width]] * len(images),
            dtype=torch.long,
            device=batch["pixel_values"].device,
        )
        predictions = self.image_processor.post_process_object_detection(
            outputs,
            threshold=self.score_threshold if score_threshold is None else score_threshold,
            target_sizes=target_sizes,
            use_focal_loss=getattr(self.model.config, "use_focal_loss", True),
        )
        results = []
        for prediction, image, (scale_y, scale_x) in zip(predictions, images, scales):
            boxes = prediction["boxes"].clone()
            boxes[:, [0, 2]] /= scale_x
            boxes[:, [1, 3]] /= scale_y
            image_height, image_width = image.shape[-2:]
            # Clip to bounds, matching RFDETRAdapter.predict and the exported
            # graph's clip_boxes (onnx_export/arch/rtdetr.py, which must keep
            # agreeing with this line). Not only a padding correction: the decoder
            # predicts normalized cxcywh, so a box centred near an edge extends
            # past the frame on the stretched path too, and would normalize past
            # 1.0 against this image's own size. On the resize-disabled path it
            # also catches whatever the model scored in the pad margin, which it
            # can — see _fixed_canvas_size on RT-DETR not masking padding.
            boxes = clip_xyxy(boxes, image_width=image_width, image_height=image_height)
            results.append(
                xyxy_prediction_to_friendy(
                    boxes,
                    prediction["scores"],
                    prediction["labels"],
                    image_width=image_width,
                    image_height=image_height,
                )
            )
        return results

    def _prepare_batch(self, images, canvas_size=None):
        """Normalize and batch already-resized images.

        With resizing enabled every image arrives at exactly the square canvas,
        so the pad below is a no-op and the model input is all real content. It
        only does work on the resize-disabled path (``input_max_size=None``),
        where the batch's own max HxW is rounded up to ``input_size_multiple``
        because RT-DETR rejects non-multiple-of-32 inputs.
        """
        device = next(self.model.parameters()).device
        image_mean = torch.tensor(self.image_mean, device=device).view(3, 1, 1)
        image_std = torch.tensor(self.image_std, device=device).view(3, 1, 1)

        prepared_images = [
            ((image.to(device).float() - image_mean) / image_std)
            for image in images
        ]
        if canvas_size is None:
            canvas_size = self._fixed_canvas_size()
        if canvas_size is not None:
            max_height = max_width = canvas_size
        else:
            max_height = max(image.shape[-2] for image in prepared_images)
            max_width = max(image.shape[-1] for image in prepared_images)
            max_height = _ceil_to_multiple(max_height, self.input_size_multiple)
            max_width = _ceil_to_multiple(max_width, self.input_size_multiple)

        pixel_values = []
        pixel_masks = []
        for image in prepared_images:
            height, width = image.shape[-2:]
            pixel_values.append(
                F.pad(image, (0, max_width - width, 0, max_height - height))
            )

            mask = torch.zeros((max_height, max_width), dtype=torch.long, device=device)
            mask[:height, :width] = 1
            pixel_masks.append(mask)

        return {
            "pixel_values": torch.stack(pixel_values),
            "pixel_mask": torch.stack(pixel_masks),
        }

    def _fixed_canvas_size(self) -> Optional[int]:
        """Square input side every image is resized to, or ``None`` to fall back
        to the batch-derived padded size (only when resizing is disabled via
        ``input_max_size``).

        HF's RT-DETR never applies ``pixel_mask`` to encoder attention or to
        the two-stage anchor/topk selection (confirmed against
        ``transformers.models.rt_detr.modeling_rt_detr``: the mask is
        downsampled in the backbone and then discarded, and the anchor
        ``valid_mask`` used at the topk step is purely geometric) — padding is
        scored identically to real content, and the decoder's reference points
        can walk straight into it. That is why images are stretched to fill
        this canvas exactly (see ``_resize_image_with_scale``) rather than
        aspect-preserved and padded: with no padding, the token count and the
        topk selection's odds depend only on ``input_max_size``, never on
        aspect ratio or batch composition.
        """
        if self.input_max_size is None or self.input_max_size <= 0:
            return None
        return _ceil_to_multiple(self.input_max_size, self.input_size_multiple)

    def _resize_training_inputs(self, images, targets, canvas_size=None):
        resized_images = []
        resized_targets = []
        for image, target in zip(images, targets):
            resized_image, scale_y, scale_x = self._resize_image_with_scale(
                image, canvas_size=canvas_size
            )
            resized_target = dict(target)
            if scale_y != 1.0 or scale_x != 1.0:
                boxes = target["boxes"].clone()
                boxes[:, [0, 2]] *= scale_x
                boxes[:, [1, 3]] *= scale_y
                resized_target["boxes"] = boxes
            resized_images.append(resized_image)
            resized_targets.append(resized_target)
        return resized_images, resized_targets

    def _resize_image_with_scale(self, image, canvas_size=None):
        """Stretch the image onto the square ``_fixed_canvas_size`` canvas.

        Per-axis scaling, aspect ratio *not* preserved — this is upstream
        RT-DETR's own preprocessing (a plain ``Resize((640, 640))``), and it is
        what keeps this adapter's geometry self-consistent: the canvas is
        entirely real content, so a box normalized over the image is identical
        to the same box normalized over the model input. Labels
        (``_prepare_labels``) and ``post_process_object_detection`` both work in
        image-normalized coordinates, so both are then correct by construction.

        Aspect-preserving letterboxing was the alternative, and it silently
        broke training: targets normalized over the un-padded image told the
        decoder to place boxes in the zero-padded margin, where deformable
        attention samples nothing, and classification confidence collapsed
        (mAP survived because post-processing scaled the boxes back out).
        Always scales — up as well as down, so a crop smaller than the canvas
        (e.g. a people_detect_first crop grown only to
        ``detector_min_box_size``) is upscaled to span more of the backbone's
        fixed 32px-per-token stride, buying the encoder/decoder spatial
        resolution to separate a subject from its neighbours at the cost of
        interpolation blur.
        """
        if canvas_size is None:
            canvas_size = self._fixed_canvas_size()
        if canvas_size is None:
            return image, 1.0, 1.0

        height, width = image.shape[-2:]
        if height == canvas_size and width == canvas_size:
            return image, 1.0, 1.0

        resized = F.interpolate(
            image.unsqueeze(0),
            size=(canvas_size, canvas_size),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)
        return resized, canvas_size / float(height), canvas_size / float(width)

    def _prepare_labels(self, targets, input_size):
        """Normalize resized-pixel target boxes over the *model input* size.

        ``input_size`` is the batched ``pixel_values`` HxW, padding included —
        not the image's own extent. The model's predictions (and the reference
        points deformable attention samples at) are normalized over the input
        tensor, so any padding the targets are not normalized against shifts
        every box the decoder is asked to produce off the content it has to
        classify.
        """
        device = next(self.model.parameters()).device
        image_height, image_width = int(input_size[0]), int(input_size[1])
        labels = []
        for target in targets:
            boxes = target["boxes"].to(device).float()
            labels.append(
                {
                    "class_labels": target["labels"].to(device).long(),
                    "boxes": xyxy_to_xywhn(
                        boxes,
                        image_width=image_width,
                        image_height=image_height,
                    ),
                }
            )
        return labels


def build_rtdetr(
    num_classes: int,
    weights: Optional[str] = None,
    score_threshold: float = 0.5,
    nms_threshold: Optional[float] = None,
    image_mean: tuple = (0.485, 0.456, 0.406),
    image_std: tuple = (0.229, 0.224, 0.225),
    input_max_size: Optional[int] = 640,
    input_size_multiple: int = 32,
    ignore_mismatched_sizes: bool = True,
    trainable_backbone_layers: Optional[int] = None,
    **config_kwargs: Any,
) -> RTDETRAdapter:
    # RT-DETRv2 ships as its own model class (RTDetrV2ForObjectDetection): the
    # v2 checkpoints (PekingU/rtdetr_v2_*) won't load through the v1 class. We
    # route by repo id so a v2 selection in the weights dropdown "just works",
    # while the image processor is shared between the two.
    if _is_rtdetr_v2(weights):
        (
            RTDetrConfig,
            RTDetrForObjectDetection,
            RTDetrImageProcessor,
        ) = _load_transformers_rtdetr_v2()
    else:
        (
            RTDetrConfig,
            RTDetrForObjectDetection,
            RTDetrImageProcessor,
        ) = _load_transformers_rtdetr()

    input_max_size = config_kwargs.pop("input_max_size", input_max_size)
    input_size_multiple = config_kwargs.pop("input_size_multiple", input_size_multiple)

    id2label = config_kwargs.pop(
        "id2label",
        {class_id: str(class_id) for class_id in range(num_classes)},
    )
    label2id = config_kwargs.pop(
        "label2id",
        {class_name: class_id for class_id, class_name in id2label.items()},
    )

    if weights is True:
        weights = DEFAULT_RTDETR_WEIGHTS
    elif weights is False:
        weights = None

    def _from_scratch():
        config = RTDetrConfig(
            num_labels=num_classes,
            id2label=id2label,
            label2id=label2id,
            **config_kwargs,
        )
        return RTDetrForObjectDetection(config)

    if weights is None:
        model = _from_scratch()
    else:
        try:
            config = RTDetrConfig.from_pretrained(weights, **config_kwargs)
            config.id2label = id2label
            config.label2id = label2id
            config.num_labels = num_classes
            model = RTDetrForObjectDetection.from_pretrained(
                weights,
                config=config,
                ignore_mismatched_sizes=ignore_mismatched_sizes,
            )
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"RT-DETR pretrained weights {weights!r} were requested but could "
                "not be loaded; refusing to silently train from random initialization."
            ) from exc

    if trainable_backbone_layers is not None:
        _freeze_rtdetr_backbone(model, trainable_backbone_layers)

    return RTDETRAdapter(
        model=model,
        image_processor=RTDetrImageProcessor(),
        num_classes=num_classes,
        score_threshold=score_threshold,
        nms_threshold=nms_threshold,
        image_mean=image_mean,
        image_std=image_std,
        input_max_size=input_max_size,
        input_size_multiple=input_size_multiple,
    )


def build_rtdetr_gun(
    num_classes: int,
    weights: Optional[str] = None,
    image_mean: tuple = (0.0, 0.0, 0.0),
    image_std: tuple = (1.0, 1.0, 1.0),
    **kwargs: Any,
) -> RTDETRAdapter:
    """RT-DETR r18vd started from the CLEI 2024 gun detector ("R18B").

    Same model/adapter as ``rtdetr``; only the defaults differ:

    * ``weights`` defaults to the converted R18B checkpoint (one class, ``gun``;
      a different class count re-initializes only the class heads).
    * Input normalization is ``/255`` with no mean/std, which is what R18B was
      trained with (Paddle ``NormalizeImage norm_type: none``) and what HF's
      own PekingU RT-DETR processors use (``do_normalize: false``). Feeding
      ImageNet-normalized pixels would shift every input the pretrained
      weights see. The exported ONNX carries this in its meta ``normalize``.
    """
    if weights is None or weights is True:
        weights = DEFAULT_RTDETR_GUN_WEIGHTS
    adapter = build_rtdetr(
        num_classes=num_classes,
        weights=weights,
        image_mean=image_mean,
        image_std=image_std,
        **kwargs,
    )
    adapter.name = "rtdetr_gun"
    if weights:
        _prior_init_resized_class_heads(adapter.model, weights, num_classes)
    return adapter


def _prior_init_resized_class_heads(model, weights, num_classes: int) -> None:
    """Give class heads re-created for a new class count RT-DETR's focal prior.

    HF re-initializes size-mismatched heads with a ~0.33 starting score per
    query (bias -0.69), where RT-DETR initializes them at prior 0.01 (bias
    -4.6). Starting all 300 queries a third "on" makes the first VFL losses
    ~20x larger than they need to be, which the tight gradient clip then turns
    into a slow, noisy start.
    """
    import math

    from transformers import PretrainedConfig

    try:
        source_labels = PretrainedConfig.from_pretrained(weights).num_labels
    except Exception:  # noqa: BLE001 — unreadable source config: leave HF's init
        return
    if source_labels == num_classes:
        return
    bias = -math.log((1 - 0.01) / 0.01)
    heads = [model.model.enc_score_head, *model.model.decoder.class_embed]
    with torch.no_grad():
        for head in heads:
            head.bias.fill_(bias)


def _freeze_rtdetr_backbone(model, trainable_backbone_layers: int) -> None:
    """Freeze the ResNet backbone's stem/stages, torchvision-style.

    ``trainable_backbone_layers`` follows torchvision's ``trainable_backbone_layers``
    convention exactly: 0 freezes the whole backbone (stem + all 4 stages), 5 leaves
    everything trainable. The backbone's BatchNorm is already frozen structurally by
    HF (``RTDetrFrozenBatchNorm2d``, ``freeze_backbone_batch_norms=True`` default), so
    no BatchNorm eval-mode bookkeeping is needed here.
    """
    trainable_backbone_layers = max(0, min(5, trainable_backbone_layers))
    resnet = model.model.backbone.model
    ordered = list(reversed(list(resnet.encoder.stages))) + [resnet.embedder]
    for module in ordered[trainable_backbone_layers:]:
        module.requires_grad_(False)


def _ceil_to_multiple(value: int, multiple: int) -> int:
    if multiple <= 1:
        return value
    return ((value + multiple - 1) // multiple) * multiple


def _is_rtdetr_v2(weights) -> bool:
    """True when ``weights`` names an RT-DETRv2 checkpoint (repo id or path).

    v2 checkpoints must be built with ``RTDetrV2ForObjectDetection``; the v1
    class silently fails to load them. Matches both the HuggingFace repo-id
    spelling (``PekingU/rtdetr_v2_r50vd``) and the class-name spelling.
    """
    if not isinstance(weights, str):
        return False
    normalized = weights.lower()
    return "rtdetr_v2" in normalized or "rtdetrv2" in normalized


def _load_transformers_rtdetr():
    try:
        from transformers import (
            RTDetrConfig,
            RTDetrForObjectDetection,
            RTDetrImageProcessor,
        )
    except ImportError as exc:
        raise ImportError(
            "RT-DETR requires optional dependencies. "
            "Install it with `pip install -r requirements-rtdetr.txt`."
        ) from exc

    return RTDetrConfig, RTDetrForObjectDetection, RTDetrImageProcessor


def _load_transformers_rtdetr_v2():
    """RT-DETRv2 config/model classes (+ the shared v1 image processor).

    RT-DETRv2 landed in a later transformers release than v1, so a clear error
    beats an AttributeError if the installed transformers is too old.
    """
    try:
        from transformers import (
            RTDetrV2Config,
            RTDetrV2ForObjectDetection,
            RTDetrImageProcessor,
        )
    except ImportError as exc:
        raise ImportError(
            "RT-DETRv2 weights need a transformers new enough to ship "
            "RTDetrV2ForObjectDetection. Upgrade with `pip install -U transformers` "
            "(see requirements-rtdetr.txt)."
        ) from exc

    return RTDetrV2Config, RTDetrV2ForObjectDetection, RTDetrImageProcessor
