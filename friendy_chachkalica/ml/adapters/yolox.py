from dataclasses import dataclass
from typing import Any, Optional

import torch
import torch.nn.functional as F

try:
    from ...formats import clip_xyxy, xyxy_prediction_to_friendy, xyxy_to_xywh
except ImportError:
    from formats import clip_xyxy, xyxy_prediction_to_friendy, xyxy_to_xywh

try:
    from .train_forward import TrainForwardMixin
except ImportError:
    from ml.adapters.train_forward import TrainForwardMixin

try:
    from .retinanet import _set_batch_norm_eval
except ImportError:
    from adapters.retinanet import _set_batch_norm_eval


DEFAULT_YOLOX_VARIANT = "yolox-s"

# YOLOX's own letterbox convention pads with gray (114, 114, 114) in raw 0-255
# pixel space. This pipeline's dataset already normalizes images to [0,1]
# before they reach the adapter (see FriendyDetectionDataset), so the
# equivalent pad value here is 114/255, not the raw 114 — padding with
# unscaled 114 would be ~113x brighter than any real pixel the model ever sees.
YOLOX_PAD_VALUE = 114.0 / 255.0

# Official COCO-pretrained YOLOX checkpoints, keyed by variant. Passing
# ``weights=True`` fetches the one matching ``variant`` — the yolox counterpart
# to RF-DETR's default download and RT-DETR's ``weights=True``.
#
# LICENSE: every variant here is released by Megvii under Apache-2.0 (both the
# code and these weights) and is free for commercial, closed-source use. YOLOX
# has no restricted tier — unlike RF-DETR, whose `[plus]` XLarge/2XLarge weights
# are PML-1.0 (non-commercial) and are deliberately excluded there. So this whole
# map is safe to ship; do not add third-party YOLOX weights without checking
# their license first.
YOLOX_PRETRAINED_URLS = {
    "yolox-nano": "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.pth",
    "yolox-tiny": "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_tiny.pth",
    "yolox-s": "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.pth",
    "yolox-m": "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_m.pth",
    "yolox-l": "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_l.pth",
    "yolox-x": "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_x.pth",
}


@dataclass
class YOLOXAdapter(TrainForwardMixin):
    model: torch.nn.Module
    num_classes: int
    score_threshold: float = 0.3
    nms_threshold: float = 0.45
    frozen_backbone_stages: tuple = ()
    input_max_size: Optional[int] = 640
    input_size_multiple: int = 32
    name: str = "yolox"

    def to(self, device):
        self.model.to(device)
        return self

    def train(self, mode: bool = True):
        self.model.train(mode)
        return self

    def eval(self):
        self.model.eval()
        return self

    def training_step(self, images, targets):
        self.model.train()
        for stage in self.frozen_backbone_stages:
            _set_batch_norm_eval(stage)
        images, targets = self._resize_training_inputs(images, targets)
        return self._loss_forward(images, targets)

    def validation_step(self, images, targets):
        was_training = self.model.training
        self.model.train()
        _set_batch_norm_eval(self.model)
        try:
            images, targets = self._resize_training_inputs(images, targets)
            return self._loss_forward(images, targets)
        finally:
            self.model.train(was_training)

    def _loss_forward(self, images, targets):
        batch = self._prepare_batch(images)
        yolox_targets = self._prepare_targets(targets, images)
        outputs = self._train_forward(batch, yolox_targets)
        losses = {k: v for k, v in outputs.items() if k != "total_loss"}
        return outputs["total_loss"], losses

    @torch.no_grad()
    def predict(
        self,
        images,
        score_threshold: Optional[float] = None,
        nms_threshold: Optional[float] = None,
    ):
        try:
            from ...vendor.yolox.utils import postprocess
        except ImportError:
            from vendor.yolox.utils import postprocess

        self.model.eval()
        resized = [self._resize_image_with_scale(image) for image in images]
        batch = self._prepare_batch([r[0] for r in resized])
        outputs = self.model(batch)
        detections = postprocess(
            outputs,
            num_classes=self.num_classes,
            conf_thre=self.score_threshold if score_threshold is None else score_threshold,
            nms_thre=self.nms_threshold if nms_threshold is None else nms_threshold,
        )
        return [
            yolox_detection_to_friendy(detection, image, scale_y, scale_x)
            for detection, image, (_, scale_y, scale_x) in zip(detections, images, resized)
        ]

    def _prepare_batch(self, images):
        device = next(self.model.parameters()).device
        prepared_images = [image.to(device).float() for image in images]
        canvas_size = self._fixed_canvas_size()
        if canvas_size is not None:
            max_height = max_width = canvas_size
        else:
            max_height = _make_divisible(
                max(image.shape[-2] for image in prepared_images),
                self.input_size_multiple,
            )
            max_width = _make_divisible(
                max(image.shape[-1] for image in prepared_images),
                self.input_size_multiple,
            )

        padded_images = []
        for image in prepared_images:
            height, width = image.shape[-2:]
            padded_images.append(
                F.pad(
                    image,
                    (0, max_width - width, 0, max_height - height),
                    value=YOLOX_PAD_VALUE,
                )
            )

        return torch.stack(padded_images)

    def _fixed_canvas_size(self) -> Optional[int]:
        """Square canvas side every batch letterboxes to, or ``None`` to fall
        back to the old batch-derived size (only when resizing is disabled via
        ``input_max_size``). Mirrors RTDETRAdapter._fixed_canvas_size."""
        if self.input_max_size is None or self.input_max_size <= 0:
            return None
        return _make_divisible(self.input_max_size, self.input_size_multiple)

    def _resize_training_inputs(self, images, targets):
        resized_images = []
        resized_targets = []
        for image, target in zip(images, targets):
            resized_image, scale_y, scale_x = self._resize_image_with_scale(image)
            resized_target = dict(target)
            if scale_y != 1.0 or scale_x != 1.0:
                boxes = target["boxes"].clone()
                boxes[:, [0, 2]] *= scale_x
                boxes[:, [1, 3]] *= scale_y
                resized_target["boxes"] = boxes
            resized_images.append(resized_image)
            resized_targets.append(resized_target)
        return resized_images, resized_targets

    def _resize_image(self, image):
        resized_image, _, _ = self._resize_image_with_scale(image)
        return resized_image

    def _resize_image_with_scale(self, image):
        """Aspect-preserving scale to land the longest side on ``input_max_size``.

        Always scales — up as well as down — matching RTDETRAdapter's resize:
        a crop smaller than ``input_max_size`` is upscaled to fill more of the
        fixed canvas instead of being left native and mostly letterboxed.
        """
        if self.input_max_size is None or self.input_max_size <= 0:
            return image, 1.0, 1.0

        height, width = image.shape[-2:]
        longest_side = max(height, width)
        if longest_side == self.input_max_size:
            return image, 1.0, 1.0

        scale = self.input_max_size / float(longest_side)
        resized_height = max(1, round(height * scale))
        resized_width = max(1, round(width * scale))
        resized = F.interpolate(
            image.unsqueeze(0),
            size=(resized_height, resized_width),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)
        return resized, resized_height / float(height), resized_width / float(width)

    def _prepare_targets(self, targets, images):
        device = next(self.model.parameters()).device
        max_objects = max((len(target["labels"]) for target in targets), default=0)
        yolox_targets = torch.zeros(
            (len(targets), max_objects, 5),
            dtype=torch.float32,
            device=device,
        )

        for batch_index, target in enumerate(targets):
            labels = target["labels"].to(device).float()
            boxes = target["boxes"].to(device).float()
            if boxes.numel() == 0:
                continue

            xywh = xyxy_to_xywh(boxes)
            yolox_targets[batch_index, : len(labels), 0] = labels
            yolox_targets[batch_index, : len(labels), 1:5] = xywh

        return yolox_targets


def build_yolox(
    num_classes: int,
    weights=None,
    variant: str = DEFAULT_YOLOX_VARIANT,
    score_threshold: float = 0.3,
    nms_threshold: float = 0.45,
    trainable_backbone_layers: Optional[int] = None,
    input_max_size: Optional[int] = 640,
    input_size_multiple: int = 32,
    **builder_options: Any,
) -> YOLOXAdapter:
    try:
        from ...vendor.yolox.models import build_yolox_model
    except ImportError:
        from vendor.yolox.models import build_yolox_model

    # weights: True -> the variant's default COCO-pretrained checkpoint (mirrors
    # rtdetr); False/None -> train from scratch; a str -> a URL or local path.
    if weights is True:
        try:
            weights = YOLOX_PRETRAINED_URLS[variant]
        except KeyError as exc:
            available = ", ".join(sorted(YOLOX_PRETRAINED_URLS))
            raise ValueError(
                f"No default pretrained weights for YOLOX variant {variant!r}. "
                f"Variants with published weights: {available}."
            ) from exc
    elif weights is False:
        weights = None

    model = build_yolox_model(
        num_classes=num_classes,
        variant=variant,
        **builder_options,
    )
    if weights:
        try:
            _load_checkpoint(model, weights)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"YOLOX pretrained weights {weights!r} were requested but could "
                "not be loaded; refusing to silently train from random initialization."
            ) from exc

    frozen_backbone_stages = ()
    if trainable_backbone_layers is not None:
        frozen_backbone_stages = _freeze_yolox_backbone(model, trainable_backbone_layers)

    return YOLOXAdapter(
        model=model,
        num_classes=num_classes,
        score_threshold=score_threshold,
        nms_threshold=nms_threshold,
        frozen_backbone_stages=frozen_backbone_stages,
        input_max_size=input_max_size,
        input_size_multiple=input_size_multiple,
    )


def yolox_detection_to_friendy(
    detection: Optional[torch.Tensor],
    image: torch.Tensor,
    scale_y: float = 1.0,
    scale_x: float = 1.0,
) -> torch.Tensor:
    if detection is None or detection.numel() == 0:
        return image.new_zeros((0, 6))

    boxes = detection[:, 0:4]
    if scale_y != 1.0 or scale_x != 1.0:
        boxes = boxes.clone()
        boxes[:, [0, 2]] /= scale_x
        boxes[:, [1, 3]] /= scale_y

    image_height, image_width = image.shape[-2:]
    boxes = clip_xyxy(
        boxes,
        image_width=image_width,
        image_height=image_height,
    )
    confidence = detection[:, 4] * detection[:, 5]

    return xyxy_prediction_to_friendy(
        boxes,
        confidence,
        detection[:, 6],
        image_width=image_width,
        image_height=image_height,
    )


def _freeze_yolox_backbone(model: torch.nn.Module, trainable_backbone_layers: int) -> tuple:
    """Freeze the CSPDarknet backbone's stages, torchvision-style.

    ``trainable_backbone_layers`` follows torchvision's ``trainable_backbone_layers``
    convention exactly: 0 freezes the whole backbone (stem + all 4 dark stages), 5
    leaves everything trainable. Returns the frozen stage modules so the adapter can
    force their BatchNorm layers back into eval mode every training step (freezing
    ``requires_grad`` alone does not stop BatchNorm running stats from drifting).
    """
    trainable_backbone_layers = max(0, min(5, trainable_backbone_layers))
    darknet = model.backbone.backbone
    ordered = [darknet.dark5, darknet.dark4, darknet.dark3, darknet.dark2, darknet.stem]
    frozen = tuple(ordered[trainable_backbone_layers:])
    for stage in frozen:
        stage.requires_grad_(False)
    return frozen


def _make_divisible(value: int, divisor: int) -> int:
    if divisor <= 1:
        return value
    return int((value + divisor - 1) // divisor * divisor)


def _load_checkpoint(model: torch.nn.Module, checkpoint_ref: str) -> None:
    """Load pretrained YOLOX weights from a URL or local path.

    Tolerates a class-count mismatch: tensors whose shape differs from the model
    (e.g. the ``head.cls_preds`` classification layers when fine-tuning an
    80-class COCO checkpoint onto a different class count) are skipped and left
    at their fresh init, exactly like RF-DETR / RT-DETR's head re-initialization.
    Backbone, neck, and the class-agnostic box/objectness heads still load.
    """
    if isinstance(checkpoint_ref, str) and checkpoint_ref.startswith(("http://", "https://")):
        checkpoint = torch.hub.load_state_dict_from_url(checkpoint_ref, map_location="cpu")
    else:
        checkpoint = torch.load(checkpoint_ref, map_location="cpu")
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        raise ValueError(
            "This is a Friendy training checkpoint. Select it as 'Your model' "
            "so the checked warm-start loader is used."
        )
    state_dict = (
        checkpoint.get("model", checkpoint)
        if isinstance(checkpoint, dict)
        else checkpoint
    )
    if not isinstance(state_dict, dict):
        raise ValueError(
            "YOLOX pretrained checkpoint does not contain a state dict")

    model_state = model.state_dict()
    compatible = {
        key: tensor for key, tensor in state_dict.items()
        if key in model_state and torch.is_tensor(tensor) and tensor.shape == model_state[key].shape
    }
    reinit = [key for key in state_dict if key not in compatible]
    if not compatible:
        raise ValueError(
            "YOLOX pretrained checkpoint has no tensors compatible with this model"
        )
    model.load_state_dict(compatible, strict=False)
    if reinit:
        print(
            f"[yolox] Loaded {len(compatible)}/{len(state_dict)} pretrained tensor(s); "
            f"re-initialized {len(reinit)} with a mismatched shape "
            f"(the detection head for a new class count): {reinit[:6]}"
            + (" …" if len(reinit) > 6 else "")
        )


