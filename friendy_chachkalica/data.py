from pathlib import Path
from typing import Optional

import torch
from torch.utils.data import DataLoader, Sampler

try:
    from .config import DatasetConfig, ExperimentConfig
    from .formats import xywhn_to_xyxy
except ImportError:
    from config import DatasetConfig, ExperimentConfig
    from formats import xywhn_to_xyxy


IMAGE_EXTENSIONS = {".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}


def _resolve_image_dir(images_root):
    images_root = Path(images_root).resolve()
    if not images_root.is_dir():
        raise FileNotFoundError(f"Could not resolve images directory: {images_root}")
    return sorted(
        path.resolve()
        for path in images_root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def _image_to_label_path(image_path, images_root, labels_root):
    relative_path = image_path.relative_to(images_root)
    # Two label-naming conventions occur in practice: "<stem>.txt" (drop the
    # image suffix, e.g. frame_000.txt) and "<image filename>.txt" (append,
    # e.g. frame_000.jpg.txt). Prefer the appended form when it exists on disk,
    # otherwise fall back to the stripped form (also the not-found default, so
    # callers that only test .exists() behave as before).
    stripped = (labels_root / relative_path).with_suffix(".txt")
    appended = labels_root / relative_path.parent / (relative_path.name + ".txt")
    try:
        appended_exists = appended.exists()
    except OSError:
        # "<image filename>.txt" can exceed NAME_MAX (255) for long image names;
        # pathlib only swallows ENOENT-style errors, not ENAMETOOLONG.
        appended_exists = False
    if appended_exists and not stripped.exists():
        return appended
    return stripped


def _read_yolo_label_file(label_path, image_width, image_height):
    boxes = []
    labels = []

    if not label_path.exists():
        return boxes, labels

    with open(label_path) as file:
        for line in file:
            parts = line.strip().split()
            if len(parts) < 5:
                continue

            class_id = int(float(parts[0]))
            values = [float(value) for value in parts[1:]]
            if len(values) == 4:
                box = xywhn_to_xyxy(values, image_width, image_height)
            elif len(values) == 5:
                # YOLO OBB format (cx cy w h angle) — treat as axis-aligned bbox
                box = xywhn_to_xyxy(values[:4], image_width, image_height)
            elif len(values) >= 6 and len(values) % 2 == 0:
                box = _normalized_polygon_to_xyxy(values, image_width, image_height)
            else:
                continue

            if box[2] <= box[0] or box[3] <= box[1]:
                continue

            boxes.append(box)
            labels.append(class_id)

    return boxes, labels


def _scan_label_file(label_path, valid_class_ids):
    """Count label lines with out-of-range class ids or clearly unnormalized coords.

    Mirrors ``_read_yolo_label_file``'s parsing so it only inspects lines that
    would actually produce a box. Coordinates are flagged when far outside
    [0, 1] (i.e. pixel coordinates in a file that must be normalized); for the
    5-value OBB form the trailing angle is exempt from the range check.
    """
    bad_class_lines = 0
    unnormalized_lines = 0
    valid_class_ids = set(valid_class_ids)
    with open(label_path) as file:
        for line in file:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            try:
                class_id = int(float(parts[0]))
                values = [float(value) for value in parts[1:]]
            except ValueError:
                continue
            if class_id not in valid_class_ids:
                bad_class_lines += 1
            coords = values[:4] if len(values) == 5 else values
            if any(value < -0.5 or value > 1.5 for value in coords):
                unnormalized_lines += 1
    return bad_class_lines, unnormalized_lines


def _normalized_polygon_to_xyxy(points, image_width, image_height):
    xs = points[0::2]
    ys = points[1::2]
    x1 = min(xs) * image_width
    y1 = min(ys) * image_height
    x2 = max(xs) * image_width
    y2 = max(ys) * image_height
    return [x1, y1, x2, y2]


class YoloDetectionDataset:
    def __init__(self, images_dir, labels_dir, classes, transforms=None, require_labels=False):
        self.transforms = transforms
        self.images_root = Path(images_dir).resolve()
        self.labels_root = Path(labels_dir).resolve() if labels_dir is not None else None
        self.names = dict(classes)
        self.image_paths = _resolve_image_dir(self.images_root)
        # Corrupt/truncated files show up in real-world datasets often enough
        # that one bad JPEG shouldn't take down a whole multi-epoch run; see
        # __getitem__. Logged once per path so a repeat-offender doesn't spam
        # every epoch.
        self._warned_bad_paths = set()

        if self.labels_root is not None and not self.labels_root.is_dir():
            raise FileNotFoundError(f"Could not resolve labels directory: {self.labels_root}")

        label_count = 0
        bad_class_lines = 0
        unnormalized_lines = 0
        for image_path in self.image_paths:
            if self.labels_root is None:
                continue
            label_path = _image_to_label_path(image_path, self.images_root, self.labels_root)
            if not label_path.exists():
                continue
            label_count += 1
            bad_classes, unnormalized = _scan_label_file(label_path, self.names)
            bad_class_lines += bad_classes
            unnormalized_lines += unnormalized
        print(
            f"[data] Dataset ready: images={len(self.image_paths)} labels_found={label_count} "
            f"classes={len(self.names)} images_root={self.images_root} labels_root={self.labels_root}"
        )
        # Both anomalies below corrupt training/eval without crashing, so call
        # them out once per dataset instead of failing silently per line.
        if bad_class_lines:
            print(
                f"[data] WARNING: {bad_class_lines} label line(s) use class ids outside the "
                f"{len(self.names)} configured classes. Those boxes will crash training or be "
                f"silently dropped from eval — check that the class list matches how the "
                f"labels were exported (e.g. 0-based vs 1-based ids)."
            )
        if unnormalized_lines:
            print(
                f"[data] WARNING: {unnormalized_lines} label line(s) have coordinates far "
                f"outside [0, 1]. Labels must be normalized YOLO xywh; pixel-coordinate "
                f"labels produce garbage boxes without crashing."
            )
        # Zero labels found almost always means a path/naming mismatch, not a
        # dataset that is genuinely all-background. For eval sets this silently
        # produces meaningless loss/mAP (every prediction scored against empty
        # ground truth), so fail loud. Train tolerates it with a warning.
        if label_count == 0 and self.labels_root is not None:
            message = (
                f"No labels matched any of {len(self.image_paths)} images under "
                f"{self.labels_root} (checked both '<stem>.txt' and "
                f"'<image>.txt' naming). Check the labels directory and filename "
                f"convention."
            )
            if require_labels:
                raise FileNotFoundError(message)
            print(f"[data] WARNING: {message}")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index, _attempt=0):
        import numpy as np
        import torch
        from PIL import Image, ImageOps

        image_path = self.image_paths[index]
        try:
            # Match browser/display orientation before deriving dimensions and boxes.
            image = ImageOps.exif_transpose(Image.open(image_path)).convert("RGB")
        except OSError as exc:
            # Truncated/corrupt files happen in real datasets (bad export,
            # interrupted copy, ...). Crashing the whole DataLoader worker over
            # one file kills a run that may be hours into training, so skip it
            # and substitute a neighboring sample instead. Bounded by dataset
            # size so a dataset that's corrupt end-to-end still raises instead
            # of recursing forever.
            if image_path not in self._warned_bad_paths:
                self._warned_bad_paths.add(image_path)
                print(f"[data] WARNING: skipping unreadable image {image_path}: {exc}")
            if _attempt >= len(self):
                raise
            return self.__getitem__((index + 1) % len(self), _attempt=_attempt + 1)
        width, height = image.size
        label_path = (_image_to_label_path(image_path, self.images_root, self.labels_root)
                      if self.labels_root is not None else None)
        boxes, labels = (_read_yolo_label_file(label_path, width, height)
                         if label_path is not None else ([], []))

        image = np.asarray(image).copy()
        image_tensor = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        boxes_tensor = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        labels_tensor = torch.tensor(labels, dtype=torch.int64)
        area = (boxes_tensor[:, 2] - boxes_tensor[:, 0]) * (boxes_tensor[:, 3] - boxes_tensor[:, 1])

        target = {
            "boxes": boxes_tensor,
            "labels": labels_tensor,
            "image_id": torch.tensor([index], dtype=torch.int64),
            "area": area,
            "iscrowd": torch.zeros((len(labels),), dtype=torch.int64),
            "image_path": str(image_path),
            "label_path": str(label_path) if label_path is not None else None,
            "orig_size": torch.tensor([height, width], dtype=torch.int64),
        }

        if self.transforms is not None:
            image_tensor, target = self.transforms(image_tensor, target)

        return image_tensor, target


def detection_collate_fn(batch):
    images, targets = zip(*batch)
    return list(images), list(targets)


class TrainAugmentations:
    """Random train-time augmentations, each applied to a fraction of samples.

    ``fractions`` maps augmentation name -> probability per sample per epoch
    (see ``config.AUGMENTATION_KEYS``). Boxes stay absolute xyxy on the
    (possibly transformed) image; images keep their original size, so nothing
    downstream of the dataset changes shape.
    """

    SCALE_RANGE = (0.6, 1.0)  # crop window size as a fraction of each image side
    MIN_BOX_VISIBILITY = 0.25  # drop boxes with less than this area left in the crop
    MIN_BOX_SIDE_PX = 2.0  # drop boxes thinner than this after the crop resize

    # RT-DETR's strong augmentations (torchvision v2 RandomPhotometricDistort /
    # RandomZoomOut / RandomIoUCrop, Paddle RandomDistort / RandomExpand /
    # RandomCrop), applied in that order before the flip.
    ZOOM_OUT_SIDE_RANGE = (1.0, 4.0)  # canvas side as a multiple of the image side
    # Mean ImageNet colour — Paddle's RandomExpand fill, so padding reads as
    # neutral grey rather than black under either input normalization.
    ZOOM_OUT_FILL = (0.485, 0.456, 0.406)
    IOU_CROP_SCALE_RANGE = (0.3, 1.0)
    IOU_CROP_ASPECT_RANGE = (0.5, 2.0)
    IOU_CROP_MIN_IOUS = (0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0)  # 1.0 = keep the image
    IOU_CROP_TRIALS = 40

    def __init__(self, fractions: dict):
        self.hflip = float(fractions.get("hflip", 0.0))
        self.scale_crop = float(fractions.get("scale_crop", 0.0))
        self.photometric = float(fractions.get("photometric", 0.0))
        self.zoom_out = float(fractions.get("zoom_out", 0.0))
        self.iou_crop = float(fractions.get("iou_crop", 0.0))
        # CCTV degradations, opt-in (0 = off). Applied after the photometric /
        # geometric strong augmentations and switched off with them.
        self.blur = float(fractions.get("blur", 0.0))
        self.compression = float(fractions.get("compression", 0.0))
        self.night = float(fractions.get("night", 0.0))
        self.hevc = float(fractions.get("hevc", 0.0))
        self.h264 = float(fractions.get("h264", 0.0))
        self.fisheye = float(fractions.get("fisheye", 0.0))
        self.perspective = float(fractions.get("perspective", 0.0))
        # Cleared from training.aug_stop_epoch on (see set_strong_augmentations).
        self.strong_enabled = True

    def describe(self) -> str:
        return (
            f"hflip={self.hflip} scale_crop={self.scale_crop} "
            f"photometric={self.photometric} zoom_out={self.zoom_out} "
            f"iou_crop={self.iou_crop} blur={self.blur} "
            f"compression={self.compression} night={self.night} hevc={self.hevc} h264={self.h264} "
            f"fisheye={self.fisheye} perspective={self.perspective}"
        )

    def __call__(self, image, target):
        import torch

        # torch.rand honors the per-worker seeding the DataLoader sets up, so
        # runs stay reproducible under training.seed.
        if self.strong_enabled:
            if self.photometric > 0 and torch.rand(1).item() < self.photometric:
                image = _photometric_distort(image)
            if self.zoom_out > 0 and torch.rand(1).item() < self.zoom_out:
                image, target = _random_zoom_out(
                    image, target, self.ZOOM_OUT_SIDE_RANGE, self.ZOOM_OUT_FILL
                )
            if self.iou_crop > 0 and torch.rand(1).item() < self.iou_crop:
                image, target = _random_iou_crop(
                    image,
                    target,
                    self.IOU_CROP_SCALE_RANGE,
                    self.IOU_CROP_ASPECT_RANGE,
                    self.IOU_CROP_MIN_IOUS,
                    self.IOU_CROP_TRIALS,
                )
            # CCTV camera geometry: high tilted mount, then the wide-angle lens.
            if self.perspective > 0 and torch.rand(1).item() < self.perspective:
                image, target = _cctv_perspective(image, target)
            if self.fisheye > 0 and torch.rand(1).item() < self.fisheye:
                image, target = _cctv_fisheye(image, target)
            # Pixel-only CCTV degradations: boxes are unchanged. The codec
            # runs last, as in the camera.
            if self.blur > 0 and torch.rand(1).item() < self.blur:
                image = _cctv_blur(image)
            if self.night > 0 and torch.rand(1).item() < self.night:
                image = _cctv_night(image)
            image = self._compress(image)
        if self.hflip > 0 and torch.rand(1).item() < self.hflip:
            image, target = _horizontal_flip(image, target)
        if self.scale_crop > 0 and torch.rand(1).item() < self.scale_crop:
            image, target = _random_scale_crop(
                image, target, self.SCALE_RANGE, self.MIN_BOX_VISIBILITY, self.MIN_BOX_SIDE_PX
            )
        return image, target

    def _compress(self, image):
        if self.h264 > 0:
            # Partition the draw into disjoint codec probabilities.
            draw = torch.rand(1).item()
            hevc_end = self.h264 + self.hevc
            if draw < self.h264:
                return _cctv_h264(image)
            if draw < hevc_end:
                return _cctv_hevc(image)
            if draw < hevc_end + self.compression:
                return _cctv_compression(image)
            return image

        # Preserve the independent draws and their order for existing recipes.
        if self.compression > 0 and torch.rand(1).item() < self.compression:
            image = _cctv_compression(image)
        if self.hevc > 0 and torch.rand(1).item() < self.hevc:
            image = _cctv_hevc(image)
        return image


def _horizontal_flip(image, target):
    import torch

    image = torch.flip(image, dims=[2])  # (C, H, W) -> flip width
    boxes = target["boxes"]
    if boxes.numel():
        width = image.shape[2]
        flipped = boxes.clone()
        flipped[:, 0] = width - boxes[:, 2]
        flipped[:, 2] = width - boxes[:, 0]
        target["boxes"] = flipped
    return image, target


def _random_scale_crop(image, target, scale_range, min_visibility, min_side_px):
    """Crop a random window of scale_range x the image, resize back to full size.

    Boxes are shifted into the crop, clipped at its edges, rescaled with the
    image, and dropped when the crop leaves too little of them (less than
    ``min_visibility`` of their area or a side under ``min_side_px``).
    """
    import torch

    _, height, width = image.shape
    low, high = scale_range
    scale = low + (high - low) * torch.rand(1).item()
    crop_h = max(1, min(height, round(height * scale)))
    crop_w = max(1, min(width, round(width * scale)))
    if crop_h == height and crop_w == width:
        return image, target

    top = int(torch.randint(0, height - crop_h + 1, (1,)).item())
    left = int(torch.randint(0, width - crop_w + 1, (1,)).item())

    cropped = image[:, top : top + crop_h, left : left + crop_w]
    image = torch.nn.functional.interpolate(
        cropped.unsqueeze(0), size=(height, width), mode="bilinear", align_corners=False
    ).squeeze(0)

    boxes = target["boxes"]
    if boxes.numel():
        shifted = boxes - boxes.new_tensor([left, top, left, top])
        clipped = shifted.clone()
        clipped[:, 0::2] = clipped[:, 0::2].clamp(0, crop_w)
        clipped[:, 1::2] = clipped[:, 1::2].clamp(0, crop_h)

        # Rescale from crop coordinates back to the full-size image.
        scale_x = width / crop_w
        scale_y = height / crop_h
        clipped = clipped * clipped.new_tensor([scale_x, scale_y, scale_x, scale_y])
        # crop_w * (width / crop_w) can land a float ulp past the edge.
        clipped[:, 0::2] = clipped[:, 0::2].clamp(0, width)
        clipped[:, 1::2] = clipped[:, 1::2].clamp(0, height)

        widths = clipped[:, 2] - clipped[:, 0]
        heights = clipped[:, 3] - clipped[:, 1]
        original_area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        visible_area = widths * heights / (scale_x * scale_y)
        keep = (
            (widths >= min_side_px)
            & (heights >= min_side_px)
            & (visible_area >= min_visibility * original_area.clamp(min=1e-6))
        )

        target["boxes"] = clipped[keep]
        target["labels"] = target["labels"][keep]
        target["iscrowd"] = target["iscrowd"][keep]
        target["area"] = (
            (target["boxes"][:, 2] - target["boxes"][:, 0])
            * (target["boxes"][:, 3] - target["boxes"][:, 1])
        )
    return image, target


def _photometric_distort(image):
    """torchvision v2 ``RandomPhotometricDistort`` defaults on a [0,1] CHW image:
    brightness (0.875-1.125), contrast (0.5-1.5), saturation (0.5-1.5), hue
    (+-0.05), each with p=0.5, contrast before or after saturation/hue at random.
    """
    import torch
    from torchvision.transforms.v2 import functional as TF

    def uniform(low, high):
        return low + (high - low) * torch.rand(1).item()

    def coin():
        return torch.rand(1).item() < 0.5

    if coin():
        image = TF.adjust_brightness(image, uniform(0.875, 1.125))
    contrast_first = coin()
    if contrast_first and coin():
        image = TF.adjust_contrast(image, uniform(0.5, 1.5))
    if coin():
        image = TF.adjust_saturation(image, uniform(0.5, 1.5))
    if coin():
        image = TF.adjust_hue(image, uniform(-0.05, 0.05))
    if not contrast_first and coin():
        image = TF.adjust_contrast(image, uniform(0.5, 1.5))
    return image.clamp(0.0, 1.0)


def _cctv_blur(image):
    """Motion blur (line kernel, 5-15 px, random angle) or defocus (Gaussian,
    sigma 0.6-2.0) on a [0,1] CHW image, half the time each. Moving hands and
    cheap CCTV optics smear small objects such as guns."""
    import math

    import torch
    from torchvision.transforms.v2 import functional as TF

    if torch.rand(1).item() < 0.5:
        sigma = 0.6 + 1.4 * torch.rand(1).item()
        ksize = 2 * math.ceil(3 * sigma) + 1
        return TF.gaussian_blur(image, kernel_size=[ksize, ksize], sigma=[sigma, sigma])
    length = int(torch.randint(5, 16, (1,)).item()) | 1  # odd, 5..15
    angle = math.pi * torch.rand(1).item()
    kernel = torch.zeros(length, length, dtype=image.dtype)
    center = (length - 1) / 2.0
    dx, dy = math.cos(angle), math.sin(angle)
    for step in torch.linspace(-center, center, steps=4 * length).tolist():
        x = int(round(center + step * dx))
        y = int(round(center + step * dy))
        kernel[y, x] = 1.0
    kernel = kernel / kernel.sum()
    weight = kernel.view(1, 1, length, length).expand(image.shape[0], 1, length, length)
    pad = length // 2
    padded = torch.nn.functional.pad(image.unsqueeze(0), (pad, pad, pad, pad), mode="reflect")
    out = torch.nn.functional.conv2d(padded, weight, groups=image.shape[0])
    return out.squeeze(0).clamp(0.0, 1.0)


def _cctv_compression(image):
    """NVR-style quality loss on a [0,1] CHW image: half the time a
    downscale (25-60% of each side) and upscale back, then always a JPEG
    round-trip at quality 15-60 (H.264 blocking/ringing proxy)."""
    import io

    import numpy as np
    import torch
    from PIL import Image

    _, height, width = image.shape
    if torch.rand(1).item() < 0.5:
        factor = 0.25 + 0.35 * torch.rand(1).item()
        small = (max(8, round(height * factor)), max(8, round(width * factor)))
        image = torch.nn.functional.interpolate(
            image.unsqueeze(0), size=small, mode="bilinear", align_corners=False, antialias=True
        )
        image = torch.nn.functional.interpolate(
            image, size=(height, width), mode="bilinear", align_corners=False
        ).squeeze(0).clamp(0.0, 1.0)
    quality = int(torch.randint(15, 61, (1,)).item())
    array = (image.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    decoded = np.asarray(Image.open(buffer).convert("RGB")).copy()
    return torch.from_numpy(decoded).permute(2, 0, 1).to(image.dtype) / 255.0


def _cctv_night(image):
    """Night / IR mode on a [0,1] CHW image: grayscale replicated to 3
    channels, a random gamma (0.8-1.8, mostly darker) and Gaussian sensor
    noise (sigma 0.01-0.06)."""
    import torch

    gray = (0.299 * image[0] + 0.587 * image[1] + 0.114 * image[2]).unsqueeze(0)
    gamma = 0.8 + 1.0 * torch.rand(1).item()
    gray = gray.clamp(0.0, 1.0) ** gamma
    sigma = 0.01 + 0.05 * torch.rand(1).item()
    gray = gray + sigma * torch.randn_like(gray)
    return gray.clamp(0.0, 1.0).expand(3, -1, -1).contiguous()


_HEVC_FALLBACK_WARNED = False
_HEVC_ERROR_WARNED = False


def _video_codec_round_trip(av, array, qp, encoder):
    """Encode and decode one RGB frame at a constant quantization parameter."""
    import io

    # Keep codec threading bounded since DataLoader workers run in parallel.
    if encoder == "libx265":
        options = {"x265-params": f"log-level=none:qp={qp}:bframes=0:pools=1:frame-threads=1"}
    else:
        options = {"x264-params": f"qp={qp}:bframes=0:threads=1"}

    buffer = io.BytesIO()
    with av.open(buffer, "w", format="matroska") as container:
        stream = container.add_stream(encoder, rate=25)
        codec = stream.codec_context
        codec.width = array.shape[1]
        codec.height = array.shape[0]
        codec.pix_fmt = "yuv420p"
        codec.options = {"preset": "ultrafast", **options}
        for packet in stream.encode(av.VideoFrame.from_ndarray(array, format="rgb24")):
            container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    buffer.seek(0)
    with av.open(buffer) as decoded_container:
        return next(decoded_container.decode(video=0)).to_ndarray(format="rgb24")


def _cctv_hevc(image, qp_range=(30, 45), downscale_p=0.5, long_side_range=(640, 1280)):
    """Simulate a CCTV H.265 stream, with the historical JPEG fallback."""
    return _cctv_video_compression(image, "libx265", qp_range, downscale_p, long_side_range)


def _cctv_h264(image, qp_range=(28, 42), downscale_p=0.5, long_side_range=(640, 1280)):
    """Simulate H.264 compression with a native libx264 round-trip."""
    return _cctv_video_compression(image, "libx264", qp_range, downscale_p, long_side_range)


def _cctv_video_compression(image, encoder, qp_range, downscale_p, long_side_range):
    """Optionally downscale before encoding, then restore the original pixel grid."""
    import numpy as np
    import torch

    try:
        import av
    except ImportError:
        av = None
    if av is None or encoder not in av.codecs_available:
        if encoder == "libx264":
            raise RuntimeError("H.264 augmentation requires PyAV with the libx264 encoder")
        global _HEVC_FALLBACK_WARNED
        if not _HEVC_FALLBACK_WARNED:
            _HEVC_FALLBACK_WARNED = True
            print("[data] WARNING: PyAV/libx265 unavailable, hevc augmentation uses the JPEG proxy")
        return _cctv_compression(image)

    _, height, width = image.shape
    work = image
    if downscale_p > 0 and torch.rand(1).item() < downscale_p:
        low, high = long_side_range
        target_long = low + (high - low) * torch.rand(1).item()
        factor = target_long / max(height, width)
        if factor < 1.0:
            small = (max(16, round(height * factor)), max(16, round(width * factor)))
            work = torch.nn.functional.interpolate(
                image.unsqueeze(0), size=small, mode="bilinear", align_corners=False, antialias=True
            ).squeeze(0)

    # Use even sides for yuv420p and at least 16 px for both encoders.
    # Remove the replicate padding after decoding.
    _, work_h, work_w = work.shape
    pad_h = max(16 - work_h, work_h % 2)
    pad_w = max(16 - work_w, work_w % 2)
    if pad_h or pad_w:
        work = torch.nn.functional.pad(work.unsqueeze(0), (0, pad_w, 0, pad_h), mode="replicate").squeeze(0)
    array = (work.clamp(0.0, 1.0).permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    array = np.ascontiguousarray(array)

    qp = int(torch.randint(qp_range[0], qp_range[1] + 1, (1,)).item())
    try:
        decoded = _video_codec_round_trip(av, array, qp, encoder)
    except Exception as exc:  # noqa: BLE001 - retain the legacy HEVC fallback
        if encoder == "libx264":
            raise RuntimeError(f"libx264 failed to encode a {array.shape[1]}x{array.shape[0]} image") from exc
        global _HEVC_ERROR_WARNED
        if not _HEVC_ERROR_WARNED:
            _HEVC_ERROR_WARNED = True
            print(f"[data] WARNING: libx265 failed on a {array.shape[1]}x{array.shape[0]} image "
                  f"({exc}); using the JPEG proxy for such images")
        return _cctv_compression(image)

    out = torch.from_numpy(decoded.copy()).permute(2, 0, 1).to(image.dtype) / 255.0
    out = out[:, :work_h, :work_w]
    if (work_h, work_w) != (height, width):
        out = torch.nn.functional.interpolate(
            out.unsqueeze(0), size=(height, width), mode="bilinear", align_corners=False
        ).squeeze(0)
    return out.clamp(0.0, 1.0)


def _box_outline_points(boxes, per_side=8):
    """(N, 4*per_side, 2) points along each xyxy box's outline, so a non-affine
    warp can be applied to the outline and the warped box re-fit around it."""
    import torch

    t = torch.linspace(0.0, 1.0, per_side, dtype=boxes.dtype)
    x1, y1, x2, y2 = (boxes[:, i : i + 1] for i in range(4))
    xs = x1 + (x2 - x1) * t
    ys = y1 + (y2 - y1) * t
    top = torch.stack([xs, y1.expand_as(xs)], dim=-1)
    bottom = torch.stack([xs, y2.expand_as(xs)], dim=-1)
    left = torch.stack([x1.expand_as(ys), ys], dim=-1)
    right = torch.stack([x2.expand_as(ys), ys], dim=-1)
    return torch.cat([top, bottom, left, right], dim=1)


def _refit_warped_boxes(target, points, width, height, min_visibility=0.25):
    """Replace target boxes by the bbox of their warped outline ``points``,
    clipped to the image; drop boxes left with < ``min_visibility`` of their
    warped area inside the frame or thinner than 1 px."""
    import torch

    if not target["boxes"].numel():
        return target
    unclipped = torch.cat([points.min(dim=1).values, points.max(dim=1).values], dim=1)
    boxes = unclipped.clone()
    boxes[:, 0::2] = boxes[:, 0::2].clamp(0, width)
    boxes[:, 1::2] = boxes[:, 1::2].clamp(0, height)
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    full = ((unclipped[:, 2] - unclipped[:, 0]) * (unclipped[:, 3] - unclipped[:, 1])).clamp(min=1e-6)
    valid = (
        ((boxes[:, 2] - boxes[:, 0]) >= 1)
        & ((boxes[:, 3] - boxes[:, 1]) >= 1)
        & (area / full >= min_visibility)
    )
    target["boxes"] = boxes[valid]
    target["labels"] = target["labels"][valid]
    target["iscrowd"] = target["iscrowd"][valid]
    target["area"] = area[valid]
    return target


def _cctv_fisheye(image, target, strength_range=(0.15, 0.5)):
    """Barrel distortion of a wide-angle (~2.8 mm, 100-110 deg) CCTV lens.

    Output radius r (normalised so the corners are at 1) samples the source at
    r * (1 + k r^2) / (1 + k): the corners stay the corners, the centre is
    magnified by (1 + k) and straight lines bow outwards, as on our own
    cameras. Boxes are re-fit around their warped outline.
    """
    import math

    import torch

    k = strength_range[0] + (strength_range[1] - strength_range[0]) * torch.rand(1).item()
    _, height, width = image.shape
    cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
    radius = math.hypot(cx, cy) or 1.0

    ys = torch.arange(height, dtype=image.dtype)
    xs = torch.arange(width, dtype=image.dtype)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    xn, yn = (grid_x - cx) / radius, (grid_y - cy) / radius
    scale = (1.0 + k * (xn * xn + yn * yn)) / (1.0 + k)
    src_x, src_y = cx + xn * scale * radius, cy + yn * scale * radius
    grid = torch.stack(
        [src_x / max(width - 1, 1) * 2.0 - 1.0, src_y / max(height - 1, 1) * 2.0 - 1.0], dim=-1
    )
    image = torch.nn.functional.grid_sample(
        image.unsqueeze(0), grid.unsqueeze(0), mode="bilinear", padding_mode="border",
        align_corners=True,
    ).squeeze(0)

    if target["boxes"].numel():
        # Forward map a source point: solve k r^3 + r - rs (1 + k) = 0 for the
        # output radius r (monotonic for k > 0, so Newton from r = rs converges).
        points = _box_outline_points(target["boxes"])
        px, py = (points[..., 0] - cx) / radius, (points[..., 1] - cy) / radius
        rs = torch.sqrt(px * px + py * py)
        r = rs.clone()
        for _ in range(12):
            r = r - (k * r ** 3 + r - rs * (1.0 + k)) / (3.0 * k * r * r + 1.0)
        ratio = torch.where(rs > 1e-9, r / rs.clamp(min=1e-9), torch.full_like(rs, 1.0 + k))
        warped = torch.stack([cx + px * ratio * radius, cy + py * ratio * radius], dim=-1)
        target = _refit_warped_boxes(target, warped, width, height)
    return image, target


def _homography(src, dst):
    """3x3 matrix mapping the 4 ``src`` (x, y) points onto the 4 ``dst`` points."""
    import torch

    rows, rhs = [], []
    for (x, y), (u, v) in zip(src, dst):
        rows.append([x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y])
        rows.append([0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y])
        rhs.extend([u, v])
    solution = torch.linalg.solve(
        torch.tensor(rows, dtype=torch.float64), torch.tensor(rhs, dtype=torch.float64)
    )
    return torch.cat([solution, solution.new_ones(1)]).view(3, 3)


def _cctv_perspective(image, target, shrink_range=(0.05, 0.25), jitter=0.03, fill=(0.485, 0.456, 0.406)):
    """Keystone of a camera mounted high and tilted down (such cameras look down
    30-45 deg): the bottom edge is pulled in by 5-25% of the width on each side,
    so verticals converge downwards, plus a small random jitter of every
    corner. Uncovered corners get the zoom-out grey. Boxes are re-fit around
    their warped outline. A 2-D warp cannot show the top of an object the way
    a real overhead view does; it only teaches the converging geometry."""
    import torch
    from torchvision.transforms.v2 import functional as TF

    _, height, width = image.shape

    def uniform(low, high):
        return low + (high - low) * torch.rand(1).item()

    shrink = uniform(*shrink_range) * width
    jx, jy = jitter * width, jitter * height
    src = [[0.0, 0.0], [width - 1.0, 0.0], [width - 1.0, height - 1.0], [0.0, height - 1.0]]
    dst = [
        [uniform(0, jx), uniform(0, jy)],
        [width - 1.0 - uniform(0, jx), uniform(0, jy)],
        [width - 1.0 - shrink - uniform(-jx, jx), height - 1.0 - uniform(0, jy)],
        [shrink + uniform(-jx, jx), height - 1.0 - uniform(0, jy)],
    ]
    image = TF.perspective(
        image, startpoints=[[round(a) for a in p] for p in src],
        endpoints=[[round(a) for a in p] for p in dst],
        interpolation=TF.InterpolationMode.BILINEAR, fill=list(fill),
    )
    if target["boxes"].numel():
        # Same rounded corners as the image warp, so boxes and pixels agree.
        matrix = _homography(
            [[float(round(a)) for a in p] for p in src], [[float(round(a)) for a in p] for p in dst]
        )
        points = _box_outline_points(target["boxes"]).to(torch.float64)
        homogeneous = torch.cat([points, torch.ones_like(points[..., :1])], dim=-1) @ matrix.T
        warped = (homogeneous[..., :2] / homogeneous[..., 2:3]).to(target["boxes"].dtype)
        target = _refit_warped_boxes(target, warped, width, height)
    return image, target


def _random_zoom_out(image, target, side_range, fill):
    """Shrink the image into a random spot of a canvas ``r`` times its size.

    Equivalent to torchvision's ``RandomZoomOut`` / Paddle's ``RandomExpand``
    after the model's square stretch, but the canvas is kept at the image's own
    size and the content is scaled down by ``1/r`` instead — a 4x canvas of a
    1080p frame would otherwise be a ~400 MB float tensor per sample.
    """
    import torch

    _, height, width = image.shape
    low, high = side_range
    ratio = low + (high - low) * torch.rand(1).item()
    new_h = max(1, round(height / ratio))
    new_w = max(1, round(width / ratio))
    if new_h == height and new_w == width:
        return image, target

    top = int(torch.randint(0, height - new_h + 1, (1,)).item())
    left = int(torch.randint(0, width - new_w + 1, (1,)).item())
    canvas = image.new_tensor(fill).view(3, 1, 1).expand(3, height, width).clone()
    # Antialiased: a plain bilinear shrink of up to 4x samples only a 2x2
    # neighbourhood, so small objects would come out jagged in a way real
    # distant objects never look.
    canvas[:, top : top + new_h, left : left + new_w] = torch.nn.functional.interpolate(
        image.unsqueeze(0), size=(new_h, new_w), mode="bilinear", align_corners=False,
        antialias=True,
    ).squeeze(0)

    boxes = target["boxes"]
    if boxes.numel():
        scale_x = new_w / width
        scale_y = new_h / height
        moved = boxes * boxes.new_tensor([scale_x, scale_y, scale_x, scale_y])
        moved = moved + moved.new_tensor([left, top, left, top])
        # SanitizeBoundingBoxes(min_size=1): a box shrunk under a pixel has no
        # pixels left to learn from.
        valid = ((moved[:, 2] - moved[:, 0]) >= 1) & ((moved[:, 3] - moved[:, 1]) >= 1)
        target["boxes"] = moved[valid]
        target["labels"] = target["labels"][valid]
        target["iscrowd"] = target["iscrowd"][valid]
        target["area"] = (
            (target["boxes"][:, 2] - target["boxes"][:, 0])
            * (target["boxes"][:, 3] - target["boxes"][:, 1])
        )
    return canvas, target


def _random_iou_crop(image, target, scale_range, aspect_range, min_ious, trials):
    """SSD-style ``RandomIoUCrop`` (torchvision v2 / Paddle ``RandomCrop``).

    Draws a minimum IoU from ``min_ious`` (1.0 = leave the image alone), then
    searches up to ``trials`` crops of ``scale_range`` x each side with an
    aspect in ``aspect_range`` that contain at least one box centre and overlap
    some box by at least that IoU. Boxes whose centre falls outside the crop
    are dropped, the rest clipped. The crop is resized back to the image's own
    size so nothing downstream changes shape (as ``_random_scale_crop`` does).
    A background image (no boxes) gets a plain crop under the same size limits.
    """
    import torch
    from torchvision.ops import box_iou

    _, height, width = image.shape
    boxes = target["boxes"]
    has_boxes = boxes.numel() > 0

    # Bounded where torchvision loops forever: a hopeless min-IoU draw falls
    # through to the next draw, and after a few the image is kept as is.
    for _ in range(10):
        pick = int(torch.randint(len(min_ious), (1,)).item())
        min_iou = min_ious[pick]
        if min_iou >= 1.0:
            return image, target
        for _ in range(trials):
            low, high = scale_range
            crop_w = int(width * (low + (high - low) * torch.rand(1).item()))
            crop_h = int(height * (low + (high - low) * torch.rand(1).item()))
            if crop_w <= 0 or crop_h <= 0:
                continue
            aspect = crop_w / crop_h
            if not aspect_range[0] <= aspect <= aspect_range[1]:
                continue
            left = int((width - crop_w) * torch.rand(1).item())
            top = int((height - crop_h) * torch.rand(1).item())
            right, bottom = left + crop_w, top + crop_h

            if has_boxes:
                cx = (boxes[:, 0] + boxes[:, 2]) / 2
                cy = (boxes[:, 1] + boxes[:, 3]) / 2
                inside = (cx > left) & (cx < right) & (cy > top) & (cy < bottom)
                if not inside.any():
                    continue
                crop_box = boxes.new_tensor([[left, top, right, bottom]])
                if box_iou(boxes[inside], crop_box).max().item() < min_iou:
                    continue
            else:
                inside = torch.zeros((0,), dtype=torch.bool)
            return _apply_crop(image, target, inside, left, top, crop_w, crop_h)
    return image, target


def _apply_crop(image, target, keep, left, top, crop_w, crop_h):
    """Cut ``image`` to the window, keep the ``keep`` boxes clipped into it,
    and resize the window back to the original image size."""
    import torch

    _, height, width = image.shape
    cropped = image[:, top : top + crop_h, left : left + crop_w]
    image = torch.nn.functional.interpolate(
        cropped.unsqueeze(0), size=(height, width), mode="bilinear", align_corners=False
    ).squeeze(0)

    if target["boxes"].numel():
        scale_x = width / crop_w
        scale_y = height / crop_h
        boxes = target["boxes"][keep] - target["boxes"].new_tensor([left, top, left, top])
        boxes[:, 0::2] = boxes[:, 0::2].clamp(0, crop_w) * scale_x
        boxes[:, 1::2] = boxes[:, 1::2].clamp(0, crop_h) * scale_y
        boxes[:, 0::2] = boxes[:, 0::2].clamp(0, width)
        boxes[:, 1::2] = boxes[:, 1::2].clamp(0, height)
        # SanitizeBoundingBoxes(min_size=1)
        valid = ((boxes[:, 2] - boxes[:, 0]) >= 1) & ((boxes[:, 3] - boxes[:, 1]) >= 1)
        target["boxes"] = boxes[valid]
        target["labels"] = target["labels"][keep][valid]
        target["iscrowd"] = target["iscrowd"][keep][valid]
        target["area"] = (
            (target["boxes"][:, 2] - target["boxes"][:, 0])
            * (target["boxes"][:, 3] - target["boxes"][:, 1])
        )
    return image, target


def set_strong_augmentations(loader, enabled: bool) -> bool:
    """Toggle the strong augmentations on every ``TrainAugmentations`` reachable
    from ``loader`` (through Subset/ConcatDataset wrappers). Takes effect for
    the next epoch's workers, which re-pickle the dataset. Returns whether any
    augmentation object was found."""
    found = False
    stack = [getattr(loader, "dataset", loader)]
    seen = set()
    while stack:
        dataset = stack.pop()
        if id(dataset) in seen:
            continue
        seen.add(id(dataset))
        transforms = getattr(dataset, "transforms", None)
        if isinstance(transforms, TrainAugmentations):
            transforms.strong_enabled = enabled
            found = True
        inner = getattr(dataset, "dataset", None)
        if inner is not None:
            stack.append(inner)
        stack.extend(getattr(dataset, "datasets", None) or [])
    return found


def build_train_augmentations(dataset_config: DatasetConfig):
    """The transforms callable for a train dataset, or None when unconfigured."""
    fractions = {k: v for k, v in (dataset_config.augmentation or {}).items() if v > 0}
    if not fractions:
        return None
    return TrainAugmentations(fractions)


def build_dataset(
    dataset_config: DatasetConfig,
    transforms=None,
    require_labels: bool = False,
) -> YoloDetectionDataset:
    print(
        f"[data] Building dataset name={dataset_config.name} role={dataset_config.role} "
        f"classes={len(dataset_config.classes)} transforms={transforms is not None}"
    )
    return YoloDetectionDataset(
        images_dir=dataset_config.images,
        labels_dir=dataset_config.labels,
        classes=dataset_config.classes,
        transforms=transforms,
        require_labels=require_labels,
    )


class ResumableSampler(Sampler):
    """A shuffling sampler whose order is a pure function of ``(seed, epoch)``.

    That is what makes a mid-epoch resume exact: :meth:`set_epoch` with
    ``start`` skips the samples already trained on, and the rest come in the
    order they would have. ``rank``/``world`` shard what remains, so the resume
    can also happen on a different number of GPUs. Used instead of
    ``shuffle=True`` when ``training.checkpoint_minutes`` is set, and always
    under DDP.

    Every rank gets the same number of samples (the last ``< world`` of the
    remainder are dropped for the epoch), so every rank runs the same number of
    batches and of synced steps. ``k`` batches of ``b`` on every rank consume
    exactly the first ``k * b * world`` positions of the remainder, which is
    how the trainer turns its progress into ``start`` for a resume.
    """

    def __init__(self, data_len: int, seed: int = 0, rank: int = 0, world: int = 1):
        self.data_len = int(data_len)
        self.seed = int(seed)
        self.rank = int(rank)
        self.world = max(1, int(world))
        self.epoch = 0
        self.start = 0

    def set_epoch(self, epoch: int, start: int = 0) -> None:
        self.epoch = int(epoch)
        self.start = max(0, int(start))

    def order(self) -> list:
        generator = torch.Generator()
        generator.manual_seed(self.seed * 1_000_003 + self.epoch)
        return torch.randperm(self.data_len, generator=generator).tolist()

    def __iter__(self):
        remaining = self.order()[self.start:]
        usable = len(remaining) - len(remaining) % self.world
        return iter(remaining[:usable][self.rank::self.world])

    def __len__(self) -> int:
        return max(0, self.data_len - self.start) // self.world


def build_train_dataloader(
    config: ExperimentConfig,
    dataset_config: DatasetConfig,
) -> DataLoader:
    transforms = build_train_augmentations(dataset_config)
    if transforms is not None:
        print(
            f"[data] Train augmentations for {dataset_config.name}: "
            f"{transforms.describe()}"
        )
    dataset = build_dataset(dataset_config, transforms=transforms)
    # Mid-epoch checkpoints need a reproducible order (see ResumableSampler);
    # the seed is set per run by the trainer (and kept in its checkpoint).
    # Under DDP it is also what shards the data across the ranks.
    world = _ddp_world()
    sampler = (ResumableSampler(len(dataset), seed=config.training.seed or 0,
                                rank=_ddp_rank(), world=world)
               if config.training.checkpoint_minutes or world > 1 else None)
    print(
        f"[data] Building train dataloader dataset={dataset_config.name} "
        f"batch_size={config.training.batch_size} workers={config.training.num_workers} "
        f"shuffle=True{' (resumable order)' if sampler is not None else ''}"
    )
    return DataLoader(
        dataset,
        batch_size=config.training.batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=config.training.num_workers,
        collate_fn=detection_collate_fn,
        pin_memory=_cuda_is_available(),
        worker_init_fn=_train_worker_init,
    )


def _train_worker_init(worker_id: int) -> None:  # noqa: ARG001
    """Train loader workers outlive SIGTERM. A stop reaches the whole process
    group (and torchrun forwards it to its workers' groups), but the trainer
    only stops at its next step, checkpointing (under DDP every rank together,
    at the window end): it needs the batches still in flight. The workers exit
    with the trainer, and SIGKILL still takes them down."""
    import signal

    signal.signal(signal.SIGTERM, signal.SIG_IGN)


def build_eval_dataloader(
    dataset_config: Optional[DatasetConfig],
    config: ExperimentConfig,
) -> Optional[DataLoader]:
    if dataset_config is None:
        return None

    batch_size = config.evaluation.batch_size or config.training.batch_size
    num_workers = config.evaluation.num_workers
    if num_workers is None:
        num_workers = config.training.num_workers

    # Eval requires labels: a val/test set with none makes every loss and mAP
    # meaningless, so surface it as a hard error instead of "training complete".
    dataset = build_dataset(dataset_config, require_labels=dataset_config.labels is not None)
    print(
        f"[data] Building eval dataloader dataset={dataset_config.name} "
        f"batch_size={batch_size} workers={num_workers} shuffle=False"
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=detection_collate_fn,
        pin_memory=_cuda_is_available(),
    )


def _ddp_world() -> int:
    import torch.distributed as dist

    return dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1


def _ddp_rank() -> int:
    import torch.distributed as dist

    return dist.get_rank() if dist.is_available() and dist.is_initialized() else 0


def _cuda_is_available() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return torch.cuda.is_available()
