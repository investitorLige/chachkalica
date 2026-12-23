"""Classical image-quality measures: one frame at a time, or around one box.

Brightness and contrast say how a frame is exposed. They cannot say whether a
pistol is visible: a well-exposed frame can hold a black pistol against a black
jacket, and a sharp street can hold a motion-blurred person. So beside the
frame-wide numbers this measures the neighbourhood of each labelled box -- the
box against a ring of context around it.

Every measure is a fixed formula with fixed parameters (recorded in
:data:`PARAMETERS` and versioned by :data:`VERSION`), computed with OpenCV on
the decoded pixels. None of them is a learned score. Limits, said once here and
again in each tag's description:

* a box is not a mask, so "inside the box" includes background -- a thin
  diagonal rifle's box is mostly not rifle. Box-based contrast is an
  approximation that underestimates the object's own contrast;
* sharpness of a small crop is mostly the sharpness of whatever texture is in
  it, and of a tiny crop it is noise. Crops under :data:`MIN_BOX_PIXELS` pixels
  are reported as unreliable rather than given a number;
* blockiness looks for the 8x8 grid of JPEG / MPEG-2 style codecs. H.264/H.265
  damage (blur, ringing, larger blocks) is only partly visible to it;
* "monochrome" means the pixels carry no colour. An IR camera and a grey scene
  shot in colour look the same to it; only metadata can tell them apart.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

VERSION = 1

#: Luma at or below which a pixel is "crushed to black", at or above which it
#: is "clipped to white". 16 and 239 are the video-range limits: footage that
#: hits them has lost the detail there.
DARK_LUMA = 16
CLIPPED_LUMA = 239

#: Canny thresholds on 8-bit luma. Fixed rather than adaptive, so that "edge
#: density" means the same on every frame -- an adaptive threshold would find
#: edges in noise on a dark frame.
CANNY_LOW, CANNY_HIGH = 50, 150

#: Frame-wide edge density and colourfulness are measured on the frame resized
#: to this long side: a 4K frame's edge count is otherwise mostly a function of
#: its resolution.
EDGE_LONG_SIDE = 1024

#: Noise and blockiness need native pixels (a resize averages the noise away
#: and moves the block grid), so they run on a centred crop of at most this.
NATIVE_CROP = 1024

#: Colourfulness (Hasler & Süsstrunk) under which a frame counts as monochrome.
#: A grey world scores 0; an overcast colour scene stays above ~5.
MONOCHROME_COLOURFULNESS = 3.0

#: Each side of a box is padded by this share of the box's long side to make
#: its context ring.
CONTEXT_PAD = 0.5

#: Fewest pixels a box crop (and its ring) must hold for its measures to mean
#: anything: an 8x8 crop.
MIN_BOX_PIXELS = 64

#: Gradient-orientation histogram bins for texture similarity.
ORIENTATION_BINS = 8

PARAMETERS = {
    "dark_luma": DARK_LUMA, "clipped_luma": CLIPPED_LUMA,
    "canny": [CANNY_LOW, CANNY_HIGH], "edge_long_side": EDGE_LONG_SIDE,
    "native_crop": NATIVE_CROP, "monochrome_colourfulness": MONOCHROME_COLOURFULNESS,
    "context_pad": CONTEXT_PAD, "min_box_pixels": MIN_BOX_PIXELS,
    "orientation_bins": ORIENTATION_BINS, "block_step_floor": 0.5,
}


def _entropy(gray: np.ndarray, mask: np.ndarray | None = None) -> float:
    histogram = cv2.calcHist([gray], [0], mask, [256], [0, 256]).ravel()
    total = histogram.sum()
    if total <= 0:
        return 0.0
    p = histogram[histogram > 0] / total
    return float(-(p * np.log2(p)).sum())


def _centre_crop(image: np.ndarray, size: int) -> np.ndarray:
    height, width = image.shape[:2]
    top = max(0, (height - size) // 2)
    left = max(0, (width - size) // 2)
    return image[top:top + size, left:left + size]


def noise_sigma(gray: np.ndarray) -> float | None:
    """Immerkær's fast noise estimate: the residual of a Laplacian-difference
    kernel that cancels smooth structure, as a Gaussian sigma in luma units."""
    height, width = gray.shape[:2]
    if height < 3 or width < 3:
        return None
    kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)
    response = cv2.filter2D(gray.astype(np.float64), -1, kernel, borderType=cv2.BORDER_REPLICATE)
    inner = np.abs(response[1:-1, 1:-1]).sum()
    return float(math.sqrt(math.pi / 2) * inner / (6.0 * (width - 2) * (height - 2)))


#: Floor under the in-block step, in luma: a block compressed to one flat
#: colour has no step inside it at all, and that is the blockiest case there
#: is, not an undefined one.
BLOCK_STEP_FLOOR = 0.5


def blockiness(gray: np.ndarray) -> float | None:
    """Mean step across 8-pixel block boundaries over the mean step inside
    blocks, averaged over both axes. About 1 with no grid, above with one;
    ``None`` for an image too small to hold two blocks."""
    image = gray.astype(np.float64)
    ratios = []
    for axis in (1, 0):
        steps = np.abs(np.diff(image, axis=axis))
        if steps.shape[axis] < 16:
            continue
        positions = np.arange(steps.shape[axis])
        boundary = (positions + 1) % 8 == 0
        on = steps.take(np.nonzero(boundary)[0], axis=axis).mean()
        off = steps.take(np.nonzero(~boundary)[0], axis=axis).mean()
        ratios.append((on + BLOCK_STEP_FLOOR) / (off + BLOCK_STEP_FLOOR))
    return float(np.mean(ratios)) if ratios else None


def colourfulness(bgr: np.ndarray) -> float:
    """Hasler & Süsstrunk's colourfulness: spread and mean of the opponent
    channels. 0 for a grey image."""
    b, g, r = (bgr[..., i].astype(np.float64) for i in range(3))
    rg = r - g
    yb = 0.5 * (r + g) - b
    return float(math.hypot(rg.std(), yb.std()) + 0.3 * math.hypot(rg.mean(), yb.mean()))


def frame_quality(gray: np.ndarray, bgr: np.ndarray | None = None) -> dict:
    """Frame-wide quality measures beside brightness and contrast."""
    height, width = gray.shape[:2]
    stride = max(1, int(math.sqrt(gray.size / 1_000_000)))
    sample = gray[::stride, ::stride]
    out = {
        "dark share": round(float(np.mean(sample <= DARK_LUMA)), 5),
        "clipped share": round(float(np.mean(sample >= CLIPPED_LUMA)), 5),
        "entropy": round(_entropy(np.ascontiguousarray(sample)), 4),
    }
    scale = min(1.0, EDGE_LONG_SIDE / max(height, width))
    small = gray if scale >= 1 else cv2.resize(
        gray, (max(1, round(width * scale)), max(1, round(height * scale))),
        interpolation=cv2.INTER_AREA)
    out["edge density"] = round(float(np.mean(cv2.Canny(small, CANNY_LOW, CANNY_HIGH) > 0)), 5)
    native = _centre_crop(gray, NATIVE_CROP)
    sigma = noise_sigma(native)
    if sigma is not None:
        out["noise"] = round(sigma, 4)
    blocks = blockiness(native)
    if blocks is not None:
        out["blockiness"] = round(blocks, 4)
    if bgr is not None and bgr.ndim == 3 and bgr.shape[2] == 3:
        colour_sample = bgr[::stride, ::stride]
        out["colourfulness"] = round(colourfulness(colour_sample), 4)
    return out


# --------------------------------------------------------------------------
# around one box


def _orientation_histogram(gx: np.ndarray, gy: np.ndarray, mask: np.ndarray) -> np.ndarray:
    magnitude = np.hypot(gx, gy)[mask]
    angle = (np.arctan2(gy, gx)[mask] % np.pi) / np.pi  # orientation, not direction
    bins = np.minimum((angle * ORIENTATION_BINS).astype(int), ORIENTATION_BINS - 1)
    histogram = np.bincount(bins, weights=magnitude, minlength=ORIENTATION_BINS)
    total = histogram.sum()
    return histogram / total if total > 0 else histogram


def box_quality(gray: np.ndarray, lab: np.ndarray | None, box) -> dict:
    """The box's pixels against a ring of context around it.

    ``box`` is pixel xyxy in the frame. Returns ``{"reliable": False}`` when the
    box or its ring holds too few pixels to measure, and otherwise every
    measure below, keyed as the tags name them.
    """
    height, width = gray.shape[:2]
    x0, y0, x1, y1 = (float(value) for value in box)
    pad = CONTEXT_PAD * max(x1 - x0, y1 - y0)
    # Clipping-safe: both regions are cut to the frame, so a box on the border
    # has a one-sided ring rather than an out-of-range index.
    cx0, cy0 = max(0, int(math.floor(x0 - pad))), max(0, int(math.floor(y0 - pad)))
    cx1, cy1 = min(width, int(math.ceil(x1 + pad))), min(height, int(math.ceil(y1 + pad)))
    bx0, by0 = max(cx0, int(round(x0))), max(cy0, int(round(y0)))
    bx1, by1 = min(cx1, int(round(x1))), min(cy1, int(round(y1)))
    if bx1 <= bx0 or by1 <= by0:
        return {"reliable": False}

    context = gray[cy0:cy1, cx0:cx1].astype(np.float64)
    inside = np.zeros(context.shape, dtype=bool)
    inside[by0 - cy0:by1 - cy0, bx0 - cx0:bx1 - cx0] = True
    ring = ~inside
    if inside.sum() < MIN_BOX_PIXELS or ring.sum() < MIN_BOX_PIXELS:
        return {"reliable": False}

    laplacian = cv2.Laplacian(context, cv2.CV_64F, ksize=3)
    gx = cv2.Sobel(context, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(context, cv2.CV_64F, 0, 1, ksize=3)
    energy = gx * gx + gy * gy

    lap_in, lap_ring = float(laplacian[inside].var()), float(laplacian[ring].var())
    mean_in, mean_ring = float(context[inside].mean()), float(context[ring].mean())
    std_ring = float(context[ring].std())
    grad_in = float(np.sqrt(energy[inside]).mean())
    grad_ring = float(np.sqrt(energy[ring]).mean())

    hist_in = _orientation_histogram(gx, gy, inside)
    hist_ring = _orientation_histogram(gx, gy, ring)

    context_u8 = np.clip(context, 0, 255).astype(np.uint8)
    out = {
        "reliable": True,
        "sharpness": round(lap_in, 3),
        "tenengrad": round(float(energy[inside].mean()), 3),
        "context sharpness": round(lap_ring, 3),
        "relative sharpness": round(lap_in / (lap_ring + 1.0), 4),
        "luminance": round(mean_in, 3),
        "luminance difference": round(abs(mean_in - mean_ring), 3),
        "local contrast": round(abs(mean_in - mean_ring) / (std_ring + 1.0), 4),
        "edge contrast": round(grad_in / (grad_ring + 1.0), 4),
        "texture similarity": round(float(np.minimum(hist_in, hist_ring).sum()), 4),
        "context edge density": round(float(np.mean(cv2.Canny(context_u8, CANNY_LOW, CANNY_HIGH) > 0)), 5),
        "context entropy": round(_entropy(context_u8), 4),
        "dark share": round(float(np.mean(context[inside] <= DARK_LUMA)), 5),
        "clipped share": round(float(np.mean(context[inside] >= CLIPPED_LUMA)), 5),
    }
    if lab is not None:
        lab_context = lab[cy0:cy1, cx0:cx1].astype(np.float64)
        # OpenCV's 8-bit Lab is L*255/100 and a, b offset by 128; back to CIE units.
        scale = np.array([100.0 / 255.0, 1.0, 1.0])
        offset = np.array([0.0, 128.0, 128.0])
        mean_lab_in = (lab_context[inside].mean(axis=0) - offset) * scale
        mean_lab_ring = (lab_context[ring].mean(axis=0) - offset) * scale
        out["colour difference"] = round(float(np.linalg.norm(mean_lab_in - mean_lab_ring)), 3)
    return out
