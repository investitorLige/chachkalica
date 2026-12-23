"""RT-DETR service handler for a bare PaddleDetection export.

A PaddleDetection RT-DETR exported with its ``DETRPostProcess`` excluded, and
not through this repo's export wrapper (``onnx_export/arch/rtdetr.py``), emits a
single raw output instead of Contract A's ``(boxes, scores, labels)``:

  * ``[B, Q, 4 + C]`` — per query, ``cx, cy, w, h`` normalized ``[0,1]`` over
    the model input, then ``C`` per-class scores, already sigmoided.

So this handler does what the wrapper would have baked into the graph: centre to
xyxy, and the best class per query as the label. Boxes stay normalized, so the
meta says ``box_coords: "input_normalized"`` exactly as for ``rtdetr``. Every
query is returned — the score threshold downstream drops the rest, and DETR
needs no NMS.

The engine's input is the raw RGB ``[0,1]`` image (``input_scale: "unit"``, no
``normalize``); the Paddle export folds nothing else in.
"""

from __future__ import annotations

import numpy as np

from .base import ArchHandler


class RTDetrPaddleHandler(ArchHandler):
    name = "rtdetr_paddle"

    def adapt_outputs(
        self, outputs: list[np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if len(outputs) != 1:
            raise ValueError(
                f"{self.name}: expected 1 graph output [Q, 4 + C], got {len(outputs)}"
            )
        raw = np.asarray(outputs[0], dtype=np.float32)
        raw = raw.reshape(-1, raw.shape[-1])
        if raw.shape[1] < 5:
            raise ValueError(
                f"{self.name}: expected [Q, 4 + C] with C >= 1, got {raw.shape}"
            )
        cx, cy, w, h = raw[:, 0], raw[:, 1], raw[:, 2], raw[:, 3]
        boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
        class_scores = raw[:, 4:]
        labels = class_scores.argmax(axis=1).astype(np.int64)
        scores = class_scores.max(axis=1)
        return boxes.astype(np.float32), scores.astype(np.float32), labels
