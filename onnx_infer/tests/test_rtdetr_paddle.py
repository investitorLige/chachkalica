"""The bare-Paddle RT-DETR decode, and the single-output split that feeds it."""

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from onnx_infer.arch import get_handler  # noqa: E402


def test_decodes_cxcywh_and_best_class():
    raw = np.array([
        [0.5, 0.5, 0.2, 0.4, 0.9, 0.1],
        [0.25, 0.75, 0.1, 0.1, 0.2, 0.7],
    ], dtype=np.float32)
    boxes, scores, labels = get_handler("rtdetr_paddle").adapt_outputs([raw])
    np.testing.assert_allclose(boxes, [[0.4, 0.3, 0.6, 0.7], [0.2, 0.7, 0.3, 0.8]], atol=1e-6)
    np.testing.assert_allclose(scores, [0.9, 0.7])
    assert labels.tolist() == [0, 1] and labels.dtype == np.int64


def test_accepts_a_leading_batch_axis_and_one_class():
    raw = np.zeros((1, 300, 5), dtype=np.float32)
    boxes, scores, labels = get_handler("rtdetr_paddle").adapt_outputs([raw])
    assert boxes.shape == (300, 4) and scores.shape == (300,) and labels.shape == (300,)


def test_refuses_a_contract_a_triple():
    with pytest.raises(ValueError):
        get_handler("rtdetr_paddle").adapt_outputs(
            [np.zeros((4, 4)), np.zeros(4), np.zeros(4)])


def test_single_output_split_per_image():
    torch = pytest.importorskip("torch")
    from trt_infer.session import _split_single

    batched = torch.arange(2 * 3 * 5, dtype=torch.float32).reshape(2, 3, 5)
    parts = _split_single([batched], 2)
    assert len(parts) == 2 and all(len(p) == 1 for p in parts)
    assert torch.equal(parts[1][0], batched[1])

    unbatched = batched[0]
    assert torch.equal(_split_single([unbatched], 1)[0][0], unbatched)
    with pytest.raises(RuntimeError):
        _split_single([unbatched], 2)
