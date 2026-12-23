"""Pure-numpy tests for the generic preprocess/postprocess (no torch/ORT needed)."""

import numpy as np
import pytest

from onnx_infer.meta import InputSpec, ModelMeta, Normalize
from onnx_infer.preprocess import Transform, _resize_chw, preprocess
from onnx_infer.postprocess import to_friendy


def _meta(**input_kwargs):
    return ModelMeta(
        arch="retinanet",
        num_classes=2,
        class_map={0: "a", 1: "b"},
        score_threshold=0.05,
        input=InputSpec(**input_kwargs),
        normalize=None,
    )


def test_resize_none_is_identity():
    img = np.random.rand(3, 40, 50).astype(np.float32)
    batched, tf = preprocess(img, _meta(resize_mode="none"))
    assert batched.shape == (1, 3, 40, 50)
    np.testing.assert_array_equal(batched[0], img)
    assert (tf.scale_x, tf.scale_y, tf.pad_x, tf.pad_y) == (1.0, 1.0, 0, 0)
    assert (tf.orig_w, tf.orig_h) == (50, 40)


def test_pad_to_multiple_bottom_right():
    img = np.ones((3, 30, 50), dtype=np.float32)
    batched, tf = preprocess(img, _meta(resize_mode="none", multiple=32, pad_value=0.0))
    assert batched.shape == (1, 3, 32, 64)  # ceil(30->32), ceil(50->64)
    assert np.all(batched[0, :, :30, :50] == 1.0)      # original preserved, top-left
    assert np.all(batched[0, :, 30:, :] == 0.0)         # bottom pad
    assert np.all(batched[0, :, :, 50:] == 0.0)         # right pad
    assert (tf.pad_x, tf.pad_y) == (0, 0)               # bottom-right pad => no origin shift


def test_normalize_applied():
    img = np.full((3, 8, 8), 0.5, dtype=np.float32)
    meta = ModelMeta(
        arch="rtdetr", num_classes=1, class_map={0: "a"}, score_threshold=0.5,
        input=InputSpec(resize_mode="none"),
        normalize=Normalize(mean=(0.5, 0.5, 0.5), std=(0.25, 0.25, 0.25)),
    )
    batched, _ = preprocess(img, meta)
    np.testing.assert_allclose(batched[0], 0.0, atol=1e-6)  # (0.5-0.5)/0.25 == 0


def test_byte_scale():
    img = np.full((3, 4, 4), 1.0, dtype=np.float32)
    batched, _ = preprocess(img, _meta(resize_mode="none", input_scale="byte"))
    np.testing.assert_allclose(batched[0], 255.0, atol=1e-4)


def test_resize_constant_preserved():
    img = np.full((3, 10, 12), 0.7, dtype=np.float32)
    out = _resize_chw(img, 20, 8)
    assert out.shape == (3, 20, 8)
    np.testing.assert_allclose(out, 0.7, atol=1e-6)  # bilinear of a constant is constant


def test_square_transform_scales():
    img = np.random.rand(3, 100, 200).astype(np.float32)
    batched, tf = preprocess(img, _meta(resize_mode="square", size=50))
    assert batched.shape == (1, 3, 50, 50)
    assert tf.scale_x == 50 / 200
    assert tf.scale_y == 50 / 100


def test_to_friendy_maps_back_identity_transform():
    # xyxy [10,20,30,60] in a 100(w) x 200(h) image; scale=1, pad=0.
    boxes = np.array([[10, 20, 30, 60]], dtype=np.float32)
    scores = np.array([0.9], dtype=np.float32)
    labels = np.array([1], dtype=np.int64)
    tf = Transform(scale_x=1.0, scale_y=1.0, pad_x=0, pad_y=0, orig_w=100, orig_h=200)
    out = to_friendy(boxes, scores, labels, tf, score_threshold=0.05)
    # cx=20,cy=40,w=20,h=40 -> normalized by (100,200)
    np.testing.assert_allclose(out[0, :4], [0.2, 0.2, 0.2, 0.2], atol=1e-6)
    assert out[0, 4] == pytest.approx(0.9)
    assert out[0, 5] == 1.0


def test_to_friendy_inverts_scale_and_pad():
    # A box in a resized+padded frame maps back through the recorded transform.
    tf = Transform(scale_x=0.5, scale_y=0.5, pad_x=4, pad_y=6, orig_w=100, orig_h=100)
    # original box xyxy [20,20,40,40] -> input px: *0.5 then +pad = [14,16,24,26]
    boxes = np.array([[14, 16, 24, 26]], dtype=np.float32)
    out = to_friendy(boxes, np.array([0.8], np.float32), np.array([0], np.int64), tf, 0.05)
    # back to original: cx=30,cy=30,w=20,h=20 over 100 -> 0.3,0.3,0.2,0.2
    np.testing.assert_allclose(out[0, :4], [0.3, 0.3, 0.2, 0.2], atol=1e-5)


def test_to_friendy_threshold_and_empty():
    boxes = np.array([[0, 0, 10, 10], [0, 0, 5, 5]], dtype=np.float32)
    scores = np.array([0.9, 0.1], dtype=np.float32)
    labels = np.array([0, 1], dtype=np.int64)
    tf = Transform(1.0, 1.0, 0, 0, 100, 100)
    out = to_friendy(boxes, scores, labels, tf, score_threshold=0.5)
    assert out.shape == (1, 6)  # only the 0.9 box survives
    empty = to_friendy(np.zeros((0, 4), np.float32), np.zeros((0,), np.float32),
                       np.zeros((0,), np.int64), tf, 0.5)
    assert empty.shape == (0, 6)


def test_letterbox_plan_records_canvas_alongside_content():
    # 100(h) x 50(w) source, letterboxed onto 640: longest side hits 640 exactly,
    # the short side keeps its aspect, and the pad fills the rest of the square.
    img = np.random.rand(3, 100, 50).astype(np.float32)
    batched, tf = preprocess(img, _meta(resize_mode="letterbox", size=640, pad_value=0.0))
    assert batched.shape == (1, 3, 640, 640)
    assert (tf.canvas_w, tf.canvas_h) == (640, 640)
    # Content is 320x640 at the top-left; scale_* describe it, not the canvas.
    assert tf.scale_y == pytest.approx(640 / 100)
    assert tf.scale_x == pytest.approx(320 / 50)
    assert (tf.pad_x, tf.pad_y) == (0, 0)
    # Bottom-right margin is the raw pad value, the content is not.
    np.testing.assert_allclose(batched[0, :, :, 320:], 0.0)


def test_to_friendy_normalized_undoes_letterbox_padding():
    """A normalized box over a padded canvas is not that fraction of the image.

    The model input is 640x640 but only the left 320px is real content, so a
    box spanning the full content width reads as 0.5 of the canvas and has to
    come back out as 1.0 of the original image.
    """
    tf = Transform(scale_x=320 / 50, scale_y=640 / 100, pad_x=0, pad_y=0,
                   orig_w=50, orig_h=100, canvas_w=640, canvas_h=640)
    # Full-content box: x over [0, 0.5] of the canvas, y over all of it.
    boxes = np.array([[0.0, 0.0, 0.5, 1.0]], dtype=np.float32)
    out = to_friendy(boxes, np.array([0.9], np.float32), np.array([0], np.int64),
                     tf, 0.05, box_coords="input_normalized")
    # cx=0.5, cy=0.5, w=1.0, h=1.0 over the original image.
    np.testing.assert_allclose(out[0, :4], [0.5, 0.5, 1.0, 1.0], atol=1e-6)


def test_to_friendy_normalized_unchanged_without_padding():
    """The stretch path must be bit-identical to before the canvas fields existed."""
    stretched = Transform(scale_x=640 / 50, scale_y=640 / 100, pad_x=0, pad_y=0,
                          orig_w=50, orig_h=100, canvas_w=640, canvas_h=640)
    unrecorded = Transform(scale_x=640 / 50, scale_y=640 / 100, pad_x=0, pad_y=0,
                           orig_w=50, orig_h=100)
    boxes = np.array([[0.1, 0.2, 0.3, 0.6]], dtype=np.float32)
    args = (np.array([0.9], np.float32), np.array([0], np.int64))
    with_canvas = to_friendy(boxes, *args, stretched, 0.05, box_coords="input_normalized")
    without = to_friendy(boxes, *args, unrecorded, 0.05, box_coords="input_normalized")
    np.testing.assert_allclose(with_canvas, without, atol=1e-7)
    np.testing.assert_allclose(with_canvas[0, :4], [0.2, 0.4, 0.2, 0.4], atol=1e-6)


# ── per-channel pad_value ────────────────────────────────────────────────────
# A grey letterbox margin cannot be one number once per-channel normalization is
# in play, which is the regime a D-FINE person-crop model trains in: its dataset
# is padded with grey 114 *before* normalizing, so the margin the service has to
# reproduce is three different normalized values.

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
GREY_114 = 114.0 / 255.0
# (grey - mean) / std, per channel.
GREY_114_NORMALIZED = tuple(
    (GREY_114 - m) / s for m, s in zip(IMAGENET_MEAN, IMAGENET_STD)
)


def _normalized_meta(**input_kwargs):
    return ModelMeta(
        arch="dfine",
        num_classes=1,
        class_map={0: "gun"},
        score_threshold=0.05,
        input=InputSpec(**input_kwargs),
        normalize=Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        box_coords="input_normalized",
    )


def test_per_channel_pad_fills_the_margin_channelwise():
    # 100(h) x 50(w) letterboxed onto 640: content is 640x320 top-left, and the
    # right 320 columns are margin — 50% of the canvas, which is what makes the
    # margin's colour worth getting right rather than approximating with 0.0.
    img = np.full((3, 100, 50), GREY_114, dtype=np.float32)
    meta = _normalized_meta(
        resize_mode="letterbox", size=640, pad_value=list(GREY_114_NORMALIZED)
    )
    batched, _tf = preprocess(img, meta)

    assert batched.shape == (1, 3, 640, 640)
    for channel, expected in enumerate(GREY_114_NORMALIZED):
        np.testing.assert_allclose(
            batched[0, channel, :, 320:], expected, rtol=0, atol=1e-6
        )
    # A grey-114 source image normalizes to exactly the same three values, so the
    # whole canvas is uniform — the margin is indistinguishable from real content
    # of that colour. That is the property the training tensor had.
    np.testing.assert_allclose(
        batched[0], np.full((3, 640, 640), 0.0)
        + np.asarray(GREY_114_NORMALIZED, dtype=np.float32).reshape(3, 1, 1),
        rtol=0, atol=1e-6,
    )


def test_scalar_pad_still_fills_every_channel():
    """The scalar form must stay exactly what it was before the sequence form."""
    img = np.zeros((3, 100, 50), dtype=np.float32)
    meta = _normalized_meta(resize_mode="letterbox", size=640, pad_value=0.0)
    batched, _tf = preprocess(img, meta)
    np.testing.assert_array_equal(batched[0, :, :, 320:], 0.0)


def test_per_channel_pad_survives_a_meta_round_trip():
    """JSON has no tuple, so the list has to come back as a usable pad."""
    meta = _normalized_meta(
        resize_mode="letterbox", size=640, pad_value=list(GREY_114_NORMALIZED)
    )
    restored = ModelMeta.from_dict(meta.to_dict())
    assert restored.input.pad_value == pytest.approx(GREY_114_NORMALIZED)
    # ...and hashable again, like every other frozen InputSpec.
    assert hash(restored.input) == hash(restored.input)


def test_pad_value_rejects_a_wrong_length_sequence():
    from onnx_infer.errors import MetaSchemaError

    with pytest.raises(MetaSchemaError, match="3 per-channel values"):
        InputSpec(resize_mode="letterbox", size=640, pad_value=[0.1, 0.2]).validate()
# --------------------------------------------------------------- pose keypoints

def _rtmo_outputs(dets, keypoints):
    return [np.asarray(dets, dtype=np.float32), np.asarray(keypoints, dtype=np.float32)]


def test_rtmo_hands_out_the_joints_it_spends_on_the_label():
    """The posture label and the raw joints come off the same graph outputs.

    The handler's whole reason for existing is that Contract A has nowhere to
    put a keypoint array, so the joints get turned into a class. They are still
    the most informative thing the graph produced, and ``adapt_keypoints`` is
    how a caller that can draw them gets them — unchanged, and row-matched to
    the boxes ``adapt_outputs`` returns from the same list.
    """
    from onnx_infer.arch import get_handler

    handler = get_handler("rtmo")
    joints = np.zeros((2, 17, 3), dtype=np.float32)
    joints[:, :, 2] = 0.9
    outputs = _rtmo_outputs([[10, 20, 30, 120, 0.9], [40, 50, 60, 150, 0.8]], joints)

    boxes, scores, labels = handler.adapt_outputs(outputs)
    carried = handler.adapt_keypoints(outputs)

    assert carried.shape == (boxes.shape[0], 17, 3)
    np.testing.assert_array_equal(carried, joints)
    assert scores.shape == labels.shape == (2,)


def test_a_box_arch_has_no_joints_to_hand_out():
    """``None``, not an empty array: "this graph has no keypoints" and "this pose
    graph found nobody" are different answers and callers branch on which."""
    from onnx_infer.arch import get_handler

    outputs = [np.zeros((1, 4), np.float32), np.zeros((1,), np.float32),
               np.zeros((1,), np.int64)]
    assert get_handler("retinanet").adapt_keypoints(outputs) is None


def test_keypoints_land_in_the_same_frame_as_their_boxes():
    """Joints normalize through the same inverse transform the boxes do.

    Built as the exact letterbox case the rtmo bundle runs: a 100x50 image
    scaled by 2 into a padded canvas. A joint at the middle of the subject must
    come back at the middle of the *original* image, or a skeleton would be
    drawn offset from the person it belongs to by the padding.
    """
    from onnx_infer.postprocess import keypoints_to_normalized

    transform = Transform(scale_x=2.0, scale_y=2.0, pad_x=10, pad_y=30,
                          orig_w=100, orig_h=50)
    joints = np.array([[[110.0, 80.0, 0.9], [210.0, 130.0, 0.4]]], dtype=np.float32)

    out = keypoints_to_normalized(joints, np.array([0.9]), transform, 0.5)

    assert out.shape == (1, 2, 3)
    # (110 - 10) / 2 = 50 px of 100 wide; (80 - 30) / 2 = 25 px of 50 tall.
    np.testing.assert_allclose(out[0, 0, :2], [0.5, 0.5], atol=1e-6)
    np.testing.assert_allclose(out[0, 1, :2], [1.0, 1.0], atol=1e-6)
    # Joint confidences are carried, not recomputed.
    np.testing.assert_allclose(out[0, :, 2], [0.9, 0.4], atol=1e-6)


def test_dropped_detections_drop_their_joints_too():
    """One threshold mask for both, so row i is the same person in each.

    Off-by-one here is the failure that matters: the skeletons would still be
    drawn, just on the wrong people.
    """
    from onnx_infer.postprocess import keypoints_to_normalized

    transform = Transform(scale_x=1.0, scale_y=1.0, pad_x=0, pad_y=0,
                          orig_w=10, orig_h=10)
    scores = np.array([0.9, 0.1, 0.7], dtype=np.float32)
    joints = np.zeros((3, 17, 3), dtype=np.float32)
    joints[:, 0, 0] = [1.0, 2.0, 3.0]  # a per-person marker in the first joint

    boxes = np.tile(np.array([[0.0, 0.0, 10.0, 10.0]], dtype=np.float32), (3, 1))
    labels = np.zeros(3, dtype=np.int64)
    friendy = to_friendy(boxes, scores, labels, transform, 0.5)
    out = keypoints_to_normalized(joints, scores, transform, 0.5)

    assert out.shape[0] == friendy.shape[0] == 2
    np.testing.assert_allclose(out[:, 0, 0] * transform.orig_w, [1.0, 3.0], atol=1e-6)
