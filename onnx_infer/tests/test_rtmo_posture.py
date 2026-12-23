"""RTMO's joint geometry, and the posture label read off it (pure numpy)."""

import numpy as np

from onnx_infer.arch.rtmo import (
    L_HIP, L_KNEE, L_SHOULDER, LYING, R_HIP, R_KNEE, R_SHOULDER, SITTING, STANDING,
    _classify_posture, posture_geometry,
)


def _skeleton(shoulder, hip, knee, score=0.9):
    """17 joints, all at ``score``, with both sides of shoulder/hip/knee placed."""
    kpts = np.zeros((17, 3), dtype=np.float64)
    kpts[:, 2] = score
    for (left, right), point in (((L_SHOULDER, R_SHOULDER), shoulder),
                                 ((L_HIP, R_HIP), hip), ((L_KNEE, R_KNEE), knee)):
        kpts[left, :2] = kpts[right, :2] = point
    return kpts


TALL_BOX = np.array([0.0, 0.0, 40.0, 200.0])


def test_a_standing_person_is_upright_and_straight():
    geometry = posture_geometry(_skeleton((20, 40), (20, 100), (20, 150)))

    assert geometry["torso_angle"] < 1
    assert geometry["hip_flexion"] > 179
    assert geometry["thigh_angle"] < 1
    assert geometry["visibility"] == 1.0


def test_a_seated_person_is_upright_and_bent_at_a_right_angle():
    kpts = _skeleton((20, 40), (20, 100), (70, 100))
    geometry = posture_geometry(kpts)

    assert geometry["torso_angle"] < 1
    assert abs(geometry["hip_flexion"] - 90) < 1
    assert _classify_posture(kpts, TALL_BOX) == SITTING


def test_a_lying_person_is_flat_and_straight():
    kpts = _skeleton((40, 100), (100, 100), (150, 100))
    geometry = posture_geometry(kpts)

    assert geometry["torso_angle"] > 89
    assert geometry["hip_flexion"] > 179
    assert _classify_posture(kpts, TALL_BOX) == LYING


def test_hidden_hips_leave_the_angles_unmeasured_not_zero():
    """0 degrees of tilt is "upright", a real reading; a gap must stay a gap."""
    kpts = _skeleton((20, 40), (20, 100), (20, 150))
    kpts[[L_HIP, R_HIP], 2] = 0.05

    geometry = posture_geometry(kpts)

    assert geometry["torso_angle"] is None
    assert geometry["hip_flexion"] is None
    assert geometry["thigh_angle"] is None
    assert geometry["visibility"] == 15 / 17


def test_the_label_is_the_thresholds_over_the_published_numbers():
    """The posture and the angles published beside it come from one function,
    so on a sweep of random skeletons they never tell two stories."""
    from onnx_infer.arch import rtmo

    rng = np.random.default_rng(0)
    for _ in range(500):
        kpts = np.concatenate([rng.uniform(0, 200, (17, 2)), rng.uniform(0, 1, (17, 1))], axis=1)
        geometry = posture_geometry(kpts)
        label = _classify_posture(kpts, TALL_BOX)
        torso = geometry["torso_angle"]
        if torso is None:
            continue
        if torso >= rtmo.LYING_TORSO_DEG:
            flexion = geometry["hip_flexion"]
            expected = LYING if flexion is None or flexion > rtmo.HIP_FLEXION_SITTING_MAX \
                else SITTING
            assert label == expected
        elif geometry["thigh_angle"] is not None:
            assert label == (SITTING if geometry["thigh_angle"] >= rtmo.SITTING_THIGH_DEG
                             else STANDING)
