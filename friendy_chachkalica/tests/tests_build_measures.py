"""Attributing a ground-truth box to the person it belongs to.

Two rules, and the reason there are two is the whole point: a helmet's IoU with
its own wearer is about 0.02, so anything that ranks people by IoU picks the
wrong one -- and looks entirely reasonable while doing it.
"""

import unittest

import numpy as np

from friendy_chachkalica.ml.build_measures import (
    CONTAINMENT_MIN,
    NO_PERSON,
    PERSON_IOU_MIN,
    POSE_GEOMETRY,
    VERSION,
    _joint_rows,
    _match_pose_rows,
    _match_poses,
    _pose_geometry,
    attribute,
)


def box(x0, y0, x1, y1):
    return np.array([x0, y0, x1, y1], dtype=np.float64)


class AttributionTests(unittest.TestCase):
    #: One person standing left, one right; both full height.
    PEOPLE = np.array([[100.0, 100.0, 200.0, 500.0],
                       [300.0, 100.0, 400.0, 500.0]])

    def test_a_helmet_goes_to_the_person_containing_it_not_the_best_iou(self):
        helmet = box(130, 110, 170, 150)

        # Sanity: IoU against the correct wearer is tiny, so an IoU-ranked
        # implementation has nothing to distinguish it from noise.
        intersection = 40.0 * 40.0
        union = 40.0 * 40.0 + 100.0 * 400.0 - intersection
        self.assertLess(intersection / union, 0.05)

        self.assertEqual(attribute(helmet, False, self.PEOPLE), 0)

    def test_a_helmet_over_the_other_person_goes_to_that_one(self):
        self.assertEqual(attribute(box(330, 110, 370, 150), False, self.PEOPLE), 1)

    def test_a_box_inside_nobody_is_unattributed(self):
        self.assertIsNone(attribute(box(600, 600, 640, 640), False, self.PEOPLE))

    def test_a_box_only_half_inside_a_person_is_unattributed(self):
        # 50% contained, below the floor: a box straddling an edge belongs to
        # neither, and guessing is what the floor exists to prevent.
        self.assertIsNone(attribute(box(180, 200, 220, 240), False, self.PEOPLE))

    def test_overlapping_people_hand_the_box_to_the_tighter_one(self):
        people = np.array([[0.0, 0.0, 1000.0, 1000.0],    # a large foreground figure
                           [100.0, 100.0, 200.0, 500.0]])  # the actual wearer
        self.assertEqual(attribute(box(130, 110, 170, 150), False, people), 1)

    def test_a_person_box_is_matched_by_overlap_not_containment(self):
        # A small person standing in front of a large one is fully contained by
        # them; containment would hand them to the wrong body.
        people = np.array([[0.0, 0.0, 1000.0, 1000.0],
                           [100.0, 100.0, 200.0, 500.0]])
        self.assertEqual(attribute(box(100, 100, 200, 500), True, people), 1)

    def test_a_person_box_nothing_overlaps_is_unattributed(self):
        self.assertIsNone(attribute(box(600, 600, 700, 900), True, self.PEOPLE))


class PoseMatchTests(unittest.TestCase):
    def test_each_person_takes_the_posture_of_the_box_over_them(self):
        people = np.array([[100.0, 100.0, 200.0, 500.0],
                           [300.0, 100.0, 400.0, 500.0]])
        pose_boxes = np.array([[305.0, 105.0, 395.0, 495.0],
                               [102.0, 102.0, 198.0, 498.0]])

        poses = _match_poses(people, pose_boxes, ["sitting", "standing"])

        self.assertEqual(poses, ["standing", "sitting"])

    def test_a_person_the_posture_model_missed_gets_no_posture(self):
        people = np.array([[100.0, 100.0, 200.0, 500.0]])
        poses = _match_poses(people, np.array([[800.0, 800.0, 900.0, 900.0]]), ["standing"])

        # Not a default posture: the two models disagreed, and recording a guess
        # would put that disagreement into the data as an observation.
        self.assertEqual(poses, [None])

    def test_no_postures_at_all_leaves_every_person_unposed(self):
        people = np.array([[100.0, 100.0, 200.0, 500.0]])
        self.assertEqual(_match_poses(people, np.zeros((0, 4)), []), [None])

    def test_no_people_is_an_empty_answer_not_an_error(self):
        self.assertEqual(_match_poses(np.zeros((0, 4)), np.zeros((0, 4)), []), [])


class PoseGeometryTests(unittest.TestCase):
    @staticmethod
    def _joints(shoulder, hip, knee):
        """One person's ``[1, 17, 3]`` joints, normalized over the frame."""
        joints = np.zeros((1, 17, 3), dtype=np.float32)
        joints[0, :, 2] = 0.9
        for indices, point in (((5, 6), shoulder), ((11, 12), hip), ((13, 14), knee)):
            joints[0, list(indices), :2] = point
        return joints

    def test_angles_are_measured_in_pixels_not_in_the_normalized_frame(self):
        # On a 400x100 frame, a 0.1 x 0.4 normalized step is 40 x 40 pixels:
        # 45 degrees of lean. Measured in normalized units it would read 14.
        joints = self._joints((0.5, 0.2), (0.6, 0.6), (0.6, 0.9))

        measured = _pose_geometry(joints, 400, 100)

        self.assertAlmostEqual(measured[0]["torso angle"], 45.0, places=2)

    def test_a_joint_the_engine_could_not_see_leaves_its_angle_unmeasured(self):
        joints = self._joints((0.5, 0.2), (0.5, 0.6), (0.5, 0.9))
        joints[0, [11, 12], 2] = 0.0

        measured = _pose_geometry(joints, 100, 100)

        self.assertIsNone(measured[0]["torso angle"])
        self.assertIsNone(measured[0]["hip flexion"])
        self.assertAlmostEqual(measured[0]["keypoint visibility"], 15 / 17, places=4)

    def test_an_engine_without_joints_measures_nothing(self):
        self.assertEqual(_pose_geometry(None, 100, 100), [])

    def test_a_person_takes_the_geometry_of_the_posture_row_over_them(self):
        people = np.array([[100.0, 100.0, 200.0, 500.0],
                           [300.0, 100.0, 400.0, 500.0],
                           [600.0, 100.0, 700.0, 500.0]])
        pose_boxes = np.array([[305.0, 105.0, 395.0, 495.0],
                               [102.0, 102.0, 198.0, 498.0]])

        self.assertEqual(_match_pose_rows(people, pose_boxes), [1, 0, None])


class VocabularyTests(unittest.TestCase):
    def test_the_no_person_bucket_keeps_its_exact_spelling(self):
        # This producer and the Django app's tag_analytics both name this bucket
        # and cannot import each other (no torch one way, no Django the other),
        # so the literal is pinned on both sides. A drift here would split one
        # bucket into two that look identical on the page.
        self.assertEqual(NO_PERSON, "(no person)")


if __name__ == "__main__":
    unittest.main()


class SidecarContractTests(unittest.TestCase):
    """What the reader on the other side of the repo is entitled to assume.

    ``chachkalica/training/services/tag_analytics.py`` parses this sidecar and
    cannot import this module (no torch there, no Django here), so the few
    things it hard-codes are pinned from both ends.
    """

    def test_the_version_that_carries_people_is_announced(self):
        # Version 2 added the per-image ``people`` list and each box's owning
        # person index; version 1 kept only the values derived from them, which
        # is why a v1 sidecar cannot produce a per-person table. Version 3
        # added the posture angles (POSE_GEOMETRY) beside each pose, version 4
        # each person's joints.
        self.assertEqual(VERSION, 4)

    def test_joints_are_kept_normalized_one_list_per_person(self):
        joints = np.zeros((2, 17, 3), dtype=np.float32)
        joints[1, 9] = [0.123456, 0.654321, 0.9]

        rows = _joint_rows(joints)

        self.assertEqual(len(rows), 2)
        self.assertEqual(len(rows[1]), 17)
        self.assertEqual(rows[1][9], [0.1235, 0.6543, 0.9])

    def test_an_engine_without_joints_keeps_none(self):
        self.assertEqual(_joint_rows(None), [])

    def test_the_posture_angle_keys_match_the_reader(self):
        # Pinned on the reader's side as tag_analytics.POSE_GEOMETRY_TAGS.
        self.assertEqual(list(POSE_GEOMETRY),
                         ["torso angle", "hip flexion", "keypoint visibility"])

    def test_the_attribution_thresholds_match_the_readers_fallbacks(self):
        # The sidecar writes both into every document, so the reader normally
        # uses the pass's own numbers. These are the defaults it falls back to
        # for a document written before that, and they have to agree.
        self.assertEqual(CONTAINMENT_MIN, 0.7)
        self.assertEqual(PERSON_IOU_MIN, 0.5)
