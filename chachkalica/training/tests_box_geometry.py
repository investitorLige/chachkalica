"""Box geometry: effective size, layout, and the box against people and hands.

Synthetic version 4 match tables and box-measure sidecars, so every case is a
picture one can draw on paper: a 36x12 pistol in a 1920x1080 frame, a crop
pipeline that never showed the model a box, a wrist resting on a weapon.
"""

import json
import tempfile
from pathlib import Path

import numpy as np
from django.test import SimpleTestCase

from training.services import box_geometry as bg
from training.services import tag_analytics as ta


def _table(boxes, images, frames, views=None, classes=None, gt_class=None, preds=None):
    """A version 4 match table over ``boxes`` (pixel xyxy, one image index each)."""
    frames = list(frames)
    gt = {"image": list(images), "class": list(gt_class or [0] * len(boxes)),
          "row": [], "w": [], "h": [], "x0": [], "y0": [], "x1": [], "y1": []}
    seen: dict = {}
    for box, image in zip(boxes, images):
        width, height = frames[image]
        gt["row"].append(seen.get(image, 0))
        seen[image] = seen.get(image, 0) + 1
        gt["w"].append((box[2] - box[0]) / width)
        gt["h"].append((box[3] - box[1]) / height)
        for key, value, side in zip(("x0", "y0", "x1", "y1"), box, (width, height, width, height)):
            gt[key].append(value / side)
    preds = preds or {"image": [], "class": [], "score": [], "iou": [], "gt": [],
                      "iou_other": [], "gt_other": [],
                      "geom": {"cut": 0.25, "index": [], "x0": [], "y0": [], "x1": [], "y1": []}}
    return {
        "version": 4, "iou_thresholds": [0.5], "score_threshold": 0.25,
        "score_floor": 0.001, "operating_nms_threshold": None,
        "classes": classes or {"0": "gun"},
        "images": [f"img{i}.jpg" for i in range(len(frames))],
        "frames": {"w": [w for w, _h in frames], "h": [h for _w, h in frames],
                   "views": views},
        "gt": gt, "pred": preds, "pred_operating": None,
    }


def _load(document) -> ta.MatchTable:
    directory = Path(tempfile.mkdtemp())
    path = directory / "eval_matches.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return ta.load_table(path)


def _by_key(result):
    return {measure.key: measure for measure in result.measures}


def _missing(result):
    return {missing.key: missing.why for missing in result.unavailable}


def _frame_px(table):
    return table.frame_w, table.frame_h


class EffectiveSizeTests(SimpleTestCase):
    def test_a_letterboxed_frame_shrinks_the_box_by_the_model_scale(self):
        # 1920x1080 letterboxed to 640: one third. A 36x12 pistol is 12x4.
        table = _load(_table([[900, 500, 936, 512]], [0], [(1920, 1080)],
                             views=[[[0, 0, 1920, 1080, 1 / 3, 1 / 3]]]))

        found = _by_key(bg.measure(table, *_frame_px(table)))

        self.assertAlmostEqual(found["auto:effective short side"].values[0], 4.0, places=1)
        self.assertAlmostEqual(found["auto:effective long side"].values[0], 12.0, places=1)
        self.assertAlmostEqual(found["auto:effective size"].values[0], np.sqrt(48), places=1)

    def test_a_stretch_resize_scales_the_axes_separately(self):
        table = _load(_table([[0, 0, 100, 100]], [0], [(1280, 480)],
                             views=[[[0, 0, 1280, 480, 0.5, 640 / 480]]]))

        found = _by_key(bg.measure(table, *_frame_px(table)))

        self.assertAlmostEqual(found["auto:effective short side"].values[0], 50.0, places=1)
        self.assertAlmostEqual(found["auto:effective long side"].values[0], 133.3, places=1)

    def test_the_same_box_is_bigger_to_a_higher_resolution_model(self):
        boxes, frames = [[900, 500, 936, 512]], [(1920, 1080)]
        small = _load(_table(boxes, [0], frames, views=[[[0, 0, 1920, 1080, 1 / 3, 1 / 3]]]))
        large = _load(_table(boxes, [0], frames, views=[[[0, 0, 1920, 1080, 2 / 3, 2 / 3]]]))

        short_small = _by_key(bg.measure(small, *_frame_px(small)))["auto:effective short side"]
        short_large = _by_key(bg.measure(large, *_frame_px(large)))["auto:effective short side"]

        self.assertAlmostEqual(short_large.values[0], 2 * short_small.values[0], places=1)

    def test_a_crop_pipeline_uses_the_crop_that_holds_the_box(self):
        # Two person crops; the box is wholly inside the second, seen at 2x.
        views = [[[0, 0, 100, 200, 1.0, 1.0], [500, 100, 700, 500, 2.0, 2.0]]]
        table = _load(_table([[550, 300, 570, 310]], [0], [(1000, 800)], views=views))

        found = _by_key(bg.measure(table, *_frame_px(table)))

        self.assertAlmostEqual(found["auto:effective long side"].values[0], 40.0, places=1)
        self.assertEqual(found["auto:view coverage"].values[0], 1.0)

    def test_a_box_no_crop_held_was_not_shown_to_the_model(self):
        views = [[[0, 0, 100, 200, 1.0, 1.0]], []]
        table = _load(_table([[550, 300, 570, 310], [10, 10, 30, 30]], [0, 1],
                             [(1000, 800), (1000, 800)], views=views))

        size = _by_key(bg.measure(table, *_frame_px(table)))["auto:effective size"]

        # Outside every crop, and in a frame that got no crop at all.
        self.assertFalse(size.valid.any())
        self.assertTrue(size.absent.all())
        self.assertEqual(size.absent_label, bg.NO_VIEW)

    def test_a_frame_the_eval_could_not_describe_is_unmeasured_not_unseen(self):
        views = [None, [[0, 0, 1000, 800, 1.0, 1.0]]]
        table = _load(_table([[0, 0, 10, 10], [0, 0, 10, 10]], [0, 1],
                             [(1000, 800), (1000, 800)], views=views))

        size = _by_key(bg.measure(table, *_frame_px(table)))["auto:effective size"]

        self.assertEqual(list(size.valid), [False, True])
        self.assertEqual(list(size.absent), [False, False])

    def test_an_eval_without_views_says_why(self):
        table = _load(_table([[0, 0, 10, 10]], [0], [(100, 100)], views=None))

        self.assertIn("auto:effective size", _missing(bg.measure(table, *_frame_px(table))))

    def test_a_table_without_corners_cannot_place_any_box(self):
        document = _table([[0, 0, 10, 10]], [0], [(100, 100)])
        for key in ("x0", "y0", "x1", "y1"):
            del document["gt"][key]
        document["version"] = 3
        table = _load(document)

        result = bg.measure(table, *_frame_px(table))

        self.assertFalse(result.measures)
        self.assertEqual(_missing(result)["auto:aspect ratio"], bg.NO_CORNERS_WHY)


class LayoutTests(SimpleTestCase):
    def _measure(self, boxes, frame=(640, 480), **kwargs):
        table = _load(_table(boxes, [0] * len(boxes), [frame], **kwargs))
        return table, _by_key(bg.measure(table, *_frame_px(table), person_class_ids={1}))

    def test_a_box_on_the_border_touches_the_edge(self):
        _table_, found = self._measure([[0, 100, 50, 150], [300, 200, 340, 240]])

        self.assertEqual(list(found["auto:touches edge"].values), ["touches edge", "clear of edge"])
        self.assertEqual(found["auto:edge clearance"].values[0], 0.0)
        # Nearest edge is the top, 200 px away: 200 / 40 = 5 box sizes.
        self.assertAlmostEqual(found["auto:edge clearance"].values[1], 5.0, places=3)

    def test_an_extreme_aspect_ratio_is_measured_in_pixels(self):
        # 200 x 4 px: the frame-fraction ratio would be different on a non-square frame.
        _table_, found = self._measure([[10, 10, 210, 14]], frame=(1280, 720))

        self.assertAlmostEqual(found["auto:aspect ratio"].values[0], 50.0, places=2)

    def test_a_zero_area_box_is_unmeasured_not_zero(self):
        _table_, found = self._measure([[10, 10, 10, 30], [50, 50, 60, 60]])

        self.assertEqual(list(found["auto:aspect ratio"].valid), [False, True])
        self.assertEqual(list(found["auto:edge clearance"].valid), [False, True])

    def test_the_centre_is_zero_and_a_corner_is_one(self):
        _table_, found = self._measure([[310, 230, 330, 250], [0, 0, 2, 2]])

        self.assertAlmostEqual(found["auto:off-centre"].values[0], 0.0, places=3)
        self.assertGreater(found["auto:off-centre"].values[1], 0.99)

    def test_overlapping_objects_and_labelled_people(self):
        table = _load(_table([[0, 0, 100, 100], [50, 0, 150, 100], [400, 0, 600, 400],
                              [450, 100, 470, 120]],
                             [0, 0, 0, 0], [(640, 480)],
                             classes={"0": "gun", "1": "person"}, gt_class=[0, 0, 1, 0]))

        found = _by_key(bg.measure(table, *_frame_px(table), person_class_ids={1}))

        overlap = found["auto:object overlap"]
        self.assertAlmostEqual(overlap.values[0], 1 / 3, places=3)
        self.assertFalse(overlap.valid[2])  # the person itself is not an object here
        inside = found["auto:overlap with labelled person"]
        self.assertEqual(inside.values[3], 1.0)
        self.assertEqual(inside.values[0], 0.0)


#: Joints for one standing person whose box is (x0, y0) .. (x0 + 100, y0 + 300),
#: normalized over a 1000 x 1000 frame. Right wrist at ``right_wrist`` (pixels).
def _joints(x0, y0, right_wrist, right_conf=0.9, left_conf=0.9):
    joints = np.zeros((17, 3))
    joints[:, 2] = 0.9
    points = {
        5: (x0 + 30, y0 + 60), 6: (x0 + 70, y0 + 60),    # shoulders
        7: (x0 + 25, y0 + 110), 8: (x0 + 80, y0 + 110),  # elbows
        9: (x0 + 25, y0 + 160), 10: right_wrist,          # wrists
        11: (x0 + 35, y0 + 160), 12: (x0 + 65, y0 + 160),  # hips
    }
    for index, (x, y) in points.items():
        joints[index, :2] = (x / 1000, y / 1000)
    joints[9, 2] = left_conf
    joints[10, 2] = right_conf
    return np.round(joints, 4).tolist()


def _sidecar(people_by_image, owners_by_image, version=4):
    images = {}
    for image, people in people_by_image.items():
        owners = owners_by_image.get(image, [])
        images[f"img{image}.jpg"] = {
            "boxes": [{"row": row, "class_id": 0, "class_name": "gun", "person": owner,
                       "values": {}} for row, owner in enumerate(owners)],
            "people": [{"box": [value / 1000 for value in box], "pose": "standing",
                        "size ratio": 0.03, **({"joints": joints} if joints else {})}
                       for box, joints in people],
        }
    return {"version": version, "kind": "box", "containment_min": 0.7, "person_iou_min": 0.5,
            "person_class_names": ["person"], "measures": [], "person_measures": [],
            "images": images}


class PersonAndHandTests(SimpleTestCase):
    def _measure(self, boxes, people, owners, version=4):
        table = _load(_table(boxes, [0] * len(boxes), [(1000, 1000)],
                             views=[[[0, 0, 1000, 1000, 0.64, 0.64]]]))
        persons = ta.build_persons(table, _sidecar({0: people}, {0: owners}, version))
        result = bg.measure(table, *_frame_px(table), persons=persons, person_class_ids=set())
        return _by_key(result), _missing(result)

    def test_a_pistol_at_the_waist_of_its_owner(self):
        person = ([100, 100, 200, 400], _joints(100, 100, (170, 260)))
        found, _missing_ = self._measure([[160, 240, 180, 260]], [person], [0])

        # Centre y 250 on a person spanning 100..400: half way down.
        self.assertAlmostEqual(found["auto:height on person"].values[0], 0.5, places=3)
        self.assertAlmostEqual(found["auto:size on person"].values[0],
                               np.sqrt(400 / 30000), places=3)
        self.assertEqual(found["auto:distance to person"].values[0], 0.0)

    def test_a_wrist_on_the_weapon(self):
        person = ([100, 100, 200, 400], _joints(100, 100, (165, 245)))
        found, _missing_ = self._measure([[160, 240, 180, 260]], [person], [0])

        self.assertEqual(found["auto:hand contact"].values[0], "wrist on box")
        self.assertEqual(found["auto:wrist distance"].values[0], 0.0)
        self.assertGreater(found["auto:wrist distance (centre)"].values[0], 0.0)
        self.assertEqual(found["auto:hand ambiguity"].values[0], 0.0)  # nobody else

    def test_a_weapon_held_far_from_the_wrist(self):
        person = ([100, 100, 200, 400], _joints(100, 100, (150, 260)))
        # 300 px to the right of the person -- 1.0 person heights away.
        found, _missing_ = self._measure([[500, 240, 520, 260]], [person], [-1])

        self.assertEqual(found["auto:hand contact"].values[0], "no wrist near")
        self.assertAlmostEqual(found["auto:distance to person"].values[0], 1.0, places=3)
        # The box sits on nobody, so the owner measures are absent, not zero.
        self.assertFalse(found["auto:size on person"].valid[0])
        self.assertTrue(found["auto:size on person"].absent[0])

    def test_an_unseen_wrist_is_excluded_not_counted_as_far(self):
        person = ([100, 100, 200, 400], _joints(100, 100, (170, 250), right_conf=0.1,
                                                left_conf=0.1))
        found, _missing_ = self._measure([[160, 240, 180, 260]], [person], [0])

        self.assertFalse(found["auto:wrist distance"].valid[0])
        self.assertTrue(found["auto:wrist distance"].absent[0])
        self.assertEqual(found["auto:wrist distance"].absent_label, bg.NO_WRIST)

    def test_two_people_reaching_for_one_weapon_is_ambiguous(self):
        left = ([100, 100, 200, 400], _joints(100, 100, (170, 250)))
        right = ([150, 100, 250, 400], _joints(150, 100, (175, 255)))
        found, _missing_ = self._measure([[160, 240, 180, 260]], [left, right], [0])

        self.assertGreater(found["auto:hand ambiguity"].values[0], 0.9)
        self.assertGreater(found["auto:hands nearby"].values[0], 1)
        self.assertGreater(found["auto:person crowding"].values[0], 0.3)

    def test_box_measures_before_joints_say_so(self):
        person = ([100, 100, 200, 400], None)
        found, missing = self._measure([[160, 240, 180, 260]], [person], [0], version=3)

        self.assertIn("auto:size on person", found)
        self.assertEqual(missing["auto:wrist distance"], bg.NO_JOINTS_WHY)

    def test_arm_extension_and_elbow_angle(self):
        # Right arm straight out sideways: shoulder (170,160), elbow (180,210)
        # is replaced by a straight line to the wrist.
        joints = _joints(100, 100, (370, 160))
        joints[8][:2] = [0.27, 0.16]  # elbow on the line shoulder -> wrist
        person = ([100, 100, 200, 400], joints)
        found, _missing_ = self._measure([[360, 150, 380, 170]], [person], [-1])

        self.assertAlmostEqual(found["auto:elbow angle"].values[0], 180.0, places=0)
        # 200 px shoulder to wrist over a 100 px torso.
        self.assertAlmostEqual(found["auto:arm extension"].values[0], 2.0, places=2)
        self.assertAlmostEqual(found["auto:wrist height"].values[0], 0.0, places=3)


class TagIntegrationTests(SimpleTestCase):
    def test_geometry_measures_become_numeric_box_tags_with_curves(self):
        boxes = [[10 * i, 10, 10 * i + 4 + i, 20 + i] for i in range(1, 40)]
        table = _load(_table(boxes, [0] * len(boxes), [(640, 480)],
                             views=[[[0, 0, 640, 480, 1.0, 1.0]]]))

        index = ta.build_tag_index(table, {})
        by_name = {definition.name: definition for definition in index.tags}

        size = by_name["auto:effective size"]
        self.assertEqual(size.status, "ok")
        self.assertIsNotNone(size.raw)
        self.assertTrue(size.description)
        self.assertEqual(size.group, bg.EFFECTIVE)
        self.assertIn(("auto:effective size", "low"), index.gt_masks)
        # Hands need people the bare table does not have: listed, not dropped.
        self.assertEqual(by_name["auto:wrist distance"].status, "unavailable")
