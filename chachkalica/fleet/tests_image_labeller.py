"""The console image labeller's Label Studio result conversion."""

from django.test import SimpleTestCase

from fleet.reconcile import tag_values, txt_format
from fleet.services import image_labeller as svc

SPECS = [
    {"scope": "region", "name": "Tip", "widget": "checkbox", "choices": ["Rifle", "Handgun"],
     "max_rating": 5, "required": True, "classes": ["gun"]},
    {"scope": "region", "name": "Cover", "widget": "rating", "choices": [], "max_rating": 5,
     "required": False, "classes": ["gun"]},
    {"scope": "region", "name": "Wear", "widget": "radio", "choices": ["ok", "bad"],
     "max_rating": 5, "required": True, "classes": ["helmet"]},
    {"scope": "frame", "name": "Scene", "widget": "text", "choices": [], "max_rating": 5,
     "required": False, "classes": ["gun"]},
]
CLASSES = ["gun", "helmet"]


def _body(**over):
    body = {
        "width": 640, "height": 480,
        "boxes": [{"id": "abc", "label": "gun", "x": 0.1, "y": 0.2, "w": 0.3, "h": 0.4,
                   "tags": {"Tip": ["Handgun"], "Cover": 2}}],
        "frame_tags": {"Scene": "street"},
    }
    body.update(over)
    return body


class BuildResultTests(SimpleTestCase):
    def test_round_trip_reads_like_label_studio(self):
        result = svc.build_result(_body(), class_names=CLASSES, specs=SPECS, kept=[])
        # Geometry: the txt pipeline reads it back to the same box.
        width, height, objects = txt_format.result_to_image(result, {"gun": 0, "helmet": 1})
        self.assertEqual((width, height), (640, 480))
        self.assertEqual(len(objects), 1)
        cx, cy, w, h = objects[0]["bbox"]
        self.assertAlmostEqual(cx, 0.25)
        self.assertAlmostEqual(cy, 0.4)
        self.assertEqual(objects[0]["region_id"], "abc")
        # Tags: the sidecar reader finds the region and frame answers.
        frame, regions = tag_values.collect_answers(result, SPECS)
        self.assertEqual(frame, {"Scene": "street"})
        self.assertEqual(regions, {"abc": {"Tip": ["Handgun"], "Cover": 2}})
        # And the labeller parses its own output back unchanged.
        parsed = svc.parse_result(result, SPECS)
        self.assertEqual(parsed["boxes"][0]["tags"], {"Tip": ["Handgun"], "Cover": 2})
        self.assertEqual(parsed["frame_tags"], {"Scene": "street"})
        self.assertEqual(parsed["kept"], [])

    def test_required_tag_missing_is_refused(self):
        body = _body(boxes=[{"id": "a", "label": "gun", "x": 0, "y": 0, "w": 0.5, "h": 0.5, "tags": {}}])
        with self.assertRaisesRegex(svc.LabelError, "Tip"):
            svc.build_result(body, class_names=CLASSES, specs=SPECS, kept=[])

    def test_tags_of_other_classes_are_not_asked_or_written(self):
        result = svc.build_result(_body(), class_names=CLASSES, specs=SPECS, kept=[])
        self.assertNotIn("Wear", {r["from_name"] for r in result})

    def test_bad_choice_and_unknown_class(self):
        bad = _body(boxes=[{"id": "a", "label": "gun", "x": 0, "y": 0, "w": 0.5, "h": 0.5,
                            "tags": {"Tip": ["Bazooka"]}}])
        with self.assertRaisesRegex(svc.LabelError, "Bazooka"):
            svc.build_result(bad, class_names=CLASSES, specs=SPECS, kept=[])
        with self.assertRaisesRegex(svc.LabelError, "not a class"):
            svc.build_result(_body(boxes=[{"label": "cat", "x": 0, "y": 0, "w": 0.1, "h": 0.1}]),
                             class_names=CLASSES, specs=SPECS, kept=[])

    def test_polygons_are_kept(self):
        polygon = {"id": "p1", "from_name": "segmentation", "to_name": "image", "type": "polygonlabels",
                   "value": {"points": [[1, 1], [5, 1], [3, 4]], "polygonlabels": ["gun"]}}
        parsed = svc.parse_result([polygon], SPECS)
        self.assertEqual(parsed["kept"], [polygon])
        result = svc.build_result(_body(), class_names=CLASSES, specs=SPECS, kept=parsed["kept"])
        self.assertIn(polygon, result)

    def test_empty_image_saves_nothing(self):
        result = svc.build_result(_body(boxes=[], frame_tags={}), class_names=CLASSES, specs=SPECS, kept=[])
        self.assertEqual(result, [])

    def test_image_path_refuses_traversal(self):
        class P:  # only .dataset.name is read, and only after the name checks
            pass
        for name in ("../x.jpg", "a/b.jpg", ".hidden", ""):
            self.assertIsNone(svc.image_path(P(), name))
