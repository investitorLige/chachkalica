"""Tests for "Review labels and tags with a VLM…" (vlm.services.label_corrections).

The VLM backend is stubbed: what is tested is reading proposals out of a review
answer, turning them into items, applying the reviewer's picks (the VLM's value
or a custom one) to a result without disturbing the rest, and writing them into
the run's own output label set -- never the labels that were reviewed.
"""

from unittest import mock

from django.test import TestCase

from fleet.models import Annotator, Dataset
from vlm.models import VlmCorrectionFrame, VlmCorrectionRun
from vlm.services import label_corrections as lc

CLASSES = ["gun", "knife"]
SPECS = [
    {"name": "Tip", "scope": "region", "widget": "radio", "choices": ["Handgun", "Rifle"],
     "classes": ["gun"], "max_rating": 5},
    {"name": "Stepen", "scope": "region", "widget": "rating", "choices": [], "classes": [],
     "max_rating": 5},
    {"name": "Scena", "scope": "frame", "widget": "text", "choices": [], "classes": [],
     "max_rating": 5},
]


def _rect(region_id, label, x=10, y=10, w=20, h=20):
    return {"id": region_id, "from_name": "bbox", "to_name": "image", "type": "rectanglelabels",
            "original_width": 640, "original_height": 480, "image_rotation": 0,
            "value": {"x": x, "y": y, "width": w, "height": h, "rotation": 0,
                      "rectanglelabels": [label]}}


def _choice(region_id, name, choices):
    return {"id": region_id, "from_name": name, "to_name": "image", "type": "choices",
            "original_width": 640, "original_height": 480,
            "value": {"x": 10, "y": 10, "width": 20, "height": 20, "rotation": 0,
                      "choices": choices}}


RESULT = [
    _rect("a1", "gun"),
    _choice("a1", "Tip", ["Handgun"]),
    _rect("b2", "gun", x=60, y=60),
    {"id": "fr", "from_name": "Scena", "to_name": "image", "type": "textarea",
     "value": {"text": ["shop"]}},
]


class RegionsTests(TestCase):
    def test_reads_boxes_and_their_tags(self):
        boxes = lc.regions_from_result(RESULT, CLASSES, SPECS)
        self.assertEqual([b["region_id"] for b in boxes], ["a1", "b2"])
        self.assertEqual(boxes[0]["tags"], {"Tip": ["Handgun"]})
        self.assertEqual(boxes[1]["tags"], {})
        self.assertAlmostEqual(boxes[1]["bbox"][0], 0.6)

    def test_result_hash_ignores_bookkeeping_and_order(self):
        reordered = [dict(item, origin="prediction") for item in reversed(RESULT)]
        self.assertEqual(lc.result_hash(RESULT), lc.result_hash(reordered))
        changed = [_rect("a1", "knife")] + RESULT[1:]
        self.assertNotEqual(lc.result_hash(RESULT), lc.result_hash(changed))


class ParseReviewTests(TestCase):
    def test_reads_decisions_tags_and_confidences(self):
        review = lc.parse_review(
            '```json\n{"boxes": ['
            '{"box": 1, "decision": "ok", "class": "gun", "confidence": 90, '
            ' "tags": {"Tip": {"answer": "rifle", "confidence": 70}, "Stepen": 3}},'
            '{"box": 2, "decision": "relabel", "class": "Knife", "confidence": 0.65}],'
            '"frame_tags": {"Scena": {"answer": "street", "confidence": 40}}}\n```',
            CLASSES, ["gun", "gun"], SPECS)
        self.assertEqual(review["boxes"][0]["decision"], "ok")
        self.assertEqual(review["boxes"][0]["tags"]["Tip"], {"answer": ["Rifle"], "confidence": 0.7})
        self.assertEqual(review["boxes"][0]["tags"]["Stepen"], {"answer": 3, "confidence": None})
        self.assertEqual(review["boxes"][1]["decision"], "relabel")
        self.assertEqual(review["boxes"][1]["class"], "knife")
        self.assertAlmostEqual(review["boxes"][1]["confidence"], 0.65)
        self.assertEqual(review["frame"]["Scena"]["answer"], "street")

    def test_relabel_to_own_or_unknown_class_is_ok(self):
        review = lc.parse_review(
            '{"boxes": [{"box": 1, "decision": "relabel", "class": "gun"},'
            '{"box": 2, "decision": "relabel", "class": "banana"}]}',
            CLASSES, ["gun", "gun"], SPECS)
        self.assertEqual([review["boxes"][i]["decision"] for i in (0, 1)], ["ok", "ok"])

    def test_ignores_out_of_range_boxes_and_foreign_tags(self):
        review = lc.parse_review(
            '{"boxes": [{"box": 7, "decision": "remove"},'
            '{"box": 1, "decision": "remove", "tags": {"Tip": "Rifle"}}]}',
            CLASSES, ["knife"], SPECS)
        self.assertEqual(list(review["boxes"]), [0])
        # "Tip" is tied to the gun class, so it is not a question about a knife.
        self.assertEqual(review["boxes"][0]["tags"], {})


class BuildItemsTests(TestCase):
    def setUp(self):
        self.boxes = lc.regions_from_result(RESULT, CLASSES, SPECS)
        self.candidates = [{"class": "knife", "bbox": [0.8, 0.8, 0.1, 0.1]},
                           {"class": "gun", "bbox": [0.0, 0.8, 0.1, 0.1]}]
        self.review = {
            "boxes": {
                0: {"decision": "ok", "class": "gun", "confidence": 0.9,
                    "tags": {"Tip": {"answer": ["Handgun"], "confidence": 0.8},
                             "Stepen": {"answer": 2, "confidence": 0.3}}},
                1: {"decision": "remove", "class": "gun", "confidence": 0.6, "tags": {}},
                2: {"decision": "ok", "class": "knife", "confidence": 0.8,
                    "tags": {"Stepen": {"answer": 4, "confidence": 0.5}}},
                3: {"decision": "remove", "class": "gun", "confidence": 0.9, "tags": {}},
            },
            "frame": {"Scena": {"answer": "SHOP", "confidence": 0.9}},
        }

    def test_only_disagreements_become_items_most_confident_first(self):
        items = lc.build_items(self.boxes, self.candidates, {"Scena": "shop"}, self.review)
        self.assertEqual([i["id"] for i in items], ["new:0", "remove:b2", "tag:a1:Stepen"])
        self.assertEqual(items[0]["tags"], {"Stepen": 4})
        self.assertEqual(items[0]["box"], 3)


class ApplyToResultTests(TestCase):
    def proposals(self):
        return {"width": 640, "height": 480, "items": [
            {"id": "class:a1", "kind": "relabel", "region_id": "a1", "from": "gun", "to": "knife"},
            {"id": "remove:b2", "kind": "remove", "region_id": "b2"},
            {"id": "tag:a1:Tip", "kind": "box_tag", "region_id": "a1", "tag": "Tip", "to": ["Rifle"]},
            {"id": "tag:a1:Stepen", "kind": "box_tag", "region_id": "a1", "tag": "Stepen", "to": 4},
            {"id": "tag:b2:Stepen", "kind": "box_tag", "region_id": "b2", "tag": "Stepen", "to": 1},
            {"id": "frame:Scena", "kind": "frame_tag", "tag": "Scena", "to": "street"},
            {"id": "new:0", "kind": "new_box", "class": "gun", "bbox": [0.5, 0.25, 0.1, 0.2],
             "tags": {"Tip": ["Handgun"]}},
        ]}

    def test_nothing_accepted_changes_nothing(self):
        self.assertEqual(lc.apply_to_result(RESULT, self.proposals(), [], SPECS), RESULT)

    def test_applies_each_kind(self):
        out = lc.apply_to_result(RESULT, self.proposals(),
                                 ["class:a1", "remove:b2", "tag:a1:Tip", "tag:a1:Stepen",
                                  "tag:b2:Stepen", "frame:Scena", "new:0"], SPECS)
        by = {(i["id"], i["from_name"]): i for i in out}
        self.assertEqual(by[("a1", "bbox")]["value"]["rectanglelabels"], ["knife"])
        self.assertEqual(by[("a1", "Tip")]["value"]["choices"], ["Rifle"])
        rating = by[("a1", "Stepen")]
        self.assertEqual(rating["type"], "rating")
        self.assertEqual(rating["value"]["rating"], 4)
        # A region answer repeats its region's geometry, as Label Studio writes it.
        self.assertEqual(rating["value"]["x"], 10)
        self.assertNotIn("rectanglelabels", rating["value"])
        # The removed box takes its tag answers with it.
        self.assertFalse(any(i["id"] == "b2" for i in out))
        self.assertEqual(by[("fr", "Scena")]["value"], {"text": ["street"]})
        new = [i for i in out if i["from_name"] == "bbox" and i["id"] not in ("a1", "b2")]
        self.assertEqual(len(new), 1)
        self.assertEqual(new[0]["value"]["rectanglelabels"], ["gun"])
        self.assertAlmostEqual(new[0]["value"]["x"], 50.0)
        self.assertEqual(new[0]["original_width"], 640)
        tip = [i for i in out if i["id"] == new[0]["id"] and i["from_name"] == "Tip"]
        self.assertEqual(tip[0]["value"]["choices"], ["Handgun"])
        # The input is not mutated.
        self.assertEqual(RESULT[0]["value"]["rectanglelabels"], ["gun"])

    def test_unknown_ids_are_ignored(self):
        self.assertEqual(lc.apply_to_result(RESULT, self.proposals(), ["nope"], SPECS), RESULT)


class NewBoxCandidateTests(TestCase):
    def test_drops_detections_on_existing_boxes_and_duplicates(self):
        boxes = [{"bbox": [0.1, 0.1, 0.2, 0.2]}]
        objects = [
            {"class_id": 0, "bbox": (0.2, 0.2, 0.2, 0.2), "polygon": None},     # the existing box
            {"class_id": 1, "bbox": (0.7, 0.7, 0.2, 0.2), "polygon": None},     # new
            {"class_id": 1, "bbox": (0.71, 0.7, 0.2, 0.2), "polygon": None},    # same new one
        ]
        candidates = lc.new_box_candidates(objects, boxes, CLASSES)
        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0]["class"], "knife")
        self.assertAlmostEqual(candidates[0]["bbox"][0], 0.6)


class CustomPickTests(TestCase):
    ITEMS = {"items": [
        {"id": "class:a1", "kind": "relabel", "region_id": "a1", "from": "gun", "to": "knife"},
        {"id": "remove:b2", "kind": "remove", "region_id": "b2", "from": "gun"},
        {"id": "tag:a1:Tip", "kind": "box_tag", "region_id": "a1", "tag": "Tip", "to": ["Rifle"]},
        {"id": "tag:a1:Stepen", "kind": "box_tag", "region_id": "a1", "tag": "Stepen", "to": 4},
        {"id": "frame:Scena", "kind": "frame_tag", "tag": "Scena", "to": "street"},
        {"id": "new:0", "kind": "new_box", "class": "gun", "bbox": [0.5, 0.25, 0.1, 0.2],
         "tags": {}},
    ]}

    def test_clean_choices_normalizes_and_refuses(self):
        cleaned = lc.clean_choices(self.ITEMS, {
            "class:a1": {"custom": "gun"}, "tag:a1:Tip": {"custom": "handgun"},
            "tag:a1:Stepen": {"custom": "9"}, "frame:Scena": {"custom": ""},
            "new:0": "vlm", "nope": "vlm"}, CLASSES, SPECS)
        self.assertEqual(cleaned, {"class:a1": {"custom": "gun"},
                                   "tag:a1:Tip": {"custom": ["Handgun"]},
                                   "tag:a1:Stepen": {"custom": 5},
                                   "frame:Scena": {"custom": None},
                                   "new:0": "vlm"})
        with self.assertRaises(ValueError):
            lc.clean_choices(self.ITEMS, {"class:a1": {"custom": "banana"}}, CLASSES, SPECS)
        with self.assertRaises(ValueError):
            lc.clean_choices(self.ITEMS, {"tag:a1:Tip": {"custom": ["Spoon"]}}, CLASSES, SPECS)

    def test_custom_values_are_written_instead_of_the_vlms(self):
        out = lc.apply_to_result(RESULT, self.ITEMS, {
            "class:a1": {"custom": "gun"},           # keeps gun, not the VLM's knife
            "remove:b2": {"custom": "knife"},        # not removed: relabelled
            "tag:a1:Tip": {"custom": ["Handgun", "Rifle"]},
            "frame:Scena": {"custom": None},         # cleared
            "new:0": {"custom": "knife"},
        }, SPECS)
        by = {(i["id"], i["from_name"]): i for i in out}
        self.assertEqual(by[("a1", "bbox")]["value"]["rectanglelabels"], ["gun"])
        self.assertEqual(by[("b2", "bbox")]["value"]["rectanglelabels"], ["knife"])
        self.assertEqual(by[("a1", "Tip")]["value"]["choices"], ["Handgun", "Rifle"])
        self.assertNotIn(("fr", "Scena"), by)
        new = [i for i in out if i["from_name"] == "bbox" and i["id"] not in ("a1", "b2")]
        self.assertEqual(new[0]["value"]["rectanglelabels"], ["knife"])

    def test_keep_picks_change_nothing(self):
        picks = {item["id"]: "keep" for item in self.ITEMS["items"]}
        self.assertEqual(lc.apply_to_result(RESULT, self.ITEMS, picks, SPECS), RESULT)


class ReviewAnnotatorTests(TestCase):
    def test_a_review_annotator_has_no_container_or_port(self):
        review = Annotator.objects.create(username="annotator_a-review-1", kind=Annotator.REVIEW)
        self.assertIsNone(review.port)
        self.assertEqual(review.container_name, "review-annotator_a-review-1")
        Annotator.objects.create(username="source-review-2", kind=Annotator.REVIEW)
        self.assertEqual(list(Annotator.label_studio()), [])


class OutputLabelSetTests(TestCase):
    """A run reviews a copy of its labels and writes accepted picks into that copy only."""

    TEXT = "640 480\n0 0.2 0.2 0.2 0.2\n1 0.7 0.7 0.2 0.2\n"
    SIDECAR = {"version": 1, "dataset": "ds", "annotator": None, "tags": [],
               "images": {"a.jpg": {"frame": {"Scena": "shop"},
                                    "boxes": [{"row": 0, "class_id": 0, "tags": {"Tip": ["Handgun"]}},
                                              {"row": 1, "class_id": 1, "tags": {}}]}}}

    def setUp(self):
        import json
        import tempfile
        from pathlib import Path

        import cv2
        import numpy as np

        self.tmp = Path(tempfile.mkdtemp())
        self.source = self.tmp / "source"
        self.target = self.tmp / "target"
        (self.source / "ds" / "images").mkdir(parents=True)
        self.labels = self.source / "ds" / "labels"
        self.labels.mkdir()
        self.image = self.source / "ds" / "images" / "a.jpg"
        cv2.imwrite(str(self.image), np.zeros((480, 640, 3), dtype=np.uint8))
        (self.labels / "a.txt").write_text(self.TEXT)
        (self.labels / "annotation_tags.json").write_text(json.dumps(self.SIDECAR))
        dataset = Dataset.objects.create(name="ds")
        self.run = VlmCorrectionRun.objects.create(
            dataset=dataset, dataset_name_snapshot="ds", label_source=VlmCorrectionRun.SOURCE,
            classes_snapshot=CLASSES, tag_specs_snapshot=SPECS)
        for target, value in (
                ("training.services.tag_images.image_path", (self.image, self.image.parent)),
                ("vlm.services.label_corrections.source_root", self.source),
                ("vlm.services.label_corrections.target_root", self.target)):
            patcher = mock.patch(target, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.output = lc.ensure_output(self.run)
        self.run.labels_dir = str(self.output)

    def current(self):
        return lc._read_labels(self.run, self.output, "a.jpg")[4]

    def test_the_output_is_a_review_annotators_full_copy(self):
        import json

        self.assertEqual(self.output, self.target / "ds" / f"source-review-{self.run.pk}")
        self.assertEqual((self.output / "a.txt").read_text(), self.TEXT)
        sidecar = json.loads((self.output / "annotation_tags.json").read_text())
        self.assertEqual(sidecar["annotator"], self.output.name)
        self.assertEqual(sidecar["images"], self.SIDECAR["images"])
        self.assertTrue((self.target / "ds" / f"{self.output.name}.coco.json").exists())
        self.assertEqual(self.run.output_annotator.kind, Annotator.REVIEW)
        self.assertEqual(self.run.output_annotator.username, self.output.name)

    def test_reads_rows_and_tags_as_a_result(self):
        result = self.current()
        boxes = lc.regions_from_result(result, CLASSES, SPECS)
        self.assertEqual([(b["region_id"], b["class"]) for b in boxes],
                         [("row0", "gun"), ("row1", "knife")])
        self.assertEqual(boxes[0]["tags"], {"Tip": ["Handgun"]})
        frame, _ = lc.tag_values.collect_answers(result, SPECS)
        self.assertEqual(frame, {"Scena": "shop"})
        self.assertEqual(lc.result_hash(result), lc.result_hash(self.current()))

    def test_an_unknown_class_id_is_refused(self):
        with self.assertRaises(lc.label_review.ReviewError):
            lc.source_result("5 0.5 0.5 0.1 0.1\n", CLASSES, None, SPECS)

    def test_apply_writes_only_the_output_set(self):
        import json

        frame = VlmCorrectionFrame.objects.create(
            run=self.run, task_id=1, image="a.jpg", result_hash=lc.result_hash(self.current()),
            proposals={"width": 640, "height": 480, "items": [
                {"id": "remove:row0", "kind": "remove", "region_id": "row0", "from": "gun"},
                {"id": "class:row1", "kind": "relabel", "region_id": "row1", "to": "gun"},
                {"id": "tag:row1:Tip", "kind": "box_tag", "region_id": "row1", "tag": "Tip",
                 "to": ["Rifle"]},
                {"id": "frame:Scena", "kind": "frame_tag", "tag": "Scena", "to": "street"},
                {"id": "new:0", "kind": "new_box", "class": "knife",
                 "bbox": [0.0, 0.0, 0.1, 0.1], "tags": {"Stepen": 2}},
            ]})
        lc.apply(frame, {"remove:row0": "vlm", "class:row1": "vlm", "tag:row1:Tip": "vlm",
                         "frame:Scena": {"custom": "bank"}, "new:0": "vlm"})

        lines = (self.output / "a.txt").read_text().splitlines()
        self.assertEqual(lines[0], "640 480")
        self.assertEqual([line.split()[0] for line in lines[1:]], ["0", "1"])
        self.assertTrue(lines[1].startswith("0 0.7 0.7 0.2 0.2"))
        entry = json.loads((self.output / "annotation_tags.json").read_text())["images"]["a.jpg"]
        self.assertEqual(entry["frame"], {"Scena": "bank"})
        self.assertEqual([b["tags"] for b in entry["boxes"]], [{"Tip": ["Rifle"]}, {"Stepen": 2}])
        # The reviewed labels are untouched.
        self.assertEqual((self.labels / "a.txt").read_text(), self.TEXT)
        self.assertEqual(json.loads((self.labels / "annotation_tags.json").read_text()),
                         self.SIDECAR)
        frame.refresh_from_db()
        self.assertEqual(frame.status, VlmCorrectionFrame.APPLIED)
        self.assertEqual(frame.applied, ["class:row1", "frame:Scena", "new:0", "remove:row0",
                                         "tag:row1:Tip"])
        self.assertEqual(frame.result_hash, lc.result_hash(self.current()))

    def test_refuses_an_output_file_edited_since(self):
        frame = VlmCorrectionFrame.objects.create(
            run=self.run, task_id=1, image="a.jpg", result_hash=lc.result_hash(self.current()),
            proposals={"items": [{"id": "remove:row0", "kind": "remove", "region_id": "row0"}]})
        (self.output / "a.txt").write_text("640 480\n0 0.2 0.2 0.2 0.2\n")
        with self.assertRaises(lc.StaleFrame):
            lc.apply(frame, ["remove:row0"])
        self.assertEqual((self.output / "a.txt").read_text(), "640 480\n0 0.2 0.2 0.2 0.2\n")

    def test_accepting_nothing_marks_reviewed_and_writes_nothing(self):
        frame = VlmCorrectionFrame.objects.create(
            run=self.run, task_id=1, image="a.jpg", result_hash="whatever",
            proposals={"items": [{"id": "remove:row0", "kind": "remove", "region_id": "row0"}]})
        lc.apply(frame, {"remove:row0": "keep"})
        frame.refresh_from_db()
        self.assertEqual(frame.status, VlmCorrectionFrame.APPLIED)
        self.assertEqual((self.output / "a.txt").read_text(), self.TEXT)


class ReviewSaveViewTests(TestCase):
    """The review page saves picks and the flag as they are clicked."""

    def setUp(self):
        import json
        from django.contrib.auth import get_user_model

        self.json = json
        user = get_user_model().objects.create_superuser("admin", "a@example.com", "pw")
        self.client.force_login(user)
        dataset = Dataset.objects.create(name="ds")
        self.run = VlmCorrectionRun.objects.create(dataset=dataset, dataset_name_snapshot="ds")
        self.frame = VlmCorrectionFrame.objects.create(
            run=self.run, task_id=1, image="a.jpg",
            proposals={"items": [{"id": "remove:a1"}, {"id": "frame:Scena"}]})

    def post(self, body):
        from django.urls import reverse

        return self.client.post(reverse("admin:vlm_vlmcorrectionrun_save") + f"?run={self.run.pk}",
                                data=self.json.dumps(body), content_type="application/json")

    def test_saves_known_picks_only(self):
        response = self.post({"frame": self.frame.pk,
                              "choices": {"remove:a1": "vlm", "frame:Scena": "keep",
                                          "nope": "vlm", "remove:a1x": "maybe"}})
        self.assertEqual(response.status_code, 200)
        self.frame.refresh_from_db()
        self.assertEqual(self.frame.choices, {"remove:a1": "vlm", "frame:Scena": "keep"})
        self.assertFalse(self.frame.flagged)

    def test_flag_is_saved_on_its_own_even_after_apply(self):
        self.frame.status = VlmCorrectionFrame.APPLIED
        self.frame.choices = {"remove:a1": "vlm"}
        self.frame.save()
        self.post({"frame": self.frame.pk, "flagged": True,
                   "choices": {"remove:a1": "keep"}})
        self.frame.refresh_from_db()
        self.assertTrue(self.frame.flagged)
        # What was written to the labels is not re-picked after the fact.
        self.assertEqual(self.frame.choices, {"remove:a1": "vlm"})

    def test_an_invalid_custom_value_is_refused(self):
        self.run.classes_snapshot = CLASSES
        self.run.save()
        self.frame.proposals = {"items": [{"id": "remove:a1", "kind": "remove"}]}
        self.frame.save()
        response = self.post({"frame": self.frame.pk, "choices": {"remove:a1": {"custom": "x"}}})
        self.assertEqual(response.status_code, 400)
        self.post({"frame": self.frame.pk, "choices": {"remove:a1": {"custom": "knife"}}})
        self.frame.refresh_from_db()
        self.assertEqual(self.frame.choices, {"remove:a1": {"custom": "knife"}})

    def test_a_frame_of_another_run_is_not_found(self):
        other = VlmCorrectionRun.objects.create(dataset_name_snapshot="x")
        frame = VlmCorrectionFrame.objects.create(run=other, task_id=1, image="b.jpg")
        self.assertEqual(self.post({"frame": frame.pk, "flagged": True}).status_code, 404)
