"""Tests for the VLM label review behind tag analytics' "Verify / Re-annotate through VLM".

The backend is stubbed: what is tested is the part that must be right without a
GPU — reading a verdict and a grounding answer out of free text, mapping boxes
back from the frame the model was shown, rewriting a label file in its own
dialect, and getting the annotator's file back exactly.
"""

import tempfile
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
from django.test import TestCase

from fleet.models import Dataset
from fleet.reconcile import txt_format
from vlm.models import VlmLabelReview, VlmModel
from vlm.services import label_review


class ParseVerdictTests(TestCase):
    def test_reads_a_fenced_json_answer(self):
        verdict = label_review.parse_verdict(
            'Sure.\n```json\n{"wrongness": 70, "missing": 2, "wrong": 0, "loose": 1, '
            '"reason": "two helmets unlabelled"}\n```')
        self.assertAlmostEqual(verdict["wrongness"], 0.7)
        self.assertEqual(verdict["issues"], {"missing": 2, "wrong": 0, "loose": 1})
        self.assertEqual(verdict["reason"], "two helmets unlabelled")

    def test_a_fractional_score_means_the_same_thing(self):
        self.assertAlmostEqual(label_review.parse_verdict('{"wrongness": 0.25}')["wrongness"], 0.25)

    def test_out_of_range_is_clamped(self):
        self.assertEqual(label_review.parse_verdict('{"wrongness": 140}')["wrongness"], 1.0)

    def test_falls_back_to_prose(self):
        verdict = label_review.parse_verdict("The labels look wrongness: 40 out of 100.")
        self.assertAlmostEqual(verdict["wrongness"], 0.4)

    def test_no_score_is_an_error(self):
        with self.assertRaises(ValueError):
            label_review.parse_verdict("Looks fine to me.")


class ParseDetectionsTests(TestCase):
    CLASSES = ["person", "hard_hat"]

    def test_boxes_are_normalized_to_the_frame_the_model_saw(self):
        objects = label_review.parse_detections(
            '[{"bbox_2d": [0, 0, 100, 50], "label": "person"}]', self.CLASSES, 200, 100)
        self.assertEqual(objects[0]["class_id"], 0)
        self.assertEqual(objects[0]["bbox"], (0.25, 0.25, 0.5, 0.5))

    def test_labels_match_spaces_and_plurals(self):
        objects = label_review.parse_detections(
            '[{"bbox_2d": [0, 0, 10, 10], "label": "Hard hats"}]', self.CLASSES, 100, 100)
        self.assertEqual(objects[0]["class_id"], 1)

    def test_unknown_classes_and_empty_boxes_are_dropped(self):
        objects = label_review.parse_detections(
            '[{"bbox_2d": [0, 0, 10, 10], "label": "dog"},'
            ' {"bbox_2d": [5, 5, 5, 20], "label": "person"}]', self.CLASSES, 100, 100)
        self.assertEqual(objects, [])

    def test_a_truncated_list_keeps_its_complete_entries(self):
        objects = label_review.parse_detections(
            '[{"bbox_2d": [0, 0, 10, 10], "label": "person"}, {"bbox_2d": [1, 2',
            self.CLASSES, 100, 100)
        self.assertEqual(len(objects), 1)

    def test_qwen_size_is_a_multiple_of_28_within_budget(self):
        for width, height in ((1920, 1080), (640, 480), (20, 20), (4000, 3000)):
            w, h = label_review.qwen_size(width, height)
            self.assertEqual((w % 28, h % 28), (0, 0))
            self.assertLessEqual(w * h, 1280 * 28 * 28)


class ReannotateTests(TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.images = root / "images"
        self.labels = root / "labels"
        self.images.mkdir()
        self.labels.mkdir()
        self.image = self.images / "frame.jpg"
        cv2.imwrite(str(self.image), np.zeros((100, 200, 3), dtype=np.uint8))
        (root / "classes.txt").write_text("person\nhelmet\n")
        self.dataset = Dataset.objects.create(name="ds")
        self.model = VlmModel.objects.create(
            name="Qwen", family="qwen2_vl", weights="Qwen/Qwen2.5-VL-7B-Instruct", prompt="-")
        self.review = VlmLabelReview.objects.create(
            dataset=self.dataset, labels_dir=str(self.labels), image="frame.jpg")
        patches = [
            mock.patch("training.services.tag_images.image_path",
                       return_value=(self.image, self.images)),
            mock.patch("vlm.services.dataset_runner.dataset_dir", return_value=root),
            mock.patch("vlm.services.dataset_runner.scratch_dir", return_value=root / "scratch"),
        ]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        self.addCleanup(self.tmp.cleanup)

    def _answer(self, text):
        return mock.patch("vlm.services.backend.infer", return_value={"text": text})

    def test_rewrites_the_file_in_its_own_dialect_and_keeps_the_original(self):
        original = "200 100\n1 0.5 0.5 0.2 0.2\n"
        (self.labels / "frame.jpg.txt").write_text(original)
        with self._answer('[{"bbox_2d": [0, 0, 100, 50], "label": "person"}]') as infer:
            review = label_review.reannotate(self.review, self.model)
        self.assertEqual(review.reannotate_status, VlmLabelReview.OK, review.reannotate_error)
        written = (self.labels / "frame.jpg.txt").read_text()
        width, height, objects = txt_format.parse_label_text(written)
        self.assertEqual((width, height), (200, 100))
        self.assertEqual(objects[0]["class_id"], 0)
        # Fed at a Qwen-safe size, so 100 px of that is not 100 px of the frame.
        fed_w, fed_h = label_review.qwen_size(200, 100)
        self.assertAlmostEqual(objects[0]["bbox"][2], 100 / fed_w, places=5)
        self.assertEqual(review.original_labels, original)
        self.assertTrue(review.reannotated)
        self.assertIn("person", infer.call_args.args[2])

    def test_a_second_reannotation_keeps_the_first_original(self):
        (self.labels / "frame.txt").write_text("1 0.5 0.5 0.2 0.2\n")
        with self._answer('[]'):
            label_review.reannotate(self.review, self.model)
        with self._answer('[{"bbox_2d": [0, 0, 10, 10], "label": "helmet"}]'):
            review = label_review.reannotate(self.review, self.model)
        self.assertEqual(review.original_labels, "1 0.5 0.5 0.2 0.2\n")
        # Header-less YOLO stays header-less.
        self.assertTrue((self.labels / "frame.txt").read_text().startswith("1 "))

    def test_revert_restores_the_file_or_its_absence(self):
        with self._answer('[{"bbox_2d": [0, 0, 10, 10], "label": "helmet"}]'):
            review = label_review.reannotate(self.review, self.model)
        self.assertEqual(len(list(self.labels.glob("*.txt"))), 1)
        review = label_review.revert(review)
        self.assertEqual(list(self.labels.glob("*.txt")), [])
        self.assertFalse(review.reannotated)

    def test_a_model_that_cannot_ground_is_refused(self):
        self.model.family = "smolvlm"
        review = label_review.reannotate(self.review, self.model)
        self.assertEqual(review.reannotate_status, VlmLabelReview.ERROR)
        self.assertIn("Qwen2.5-VL", review.reannotate_error)

    def test_verify_records_the_score_against_the_labels_it_saw(self):
        (self.labels / "frame.txt").write_text("0 0.5 0.5 0.2 0.2\n")
        with self._answer('{"wrongness": 80, "missing": 3, "reason": "crowd unlabelled"}') as infer:
            review = label_review.verify(self.review, self.model)
        self.assertEqual(review.verify_status, VlmLabelReview.OK, review.verify_error)
        self.assertAlmostEqual(review.wrongness, 0.8)
        self.assertEqual(review.verified_labels_hash,
                         label_review.labels_hash("0 0.5 0.5 0.2 0.2\n"))
        self.assertIn("1 × person", infer.call_args.args[2])


class GemmaGroundingTests(TestCase):
    def test_gemma_boxes_are_yxyx_on_a_1000_grid(self):
        objects = label_review.parse_detections(
            '```json\n[{"box_2d": [100, 200, 500, 600], "label": "person"}]\n```',
            ["person"], 0, 0, "yx1000")
        cx, cy, w, h = objects[0]["bbox"]
        self.assertAlmostEqual(cx, 0.4)
        self.assertAlmostEqual(cy, 0.3)
        self.assertAlmostEqual(w, 0.4)
        self.assertAlmostEqual(h, 0.4)

    def test_gemma_prompt_asks_for_its_own_convention(self):
        self.assertIn("box_2d", label_review.reannotate_prompt(["person"], "yx1000"))


class TagVerificationTests(TestCase):
    SPECS = [
        {"name": "Scene", "scope": "frame", "widget": "text", "choices": [], "classes": []},
        {"name": "Tip", "scope": "region", "widget": "checkbox",
         "choices": ["Rifle", "Handgun"], "classes": ["gun"]},
        {"name": "Occlusion", "scope": "region", "widget": "rating", "max_rating": 5,
         "classes": ["gun"]},
    ]
    SHAPES = [{"class_name": "gun"}, {"class_name": "person"}, {"class_name": "gun"}]

    def test_prompt_asks_frame_tags_and_box_tags_only_for_their_classes(self):
        prompt = label_review.verify_prompt(["gun", "person"], self.SHAPES, self.SPECS)
        self.assertIn('"Scene"', prompt)
        self.assertIn("For box(es) 1, 3:", prompt)
        self.assertIn('any of: "Rifle", "Handgun"', prompt)
        self.assertIn('"box_tags"', prompt)

    def test_no_tags_leaves_the_prompt_as_it_was(self):
        prompt = label_review.verify_prompt(["gun"], self.SHAPES, [])
        self.assertNotIn("frame_tags", prompt)

    def test_answers_are_keyed_by_label_row_and_typed_like_the_sidecar(self):
        payload = {"frame_tags": {"Scene": "a shop", "Unknown": "x"},
                   "box_tags": {"1": {"Tip": "handgun", "Occlusion": "4"},
                                "2": {"Tip": ["Rifle"]},          # a person: not asked
                                "box 3": {"Tip": ["Rifle", "Sword"], "Occlusion": 9}}}
        tags = label_review.parse_tag_answers(payload, self.SPECS, self.SHAPES)
        self.assertEqual(tags["frame"], {"Scene": "a shop"})
        self.assertEqual(tags["boxes"], {"0": {"Tip": ["Handgun"], "Occlusion": 4},
                                         "2": {"Tip": ["Rifle"], "Occlusion": 5}})


class BackendRetryTests(TestCase):
    def test_a_dropped_connection_is_retried_until_the_backend_is_back(self):
        import requests

        with mock.patch("vlm.services.backend.infer",
                        side_effect=[requests.ConnectionError("down"), {"text": "ok"}]) as infer, \
             mock.patch.object(label_review, "_RETRY_PAUSE", 0):
            self.assertEqual(label_review._infer("/x.jpg", {}, "p"), {"text": "ok"})
        self.assertEqual(infer.call_count, 2)

    def test_an_answered_error_is_not_retried(self):
        import requests

        error = requests.HTTPError("500")
        with mock.patch("vlm.services.backend.infer", side_effect=error) as infer:
            with self.assertRaises(requests.HTTPError):
                label_review._infer("/x.jpg", {}, "p")
        self.assertEqual(infer.call_count, 1)
