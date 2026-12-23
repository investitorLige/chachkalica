import json
import tempfile
import unittest
from pathlib import Path

import torch

from friendy_chachkalica.metrics import (
    MATCH_TABLE_VERSION,
    _matrix_from_confusion_data,
    evaluate_detection,
    match_table,
    remap_raw_predictions_to_eval_classes,
    select_hard_images,
)
from friendy_chachkalica.ml.train import _write_hard_images


class RemapRawPredictionsToEvalClassesTests(unittest.TestCase):
    """The raw-(N,6)-tensor remap combined multi-model eval uses to merge
    each model's predictions into one eval class space before concatenating."""

    def test_remaps_by_name_and_drops_unmatched(self):
        # Model trains class id 0 as "person", 1 as "dog"; eval space only
        # knows "car" (0) and "person" (1) — "dog" has no match and is dropped.
        predictions = torch.tensor([
            [0.5, 0.5, 0.1, 0.1, 0.9, 0.0],
            [0.2, 0.2, 0.1, 0.1, 0.8, 1.0],
        ])
        out = remap_raw_predictions_to_eval_classes(
            predictions, {0: "person", 1: "dog"}, {0: "car", 1: "person"}
        )
        self.assertEqual(out.shape, (1, 6))
        self.assertEqual(int(out[0, 5]), 1)
        self.assertAlmostEqual(float(out[0, 4]), 0.9)

    def test_two_models_with_colliding_raw_ids_land_on_distinct_eval_ids(self):
        # Both models use raw id 0 for their one class, but different names —
        # this is exactly the case combining relies on to merge safely.
        cat_model = torch.tensor([[0.5, 0.5, 0.4, 0.4, 0.9, 0.0]])
        dog_model = torch.tensor([[0.5, 0.5, 0.4, 0.4, 0.8, 0.0]])
        eval_classes = {0: "cat", 1: "dog"}
        remapped_cat = remap_raw_predictions_to_eval_classes(
            cat_model, {0: "cat"}, eval_classes
        )
        remapped_dog = remap_raw_predictions_to_eval_classes(
            dog_model, {0: "dog"}, eval_classes
        )
        merged = torch.cat([remapped_cat, remapped_dog], dim=0)
        self.assertEqual(sorted(int(row[5]) for row in merged), [0, 1])

    def test_empty_predictions_stay_empty(self):
        out = remap_raw_predictions_to_eval_classes(
            torch.empty((0, 6)), {0: "person"}, {0: "person"}
        )
        self.assertEqual(out.shape, (0, 6))

    def test_no_matches_returns_empty(self):
        predictions = torch.tensor([[0.5, 0.5, 0.1, 0.1, 0.9, 0.0]])
        out = remap_raw_predictions_to_eval_classes(
            predictions, {0: "dog"}, {0: "cat"}
        )
        self.assertEqual(out.shape, (0, 6))


class EvaluateDetectionConfusionMatrixTests(unittest.TestCase):
    def test_confusion_matrix_uses_operating_threshold_not_map_floor(self):
        target = {
            "orig_size": torch.tensor([100, 100]),
            "boxes": torch.tensor([[40.0, 40.0, 60.0, 60.0]]),
            "labels": torch.tensor([0]),
        }
        prediction = torch.tensor([
            [0.5, 0.5, 0.2, 0.2, 0.9, 0.0],
            [0.1, 0.1, 0.1, 0.1, 0.2, 0.0],
        ])

        metrics = evaluate_detection(
            [prediction],
            [target],
            iou_thresholds=[0.5],
            map_score_threshold=0.1,
            score_threshold=0.5,
            num_classes=1,
        )

        self.assertEqual(metrics["num_predictions"], 1)
        self.assertEqual(metrics["precision"], 1.0)
        self.assertEqual(metrics["confusion_matrix"]["conf_threshold"], 0.5)
        self.assertEqual(metrics["confusion_matrix"]["matrix"], [[1, 0], [0, 0]])

    def test_confusion_matrix_data_rethresholds_interactively(self):
        """The stored event histogram rebuilds the matrix at any threshold >= floor.

        Two ground truths (class 0 and class 1). A high-confidence correct class-0
        detection, a mid-confidence class-0 prediction landing on the class-1 box
        (a confusion), and a low-confidence class-1 false positive. Raising the
        threshold should first drop the false positive, then turn the mid-confidence
        confusion into a miss.
        """
        target = {
            "orig_size": torch.tensor([100, 100]),
            "boxes": torch.tensor([[40.0, 40.0, 60.0, 60.0], [10.0, 10.0, 20.0, 20.0]]),
            "labels": torch.tensor([0, 1]),
        }
        prediction = torch.tensor([
            [0.50, 0.50, 0.20, 0.20, 0.90, 0.0],  # class0 @0.90 -> box0 correct
            [0.15, 0.15, 0.10, 0.10, 0.60, 0.0],  # class0 @0.60 -> box1 location, wrong class
            [0.90, 0.90, 0.05, 0.05, 0.20, 1.0],  # class1 @0.20 -> false positive
        ])

        metrics = evaluate_detection(
            [prediction],
            [target],
            iou_thresholds=[0.5],
            map_score_threshold=0.01,
            score_threshold=0.25,
            num_classes=2,
        )

        data = metrics["confusion_matrix_data"]
        self.assertEqual(data["floor"], 0.01)
        # Matrix rows: [truth cat, truth dog, background]; cols mirror + background.
        # At the operating threshold the stored matrix and a reconstruction agree.
        self.assertEqual(
            metrics["confusion_matrix"]["matrix"],
            _matrix_from_confusion_data(data, 0.25)["matrix"],
        )
        # Below every prediction: correct hit, the confusion, and the false positive.
        self.assertEqual(
            _matrix_from_confusion_data(data, 0.01)["matrix"],
            [[1, 0, 0], [1, 0, 0], [0, 1, 0]],
        )
        # Above the false positive (0.20) but below the confusion (0.60): FP gone.
        self.assertEqual(
            _matrix_from_confusion_data(data, 0.25)["matrix"],
            [[1, 0, 0], [1, 0, 0], [0, 0, 0]],
        )
        # Above the confusion too: its ground truth becomes a miss (background col).
        self.assertEqual(
            _matrix_from_confusion_data(data, 0.70)["matrix"],
            [[1, 0, 0], [0, 0, 1], [0, 0, 0]],
        )


class EvaluateDetectionOperatingNMSTests(unittest.TestCase):
    """operating_nms_threshold dedupes the operating-point metrics; mAP never changes."""

    def _target(self):
        return {
            "orig_size": torch.tensor([100, 100]),
            "boxes": torch.tensor([[40.0, 40.0, 60.0, 60.0]]),
            "labels": torch.tensor([0]),
        }

    def _duplicate_predictions(self):
        # Two near-identical confident boxes on one object (a DETR duplicate,
        # IoU ~0.91) — without NMS the second is a guaranteed false positive.
        return torch.tensor([
            [0.50, 0.50, 0.20, 0.20, 0.90, 0.0],
            [0.50, 0.50, 0.21, 0.21, 0.80, 0.0],
        ])

    def _evaluate(self, **overrides):
        kwargs = dict(
            iou_thresholds=[0.5],
            map_score_threshold=0.01,
            score_threshold=0.5,
            num_classes=1,
        )
        kwargs.update(overrides)
        return evaluate_detection(
            [self._duplicate_predictions()], [self._target()], **kwargs
        )

    def test_duplicate_counts_as_fp_without_operating_nms(self):
        metrics = self._evaluate()
        self.assertEqual(metrics["num_predictions"], 2)
        self.assertEqual(metrics["precision"], 0.5)
        self.assertEqual(metrics["recall"], 1.0)
        self.assertEqual(metrics["per_class"][0]["precision"], 0.5)
        self.assertIsNone(metrics["operating_nms_threshold"])

    def test_operating_nms_dedupes_all_operating_metrics_but_not_map(self):
        base = self._evaluate()
        nms = self._evaluate(operating_nms_threshold=0.5)

        self.assertEqual(nms["num_predictions"], 1)
        self.assertEqual(nms["precision"], 1.0)
        self.assertEqual(nms["recall"], 1.0)
        self.assertEqual(nms["per_class"][0]["precision"], 1.0)
        self.assertEqual(nms["per_class"][0]["prediction_count"], 1)
        self.assertEqual(nms["operating_nms_threshold"], 0.5)
        # The duplicate FP disappears from the confusion matrix's background row.
        self.assertEqual(base["confusion_matrix"]["matrix"], [[1, 0], [1, 0]])
        self.assertEqual(nms["confusion_matrix"]["matrix"], [[1, 0], [0, 0]])
        # mAP integrates the raw NMS-free ranking either way.
        self.assertEqual(base["map50"], nms["map50"])
        self.assertEqual(base["map50_95"], nms["map50_95"])

    def test_operating_nms_keeps_separate_objects(self):
        # Two confident boxes on two disjoint ground truths must both survive.
        target = {
            "orig_size": torch.tensor([100, 100]),
            "boxes": torch.tensor([[10.0, 10.0, 30.0, 30.0], [60.0, 60.0, 80.0, 80.0]]),
            "labels": torch.tensor([0, 0]),
        }
        prediction = torch.tensor([
            [0.20, 0.20, 0.20, 0.20, 0.90, 0.0],
            [0.70, 0.70, 0.20, 0.20, 0.80, 0.0],
        ])
        metrics = evaluate_detection(
            [prediction], [target],
            iou_thresholds=[0.5], map_score_threshold=0.01,
            score_threshold=0.5, num_classes=1,
            operating_nms_threshold=0.5,
        )
        self.assertEqual(metrics["num_predictions"], 2)
        self.assertEqual(metrics["precision"], 1.0)
        self.assertEqual(metrics["recall"], 1.0)


class SelectHardImagesTests(unittest.TestCase):
    @staticmethod
    def _target(count=1):
        return {
            "orig_size": torch.tensor([100, 100]),
            "boxes": torch.tensor([[40.0, 40.0, 60.0, 60.0]] * count),
            "labels": torch.zeros((count,), dtype=torch.long),
        }

    @staticmethod
    def _perfect_predictions(count=1):
        return torch.tensor(
            [[0.5, 0.5, 0.2, 0.2, 0.9, 0.0]] * count,
            dtype=torch.float32,
        ).reshape(-1, 6)

    def test_operating_threshold_excludes_low_confidence_noise(self):
        prediction = torch.cat([
            self._perfect_predictions(),
            torch.tensor([[0.1, 0.1, 0.1, 0.1, 0.1, 0.0]]),
        ])
        images = select_hard_images(
            [prediction],
            [self._target()],
            [{"image_path": "/data/a.jpg"}],
            score_threshold=0.25,
        )

        self.assertEqual(images[0]["num_predictions"], 1)
        self.assertEqual(images[0]["f1"], 1.0)
        self.assertEqual(images[0]["difficulty"], 0.0)

    def test_normalized_score_surfaces_complete_single_object_failure(self):
        predictions = [
            self._perfect_predictions(5),
            torch.empty((0, 6)),
        ]
        targets = [self._target(10), self._target(1)]
        infos = [
            {"image_path": "/data/crowded.jpg"},
            {"image_path": "/data/single.jpg"},
        ]

        images = select_hard_images(predictions, targets, infos, score_threshold=0.25)

        self.assertEqual(images[0]["image_name"], "single.jpg")
        self.assertEqual(images[0]["f1"], 0.0)
        self.assertGreater(images[0]["difficulty"], images[1]["difficulty"])

    def test_wrong_class_counts_as_effective_fp_and_fn(self):
        prediction = self._perfect_predictions()
        prediction[:, 5] = 1
        image = select_hard_images(
            [prediction],
            [self._target()],
            [{"image_path": "/data/wrong.jpg"}],
            score_threshold=0.25,
        )[0]

        self.assertEqual(image["wrong_class"], 1)
        self.assertEqual(image["total_errors"], 2)
        self.assertEqual(image["f1"], 0.0)

    def test_wrong_class_box_does_not_steal_lower_scored_correct_match(self):
        prediction = torch.cat([
            self._perfect_predictions(),
            self._perfect_predictions(),
        ])
        prediction[0, 5] = 1
        prediction[1, 4] = 0.8
        image = select_hard_images(
            [prediction],
            [self._target()],
            [{"image_path": "/data/confusion.jpg"}],
            score_threshold=0.25,
        )[0]

        self.assertEqual(image["wrong_class"], 0)
        self.assertEqual(image["false_positives"], 1)
        self.assertEqual(image["missed"], 0)
        self.assertEqual(image["f1"], 0.6667)

    def test_rejects_mismatched_batch_lengths(self):
        with self.assertRaisesRegex(ValueError, "equal lengths"):
            select_hard_images(
                [self._perfect_predictions()],
                [self._target()],
                [],
            )

    def test_artifact_uses_operating_nms_and_atomic_json(self):
        duplicate_predictions = torch.cat([
            self._perfect_predictions(),
            self._perfect_predictions(),
        ])
        duplicate_predictions[1, 2:4] *= 1.05
        duplicate_predictions[1, 4] = 0.8

        with tempfile.TemporaryDirectory() as temporary_dir:
            predictions_path = Path(temporary_dir) / "val_predictions.pt"
            _write_hard_images(
                predictions_path,
                [duplicate_predictions],
                [self._target()],
                [{"image_path": "/data/a.jpg"}],
                config=None,
                prediction_classes={0: "object"},
                target_classes={0: "object"},
                eval_classes={0: "object"},
                operating_nms_threshold=0.5,
            )
            payload = json.loads(
                (Path(temporary_dir) / "val_hard_images.json").read_text()
            )

        self.assertEqual(payload["score_threshold"], 0.25)
        self.assertEqual(payload["operating_nms_threshold"], 0.5)
        self.assertEqual(payload["images"][0]["num_predictions"], 1)


class MatchTableGeometryTests(unittest.TestCase):
    """The per-box extents version 2 records, and the row they belong to.

    The match table is joined to per-box annotation tags by row number, so a
    geometry column that drifts from ``gt.row`` would attribute a box's size to
    a different box -- silently, and only on the images where a class was
    dropped by the eval-class remap.
    """

    #: 640x480 frame; the middle box is a dog, which the eval space below drops.
    TARGETS = [{
        "boxes": torch.tensor([
            [0.0, 0.0, 64.0, 48.0],      # row 0, person, 10% x 10%
            [100.0, 100.0, 420.0, 340.0],  # row 1, dog -- dropped
            [0.0, 0.0, 192.0, 240.0],    # row 2, person, 30% x 50%
        ]),
        "labels": torch.tensor([0, 1, 0]),
        "orig_size": torch.tensor([480, 640]),
    }]
    NO_PREDICTIONS = [torch.zeros((0, 6))]

    def _table(self, targets=None):
        return match_table(
            self.NO_PREDICTIONS, targets or self.TARGETS,
            iou_thresholds=[0.5], score_threshold=0.25, map_score_threshold=0.001,
            prediction_classes={0: "person"},
            target_classes={0: "person", 1: "dog"},
            eval_classes={0: "person"},
            image_names=["frame.jpg"],
        )

    def test_the_table_announces_the_version_that_carries_geometry(self):
        self.assertEqual(self._table()["version"], MATCH_TABLE_VERSION)
        # Version 3 added prediction geometry on top of the ground-truth
        # extents this class covers, version 4 corners, cross-class overlaps
        # and model views; the reader pins the same number.
        self.assertEqual(MATCH_TABLE_VERSION, 4)

    def test_extents_follow_the_surviving_rows_not_the_original_order(self):
        gt = self._table()["gt"]

        # Rows 0 and 2 survive the remap; row 1 was a dog.
        self.assertEqual(gt["row"], [0, 2])
        # If the geometry were read before the remap, the second entry would be
        # the dog's 0.5 x 0.5 rather than row 2's 0.3 x 0.5.
        self.assertEqual(gt["w"], [0.1, 0.3])
        self.assertEqual(gt["h"], [0.1, 0.5])

    def test_every_ground_truth_column_stays_the_same_length(self):
        gt = self._table()["gt"]

        lengths = {name: len(column) for name, column in gt.items()}
        self.assertEqual(len(set(lengths.values())), 1, lengths)

    def test_a_frame_of_unknown_size_says_unknown_rather_than_dividing_by_zero(self):
        # match_backfill hands back (0, 0) for a record that never stored one.
        targets = [{**self.TARGETS[0], "orig_size": torch.tensor([0, 0])}]

        gt = self._table(targets)["gt"]

        self.assertTrue(all(value == -1.0 for value in gt["w"]))
        self.assertTrue(all(value == -1.0 for value in gt["h"]))

    def test_each_frame_carries_its_pixel_size(self):
        # orig_size is (height, width); the table writes it the other way round.
        self.assertEqual(self._table()["frames"], {"w": [640], "h": [480], "views": None})

    def test_a_frame_of_unknown_size_has_no_pixel_size_either(self):
        targets = [{**self.TARGETS[0], "orig_size": torch.tensor([0, 0])}]

        self.assertEqual(self._table(targets)["frames"],
                         {"w": [-1], "h": [-1], "views": None})


class MatchTablePredictionGeometryTests(unittest.TestCase):
    """The sparse boxes version 3 adds, and why they are sparse.

    A prediction's match outcome says whether it was right; it cannot say *where
    it was*, and "which person did this land on" needs the second. Carrying the
    full prediction set's coordinates would roughly triple a table that already
    runs to tens of megabytes, almost all of it rows scoring 0.01 that no
    per-person question is ever asked of -- so geometry stops at the operating
    point, and the block records the cut it stopped at.
    """

    TARGETS = [{
        "boxes": torch.tensor([[0.0, 0.0, 64.0, 120.0]]),
        "labels": torch.tensor([0]),
        "orig_size": torch.tensor([240, 320]),
    }]
    #: Centre-xywh normalized, as the trainer's predictions come: a 0.9 box on
    #: the ground-truth object, and a 0.1 box far away and far below the cut.
    PREDICTIONS = [torch.tensor([
        [0.10, 0.25, 0.20, 0.50, 0.90, 0.0],
        [0.80, 0.80, 0.10, 0.10, 0.10, 0.0],
    ])]

    def _table(self, **kwargs):
        return match_table(
            self.PREDICTIONS, self.TARGETS,
            iou_thresholds=[0.5], score_threshold=0.25, map_score_threshold=0.001,
            prediction_classes={0: "person"}, target_classes={0: "person"},
            eval_classes={0: "person"}, image_names=["frame.jpg"], **kwargs)

    def test_only_the_operating_point_carries_a_box(self):
        geom = self._table()["pred"]["geom"]

        # Both predictions are in the rows; only the 0.9 one has geometry.
        self.assertEqual(geom["index"], [0])
        self.assertEqual(geom["cut"], 0.25)

    def test_the_box_is_a_fraction_of_its_own_frame(self):
        geom = self._table()["pred"]["geom"]

        # Centre 0.10 x 0.25, extent 0.20 x 0.50 -> corners at 0.0/0.0/0.2/0.5.
        self.assertAlmostEqual(geom["x0"][0], 0.0, places=5)
        self.assertAlmostEqual(geom["y0"][0], 0.0, places=5)
        self.assertAlmostEqual(geom["x1"][0], 0.2, places=5)
        self.assertAlmostEqual(geom["y1"][0], 0.5, places=5)

    def test_the_index_selects_exactly_the_rows_at_or_above_the_cut(self):
        block = self._table()["pred"]
        geom = block["geom"]

        expected = [row for row, score in enumerate(block["score"])
                    if score >= geom["cut"]]
        self.assertEqual(geom["index"], expected)
        for corner in ("x0", "y0", "x1", "y1"):
            self.assertEqual(len(geom[corner]), len(geom["index"]))

    def test_geometry_rides_the_operating_block_when_there_is_one(self):
        table = self._table(operating_nms_threshold=0.7)

        # The AP block is not the operating set here, so it carries no boxes:
        # the per-person question is asked of the suppressed rows.
        self.assertNotIn("geom", table["pred"])
        self.assertIn("geom", table["pred_operating"])

    def test_a_frame_of_unknown_size_contributes_no_geometry(self):
        targets = [{**self.TARGETS[0], "orig_size": torch.tensor([0, 0])}]
        geom = match_table(
            self.PREDICTIONS, targets,
            iou_thresholds=[0.5], score_threshold=0.25, map_score_threshold=0.001,
            prediction_classes={0: "person"}, target_classes={0: "person"},
            eval_classes={0: "person"}, image_names=["frame.jpg"],
        )["pred"]["geom"]

        # Sparse is the point: the rows stay, the boxes are simply absent, and
        # a reader attributes none of them rather than all of them to (0, 0).
        self.assertEqual(geom["index"], [])
        self.assertEqual(geom["x0"], [])


class MatchTableVersionFourTests(unittest.TestCase):
    """Corners, cross-class overlaps and views: what version 4 adds."""

    #: 640x480: a gun (class 0) and a phone (class 1).
    TARGETS = [{
        "boxes": torch.tensor([
            [0.0, 0.0, 64.0, 48.0],
            [320.0, 240.0, 384.0, 288.0],
        ]),
        "labels": torch.tensor([0, 1]),
        "orig_size": torch.tensor([480, 640]),
    }]
    #: Centre-xywh normalized: a "gun" right on the phone, and one on nothing.
    PREDICTIONS = [torch.tensor([
        [0.55, 0.55, 0.10, 0.10, 0.80, 0.0],
        [0.90, 0.10, 0.05, 0.05, 0.70, 0.0],
    ])]

    def _table(self, **kwargs):
        return match_table(
            self.PREDICTIONS, self.TARGETS,
            iou_thresholds=[0.5], score_threshold=0.25, map_score_threshold=0.001,
            prediction_classes={0: "gun", 1: "phone"},
            target_classes={0: "gun", 1: "phone"},
            eval_classes={0: "gun", 1: "phone"}, image_names=["frame.jpg"], **kwargs)

    def test_ground_truth_corners_are_fractions_of_the_frame(self):
        gt = self._table()["gt"]

        self.assertEqual([gt["x0"][1], gt["y0"][1], gt["x1"][1], gt["y1"][1]],
                         [0.5, 0.5, 0.6, 0.6])

    def test_a_wrong_class_box_on_a_real_object_carries_its_overlap(self):
        pred = self._table()["pred"]

        # The first prediction has no same-class overlap with the gun far
        # away, but sits exactly on the phone.
        self.assertEqual(pred["gt_other"][0], 1)
        self.assertAlmostEqual(pred["iou_other"][0], 1.0, places=5)
        # The second sits on nothing at all.
        self.assertEqual(pred["iou_other"][1], 0.0)

    def test_every_prediction_column_stays_the_same_length(self):
        pred = self._table()["pred"]

        lengths = {name: len(column) for name, column in pred.items() if name != "geom"}
        self.assertEqual(len(set(lengths.values())), 1, lengths)

    def test_views_are_carried_per_image(self):
        views = [[[0, 0, 640, 480, 1.0, 1.0]]]

        self.assertEqual(self._table(image_views=views)["frames"]["views"], views)

    def test_views_of_the_wrong_length_are_dropped_rather_than_misattributed(self):
        views = [[[0, 0, 640, 480, 1.0, 1.0]], None]

        self.assertIsNone(self._table(image_views=views)["frames"]["views"])


if __name__ == "__main__":
    unittest.main()
