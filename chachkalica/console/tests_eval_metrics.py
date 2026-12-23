from django.test import SimpleTestCase

from console.eval_metrics import curve_points, dataset_metrics, pr_curve


def points(curve):
    return curve_points([p["conf"] for p in curve], [p["precision"] for p in curve],
                        [p["recall"] for p in curve])


class PrCurveTests(SimpleTestCase):
    # 1 class; 10 truths: 8 matched at 0.90, 1 at 0.30, 1 never claimed;
    # false positives: 1 at 0.80, 4 at 0.20.
    DATA = {
        "labels": ["gun"], "background_index": 1, "floor": 0.1,
        "matched": [[0, 0, 90, 8], [0, 0, 30, 1]],
        "false_positives": [[0, 80, 1], [0, 20, 4]],
        "misses": [1],
    }

    def test_curve_rebuilds_precision_and_recall(self):
        by_conf = {round(p["conf"], 2): p for p in pr_curve(self.DATA)}
        self.assertEqual(by_conf[0.9]["precision"], 1.0)
        self.assertAlmostEqual(by_conf[0.9]["recall"], 0.8)
        self.assertAlmostEqual(by_conf[0.5]["precision"], 8 / 9)
        self.assertAlmostEqual(by_conf[0.1]["recall"], 0.9)
        self.assertAlmostEqual(by_conf[0.1]["precision"], 9 / 14)
        self.assertNotIn(0.05, by_conf)  # below the floor

    def test_points(self):
        pts = points(pr_curve(self.DATA))
        self.assertIsNone(pts["p_at_r95"])  # recall tops out at 0.9
        self.assertAlmostEqual(pts["max_recall"], 0.9)
        self.assertAlmostEqual(pts["r_at_p95"], 0.8)
        self.assertEqual(pts["r_at_p95_conf"], 0.9)
        self.assertEqual(pts["max_recall_conf"], 0.3)  # highest conf reaching 0.9
        self.assertAlmostEqual(pts["r_at_p100"], 0.8)  # first FP comes in at 0.80
        self.assertEqual(pts["r_at_p100_conf"], 0.9)

    def test_wrong_class_counts_both_ways(self):
        data = {**self.DATA, "labels": ["a", "b"], "background_index": 2,
                "matched": [[0, 0, 90, 19], [0, 1, 90, 1]], "false_positives": [], "misses": [0, 0]}
        pts = points(pr_curve(data))
        self.assertAlmostEqual(pts["p_at_r95"], 0.95)

    def test_garbage_is_empty(self):
        self.assertEqual(pr_curve(None), [])
        self.assertEqual(pr_curve({"labels": []}), [])
        m = dataset_metrics({"map50": 0.5})
        self.assertEqual(m["map50"], 0.5)
        self.assertIsNone(m["p_at_r95"])
        self.assertIsNone(m["fppi"])

    def test_dataset_metrics_extras(self):
        m = dataset_metrics({
            "num_images": 10, "confusion_matrix_data": self.DATA,
            "confusion_matrix": {"labels": ["gun"], "background_index": 1, "matrix": [[8, 2], [3, 0]]},
            "per_class": {"0": {"ap50": 0.7, "ground_truth_count": 5}, "1": {"ap50": 0.2, "ground_truth_count": 0}},
        })
        self.assertAlmostEqual(m["fppi"], 0.3)
        self.assertEqual(m["worst_ap50"], 0.7)
        self.assertAlmostEqual(m["r_at_p90"], 0.9)

    def test_sweep_counts_per_confidence(self):
        # The matrix's confidence slider reads P/R/FP per image off these.
        s = dataset_metrics({"num_images": 10, "confusion_matrix_data": self.DATA})["sweep"]
        self.assertEqual((s["floor"], s["gt"], s["images"]), (10, 10, 10))
        self.assertEqual(len(s["tp"]), 91)  # 0.10 … 1.00

        def at(conf):
            i = round(conf * 100) - s["floor"]
            return s["tp"][i], s["fp"][i]
        self.assertEqual(at(0.9), (8, 0))
        self.assertEqual(at(0.5), (8, 1))
        self.assertEqual(at(0.3), (9, 1))
        self.assertEqual(at(0.1), (9, 5))
        self.assertEqual(at(0.91), (0, 0))
        # Same points as the PR curve.
        for p in pr_curve(self.DATA):
            tp, fp = at(p["conf"])
            self.assertAlmostEqual(tp / (tp + fp), p["precision"])
            self.assertAlmostEqual(tp / s["gt"], p["recall"])
        # No images, or no stored histogram: no sweep.
        self.assertNotIn("sweep", dataset_metrics({"confusion_matrix_data": self.DATA}))
        self.assertNotIn("sweep", dataset_metrics({"num_images": 10}))


class FrameClassificationTests(SimpleTestCase):
    """A VLM video eval scored per (frame, class), not by box IoU."""

    def _table(self, gt, preds, frames=4):
        from types import SimpleNamespace

        import numpy as np

        return SimpleNamespace(
            num_images=frames, classes={0: "gun", 1: "knife"},
            gt_image=np.array([i for i, _ in gt], dtype=int),
            gt_class=np.array([c for _, c in gt], dtype=int),
            pred_image=np.array([i for i, _, _ in preds], dtype=int),
            pred_class=np.array([c for _, c, _ in preds], dtype=int),
            pred_score=np.array([s for _, _, s in preds], dtype=float))

    def test_full_frame_claims_score_per_frame(self):
        from console.eval_metrics import frame_classification_metrics

        # Guns on frames 0 and 1; the VLM is sure of 0, unsure of 1, wrong on 2.
        table = self._table([(0, 0), (1, 0)], [(0, 0, 0.9), (1, 0, 0.4), (2, 0, 0.6)])
        m = frame_classification_metrics(table, 0.5)
        self.assertEqual(m["targets"], 2)
        self.assertEqual(m["max_recall"], 1.0)
        self.assertEqual(m["p_at_r90"], round(2 / 3, 4))
        self.assertEqual(m["p_at_r90_conf"], 0.4)
        self.assertEqual(m["r_at_p100"], 0.5)
        self.assertEqual(m["fppi"], 0.25)  # frame 2's gun at >= 0.5
        self.assertAlmostEqual(m["map50"], 0.5 + 0.5 * 2 / 3, places=4)
        self.assertIsNone(m["map50_95"])

    def test_unclaimed_frames_are_not_a_curve_point(self):
        from console.eval_metrics import frame_classification_metrics

        # Free-text run: a named class is 1.0, every other frame was never claimed.
        table = self._table([(0, 0), (1, 0)], [(0, 0, 1.0)])
        m = frame_classification_metrics(table, 0.5)
        self.assertEqual(m["recall"], 0.5)
        self.assertEqual(m["precision"], 1.0)
        self.assertEqual(m["map50"], 0.5)
        self.assertIsNone(m["p_at_r90"])


class BoxBucketTests(SimpleTestCase):
    """A box-size bucket keeps its boxes and the predictions about them (COCO area range)."""

    def _table(self):
        from pathlib import Path

        import numpy as np

        from training.services.tag_analytics import MatchTable

        a = np.array
        # One 100x100 frame: a 10 px box (gt 0) and a 50 px box (gt 1).
        # p0 finds the big one, p1 the small one, p2 is a 10 px stray on nothing.
        pred = dict(image=a([0, 0, 0]), klass=a([0, 0, 0]), score=a([0.9, 0.8, 0.7]),
                    iou=a([0.8, 0.7, 0.0]), gt=a([1, 0, -1]))
        return MatchTable(
            path=Path("x"), version=4, iou_thresholds=[0.5], score_threshold=0.5, score_floor=0.01,
            backfilled=False, classes={0: "gun"}, images=["a.jpg"],
            gt_image=a([0, 0]), gt_class=a([0, 0]), gt_row=a([0, 1]),
            gt_w=a([0.1, 0.5]), gt_h=a([0.1, 0.5]),
            pred_image=pred["image"], pred_class=pred["klass"], pred_score=pred["score"],
            pred_iou=pred["iou"], pred_gt=pred["gt"],
            op_image=pred["image"], op_class=pred["klass"], op_score=pred["score"],
            op_iou=pred["iou"], op_gt=pred["gt"], operating_is_ap=True,
            op_geom_row=a([0, 1, 2]),
            op_geom_box=a([[0.0, 0.0, 0.5, 0.5], [0.6, 0.6, 0.7, 0.7], [0.8, 0.8, 0.9, 0.9]]),
            geom_cut=0.5, frame_w=a([100.0]), frame_h=a([100.0]))

    def test_strays_go_by_their_own_size(self):
        import numpy as np

        from console.eval_metrics import (SLICE_DIMS, _box_bucket_table, _bucket_of,
                                          _prediction_buckets, table_metrics)
        from training.services import tag_analytics as ta

        table = self._table()
        buckets = SLICE_DIMS["box_size"]["buckets"]
        fw, fh = ta.frame_pixels(table)
        w, h, valid, in_px = ta.box_pixels(table, fw, fh)
        self.assertTrue(in_px)
        gt_b = _bucket_of(np.sqrt(w * h), valid, buckets)
        self.assertEqual(gt_b.tolist(), [0, 2])  # < 16 px, 32-64 px
        ap_b, op_b = _prediction_buckets(table, gt_b, fw, fh, buckets)
        self.assertEqual(op_b.tolist(), [2, 0, 0])
        everything = np.ones(1, dtype=bool)
        small = table_metrics(_box_bucket_table(table, gt_b == 0, ap_b == 0, op_b == 0), everything, op_conf=0.5)
        self.assertEqual(small["targets"], 1)
        self.assertEqual(small["recall"], 1.0)
        self.assertEqual(small["precision"], 0.5)  # the stray counts here
        big = table_metrics(_box_bucket_table(table, gt_b == 2, ap_b == 2, op_b == 2), everything, op_conf=0.5)
        self.assertEqual(big["map50"], 1.0)
        self.assertEqual(big["precision"], 1.0)


class BucketImagesTests(SimpleTestCase):
    """A cut's images, grouped by the dataset each came from."""

    def _table(self):
        from pathlib import Path

        import numpy as np

        from training.services.tag_analytics import MatchTable

        a = np.array
        e = np.zeros(0)
        ei = np.zeros(0, dtype=np.int64)
        return MatchTable(
            path=Path("x"), version=4, iou_thresholds=[0.5], score_threshold=0.5, score_floor=0.01,
            backfilled=False, classes={0: "gun"}, images=["A__1.jpg", "B__2.jpg", "C__3.jpg"],
            gt_image=a([0, 2]), gt_class=a([0, 0]), gt_row=a([0, 0]),
            gt_w=a([0.1, 0.1]), gt_h=a([0.1, 0.1]),
            pred_image=ei, pred_class=ei, pred_score=e, pred_iou=e, pred_gt=ei,
            op_image=ei, op_class=ei, op_score=e, op_iou=e, op_gt=ei, operating_is_ap=True,
            op_geom_row=ei, op_geom_box=np.zeros((0, 4)),
            geom_cut=0.5, frame_w=a([1920.0, 640.0, 2000.0]), frame_h=a([1200.0, 480.0, 1300.0]))

    def _run(self, dim="", bucket=""):
        from pathlib import Path
        from types import SimpleNamespace
        from unittest import mock

        from console import eval_metrics as em

        obj = SimpleNamespace(pk=7, dataset_id=3, dataset=SimpleNamespace(name="TEST"), output_dir="/x")
        chains = {"A__1.jpg": ["A"], "B__2.jpg": ["B"], "C__3.jpg": ["C", "AC", "TEST"]}
        with mock.patch("training.services.tag_analytics.match_table_artifact", return_value=Path("/x/m.json")), \
             mock.patch("training.services.tag_analytics.load_table", return_value=self._table()), \
             mock.patch("fleet.services.image_sources.chain_by_image", return_value=chains), \
             mock.patch("fleet.services.measures.load", return_value=None), \
             mock.patch("fleet.services.measures.measures_path", return_value=Path("/nope/m")), \
             mock.patch("fleet.services.image_sources.path_for", return_value=Path("/nope/s")), \
             mock.patch.object(em, "cache") as cache:
            cache.get.return_value = None
            return em.bucket_images(obj, dim, bucket)

    def test_resolution_bucket_groups_by_source(self):
        out = self._run("image_res", "1080_1440")
        self.assertEqual(out["count"], 2)
        self.assertEqual(out["of"], 3)
        self.assertEqual(out["label"], "image resolution 1080–1439p")
        by = {s["dataset"]: s for s in out["sources"]}
        self.assertEqual(by["A"]["images"], ["A__1.jpg"])
        # Merged through AC: the step before the test set, with its origin under it.
        self.assertEqual(by["AC"]["origins"], [{"dataset": "C", "images": ["C__3.jpg"]}])
        self.assertNotIn("B", by)

    def test_crowding_and_whole_set(self):
        self.assertEqual(self._run("crowding", "0")["count"], 1)
        self.assertEqual(self._run()["count"], 3)
        self.assertIn("error", self._run("image_res", "nope"))


class FrameVerdictsTests(SimpleTestCase):
    """One image's found / missed boxes and right / false predictions."""

    def test_verdicts(self):
        from pathlib import Path
        from types import SimpleNamespace
        from unittest import mock

        from console import eval_metrics as em

        table = BoxBucketTests()._table()
        obj = SimpleNamespace(pk=1, output_dir="/x", model_label=lambda: "m1")
        with mock.patch("training.services.tag_analytics.match_table_artifact", return_value=Path("/x/m.json")), \
             mock.patch("training.services.tag_analytics.load_table", return_value=table):
            out = em.frame_verdicts(obj, "dir/a.jpg")
            missing = em.frame_verdicts(obj, "b.jpg")
        self.assertTrue(out["in_eval"])
        self.assertEqual(out["model"], "m1")
        # gt 1 (big) claimed by p0 at 0.9, gt 0 (small) by p1 at 0.8.
        self.assertEqual([g["claim"] for g in out["gt"]], [0.8, 0.9])
        self.assertEqual([p["correct"] for p in out["predictions"]], [True, True, False])
        self.assertEqual(out["predictions"][2]["score"], 0.7)
        self.assertFalse(missing["in_eval"])
