"""Two evals of one dataset, head to head: deltas, verdict, and paired boxes.

The paired numbers are worked out by hand from two four-image tables of the
same five labelled boxes (see ``_TABLE_A`` / ``_TABLE_B``).
"""

import json
import tempfile
from pathlib import Path

from django.test import SimpleTestCase

from training.services import eval_head_to_head as h2h
from training.services import tag_analytics

# Five boxes on four images. A finds gt0, gt1 and gt4; its 0.7 box on img1
# lands beside gt2 (IoU 0.1), a false positive.
_TABLE_A = {
    "version": 1, "iou_thresholds": [0.5], "score_threshold": 0.25, "score_floor": 0.001,
    "operating_nms_threshold": None, "classes": {"0": "person"},
    "images": ["img0.jpg", "img1.jpg", "img2.jpg", "img3.jpg"],
    "gt": {"image": [0, 0, 1, 2, 3], "class": [0, 0, 0, 0, 0], "row": [0, 1, 0, 0, 0]},
    "pred": {"image": [0, 0, 1, 3], "class": [0, 0, 0, 0],
             "score": [0.9, 0.8, 0.7, 0.3], "iou": [0.9, 0.8, 0.1, 0.6], "gt": [0, 1, 2, 4]},
    "pred_operating": None,
}
# B finds gt0, gt1 and gt2; its box on gt4 is below its confidence (0.2 < 0.25),
# and a 0.6 box on img2 overlaps nothing -- a false positive there.
_TABLE_B = {
    **_TABLE_A,
    "pred": {"image": [0, 0, 1, 2, 3], "class": [0, 0, 0, 0, 0],
             "score": [0.9, 0.8, 0.7, 0.6, 0.2], "iou": [0.9, 0.8, 0.7, 0.0, 0.6],
             "gt": [0, 1, 2, 3, 4]},
}


class PairedTests(SimpleTestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _load(self, name, table):
        path = self.root / f"{name}_matches.json"
        path.write_text(json.dumps(table), encoding="utf-8")
        return tag_analytics.load_table(path)

    def test_boxes_are_paired_by_image_and_row(self):
        out = h2h.paired(self._load("a", _TABLE_A), self._load("b", _TABLE_B))
        self.assertEqual(out["boxes"]["both"], 2)       # gt0, gt1
        self.assertEqual(out["boxes"]["only_b"], 1)     # gt2
        self.assertEqual(out["boxes"]["only_a"], 1)     # gt4
        self.assertEqual(out["boxes"]["neither"], 1)    # gt3
        self.assertEqual(out["boxes"]["total"], 5)
        self.assertEqual(out["false_positives"], {"a": 1, "b": 1})

    def test_images_are_ranked_by_who_made_fewer_mistakes(self):
        out = h2h.paired(self._load("a", _TABLE_A), self._load("b", _TABLE_B))
        # img1: A misses gt2 and fires beside it (2 mistakes), B gets it (0).
        self.assertEqual([r["image"] for r in out["b_better"]], ["img1.jpg"])
        self.assertEqual(out["b_better"][0]["gain"], 2)
        # img2: B adds a false positive; img3: B loses gt4.
        self.assertEqual([r["image"] for r in out["a_better"]], ["img2.jpg", "img3.jpg"])
        self.assertEqual(out["images"]["clean"], 1)
        self.assertEqual(out["images"]["shared"], 4)

    def test_an_image_only_one_eval_scored_is_left_out(self):
        smaller = {**_TABLE_B, "images": ["img0.jpg", "img1.jpg", "img2.jpg", "other.jpg"]}
        out = h2h.paired(self._load("a", _TABLE_A), self._load("b", smaller))
        self.assertEqual(out["images"]["only_in_a"], 1)
        self.assertEqual(out["images"]["only_in_b"], 1)
        self.assertEqual(out["boxes"]["total"], 4)

    def test_the_lists_are_capped(self):
        out = h2h.paired(self._load("a", _TABLE_A), self._load("b", _TABLE_B), limit=1)
        self.assertEqual(len(out["a_better"]), 1)
        self.assertEqual(out["images"]["a_better"], 2)


class SignTestTests(SimpleTestCase):
    def test_an_even_split_is_not_significant(self):
        self.assertEqual(h2h.sign_test(5, 5), 1.0)

    def test_a_lopsided_split_is(self):
        # 0 of 10 by chance: 2 * 0.5**10.
        self.assertAlmostEqual(h2h.sign_test(0, 10), 2 / 1024)

    def test_no_discordant_pairs_has_no_p_value(self):
        self.assertIsNone(h2h.sign_test(0, 0))

    def test_large_counts_do_not_overflow(self):
        self.assertLess(h2h.sign_test(4000, 5000), 1e-6)


class OverviewTests(SimpleTestCase):
    def _col(self, **metrics):
        return {"metrics": metrics}

    def test_deltas_are_b_minus_a_and_marked_by_direction(self):
        out = h2h.overview(self._col(map50=0.60, precision=0.80, eval_seconds=10.0, num_images=100),
                           self._col(map50=0.65, precision=0.78, eval_seconds=8.0, num_images=100))
        rows = {r["key"]: r for r in out["rows"]}
        self.assertEqual(rows["map50"]["delta_text"], "+5.0 pp")
        self.assertEqual(rows["map50"]["better"], "b")
        self.assertEqual(rows["precision"]["better"], "a")
        self.assertEqual(rows["eval_seconds"]["better"], "b")       # lower is better
        self.assertIsNone(rows["num_images"]["better"])              # context only
        self.assertIn("ahead on mAP@50 +5.0", out["verdict"])
        self.assertIn("behind on Precision -2.0", out["verdict"])

    def test_tiny_moves_are_no_difference(self):
        out = h2h.overview(self._col(map50=0.600, f1=0.7), self._col(map50=0.602, f1=0.701))
        self.assertTrue(out["verdict"].startswith("No meaningful difference"))

    def test_class_deltas_join_by_name_biggest_move_first(self):
        a = self._col(per_class={"0": {"class_name": "helmet", "ap50": 0.5},
                                 "1": {"class_name": "vest", "ap50": 0.7}})
        b = self._col(per_class={"3": {"class_name": "vest", "ap50": 0.5},
                                 "4": {"class_name": "helmet", "ap50": 0.55}})
        rows = h2h.class_deltas(a, b)
        self.assertEqual([r["class_name"] for r in rows], ["vest", "helmet"])
        self.assertEqual(rows[0]["ap50"]["better"], "a")
