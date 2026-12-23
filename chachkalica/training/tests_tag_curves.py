"""Tag analytics as curves: over confidence, and along a measure's raw value.

Built on the hand-computed four-image tables in ``tests_tag_analytics``, so a
failure here names the step that drifted. Wherever a curve point and a slice
from :mod:`tag_analytics` describe the same population at the same confidence,
the test checks they agree exactly: the curves are a faster path to numbers
that module already proves against the trainer, not a second definition.
"""

import json
from unittest import mock

import numpy as np
from django.core.serializers.json import DjangoJSONEncoder
from django.test import SimpleTestCase

from training.services import tag_analytics as ta
from training.services import tag_curves as tc
from training.services import tag_images
from training.tests_tag_analytics import (
    TagAnalyticsSetup, _person_measures, _person_table, _table, _table_v2, _tags,
)


class WilsonTests(SimpleTestCase):
    def test_an_empty_population_has_no_interval(self):
        self.assertEqual(tc.wilson(0, 0), (None, None))

    def test_a_perfect_score_over_few_examples_still_has_a_wide_band(self):
        # The normal approximation would give [1, 1] here -- the one place a
        # reader most needs to be told the number is a guess.
        low, high = tc.wilson(5, 5)

        self.assertEqual(high, 1.0)
        self.assertLess(low, 0.6)

    def test_the_band_narrows_as_the_population_grows(self):
        small = tc.wilson(5, 10)
        large = tc.wilson(500, 1000)

        self.assertLess(large[1] - large[0], small[1] - small[0])
        self.assertTrue(small[0] < 0.5 < small[1])


class BinTests(SimpleTestCase):
    def test_a_measure_with_few_distinct_values_gets_a_point_per_value(self):
        values = np.array([0, 1, 1, 2, 2, 2, 5], dtype=float)

        mode, groups = tc._bins(values, np.ones(values.size, dtype=bool))

        self.assertEqual(mode, "discrete")
        self.assertEqual([group[0] for group in groups], [0.0, 1.0, 2.0, 5.0])
        self.assertEqual([group[3].size for group in groups], [1, 2, 3, 1])

    def test_a_continuous_measure_is_cut_into_separate_equal_bins(self):
        values = np.random.default_rng(0).normal(size=1000)

        mode, groups = tc._bins(values, np.ones(values.size, dtype=bool))

        self.assertEqual(mode, "bins")
        self.assertEqual(len(groups), tc.CURVE_POINTS)
        sizes = {group[3].size for group in groups}
        self.assertLessEqual(max(sizes) - min(sizes), 1)
        # Separate: every entry lands in exactly one bin.
        members = np.concatenate([group[3] for group in groups])
        self.assertEqual(sorted(members.tolist()), list(range(1000)))
        centres = [group[0] for group in groups]
        self.assertEqual(centres, sorted(centres))
        for centre, low, high, _members in groups:
            self.assertTrue(low <= centre <= high)

    def test_a_small_population_gets_fewer_wider_bins_spanning_all_of_it(self):
        # The case that used to collapse: 43 entries, where a sliding window
        # of 40 put every point at nearly the same median.
        values = np.arange(43, dtype=float)

        _mode, groups = tc._bins(values, np.ones(values.size, dtype=bool))

        self.assertEqual(len(groups), 43 // tc.MIN_BIN)
        self.assertTrue(all(group[3].size >= tc.MIN_BIN for group in groups))
        self.assertEqual(groups[0][1], 0.0)
        self.assertEqual(groups[-1][2], 42.0)

    def test_too_few_for_two_bins_is_one_point(self):
        values = np.arange(15, dtype=float)

        _mode, groups = tc._bins(values, np.ones(values.size, dtype=bool))

        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0][3].size, 15)

    def test_unmeasured_entries_never_land_in_a_bin(self):
        values = np.arange(100, dtype=float)
        valid = values % 2 == 0

        _mode, groups = tc._bins(values, valid)

        for _x, _lo, _hi, members in groups:
            self.assertTrue(np.all(valid[members]))


class ConfidenceCurveTests(TagAnalyticsSetup):
    def test_the_sweep_reproduces_the_slice_numbers_at_every_threshold(self):
        table, _index = self.load()

        curves = tc.confidence_curves(table)

        everything = np.ones(table.num_images, dtype=bool)
        for position in range(0, len(curves["thresholds"]), 7):
            cut = curves["thresholds"][position]
            expected = ta.image_slice_metrics(table, everything, cut)
            if expected["predictions"]:
                self.assertAlmostEqual(curves["overall"]["precision"][position],
                                       expected["precision"], places=4)
            self.assertAlmostEqual(curves["overall"]["recall"][position],
                                   expected["recall"], places=4)

    def test_hand_computed_points(self):
        table, _index = self.load()
        grid = np.array([0.25, 0.5, 0.75])

        swept = tc._sweep(table.op_score, tc._op_verdicts(table), table.num_gt, grid)

        # >= .25: all four, three right. >= .5: .9 .8 .7, two right.
        # >= .75: .9 .8, both right.
        np.testing.assert_allclose(swept["precision"], [0.75, 2 / 3, 1.0])
        np.testing.assert_allclose(swept["recall"], [0.6, 0.4, 0.4])

    def test_per_class_ap_matches_the_slice_ap(self):
        table, _index = self.load()

        curves = tc.confidence_curves(table)

        whole = ta.image_slice_metrics(table, np.ones(table.num_images, dtype=bool))
        self.assertAlmostEqual(curves["per_class"][0]["ap50"], whole["per_class"][0]["ap50"],
                               places=5)

    def test_the_pr_curve_runs_through_every_recall_step_and_the_tail(self):
        table, _index = self.load()

        pr = tc.confidence_curves(table)["per_class"][0]["pr"]

        # Rows .9 .8 .7 .3: hits at .9, .8 and .3, the miss at .7 skipped. The
        # .3 hit is also the last row, so the tail adds no extra vertex.
        np.testing.assert_allclose(pr["recall"], [0.2, 0.4, 0.6])
        np.testing.assert_allclose(pr["precision"], [1.0, 1.0, 0.75])

    def test_the_operating_point_lies_on_its_own_curve(self):
        table, _index = self.load()

        entry = tc.confidence_curves(table)["per_class"][0]

        self.assertAlmostEqual(entry["operating"]["recall"], 0.6)
        self.assertAlmostEqual(entry["operating"]["precision"], 0.75)

    def test_the_best_f1_is_the_peak_of_the_swept_curve(self):
        table, _index = self.load()

        curves = tc.confidence_curves(table)

        f1 = [value for value in curves["overall"]["f1"] if value is not None]
        self.assertAlmostEqual(curves["best"]["f1"], max(f1), places=5)

    def test_the_histograms_account_for_every_prediction(self):
        table, _index = self.load()

        curves = tc.confidence_curves(table)

        hist = curves["score_hist"]
        self.assertEqual(sum(hist["true"]), 3)
        self.assertEqual(sum(hist["false"]), 1)
        self.assertEqual(sum(curves["iou_hist"]["counts"]), 3)

    def test_the_payload_is_plain_json(self):
        table, _index = self.load()

        json.dumps(tc.confidence_curves(table), cls=DjangoJSONEncoder)


class MeasureCurveTests(TagAnalyticsSetup):
    def test_box_size_is_drawn_one_point_per_box_here(self):
        table, index = self.load(table=_table_v2())

        curve = tc.measure_curve(table, index, ta.BOX_SIZE_TAG)

        # Five distinct sizes, so five points; gt0, gt1 and gt4 are found.
        self.assertEqual(curve["mode"], "discrete")
        self.assertEqual(curve["scale"], "log")
        np.testing.assert_allclose([p["x"] for p in curve["points"]], [0.1, 0.2, 0.3, 0.4, 0.5])
        self.assertEqual([p["recall"]["value"] for p in curve["points"]], [1, 1, 0, 0, 1])
        self.assertAlmostEqual(curve["points"][0]["mean_iou"]["value"], 0.9)
        self.assertAlmostEqual(curve["overall"]["recall"]["value"], 0.6)

    def test_a_frame_measure_point_scores_like_the_slice_of_the_same_frames(self):
        table, index = self.load()

        curve = tc.measure_curve(table, index, ta.CROWDING_TAG)

        # img0 holds two boxes, the other three one each.
        by_x = {point["x"]: point for point in curve["points"]}
        self.assertEqual(sorted(by_x), [1.0, 2.0])
        mask = np.array([False, True, True, True])
        expected = ta.image_slice_metrics(table, mask)
        self.assertAlmostEqual(by_x[1.0]["map50"]["value"], expected["map50"], places=5)
        self.assertAlmostEqual(by_x[1.0]["precision"]["value"], expected["precision"], places=4)
        self.assertAlmostEqual(by_x[1.0]["recall"]["value"], expected["recall"], places=4)
        # And by hand: .7 misses, .3 hits, three boxes -> AP = 1/3 * 1/2.
        self.assertAlmostEqual(by_x[1.0]["map50"]["value"], 1 / 6, places=4)
        self.assertEqual(by_x[2.0]["map50"]["value"], 1.0)

    def test_proportions_carry_an_interval_and_ap_does_not(self):
        table, index = self.load()

        point = tc.measure_curve(table, index, ta.CROWDING_TAG)["points"][0]

        self.assertIsNotNone(point["recall"]["low"])
        self.assertIsNone(point["map50"]["low"])

    def test_the_distribution_counts_every_measured_entry(self):
        table, index = self.load(table=_table_v2())

        curve = tc.measure_curve(table, index, ta.BOX_SIZE_TAG)

        self.assertEqual(sum(curve["distribution"]["counts"]), 5)

    def test_a_tag_with_no_raw_measure_is_refused(self):
        table, index = self.load()

        with self.assertRaises(tc.UnknownCurve):
            tc.measure_curve(table, index, "weather")

    def test_only_measured_numeric_tags_are_offered_as_curves(self):
        table, index = self.load(table=_table_v2())

        names = [entry["name"] for entry in tc.curve_tags(index)]

        self.assertIn(ta.CROWDING_TAG, names)
        self.assertIn(ta.BOX_SIZE_TAG, names)
        self.assertNotIn("weather", names)

    def test_box_size_carries_precision_by_predicted_size_only_with_prediction_boxes(self):
        table, index = self.load(table=_table_v2())

        companion = tc.measure_curve(table, index, ta.BOX_SIZE_TAG)["companion"]

        self.assertFalse(companion["available"])
        self.assertIn("version 3", companion["detail"])

    def test_a_box_size_point_says_what_its_boxes_typically_look_like(self):
        table, index = self.load(table=_table_v2(
            frames={"w": [1000, 1000, 200, 100], "h": [500, 500, 200, 100]}))

        curve = tc.measure_curve(table, index, ta.BOX_SIZE_TAG)

        for point in curve["points"]:
            self.assertIn("w", point)
            self.assertIn("h", point)
        # The 212 px box is 300 wide and 150 tall.
        biggest = max(curve["points"], key=lambda p: p["x"])
        self.assertEqual((biggest["w"], biggest["h"]), (300.0, 150.0))

    def test_the_shape_scatter_puts_every_box_at_its_width_and_height(self):
        table, index = self.load(table=_table_v2(
            frames={"w": [1000, 1000, 200, 100], "h": [500, 500, 200, 100]}))

        shape = tc.box_shape(table, index)

        self.assertEqual(shape["x_format"], "px")
        self.assertEqual([(b["w"], b["h"]) for b in shape["boxes"]],
                         [(100.0, 50.0), (200.0, 100.0), (300.0, 150.0), (80.0, 80.0), (50.0, 50.0)])
        # gt0, gt1 and gt4 are found at the eval's own cut; gt2 is missed and
        # gt3 never predicted -- the same three the recall tests count.
        self.assertEqual([b["found"] for b in shape["boxes"]], [True, True, False, False, True])
        self.assertEqual(shape["found"], 3)

    def test_the_shape_scatter_draws_a_fixed_sample_of_a_large_eval(self):
        table, index = self.load(table=_table_v2(
            frames={"w": [1000, 1000, 200, 100], "h": [500, 500, 200, 100]}))
        with mock.patch.object(tc, "SHAPE_POINTS", 2):
            first = tc.box_shape(table, index)
            second = tc.box_shape(table, index)

        self.assertEqual((first["shown"], first["total"]), (2, 5))
        self.assertEqual(first["boxes"], second["boxes"])

    def test_predicted_box_size_shares_the_pixel_axis_of_the_labelled_one(self):
        table, index = self.load(table=_person_table(
            frames={"w": [200, 400, 400, 400], "h": [200, 400, 400, 400]}))

        curve = tc.measure_curve(table, index, ta.BOX_SIZE_TAG)

        self.assertEqual(curve["x_format"], "px")
        # Labelled boxes are 0.1 of the frame: 20 px on img0, 40 px on img1/img2.
        self.assertEqual(sorted({p["lo"] for p in curve["points"]} | {p["hi"] for p in curve["points"]}),
                         [20.0, 40.0])
        companion = curve["companion"]
        self.assertTrue(companion["available"])
        # Predicted boxes are 0.1 of the frame too: 20 and 20 px on img0, 40 on
        # img1 -- two distinct sizes, so one point each.
        self.assertEqual([(p["x"], p["n"]) for p in companion["points"]], [(20.0, 2), (40.0, 1)])


class TagValueCurveTests(TagAnalyticsSetup):
    def test_each_frame_value_matches_its_slice_at_every_threshold(self):
        table, index = self.load()

        curves = tc.tag_value_curves(table, index, "weather")

        for series in curves["series"]:
            for position in range(0, len(curves["thresholds"]), 9):
                cut = curves["thresholds"][position]
                expected = ta.slice_metrics(table, index, [("weather", series["value"])], cut)
                self.assertAlmostEqual(series["lines"]["recall"][position], expected["recall"],
                                       places=4)

    def test_each_box_value_matches_its_slice_at_every_threshold(self):
        table, index = self.load()

        curves = tc.tag_value_curves(table, index, "occluded")

        self.assertEqual([metric for metric, _label in curves["metrics"]], ["recall"])
        for series in curves["series"]:
            for position in range(0, len(curves["thresholds"]), 9):
                cut = curves["thresholds"][position]
                expected = ta.slice_metrics(table, index, [("occluded", series["value"])], cut)
                self.assertAlmostEqual(series["lines"]["recall"][position], expected["recall"],
                                       places=4)

    def test_a_person_sweep_starts_where_prediction_boxes_were_stored(self):
        # Below the geometry cut no prediction can be placed on anyone, so
        # every person would read "model said nothing" -- a flat line that
        # looks like a finding.
        path = self.root / "eval_matches.json"
        path.write_text(json.dumps(_person_table()), encoding="utf-8")
        table = ta.load_table(path)
        measures = _person_measures()
        persons = ta.build_persons(table, measures)
        index = ta.build_tag_index(table, _tags(), box_measures=measures, persons=persons)

        curves = tc.tag_value_curves(table, index, ta.POSE_TAG)

        self.assertEqual(curves["kind"], "person")
        self.assertAlmostEqual(curves["thresholds"][0], table.geom_cut)


class BarTests(TagAnalyticsSetup):
    def test_a_bucket_with_no_ground_truth_keeps_only_its_precision(self):
        table, index = self.load(table=_table(
            images=["img0.jpg", "img1.jpg", "img2.jpg", "img3.jpg", "img4.jpg"],
            pred={"image": [0, 0, 1, 3, 4], "class": [0, 0, 0, 0, 0],
                  "score": [0.9, 0.8, 0.7, 0.3, 0.6], "iou": [0.9, 0.8, 0.1, 0.6, 0.0],
                  "gt": [0, 1, 2, 4, -1]}))
        report = ta.report(table, index)

        bars = {bar["name"]: bar for bar in tc.breakdown_bars(report["breakdowns"])}

        crowding = {row["value"]: row for row in bars[ta.CROWDING_TAG]["rows"]}
        empty = next(row for row in crowding.values() if row["no_gt"])
        self.assertIsNone(empty["metrics"]["map50"])
        self.assertIsNone(empty["metrics"]["recall"])
        self.assertIsNotNone(empty["metrics"]["precision"])

    def test_bars_carry_the_counts_an_interval_needs(self):
        table, index = self.load()
        report = ta.report(table, index)

        bars = {bar["name"]: bar for bar in tc.breakdown_bars(report["breakdowns"])}

        occluded = {row["value"]: row for row in bars["occluded"]["rows"]}
        self.assertEqual((occluded["no"]["found"], occluded["no"]["gt"]), (1, 2))
        json.dumps(bars, cls=DjangoJSONEncoder)


class CompareTests(TagAnalyticsSetup):
    def _columns(self):
        table, index = self.load(table=_table_v2())
        return [{"label": "a", "dataset": "ds", "table": table, "index": index},
                {"label": "b", "dataset": "ds", "table": table, "index": index}]

    def test_each_eval_gets_its_own_sweep_and_operating_point(self):
        series = tc.compare_confidence(self._columns())["series"]

        self.assertEqual([entry["label"] for entry in series], ["a", "b"])
        self.assertAlmostEqual(series[0]["operating"]["precision"], 0.75)
        self.assertAlmostEqual(series[0]["operating"]["recall"], 0.6)

    def test_a_measure_compares_on_its_raw_axis(self):
        payload = tc.compare_measure(self._columns(), ta.BOX_SIZE_TAG, "recall")

        self.assertEqual(payload["kind"], "box")
        self.assertEqual([p["value"] for p in payload["series"][0]["points"]], [1, 1, 0, 0, 1])

    def test_a_metric_the_population_lacks_falls_back_to_its_first(self):
        payload = tc.compare_measure(self._columns(), ta.BOX_SIZE_TAG, "map50")

        self.assertEqual(payload["metric"], "recall")

    def test_a_tag_no_column_measures_is_refused(self):
        with self.assertRaises(tc.UnknownCurve):
            tc.compare_measure(self._columns(), "weather", "recall")


class MemberTests(TagAnalyticsSetup):
    """What sits behind a point, a bar or a table cell -- worst first.

    At the eval's own cut on the shared table: img0's two boxes are found;
    img1's box is missed and its one prediction a false positive; img2's box is
    missed; img3's box is found.
    """

    def test_each_point_lists_exactly_the_entries_it_was_scored_over(self):
        table, index = self.load(table=_table_v2())
        curve = tc.measure_curve(table, index, ta.BOX_SIZE_TAG)

        for position, point in enumerate(curve["points"]):
            members = tc.measure_members(table, index, ta.BOX_SIZE_TAG, point=position)
            self.assertEqual(members["total"], point["n"])
            found = sum(item["found"] for item in members["items"])
            self.assertEqual(found / point["n"], point["recall"]["value"])

    def test_the_bars_account_for_every_measured_entry_once(self):
        table, index = self.load(table=_table_v2())
        curve = tc.measure_curve(table, index, ta.BOX_SIZE_TAG)

        totals = [tc.measure_members(table, index, ta.BOX_SIZE_TAG, bar=bar)["total"]
                  for bar in range(len(curve["distribution"]["counts"]))]

        self.assertEqual(totals, curve["distribution"]["counts"])
        third = tc.measure_members(table, index, ta.BOX_SIZE_TAG, bar=2)["items"][0]
        self.assertEqual((third["image"], third["gt_row"], third["found"]), ("img1.jpg", 0, False))

    def test_a_continuous_bar_holds_its_edges_once(self):
        values = np.concatenate([np.linspace(1, 10, 100), [1.0, 10.0, 5.5]])
        valid = np.ones(values.size, dtype=bool)
        counts = tc._histogram(values, False, False)["counts"]

        held = [tc._hist_members(values, valid, False, False, bar)[0] for bar in range(len(counts))]

        self.assertEqual([members.size for members in held], counts)
        self.assertEqual(sorted(np.concatenate(held).tolist()), list(range(values.size)))

    def test_frames_come_worst_first_and_can_be_narrowed_to_errors(self):
        table, index = self.load()
        curve = tc.measure_curve(table, index, ta.CROWDING_TAG)
        single = next(i for i, p in enumerate(curve["points"]) if p["x"] == 1.0)

        members = tc.measure_members(table, index, ta.CROWDING_TAG, point=single)
        errors = tc.measure_members(table, index, ta.CROWDING_TAG, point=single, errors_only=True)

        self.assertEqual([item["image"] for item in members["items"]],
                         ["img1.jpg", "img2.jpg", "img3.jpg"])
        self.assertEqual((members["items"][0]["missed"], members["items"][0]["false_positives"]), (1, 1))
        self.assertEqual((members["errors"], errors["matching"]), (2, 2))
        self.assertEqual([item["image"] for item in errors["items"]], ["img1.jpg", "img2.jpg"])

    def test_a_table_row_lists_the_population_it_was_scored_on(self):
        table, index = self.load()

        frames = tc.slice_members(table, index, [("weather", "rain")])
        boxes = tc.slice_members(table, index, [("occluded", "yes")])

        self.assertEqual(frames["kind"], "frame")
        self.assertEqual([item["image"] for item in frames["items"]], ["img1.jpg", "img0.jpg"])
        self.assertEqual(frames["total"], ta.slice_metrics(table, index, [("weather", "rain")])["images"])
        self.assertEqual(boxes["kind"], "box")
        self.assertEqual([(item["image"], item["found"]) for item in boxes["items"]],
                         [("img2.jpg", False), ("img0.jpg", True)])

    def test_a_cross_tab_cell_intersects_its_two_clauses(self):
        table, index = self.load()

        cell = tc.slice_members(table, index, [("weather", "rain"), ("occluded", "no")])

        self.assertEqual(sorted((item["image"], item["gt_row"]) for item in cell["items"]),
                         [("img0.jpg", 0), ("img1.jpg", 0)])

    def test_pages_walk_the_same_order(self):
        table, index = self.load()

        whole = tc.slice_members(table, index, [("weather", "sun")])["items"]
        second = tc.slice_members(table, index, [("weather", "sun")], offset=1, limit=1)

        self.assertEqual(second["items"], whole[1:2])
        self.assertEqual(second["matching"], 2)

    def test_an_entry_says_every_tag_it_carries(self):
        table, index = self.load()

        frame = tc.member_tags(table, index, "frame", 0)
        box = tc.member_tags(table, index, "box", 1)

        self.assertIn({"tag": "weather", "value": "rain", "scope": "frame", "name": "weather",
                       "source": "annotator", "widget": "radio"}, frame)
        self.assertEqual([(t["tag"], t["value"]) for t in box if t["tag"] in ("occluded", "weather")],
                         [("occluded", "yes"), ("weather", "rain")])

    def test_a_frame_lists_its_boxes_tags_by_row(self):
        table, index = self.load()

        frame = tc.member_tags(table, index, "frame", int(table.gt_image[1]))
        box = tc.member_tags(table, index, "box", 1)

        own = [t for t in box if t["scope"] == "box"]
        self.assertTrue(own)
        self.assertTrue(all(t["row"] == int(table.gt_row[1]) for t in own))
        for entry in own:
            self.assertIn(entry, frame)

    def test_a_point_or_entry_that_does_not_exist_is_refused(self):
        table, index = self.load(table=_table_v2())

        with self.assertRaises(tc.UnknownCurve):
            tc.measure_members(table, index, ta.BOX_SIZE_TAG, point=99)
        with self.assertRaises(tc.UnknownCurve):
            tc.measure_members(table, index, ta.BOX_SIZE_TAG)
        with self.assertRaises(tc.UnknownCurve):
            tc.member_tags(table, index, "box", 99)

    def test_the_payload_is_plain_json(self):
        table, index = self.load(table=_table_v2())

        json.dumps(tc.measure_members(table, index, ta.BOX_SIZE_TAG, bar=0), cls=DjangoJSONEncoder)
        json.dumps(tc.slice_members(table, index, [("weather", "rain")]), cls=DjangoJSONEncoder)


class TagImageTests(SimpleTestCase):
    """Finding a match-table frame again, and drawing what is in it."""

    def setUp(self):
        import tempfile
        from pathlib import Path

        import cv2

        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        self.images = root / "images"
        self.labels = root / "labels"
        (self.images / "cam1").mkdir(parents=True)
        (self.images / "cam2").mkdir(parents=True)
        (self.labels / "cam1").mkdir(parents=True)
        frame = np.zeros((200, 400, 3), dtype=np.uint8)
        for path in (self.images / "cam1" / "a.jpg", self.images / "cam1" / "dup.jpg",
                     self.images / "cam2" / "dup.jpg"):
            cv2.imwrite(str(path), frame)
        # Row 0 a centred box, row 1 a small one top-left.
        (self.labels / "cam1" / "a.txt").write_text("0 0.5 0.5 0.2 0.4\n1 0.1 0.1 0.05 0.1\n")
        listing = sorted(self.images.rglob("*.jpg"))
        patcher = mock.patch.object(tag_images.measures_svc, "dataset_images",
                                    return_value=(self.images, listing))
        self.listing = patcher.start()
        self.addCleanup(patcher.stop)
        tag_images._lookups.clear()

    def tearDown(self):
        self._tmp.cleanup()

    def test_a_basename_finds_its_frame_in_a_nested_tree(self):
        path, images_dir = tag_images.image_path("ds", "a.jpg")

        self.assertEqual(path, self.images / "cam1" / "a.jpg")
        self.assertEqual(images_dir, self.images)

    def test_an_ambiguous_or_unknown_name_is_refused(self):
        with self.assertRaises(FileNotFoundError):
            tag_images.image_path("ds", "dup.jpg")
        with self.assertRaises(FileNotFoundError):
            tag_images.image_path("ds", "nope.jpg")

    def test_the_tree_is_walked_once_for_names_it_knows(self):
        tag_images.image_path("ds", "a.jpg")
        tag_images.image_path("ds", "a.jpg")

        self.assertEqual(self.listing.call_count, 1)

    def test_label_rows_come_back_as_xyxy_in_file_order(self):
        path, images_dir = tag_images.image_path("ds", "a.jpg")

        boxes = tag_images.label_boxes(self.labels, path, images_dir)

        np.testing.assert_allclose(boxes, [[0.4, 0.3, 0.6, 0.7], [0.075, 0.05, 0.125, 0.15]])
        self.assertEqual(tag_images.label_boxes(None, path, images_dir), [])

    def test_a_crop_is_a_tile_wide_jpeg_and_a_full_frame_keeps_its_shape(self):
        import cv2

        path, _ = tag_images.image_path("ds", "a.jpg")

        tile = cv2.imdecode(np.frombuffer(tag_images.crop(path, [0.075, 0.05, 0.125, 0.15],
                                                          tag_images.MISSED), np.uint8), 1)
        full = cv2.imdecode(np.frombuffer(tag_images.annotated(
            path, [([0.4, 0.3, 0.6, 0.7], tag_images.FOUND, False)], focus=[0.4, 0.3, 0.6, 0.7]),
            np.uint8), 1)

        self.assertEqual(tile.shape[1], tag_images.CROP_WIDTH)
        self.assertEqual(full.shape[:2], (200, 400))


class PeopleMemberTests(TagAnalyticsSetup):
    """The People tables' cells list the people (and boxes) they counted."""

    def load_people(self):
        path = self.root / "eval_matches.json"
        path.write_text(json.dumps(_person_table()), encoding="utf-8")
        table = ta.load_table(path)
        measures = _person_measures()
        persons = ta.build_persons(table, measures)
        return table, persons, ta.build_tag_index(table, _tags(), box_measures=measures,
                                                  persons=persons)

    def test_each_class_cell_lists_exactly_the_people_it_counted(self):
        table, persons, index = self.load_people()
        overall = ta.person_slice_metrics(table, persons, np.ones(persons.count, dtype=bool))

        for row in overall["per_class"]:
            for outcome in ("hit", "miss", "false_alarm", "correct_reject"):
                members = tc.person_outcome_members(table, index, outcome, row["class_id"])
                self.assertEqual(members["total"], row[outcome], (row["class_id"], outcome))
                self.assertEqual(members["kind"], "person")
            labelled = tc.person_outcome_members(table, index, "labelled", row["class_id"])
            self.assertEqual(labelled["total"], row["gt_yes"])

    def test_the_overall_cell_lists_each_person_once(self):
        table, persons, index = self.load_people()

        members = tc.person_outcome_members(table, index, "correct_reject")

        refs = [item["ref"] for item in members["items"]]
        self.assertEqual(len(refs), len(set(refs)))
        self.assertLessEqual(members["total"], persons.count)

    def test_each_orphan_cell_lists_exactly_the_boxes_it_counted(self):
        table, persons, index = self.load_people()
        orphans = ta.person_orphans(table, persons)

        for row in orphans["per_class"]:
            for group, key in (("gt", "gt"), ("on_nobody", "on_nobody"), ("found", "found"),
                               ("missed", "missed"), ("unmeasured", "unmeasured")):
                members = tc.orphan_members(table, index, group, row["class_id"])
                self.assertEqual(members["total"], row[key], (row["class_id"], group))
        whole = tc.orphan_members(table, index, "on_nobody")
        self.assertEqual(whole["total"], orphans["gt_on_nobody"])

    def test_an_unknown_outcome_or_class_is_refused(self):
        table, _persons, index = self.load_people()

        with self.assertRaises(tc.UnknownCurve):
            tc.person_outcome_members(table, index, "maybe")
        with self.assertRaises(tc.UnknownCurve):
            tc.orphan_members(table, index, "on_nobody", 999)


def _partial_table(**overrides) -> dict:
    """Three guns: one found, one with only a piece predicted, one boxed too large.

    Every IoU below is the exact one for the boxes given, so the intersections
    :func:`tc._overlaps` solves for are the real ones.
    """
    table = {
        "version": 3,
        "iou_thresholds": [0.5],
        "score_threshold": 0.25,
        "score_floor": 0.001,
        "operating_nms_threshold": None,
        "classes": {"0": "gun"},
        "images": ["img0.jpg", "img1.jpg", "img2.jpg"],
        "gt": {"image": [0, 1, 2], "class": [0, 0, 0], "row": [0, 0, 0],
               "w": [0.4, 0.4, 0.2], "h": [0.4, 0.4, 0.2]},
        "pred": {
            "image": [0, 0, 1, 2, 2, 0, 1],
            "class": [0, 0, 0, 0, 0, 0, 0],
            "score": [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.1],
            # exact; a corner piece of the found gun; a quarter-area piece of the
            # missed one; four times the third; nowhere near it; a near copy of
            # the found gun; and a piece below the confidence cut.
            "iou": [1.0, 0.0625, 0.25, 0.25, 0.0, 0.9, 0.0625],
            "gt": [0, 0, 1, 2, 2, 0, 1],
            "geom": {
                "cut": 0.001,
                "index": [0, 1, 2, 3, 4, 5, 6],
                "x0": [0.1, 0.1, 0.1, 0.0, 0.7, 0.1, 0.1],
                "y0": [0.1, 0.1, 0.1, 0.0, 0.7, 0.1, 0.1],
                "x1": [0.5, 0.2, 0.3, 0.4, 0.9, 0.48, 0.2],
                "y1": [0.5, 0.2, 0.3, 0.4, 0.9, 0.48, 0.2],
            },
        },
        "pred_operating": None,
    }
    table.update(overrides)
    return table


class PartialDetectionTests(TagAnalyticsSetup):
    def load_partials(self, table=None):
        path = self.root / "eval_matches.json"
        path.write_text(json.dumps(table or _partial_table()), encoding="utf-8")
        loaded = ta.load_table(path)
        return loaded, ta.build_tag_index(loaded, _tags(images={}))

    def test_each_miss_is_given_the_cause_its_predictions_show(self):
        table, index = self.load_partials()

        result = tc.partial_detections(table, index)

        overall = result["overall"]
        self.assertTrue(result["available"])
        self.assertEqual(overall["gt"], 3)
        self.assertEqual(overall["found"], 1)
        self.assertEqual(overall["missed"],
                         {"partial": 1, "oversized": 1, "shifted": 0, "unseen": 0})
        self.assertAlmostEqual(overall["recall"]["value"], 1 / 3, places=4)
        self.assertAlmostEqual(overall["recall_with_partial"]["value"], 2 / 3, places=4)

    def test_each_false_positive_is_sorted_against_its_best_box(self):
        table, index = self.load_partials()

        fps = tc.partial_detections(table, index)["overall"]["false_positives"]

        # The piece at 0.1 is below the eval's 0.25 and is not counted at all.
        self.assertEqual(fps, {"part_of_missed": 1, "part_of_found": 1, "duplicate": 1,
                               "oversized": 1, "shifted": 0, "background": 1})

    def test_area_ratios_are_solved_from_the_iou(self):
        table, index = self.load_partials()

        ratio = tc.partial_detections(table, index)["overall"]["ratio"]

        self.assertAlmostEqual(ratio["found"]["median"], 1.0, places=4)
        self.assertEqual(ratio["pieces"]["n"], 2)
        # 0.01 / 0.16 and 0.04 / 0.16.
        self.assertAlmostEqual(ratio["pieces"]["median"], (0.0625 + 0.25) / 2, places=4)

    def test_a_lower_cut_finds_the_piece_it_was_hiding(self):
        table, index = self.load_partials()

        fps = tc.partial_detections(table, index, 0.05)["overall"]["false_positives"]

        self.assertEqual(fps["part_of_missed"], 2)

    def test_segments_list_exactly_what_they_counted(self):
        table, index = self.load_partials()

        partial = tc.partial_members(table, index, "miss:partial", 0)
        frames = tc.partial_members(table, index, "fp:part_of_found")

        self.assertEqual(partial["kind"], "box")
        self.assertEqual([item["image"] for item in partial["items"]], ["img1.jpg"])
        self.assertEqual(frames["kind"], "frame")
        self.assertEqual([item["image"] for item in frames["items"]], ["img0.jpg"])
        with self.assertRaises(tc.UnknownCurve):
            tc.partial_members(table, index, "miss:maybe")

    def test_a_table_without_prediction_boxes_says_so(self):
        table, index = self.load_partials(_table_v2())

        result = tc.partial_detections(table, index)

        self.assertFalse(result["available"])
        self.assertIn("version 3", result["detail"])

    def test_the_payload_is_json_safe(self):
        table, index = self.load_partials()

        json.dumps(tc.partial_detections(table, index), cls=DjangoJSONEncoder, allow_nan=False)

    def test_a_looser_match_iou_turns_pieces_into_matches(self):
        table, index = self.load_partials()

        by_iou = tc.partial_detections(table, index)["by_iou"]

        gun = by_iou["per_class"][0]
        here = by_iou["cuts"].index(by_iou["cut"])
        at = {threshold: position for position, threshold in enumerate(by_iou["thresholds"])}
        counts = {cause: values[here][at[0.5]] for cause, values in gun["counts"].items()}
        self.assertEqual(counts, {"match": 1, "part_of_missed": 1, "part_of_found": 1,
                                  "duplicate": 1, "oversized": 1, "shifted": 0, "background": 1})
        # At 0.2 the quarter-area piece and the four-times box both match;
        # the corner piece (IoU 0.0625) is still a piece.
        counts = {cause: values[here][at[0.2]] for cause, values in gun["counts"].items()}
        self.assertEqual(counts, {"match": 3, "part_of_missed": 0, "part_of_found": 1,
                                  "duplicate": 1, "oversized": 0, "shifted": 0, "background": 1})
        self.assertAlmostEqual(gun["recall"][here][at[0.2]], 1.0)

    def test_every_confidence_step_matches_scoring_at_that_confidence(self):
        table, index = self.load_partials()

        by_iou = tc.partial_detections(table, index)["by_iou"]

        self.assertIn(by_iou["cut"], by_iou["cuts"])
        self.assertEqual(by_iou["cuts"], sorted(by_iou["cuts"]))
        for step, cut in enumerate(by_iou["cuts"]):
            alone = tc.partial_detections(table, index, cut)["by_iou"]
            mine = alone["cuts"].index(alone["cut"])
            for row, other in zip(by_iou["per_class"], alone["per_class"]):
                for cause, values in row["counts"].items():
                    self.assertEqual(values[step], other["counts"][cause][mine], (cut, cause))

    def test_a_segment_at_another_iou_lists_its_own_frames(self):
        table, index = self.load_partials()

        matches = tc.partial_members(table, index, "fp:match", 0, iou=0.2)

        self.assertEqual(sorted(item["image"] for item in matches["items"]),
                         ["img0.jpg", "img1.jpg", "img2.jpg"])
