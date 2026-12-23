"""Scoring an eval over the slices its annotation tags define.

The numbers in these tests are worked out by hand from a four-image table, so a
failure says which step of the accumulation drifted rather than only that two
implementations disagree. Parity with the trainer's own ``evaluate_detection``
over random data is checked separately, where torch is available (see
``docs/annotation-tags.md``).
"""

import json
import tempfile
from pathlib import Path

import numpy as np
from django.test import TestCase

from training.services import tag_analytics


# Four images, one class, one IoU threshold. Ground truth, in order:
#   gt0  img0 row0   found by a 0.90-confidence box at IoU 0.90
#   gt1  img0 row1   found by a 0.80-confidence box at IoU 0.80
#   gt2  img1 row0   a 0.70-confidence box lands nearby (IoU 0.10) but misses it
#   gt3  img2 row0   nothing predicted at all
#   gt4  img3 row0   found by a 0.30-confidence box at IoU 0.60
def _table(**overrides) -> dict:
    table = {
        "version": 1,
        "iou_thresholds": [0.5],
        "score_threshold": 0.25,
        "score_floor": 0.001,
        "operating_nms_threshold": None,
        "classes": {"0": "person"},
        "images": ["img0.jpg", "img1.jpg", "img2.jpg", "img3.jpg"],
        "gt": {"image": [0, 0, 1, 2, 3], "class": [0, 0, 0, 0, 0], "row": [0, 1, 0, 0, 0]},
        "pred": {
            "image": [0, 0, 1, 3],
            "class": [0, 0, 0, 0],
            "score": [0.9, 0.8, 0.7, 0.3],
            "iou": [0.9, 0.8, 0.1, 0.6],
            "gt": [0, 1, 2, 4],
        },
        "pred_operating": None,
    }
    table.update(overrides)
    return table


def _table_v2(**overrides) -> dict:
    """The same table, at the version that also records each box's extent."""
    table = _table(version=2)
    table["gt"] = {
        **table["gt"],
        "w": [0.1, 0.2, 0.3, 0.4, 0.5],
        "h": [0.1, 0.2, 0.3, 0.4, 0.5],
    }
    table.update(overrides)
    return table


def _tags(**overrides) -> dict:
    document = {
        "version": 1,
        "dataset": "ds",
        "annotator": "ann1",
        "tags": [
            {"name": "weather", "scope": "frame", "widget": "radio",
             "choices": ["sun", "rain"], "max_rating": 5},
            {"name": "occluded", "scope": "region", "widget": "radio",
             "choices": ["yes", "no"], "max_rating": 5},
        ],
        "images": {
            "img0.jpg": {"frame": {"weather": ["rain"]},
                         "boxes": [{"row": 0, "class_id": 0, "tags": {"occluded": ["no"]}},
                                   {"row": 1, "class_id": 0, "tags": {"occluded": ["yes"]}}]},
            "img1.jpg": {"frame": {"weather": ["rain"]},
                         "boxes": [{"row": 0, "class_id": 0, "tags": {"occluded": ["no"]}}]},
            "img2.jpg": {"frame": {"weather": ["sun"]},
                         "boxes": [{"row": 0, "class_id": 0, "tags": {"occluded": ["yes"]}}]},
            "img3.jpg": {"frame": {"weather": ["sun"]}},
        },
    }
    document.update(overrides)
    return document


class TagAnalyticsSetup(TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def load(self, table=None, tags=None):
        path = self.root / "eval_matches.json"
        path.write_text(json.dumps(table or _table()), encoding="utf-8")
        loaded = tag_analytics.load_table(path)
        return loaded, tag_analytics.build_tag_index(loaded, tags or _tags())


class UnfilteredTests(TagAnalyticsSetup):
    def test_the_whole_table_scores_to_the_hand_computed_numbers(self):
        table, _index = self.load()

        metrics = tag_analytics.image_slice_metrics(table, np.ones(4, dtype=bool))

        # Three of four predictions win a box; five boxes exist.
        self.assertEqual(metrics["predictions"], 4)
        self.assertEqual(metrics["gt"], 5)
        self.assertAlmostEqual(metrics["precision"], 0.75)
        self.assertAlmostEqual(metrics["recall"], 0.6)
        # Precision envelope 1, 1, .75 over recall steps .2, .2, .2.
        self.assertAlmostEqual(metrics["map50"], 0.55)

    def test_the_page_reports_agreement_with_the_evals_own_metrics(self):
        table, index = self.load()

        report = tag_analytics.report(
            table, index, {"map50": 0.55, "precision": 0.75, "recall": 0.6})

        self.assertTrue(report["check"]["agrees"])

    def test_a_table_built_with_other_thresholds_is_called_out(self):
        table, index = self.load()

        report = tag_analytics.report(table, index, {"map50": 0.91})

        self.assertFalse(report["check"]["agrees"])


class FrameTagTests(TagAnalyticsSetup):
    def test_a_frame_value_is_scored_as_its_own_little_dataset(self):
        table, index = self.load()

        rain = tag_analytics.slice_metrics(table, index, [("weather", "rain")])

        self.assertEqual(rain["kind"], "frame")
        self.assertEqual(rain["images"], 2)
        self.assertEqual(rain["gt"], 3)
        self.assertEqual(rain["predictions"], 3)
        self.assertAlmostEqual(rain["precision"], 2 / 3)
        self.assertAlmostEqual(rain["recall"], 2 / 3)
        self.assertAlmostEqual(rain["map50"], 2 / 3)

    def test_the_breakdown_measures_each_value_against_the_whole_dataset(self):
        table, index = self.load()
        definition = index.tag("weather")

        breakdown = tag_analytics.tag_breakdown(table, index, definition)

        rows = {row["value"]: row for row in breakdown["rows"]}
        self.assertEqual(set(rows), {"sun", "rain"})
        self.assertAlmostEqual(rows["rain"]["delta"], 2 / 3 - 0.55)
        self.assertLess(rows["sun"]["delta"], 0)
        # Declared order wins over observed frequency, so the reader sees the
        # options in the order the annotator saw them.
        self.assertEqual([row["value"] for row in breakdown["rows"]], ["sun", "rain"])

    def test_images_nobody_answered_become_their_own_named_group(self):
        tags = _tags()
        del tags["images"]["img3.jpg"]
        table, index = self.load(tags=tags)

        unanswered = tag_analytics.slice_metrics(
            table, index, [("weather", tag_analytics.UNANSWERED)])

        self.assertEqual(unanswered["images"], 1)


class BoxTagTests(TagAnalyticsSetup):
    def test_a_box_value_is_scored_on_whether_its_boxes_were_found(self):
        table, index = self.load()

        occluded = tag_analytics.slice_metrics(table, index, [("occluded", "yes")])

        # gt1 (claimed at 0.80) and gt3 (never predicted).
        self.assertEqual(occluded["kind"], "box")
        self.assertEqual(occluded["gt"], 2)
        self.assertEqual(occluded["found"], 1)
        self.assertEqual(occluded["missed"], 1)
        self.assertAlmostEqual(occluded["recall"], 0.5)
        self.assertAlmostEqual(occluded["mean_iou"], 0.8)
        self.assertAlmostEqual(occluded["mean_score"], 0.8)

    def test_a_box_slice_offers_no_precision_or_map(self):
        table, index = self.load()

        occluded = tag_analytics.slice_metrics(table, index, [("occluded", "yes")])

        self.assertNotIn("map50", occluded)
        self.assertNotIn("precision", occluded)

    def test_a_box_found_only_below_the_operating_confidence_counts_as_missed(self):
        table, index = self.load()

        # img3 answered no box tags, so its gt4 falls in the unanswered group.
        # Its only claimant scores 0.30: found at the eval's 0.25 operating
        # point, and not found at 0.5.
        clause = [("occluded", tag_analytics.UNANSWERED)]
        self.assertEqual(tag_analytics.slice_metrics(table, index, clause)["found"], 1)

        table.score_threshold = 0.5
        table.claims.clear()
        self.assertEqual(tag_analytics.slice_metrics(table, index, clause)["found"], 0)

    def test_boxes_nobody_answered_for_are_a_group_rather_than_dropped(self):
        table, index = self.load()

        # "The model is worse on the boxes nobody tagged" is a finding about the
        # annotation job; excluding them silently would hide it.
        answered = tag_analytics.slice_metrics(table, index, [("occluded", "no")])
        unanswered = tag_analytics.slice_metrics(
            table, index, [("occluded", tag_analytics.UNANSWERED)])

        self.assertEqual(answered["gt"], 2)      # gt0, gt2
        self.assertEqual(answered["found"], 1)   # gt2's nearest box misses at IoU 0.1
        self.assertEqual(unanswered["gt"], 1)    # gt4, on the untagged image


class CrossUnionTests(TagAnalyticsSetup):
    def test_a_frame_clause_narrows_the_boxes_a_box_clause_selects(self):
        table, index = self.load()

        both = tag_analytics.slice_metrics(
            table, index, [("weather", "rain"), ("occluded", "yes")])

        # Only gt1 is both occluded and in a rainy frame.
        self.assertEqual(both["kind"], "box")
        self.assertEqual(both["gt"], 1)
        self.assertEqual(both["found"], 1)

    def test_two_frame_clauses_keep_the_full_metric_set(self):
        tags = _tags()
        tags["tags"].append({"name": "shift", "scope": "frame", "widget": "radio",
                             "choices": ["day", "night"], "max_rating": 5})
        for name in ("img0.jpg", "img1.jpg"):
            tags["images"][name]["frame"]["shift"] = ["night"]
        table, index = self.load(tags=tags)

        both = tag_analytics.slice_metrics(
            table, index, [("weather", "rain"), ("shift", "night")])

        self.assertEqual(both["kind"], "frame")
        self.assertEqual(both["images"], 2)
        self.assertAlmostEqual(both["map50"], 2 / 3)

    def test_an_impossible_combination_is_an_empty_slice_not_an_error(self):
        table, index = self.load()

        empty = tag_analytics.slice_metrics(
            table, index, [("weather", "sun"), ("weather", "rain")])

        self.assertEqual(empty["images"], 0)
        self.assertEqual(empty["gt"], 0)
        self.assertEqual(empty["map50"], 0.0)

    def test_a_cross_tab_fills_every_combination_of_two_tags(self):
        table, index = self.load()

        grid = tag_analytics.cross_tab(table, index, "weather", "occluded", "recall")

        self.assertEqual(grid["kind"], "box")
        # img3's boxes were never answered, so the grid carries that column too.
        self.assertEqual(grid["columns"], ["yes", "no", tag_analytics.UNANSWERED])
        cells = {(row["label"], cell["column"]): cell
                 for row in grid["rows"] for cell in row["cells"]}
        self.assertAlmostEqual(cells[("rain", "yes")]["value"], 1.0)
        self.assertAlmostEqual(cells[("sun", "yes")]["value"], 0.0)

    def test_a_metric_the_slice_kind_cannot_answer_falls_back(self):
        table, index = self.load()

        grid = tag_analytics.cross_tab(table, index, "weather", "occluded", "map50")

        self.assertEqual(grid["metric"], "recall")

    def test_a_value_nothing_carries_is_refused_rather_than_scored_as_empty(self):
        table, index = self.load()

        with self.assertRaises(tag_analytics.UnknownClause):
            tag_analytics.slice_metrics(table, index, [("weather", "hail")])


class JoinIntegrityTests(TagAnalyticsSetup):
    def test_box_tags_are_dropped_when_the_rows_no_longer_describe_the_labels(self):
        tags = _tags()
        # The labels were re-promoted and img0's second box is a different class
        # now — its row means something else than when the tags were answered.
        tags["images"]["img0.jpg"]["boxes"][1]["class_id"] = 7
        table, index = self.load(tags=tags)

        self.assertEqual(index.row_mismatches, 1)
        occluded = tag_analytics.slice_metrics(table, index, [("occluded", "yes")])
        self.assertEqual(occluded["gt"], 1)  # only img2's box survives
        # The frame answer on the same image is untouched by a box-level drift.
        rain = tag_analytics.slice_metrics(table, index, [("weather", "rain")])
        self.assertEqual(rain["images"], 2)

    def test_tagged_images_the_eval_never_saw_are_counted_not_joined(self):
        tags = _tags()
        tags["images"]["elsewhere.jpg"] = {"frame": {"weather": ["sun"]}}
        table, index = self.load(tags=tags)

        self.assertEqual(index.unmatched_images, 1)
        self.assertEqual(index.matched_images, 4)

    def test_a_future_table_version_is_refused_rather_than_misread(self):
        path = self.root / "eval_matches.json"
        path.write_text(json.dumps(_table(version=5)), encoding="utf-8")

        with self.assertRaises(ValueError):
            tag_analytics.load_table(path)

    def test_the_version_that_carries_box_geometry_is_read(self):
        table, _index = self.load(table=_table_v2())

        self.assertEqual(table.version, 2)
        self.assertTrue(table.has_geometry)

    def test_a_version_one_table_reads_with_the_geometry_simply_unknown(self):
        table, _index = self.load()

        self.assertEqual(table.version, 1)
        self.assertFalse(table.has_geometry)
        self.assertEqual(table.gt_w.size, table.num_gt)

    def test_a_truncated_ground_truth_column_is_refused_not_zipped_past(self):
        # A short column would silently pair a class with another box's row and
        # mis-tag every box after it, which no later check would notice.
        broken = _table()
        broken["gt"]["row"] = broken["gt"]["row"][:-1]
        path = self.root / "eval_matches.json"
        path.write_text(json.dumps(broken), encoding="utf-8")

        with self.assertRaises(ValueError) as caught:
            tag_analytics.load_table(path)

        self.assertIn("gt.row", str(caught.exception))


class ArtifactDiscoveryTests(TagAnalyticsSetup):
    def test_either_evals_naming_of_the_artifact_is_found(self):
        (self.root / "predictions_matches.json").write_text("{}", encoding="utf-8")

        found = tag_analytics.match_table_artifact(self.root)

        self.assertEqual(found.name, "predictions_matches.json")

    def test_a_directory_without_one_is_simply_none(self):
        self.assertIsNone(tag_analytics.match_table_artifact(self.root))
        self.assertIsNone(tag_analytics.match_table_artifact(""))


class TercileBucketTests(TestCase):
    """Cutting a measure into low/medium/high without inventing empty rows."""

    def test_a_spiky_discrete_measure_still_yields_three_populated_buckets(self):
        # 80% of frames hold exactly one box, so the 33rd and 66th percentiles
        # are both 1.0 and a naive tercile leaves the middle bucket empty.
        result = tag_analytics.tercile_buckets(
            np.array([1.0] * 80 + [2.0] * 10 + [3.0] * 10))

        counts = {cut["value"]: cut["count"] for cut in result["cuts"]}
        self.assertEqual(counts, {"low": 80, "medium": 10, "high": 10})

    def test_a_continuous_measure_cuts_where_the_percentiles_do(self):
        values = np.linspace(0.0, 1.0, 3000)

        result = tag_analytics.tercile_buckets(values)

        self.assertAlmostEqual(result["cuts"][0]["max"],
                               float(np.quantile(values, 1 / 3)), places=2)
        self.assertAlmostEqual(result["cuts"][1]["max"],
                               float(np.quantile(values, 2 / 3)), places=2)

    def test_a_constant_measure_says_so_rather_than_showing_one_full_width_row(self):
        result = tag_analytics.tercile_buckets(np.full(50, 4.0))

        self.assertEqual(result["degenerate"], "constant")
        self.assertEqual(len(result["cuts"]), 1)

    def test_two_distinct_values_give_two_buckets_not_an_empty_middle(self):
        result = tag_analytics.tercile_buckets(np.array([1.0] * 30 + [7.0] * 70))

        self.assertEqual([cut["value"] for cut in result["cuts"]], ["low", "high"])
        self.assertTrue(all(cut["count"] for cut in result["cuts"]))

    def test_entries_with_no_value_are_left_unbucketed(self):
        result = tag_analytics.tercile_buckets(
            np.array([1.0, 5.0, 9.0, 0.0]),
            np.array([True, True, True, False]),
        )

        self.assertEqual(int(result["assignment"][3]), -1)


class AutomaticTagTests(TagAnalyticsSetup):
    """Slices nobody had to annotate."""

    def _bare(self, table=None):
        path = self.root / "eval_matches.json"
        path.write_text(json.dumps(table or _table()), encoding="utf-8")
        loaded = tag_analytics.load_table(path)
        return loaded, tag_analytics.build_tag_index(loaded)

    def test_crowding_works_with_no_tag_sidecar_at_all(self):
        _table_obj, index = self._bare()

        crowding = index.tag("auto:crowding")

        self.assertEqual(crowding.source, "auto")
        # img0 holds two boxes; the other three hold one each.
        self.assertEqual(crowding.counts["low"], 3)
        self.assertEqual(crowding.counts["high"], 1)

    def test_a_crowding_slice_scores_the_images_it_names(self):
        table, index = self._bare()

        busiest = tag_analytics.slice_metrics(table, index, [("auto:crowding", "high")])

        self.assertEqual(busiest["images"], 1)
        self.assertEqual(busiest["gt"], 2)

    def test_box_size_says_which_action_unlocks_it_when_geometry_is_missing(self):
        _table_obj, index = self.load()

        box_size = index.tag("auto:box size")

        self.assertEqual(box_size.status, "unavailable")
        self.assertFalse(box_size.usable)
        self.assertIn("Build tag analytics data", box_size.status_detail)

    def test_box_size_buckets_every_box_once_the_table_carries_geometry(self):
        _table_obj, index = self.load(table=_table_v2())

        box_size = index.tag("auto:box size")

        self.assertEqual(box_size.status, "ok")
        self.assertEqual(sum(box_size.counts.values()), 5)
        self.assertTrue(box_size.cuts)

    def test_box_size_is_in_pixels_when_the_table_records_frame_sizes(self):
        table = _table_v2(frames={"w": [1000, 1000, 200, 100], "h": [500, 500, 200, 100]})
        _table_obj, index = self._bare(table)

        box_size = index.tag("auto:box size")

        # gt0 on img0: 0.1 of 1000 x 0.1 of 500 -> sqrt(100 * 50) = 70.7 -> 71 px.
        # gt2 is on img1 (1000 x 500), gt3 on img2 (200), gt4 on img3 (100).
        self.assertEqual(box_size.x_format, "px")
        self.assertEqual(box_size.raw.tolist(), [71.0, 141.0, 212.0, 80.0, 50.0])
        self.assertEqual(box_size.caution, "")

    def test_box_width_and_height_are_kept_as_tags_of_their_own(self):
        table = _table_v2(frames={"w": [1000, 1000, 200, 100], "h": [500, 500, 200, 100]})
        _table_obj, index = self._bare(table)

        width = index.tag("auto:box width")
        height = index.tag("auto:box height")

        # gt0: 0.1 of 1000 wide, 0.1 of 500 tall -- not the 71 px its size says.
        self.assertEqual(width.raw.tolist(), [100.0, 200.0, 300.0, 80.0, 50.0])
        self.assertEqual(height.raw.tolist(), [50.0, 100.0, 150.0, 80.0, 50.0])
        self.assertEqual((width.x_format, height.x_format), ("px", "px"))
        self.assertTrue(width.usable and height.usable)

    def test_without_geometry_width_and_height_say_why_too(self):
        _table_obj, index = self.load()

        for name in ("auto:box width", "auto:box height"):
            self.assertEqual(index.tag(name).status, "unavailable")

    def test_box_size_takes_frame_sizes_from_the_image_measures_for_an_older_table(self):
        path = self.root / "eval_matches.json"
        path.write_text(json.dumps(_table_v2()), encoding="utf-8")
        loaded = tag_analytics.load_table(path)
        measures = {"images": {f"img{i}.jpg": {"brightness": 100.0, "contrast": 50.0,
                                               "width": 100, "height": 100}
                               for i in range(4)}}

        index = tag_analytics.build_tag_index(loaded, measures=measures)

        box_size = index.tag("auto:box size")
        self.assertEqual(box_size.x_format, "px")
        self.assertEqual(box_size.raw.tolist(), [10.0, 20.0, 30.0, 40.0, 50.0])
        self.assertEqual(index.frame_w.tolist(), [100.0] * 4)

    def test_box_size_falls_back_to_the_frame_fraction_and_says_how_to_get_pixels(self):
        _table_obj, index = self.load(table=_table_v2())

        box_size = index.tag("auto:box size")

        self.assertEqual(box_size.x_format, "fraction")
        self.assertEqual(box_size.status, "ok")
        self.assertIn("Measure image statistics", box_size.caution)

    def test_the_agreement_check_still_holds_with_computed_tags_present(self):
        table, index = self.load(table=_table_v2())

        report = tag_analytics.report(
            table, index, {"map50": 0.55, "precision": 0.75, "recall": 0.6})

        self.assertTrue(report["check"]["agrees"])


class EveryTagIsListedTests(TagAnalyticsSetup):
    """What could this eval have been sliced by — including the answer 'nothing'."""

    _SHIFT = [{"name": "shift", "scope": "frame", "widget": "radio",
               "choices": ["day", "night"], "max_rating": 5}]

    def _with_choices(self, *choices):
        tags = _tags()
        tags["tags"][0]["choices"] = list(choices)
        return self.load(tags=tags)

    def test_a_declared_option_nobody_picked_is_a_zero_row_not_a_missing_one(self):
        _table_obj, index = self._with_choices("sun", "rain", "hail")

        weather = index.tag("weather")

        self.assertIn("hail", weather.values)
        self.assertEqual(weather.counts["hail"], 0)

    def test_a_zero_row_can_still_be_scored_rather_than_refused(self):
        table, index = self._with_choices("sun", "rain", "hail")

        empty = tag_analytics.slice_metrics(table, index, [("weather", "hail")])

        self.assertEqual(empty["images"], 0)

    def test_a_tag_defined_on_the_dataset_but_never_synced_is_listed_with_why(self):
        table, _index = self.load()
        index = tag_analytics.build_tag_index(
            table, _tags(), declared_specs=self._SHIFT)

        shift = index.tag("shift")

        self.assertEqual(shift.status, "unsynced")
        self.assertFalse(shift.usable)
        self.assertIn("sync", shift.status_detail.lower())

    def test_a_tag_with_no_data_is_reported_rather_than_dropped(self):
        table, _index = self.load()
        index = tag_analytics.build_tag_index(
            table, _tags(), declared_specs=self._SHIFT)

        report = tag_analytics.report(table, index)

        self.assertIn("shift", {e["name"] for e in report["tags_without_data"]})
        self.assertNotIn("shift", {b["name"] for b in report["breakdowns"]})

    def test_a_value_neither_declared_nor_observed_is_still_refused(self):
        table, index = self.load()

        with self.assertRaises(tag_analytics.UnknownClause):
            tag_analytics.slice_metrics(table, index, [("weather", "hail")])

    def test_a_frame_slice_with_no_ground_truth_reports_undefined_not_zero(self):
        # Empty frames are real and attract false positives, so the row stays --
        # but a mean over no boxes is 0.0, which would read as a catastrophic
        # mAP rather than an undefined one.
        only_img0_has_boxes = _table()
        only_img0_has_boxes["gt"] = {"image": [0, 0], "class": [0, 0], "row": [0, 1]}
        only_img0_has_boxes["pred"] = {"image": [0, 3], "class": [0, 0],
                                       "score": [0.9, 0.8], "iou": [0.9, 0.0],
                                       "gt": [0, -1]}
        table, index = self.load(table=only_img0_has_boxes)

        breakdown = tag_analytics.tag_breakdown(
            table, index, index.tag("auto:crowding"))
        barren = next(r for r in breakdown["rows"] if r["gt"] == 0)

        self.assertTrue(barren["no_ground_truth"])
        self.assertIsNone(barren["delta"])


class BoxMeasureTests(TagAnalyticsSetup):
    """Person size and pose, joined to ground-truth boxes by row."""

    def _document(self, **overrides):
        document = {
            "version": 1, "kind": "box", "complete": True,
            "person_source": "rtmo",
            "measures": [{"name": "pose", "kind": "categorical",
                          "choices": ["standing", "sitting", "lying", "(no person)"]},
                         {"name": "person size ratio", "kind": "numeric"}],
            "images": {
                "img0.jpg": {"boxes": [
                    {"row": 0, "class_id": 0,
                     "values": {"pose": "standing", "person size ratio": 0.05}},
                    {"row": 1, "class_id": 0,
                     "values": {"pose": "sitting", "person size ratio": 0.30}},
                ]},
                "img1.jpg": {"boxes": [
                    {"row": 0, "class_id": 0,
                     "values": {"pose": "standing", "person size ratio": 0.12}},
                ]},
                "img2.jpg": {"boxes": [
                    {"row": 0, "class_id": 0, "values": {"pose": "(no person)"}},
                ]},
                "img3.jpg": {"boxes": [
                    {"row": 0, "class_id": 0,
                     "values": {"pose": "lying", "person size ratio": 0.45}},
                ]},
            },
        }
        document.update(overrides)
        return document

    def _index(self, document=None):
        table, _index = self.load()
        return table, tag_analytics.build_tag_index(
            table, _tags(), box_measures=document or self._document())

    def test_pose_becomes_a_box_slice(self):
        _table, index = self._index()

        pose = index.tag(tag_analytics.POSE_TAG)

        self.assertEqual(pose.source, "auto")
        self.assertEqual(pose.counts["standing"], 2)
        self.assertEqual(pose.counts["sitting"], 1)
        self.assertEqual(pose.counts["lying"], 1)

    def test_a_box_with_nobody_around_it_is_its_own_bucket(self):
        _table, index = self._index()

        pose = index.tag(tag_analytics.POSE_TAG)

        # Distinct from "not measured": the pass looked and found nobody.
        self.assertEqual(pose.counts[tag_analytics.NO_PERSON], 1)
        self.assertNotIn(tag_analytics.UNMEASURED, pose.counts)

    def test_a_posture_nobody_struck_is_a_zero_row(self):
        document = self._document()
        for entry in document["images"].values():
            for box in entry["boxes"]:
                box["values"]["pose"] = "standing"
        _table, index = self._index(document)

        pose = index.tag(tag_analytics.POSE_TAG)

        self.assertIn("lying", pose.values)
        self.assertEqual(pose.counts["lying"], 0)

    def test_person_size_is_bucketed_over_the_boxes_that_have_one(self):
        _table, index = self._index()

        size = index.tag(tag_analytics.PERSON_SIZE_TAG)

        self.assertEqual(size.status, "ok")
        # Four ratios, one box with no person and therefore no ratio.
        self.assertEqual(sum(cut["count"] for cut in size.cuts), 4)

    def test_person_size_is_in_pixels_when_frame_sizes_are_known(self):
        table, _index = self.load()
        measures = {"images": {f"img{i}.jpg": {"brightness": 100.0, "contrast": 50.0,
                                               "width": 100, "height": 100}
                               for i in range(4)}}

        index = tag_analytics.build_tag_index(
            table, _tags(), measures=measures, box_measures=self._document())

        size = index.tag(tag_analytics.PERSON_SIZE_TAG)
        # sqrt(ratio * 100 * 100): 0.05 -> 22, 0.30 -> 55, 0.12 -> 35, 0.45 -> 67.
        self.assertEqual(size.x_format, "px")
        valid = size.raw[size.raw_valid].tolist()
        self.assertEqual(valid, [22.0, 55.0, 35.0, 67.0])
        self.assertEqual(size.caution, "")
        self.assertEqual(size.counts[tag_analytics.NO_PERSON], 1)

    def test_person_size_falls_back_to_the_frame_fraction(self):
        _table, index = self._index()

        size = index.tag(tag_analytics.PERSON_SIZE_TAG)

        self.assertEqual(size.x_format, "fraction")
        self.assertEqual(size.caution, tag_analytics.NO_FRAME_SIZE_CAUTION)

    def test_person_size_keeps_no_person_out_of_not_measured(self):
        """The pass looked at that box; it just found nobody to measure.

        ``pose`` has always kept the two apart because the producer declares
        NO_PERSON as a choice. Folding them together here made a measurement
        gap out of an observation — and on a label set where the person
        detector fails systematically, out of the finding.
        """
        _table, index = self._index()

        size = index.tag(tag_analytics.PERSON_SIZE_TAG)

        self.assertEqual(size.counts[tag_analytics.NO_PERSON], 1)
        self.assertNotIn(tag_analytics.UNMEASURED, size.counts)
        # Measured, so it counts as answered: 4 ratios + 1 looked-at box.
        self.assertEqual(size.answered, 5)

    def test_a_pose_slice_can_be_scored(self):
        table, index = self._index()

        standing = tag_analytics.slice_metrics(
            table, index, [(tag_analytics.POSE_TAG, "standing")])

        self.assertEqual(standing["kind"], "box")
        self.assertEqual(standing["gt"], 2)

    def test_a_drifted_row_drops_that_image_rather_than_mislabelling_it(self):
        document = self._document()
        # The sidecar thinks img0's boxes are class 7; the labels say 0.
        for box in document["images"]["img0.jpg"]["boxes"]:
            box["class_id"] = 7
        _table, index = self._index(document)

        pose = index.tag(tag_analytics.POSE_TAG)

        # img0's two boxes are left unmeasured rather than attributed to
        # whatever now sits on those lines.
        self.assertEqual(pose.counts["standing"], 1)
        self.assertEqual(pose.counts["sitting"], 0)

    def test_the_no_person_bucket_keeps_its_exact_spelling(self):
        # friendy_chachkalica/ml/build_measures.py writes this string and pins
        # the same literal. The two cannot import each other (no torch here, no
        # Django there), so a drift would split one bucket into two that look
        # identical on the page.
        self.assertEqual(tag_analytics.NO_PERSON, "(no person)")

    def test_without_a_sidecar_both_tags_name_the_pass_that_makes_one(self):
        table, _index = self.load()
        index = tag_analytics.build_tag_index(table, _tags())

        for name in (tag_analytics.POSE_TAG, tag_analytics.PERSON_SIZE_TAG):
            definition = index.tag(name)
            self.assertEqual(definition.status, "unavailable")
            self.assertIn("Measure box statistics", definition.status_detail)


class ClassAliasTests(TagAnalyticsSetup):
    """Joining two sidecars that number classes in the dataset's space.

    The bug these pin: a sidecar records the class off the label line, an index
    into ``classes.txt``; a match table records the class the *eval* scored it
    as. Those are different numbers for every class a ``class_map`` collapsed,
    and a drift guard comparing them raw reads a whole class as a relabel --
    then drops its images, silently, leaving a bucket that looks like a
    measurement gap and is really a class.
    """

    #: A four-class weapon set scored against a one-class model, which is the
    #: shape that breaks: handgun and rifle collapse onto "gun", the rest drop.
    SOURCE_CLASSES = ["handgun", "rifle", "knife", "bat"]
    CLASS_MAP = {"handgun": "gun", "rifle": "gun", "knife": None, "bat": None}

    def _alias(self):
        return tag_analytics.build_class_alias(
            self.CLASS_MAP, self.SOURCE_CLASSES, {0: "gun"})

    def _collapsed_table(self):
        """A table whose five boxes all scored as eval class 0."""
        table = _table_v2()
        table["classes"] = {"0": "gun"}
        return table

    def _sidecar(self, class_ids, **overrides):
        """A box-measure sidecar naming each box's class in dataset space."""
        images = {}
        for (image, row), class_id in class_ids.items():
            images.setdefault(f"img{image}.jpg", {"boxes": []})["boxes"].append({
                "row": row, "class_id": class_id,
                "values": {"pose": "standing", "person size ratio": 0.1 * (row + 1)},
            })
        document = {
            "version": 1, "kind": "box", "complete": True, "person_source": "rtmo",
            "measures": [{"name": "pose", "kind": "categorical",
                          "choices": ["standing", "sitting", "lying", "(no person)"]},
                         {"name": "person size ratio", "kind": "numeric"}],
            "images": images,
        }
        document.update(overrides)
        return document

    #: Boxes 2 and 4 are rifles; the rest handguns. Every one scored as "gun".
    LAYOUT = {(0, 0): 0, (0, 1): 0, (1, 0): 1, (2, 0): 0, (3, 0): 1}

    def test_a_collapsed_class_is_not_drift(self):
        table = tag_analytics.load_table(self._write(self._collapsed_table()))

        index = tag_analytics.build_tag_index(
            table, box_measures=self._sidecar(self.LAYOUT),
            class_alias=self._alias())

        # Without the alias the two rifles look like class 1 sitting on a row
        # the table calls class 0, and their images go out whole.
        self.assertEqual(index.box_measure_mismatches, 0)
        self.assertEqual(index.tag(tag_analytics.POSE_TAG).counts["standing"], 5)

    def test_without_an_alias_the_collapsed_class_is_still_dropped(self):
        """The old behaviour, kept deliberately for a caller that cannot translate.

        Comparing the ids raw is right whenever the eval scored the dataset's
        own classes, and no worse than what it replaced when it did not -- but
        it is now visible in ``box_measure_mismatches`` instead of silent.
        """
        table = tag_analytics.load_table(self._write(self._collapsed_table()))

        index = tag_analytics.build_tag_index(
            table, box_measures=self._sidecar(self.LAYOUT), class_alias=None)

        self.assertEqual(index.box_measure_mismatches, 2)

    def test_a_genuine_relabel_is_still_drift(self):
        # class 3 is "bat", which this eval dropped -- so a scored row claiming
        # to be one has genuinely drifted, and must not be attributed.
        layout = {**self.LAYOUT, (1, 0): 3}
        table = tag_analytics.load_table(self._write(self._collapsed_table()))

        index = tag_analytics.build_tag_index(
            table, box_measures=self._sidecar(layout), class_alias=self._alias())

        self.assertEqual(index.box_measure_mismatches, 1)

    def test_a_class_name_beats_a_reordered_classes_file(self):
        """A sidecar that records the name survives classes.txt being reordered.

        ``build_measures`` writes both; the name is preferred because the id is
        only meaningful against the file it indexes into, and nothing stops
        that file changing after the pass ran.
        """
        document = self._sidecar(self.LAYOUT)
        for entry in document["images"].values():
            for box in entry["boxes"]:
                box["class_id"] = 99          # as if classes.txt had been rewritten
                box["class_name"] = "rifle"
        table = tag_analytics.load_table(self._write(self._collapsed_table()))

        index = tag_analytics.build_tag_index(
            table, box_measures=document, class_alias=self._alias())

        self.assertEqual(index.box_measure_mismatches, 0)

    def test_the_source_class_tag_splits_what_the_eval_merged(self):
        table = tag_analytics.load_table(self._write(self._collapsed_table()))

        index = tag_analytics.build_tag_index(
            table, box_measures=self._sidecar(self.LAYOUT),
            class_alias=self._alias())
        source = index.tag(tag_analytics.SOURCE_CLASS_TAG)

        self.assertEqual(source.status, "ok")
        self.assertEqual(source.counts["handgun"], 3)
        self.assertEqual(source.counts["rifle"], 2)
        # A class the eval dropped never had a scored box, so it is not a row.
        self.assertNotIn("knife", source.values)

    def test_the_source_class_tag_can_be_scored_like_any_other(self):
        table = tag_analytics.load_table(self._write(self._collapsed_table()))
        index = tag_analytics.build_tag_index(
            table, box_measures=self._sidecar(self.LAYOUT),
            class_alias=self._alias())

        rifles = tag_analytics.slice_metrics(
            table, index, [(tag_analytics.SOURCE_CLASS_TAG, "rifle")])

        self.assertEqual(rifles["kind"], "box")
        self.assertEqual(rifles["gt"], 2)

    def test_no_class_map_maps_every_class_to_itself(self):
        alias = tag_analytics.build_class_alias(
            {}, ["person", "car"], {0: "person", 1: "car"})

        self.assertEqual(alias.by_id, {0: 0, 1: 1})
        self.assertEqual(alias.scored_names(), ["person", "car"])

    def test_a_dataset_with_no_classes_file_builds_no_alias(self):
        # The joins then compare raw ids, which is what they did before.
        self.assertIsNone(tag_analytics.build_class_alias({}, [], {0: "gun"}))

    def _write(self, table):
        path = self.root / "eval_matches.json"
        path.write_text(json.dumps(table), encoding="utf-8")
        return path


class CompositionCautionTests(TagAnalyticsSetup):
    """Warning when a tag's buckets hold different classes, not conditions.

    The artifact this exists for: on an eval whose class map collapsed a
    taxonomy, any measure that happens to sort the collapsed classes apart
    inherits their metric gap and presents it as its own finding.
    """

    def _index(self, sizes, classes):
        table = _table_v2()
        table["classes"] = {"0": "gun"}
        table["images"] = [f"img{i}.jpg" for i in range(len(sizes))]
        table["gt"] = {
            "image": list(range(len(sizes))), "class": [0] * len(sizes),
            "row": [0] * len(sizes),
            "w": list(sizes), "h": list(sizes),
        }
        table["pred"] = {"image": [], "class": [], "score": [], "iou": [], "gt": []}
        path = self.root / "eval_matches.json"
        path.write_text(json.dumps(table), encoding="utf-8")
        loaded = tag_analytics.load_table(path)

        document = {
            "version": 1, "kind": "box", "complete": True, "person_source": "rtmo",
            "measures": [{"name": "pose", "kind": "categorical", "choices": ["standing"]},
                         {"name": "person size ratio", "kind": "numeric"}],
            "images": {
                f"img{i}.jpg": {"boxes": [{"row": 0, "class_name": name, "class_id": 0,
                                           "values": {"pose": "standing"}}]}
                for i, name in enumerate(classes)
            },
        }
        alias = tag_analytics.build_class_alias(
            {"handgun": "gun", "rifle": "gun"}, ["handgun", "rifle"], {0: "gun"})
        return loaded, tag_analytics.build_tag_index(
            loaded, box_measures=document, class_alias=alias)

    def test_buckets_that_sort_the_classes_apart_are_flagged(self):
        # Small boxes are all handguns, large ones all rifles: a recall gap
        # across box size here says nothing about size.
        sizes = [0.01 * (i + 1) for i in range(90)]
        classes = ["handgun"] * 45 + ["rifle"] * 45

        _table, index = self._index(sizes, classes)

        caution = index.tag(tag_analytics.BOX_SIZE_TAG).caution
        self.assertIn("do not hold the same thing", caution)
        # Names one of the two classes and the buckets it swings between, so
        # the reader can check the claim rather than take it.
        self.assertTrue("handgun" in caution or "rifle" in caution, caution)
        self.assertIn("100% of \u201clow\u201d", caution)
        self.assertIn("0% of \u201chigh\u201d", caution)
        self.assertIn("source class", caution)

    def test_evenly_mixed_buckets_are_not_flagged(self):
        sizes = [0.01 * (i + 1) for i in range(90)]
        classes = ["handgun", "rifle"] * 45

        _table, index = self._index(sizes, classes)

        self.assertNotIn("do not hold the same thing",
                         index.tag(tag_analytics.BOX_SIZE_TAG).caution)

    def test_the_source_class_tag_does_not_caution_about_itself(self):
        sizes = [0.01 * (i + 1) for i in range(90)]
        classes = ["handgun"] * 45 + ["rifle"] * 45

        _table, index = self._index(sizes, classes)

        self.assertEqual(index.tag(tag_analytics.SOURCE_CLASS_TAG).caution, "")
# Five people over four frames, one scored class. Laid out so every number
# below can be read off the picture:
#
#   img0  P0 standing, wearing a helmet, and the model says so      -> hit
#         P1 lying,    wearing a helmet, and the model says so      -> hit
#   img1  P2 standing, wearing nothing, and the model says helmet   -> false alarm
#         plus a helmet lying on the floor, on nobody               -> an orphan
#   img2  P3 lying,    wearing a helmet, and the model says nothing -> miss
#   img3  P4 standing, wearing nothing, and the model agrees        -> correct reject
def _person_table(**overrides) -> dict:
    table = {
        "version": 3,
        "iou_thresholds": [0.5],
        "score_threshold": 0.25,
        "score_floor": 0.001,
        "operating_nms_threshold": None,
        # "person" is in the class space and is deliberately never asked about:
        # "does this person have a person on them" is not a question.
        "classes": {"0": "helmet", "1": "person"},
        "images": ["img0.jpg", "img1.jpg", "img2.jpg", "img3.jpg"],
        "gt": {
            "image": [0, 0, 1, 2], "class": [0, 0, 0, 0], "row": [0, 1, 0, 0],
            "w": [0.1, 0.1, 0.1, 0.1], "h": [0.1, 0.1, 0.1, 0.1],
        },
        "pred": {
            "image": [0, 0, 1],
            "class": [0, 0, 0],
            "score": [0.9, 0.8, 0.7],
            "iou": [0.9, 0.8, 0.1],
            "gt": [0, 1, 2],
            "geom": {
                "cut": 0.25,
                "index": [0, 1, 2],
                "x0": [0.05, 0.55, 0.15], "y0": [0.05, 0.05, 0.15],
                "x1": [0.15, 0.65, 0.25], "y1": [0.15, 0.15, 0.25],
            },
        },
        "pred_operating": None,
    }
    table.update(overrides)
    return table


def _person_measures(**overrides) -> dict:
    document = {
        "version": 2,
        "kind": "box",
        "person_source": "detector",
        "containment_min": 0.7,
        "person_iou_min": 0.5,
        "person_class_names": ["person", "people", "pedestrian"],
        "person_measures": [
            {"name": "pose", "kind": "categorical",
             "choices": ["standing", "sitting", "lying"]},
            {"name": "size ratio", "kind": "numeric"},
        ],
        "images": {
            "img0.jpg": {
                "people": [
                    {"box": [0.0, 0.0, 0.4, 1.0], "pose": "standing", "size ratio": 0.40},
                    {"box": [0.5, 0.0, 0.9, 1.0], "pose": "lying", "size ratio": 0.40},
                ],
                "boxes": [
                    {"row": 0, "class_id": 0, "person": 0, "values": {"pose": "standing"}},
                    {"row": 1, "class_id": 0, "person": 1, "values": {"pose": "lying"}},
                ],
            },
            "img1.jpg": {
                "people": [
                    {"box": [0.1, 0.1, 0.5, 0.9], "pose": "standing", "size ratio": 0.32},
                ],
                # The helmet on the floor: measured, and on nobody.
                "boxes": [{"row": 0, "class_id": 0, "person": None,
                           "values": {"pose": "(no person)"}}],
            },
            "img2.jpg": {
                "people": [
                    {"box": [0.0, 0.0, 0.5, 1.0], "pose": "lying", "size ratio": 0.50},
                ],
                "boxes": [{"row": 0, "class_id": 0, "person": 0,
                           "values": {"pose": "lying"}}],
            },
            # No labels at all, which is exactly why this frame matters: the
            # person in it can only ever be a correct rejection.
            "img3.jpg": {
                "people": [
                    {"box": [0.2, 0.2, 0.6, 0.8], "pose": "standing", "size ratio": 0.24},
                ],
                "boxes": [],
            },
        },
    }
    document.update(overrides)
    return document


class PersonScoringTests(TagAnalyticsSetup):
    """The population where a false positive has an owner."""

    def load_persons(self, table=None, measures=None):
        path = self.root / "eval_matches.json"
        path.write_text(json.dumps(table or _person_table()), encoding="utf-8")
        loaded = tag_analytics.load_table(path)
        persons = tag_analytics.build_persons(
            loaded, _person_measures() if measures is None else measures)
        index = tag_analytics.build_tag_index(
            loaded, {}, box_measures=_person_measures() if measures is None else measures,
            persons=persons)
        return loaded, persons, index

    def test_everybody_the_pass_found_is_a_row_including_the_empty_handed(self):
        _table, persons, _index = self.load_persons()

        # Four ground-truth boxes but five people: the two the model was right
        # about carrying nothing have no box to appear as.
        self.assertEqual(persons.count, 5)

    def test_the_confusion_matches_the_picture_in_the_fixture(self):
        table, persons, index = self.load_persons()

        metrics = tag_analytics.overall_metrics(table, index, "person")

        self.assertEqual(metrics["hit"], 2)
        self.assertEqual(metrics["miss"], 1)
        self.assertEqual(metrics["false_alarm"], 1)
        self.assertEqual(metrics["correct_reject"], 1)
        self.assertAlmostEqual(metrics["precision"], 2 / 3)
        self.assertAlmostEqual(metrics["recall"], 2 / 3)
        # Two people carry nothing; the model fired on one of them.
        self.assertAlmostEqual(metrics["specificity"], 0.5)
        self.assertAlmostEqual(metrics["accuracy"], 0.6)

    def test_pose_slices_people_rather_than_boxes(self):
        table, _persons, index = self.load_persons()

        pose = index.tag(tag_analytics.POSE_TAG)
        standing = tag_analytics.slice_metrics(
            table, index, [(tag_analytics.POSE_TAG, "standing")])

        self.assertEqual(pose.scope, tag_analytics.PERSON_SCOPE)
        self.assertEqual(pose.kind, "person")
        self.assertEqual(standing["kind"], "person")
        # P0 (hit), P2 (false alarm), P4 (correct reject).
        self.assertEqual(standing["persons"], 3)
        self.assertEqual(standing["hit"], 1)
        self.assertEqual(standing["false_alarm"], 1)
        self.assertEqual(standing["correct_reject"], 1)
        self.assertAlmostEqual(standing["precision"], 0.5)
        self.assertAlmostEqual(standing["recall"], 1.0)

    def test_the_lying_slice_is_the_one_the_model_is_worse_on(self):
        table, _persons, index = self.load_persons()

        lying = tag_analytics.slice_metrics(
            table, index, [(tag_analytics.POSE_TAG, "lying")])

        self.assertEqual(lying["persons"], 2)
        self.assertEqual(lying["hit"], 1)
        self.assertEqual(lying["miss"], 1)
        self.assertAlmostEqual(lying["recall"], 0.5)
        # Nothing was predicted wrongly here, so precision is a clean 1.0 --
        # the failure is entirely on the recall side.
        self.assertAlmostEqual(lying["precision"], 1.0)

    def test_a_person_class_is_never_asked_about_itself(self):
        table, persons, _index = self.load_persons()

        self.assertEqual(
            [table.classes[c] for c in tag_analytics.scored_class_ids(table, persons)],
            ["helmet"])

    def test_a_box_on_nobody_is_counted_and_scored_apart(self):
        table, persons, _index = self.load_persons()

        orphans = tag_analytics.person_orphans(table, persons)

        self.assertEqual(orphans["gt_on_person"], 3)
        self.assertEqual(orphans["gt_on_nobody"], 1)
        self.assertEqual(orphans["gt_unmeasured"], 0)
        helmet = orphans["per_class"][0]
        self.assertEqual(helmet["on_nobody"], 1)
        # The 0.7 prediction lands near it at IoU 0.1, which is a miss.
        self.assertEqual(helmet["found"], 0)
        self.assertAlmostEqual(helmet["recall"], 0.0)

    def test_predictions_are_accounted_for_three_ways(self):
        table, persons, _index = self.load_persons()

        predictions = tag_analytics.person_orphans(table, persons)["predictions"]

        self.assertEqual(predictions["total"], 3)
        self.assertEqual(predictions["on_person"], 3)
        self.assertEqual(predictions["on_nobody"], 0)
        self.assertEqual(predictions["no_geometry"], 0)

    def test_a_prediction_landing_on_no_one_is_not_silently_dropped(self):
        table = _person_table()
        # Move the img1 prediction into a corner no person occupies.
        table["pred"]["geom"]["x0"][2] = 0.90
        table["pred"]["geom"]["y0"][2] = 0.90
        table["pred"]["geom"]["x1"][2] = 0.98
        table["pred"]["geom"]["y1"][2] = 0.98
        loaded, persons, index = self.load_persons(table=table)

        orphans = tag_analytics.person_orphans(loaded, persons)
        metrics = tag_analytics.overall_metrics(loaded, index, "person")

        self.assertEqual(orphans["predictions"]["on_nobody"], 1)
        # It stops being a false alarm against P2, so P2 becomes a correct
        # rejection -- and the prediction is now only visible in the orphan
        # panel, which is why that panel has to exist.
        self.assertEqual(metrics["false_alarm"], 0)
        self.assertEqual(metrics["correct_reject"], 2)

    def test_geometry_survives_the_sort_into_score_order(self):
        table = _person_table()
        # Same three predictions, written to the file in ascending score, so a
        # loader that forgot to permute the sparse index would hang each box on
        # the wrong prediction.
        table["pred"] = {
            "image": [1, 0, 0],
            "class": [0, 0, 0],
            "score": [0.7, 0.8, 0.9],
            "iou": [0.1, 0.8, 0.9],
            "gt": [2, 1, 0],
            "geom": {
                "cut": 0.25,
                "index": [0, 1, 2],
                "x0": [0.15, 0.55, 0.05], "y0": [0.15, 0.05, 0.05],
                "x1": [0.25, 0.65, 0.15], "y1": [0.25, 0.15, 0.15],
            },
        }
        loaded, _persons, index = self.load_persons(table=table)

        metrics = tag_analytics.overall_metrics(loaded, index, "person")

        self.assertEqual(metrics["hit"], 2)
        self.assertEqual(metrics["false_alarm"], 1)

    def test_a_frame_clause_narrows_the_people(self):
        table, _persons, index = self.load_persons()
        tags = {
            "tags": [{"name": "weather", "scope": "frame", "widget": "radio",
                      "choices": ["sun", "rain"]}],
            "images": {"img0.jpg": {"frame": {"weather": ["rain"]}},
                       "img1.jpg": {"frame": {"weather": ["sun"]}},
                       "img2.jpg": {"frame": {"weather": ["sun"]}},
                       "img3.jpg": {"frame": {"weather": ["sun"]}}},
        }
        index = tag_analytics.build_tag_index(
            table, tags, box_measures=_person_measures(), persons=index.persons)

        rainy = tag_analytics.slice_metrics(
            table, index, [(tag_analytics.POSE_TAG, "standing"), ("weather", "rain")])

        # Only P0 stands in the rain.
        self.assertEqual(rainy["kind"], "person")
        self.assertEqual(rainy["persons"], 1)
        self.assertEqual(rainy["hit"], 1)

    def test_a_table_without_prediction_geometry_says_so_instead_of_scoring(self):
        table = _person_table(version=2)
        table["pred"].pop("geom")
        loaded, persons, index = self.load_persons(table=table)

        section = tag_analytics.person_section(loaded, index)

        self.assertIsNone(persons)
        self.assertFalse(section["available"])
        self.assertIn("Build tag analytics data", section["detail"])

    def test_an_older_sidecar_keeps_the_box_scope_tables(self):
        # No "people" key: the measures pass predates per-person rows. The tag
        # does not vanish, it just answers the smaller question it always did.
        measures = _person_measures()
        for entry in measures["images"].values():
            entry.pop("people")
        _loaded, persons, index = self.load_persons(measures=measures)

        pose = index.tag(tag_analytics.POSE_TAG)

        self.assertIsNone(persons)
        self.assertEqual(pose.kind, "box")

    def test_the_section_names_the_pass_that_would_produce_people(self):
        loaded, _persons, index = self.load_persons(measures={})

        section = tag_analytics.person_section(loaded, index)

        self.assertFalse(section["available"])
        self.assertIn("Measure box statistics", section["detail"])


class AttributionTests(TestCase):
    """The rule that decides which person a box belongs to."""

    def test_a_small_box_goes_to_the_smallest_person_containing_it(self):
        people = np.array([[0.0, 0.0, 1.0, 1.0], [0.1, 0.1, 0.3, 0.3]])
        boxes = np.array([[0.15, 0.15, 0.2, 0.2]])

        owner = tag_analytics.attribute_boxes(
            boxes, np.array([False]), people,
            containment_min=0.7, person_iou_min=0.5)

        # Both contain it; the tighter enclosure is the wearer far more often
        # than the large figure in the foreground.
        self.assertEqual(int(owner[0]), 1)

    def test_a_box_that_is_itself_a_person_is_matched_by_overlap(self):
        people = np.array([[0.0, 0.0, 1.0, 1.0], [0.1, 0.1, 0.3, 0.3]])
        boxes = np.array([[0.1, 0.1, 0.3, 0.3]])

        owner = tag_analytics.attribute_boxes(
            boxes, np.array([True]), people,
            containment_min=0.7, person_iou_min=0.5)

        # Containment would have handed this to the full-frame person, which is
        # a different human being.
        self.assertEqual(int(owner[0]), 1)

    def test_a_box_inside_nobody_belongs_to_nobody(self):
        people = np.array([[0.0, 0.0, 0.2, 0.2]])
        boxes = np.array([[0.8, 0.8, 0.9, 0.9]])

        owner = tag_analytics.attribute_boxes(
            boxes, np.array([False]), people,
            containment_min=0.7, person_iou_min=0.5)

        self.assertEqual(int(owner[0]), -1)

    def test_a_box_half_out_of_a_person_is_not_theirs(self):
        people = np.array([[0.0, 0.0, 0.5, 1.0]])
        boxes = np.array([[0.4, 0.4, 0.6, 0.6]])

        owner = tag_analytics.attribute_boxes(
            boxes, np.array([False]), people,
            containment_min=0.7, person_iou_min=0.5)

        # Half its area falls outside, which is under the 0.7 containment floor.
        self.assertEqual(int(owner[0]), -1)

    def test_the_rule_constants_match_the_pass_that_wrote_the_sidecar(self):
        # friendy_chachkalica/ml/build_measures.py pins the same two numbers and
        # writes them into every sidecar it produces. These defaults are only
        # reached for a sidecar that predates that, so they have to agree.
        self.assertEqual(tag_analytics.DEFAULT_CONTAINMENT_MIN, 0.7)
        self.assertEqual(tag_analytics.DEFAULT_PERSON_IOU_MIN, 0.5)


class AllTagsGridTests(TagAnalyticsSetup):
    """The one grid at the end that lays every tag's values side by side."""

    def test_each_population_gets_its_own_table(self):
        table, index = self.load()
        report = tag_analytics.report(table, index)

        kinds = [group["kind"] for group in report["all_tags"]]

        # Frame and box tags never share a metric set, so they never share a
        # table either.
        self.assertIn("frame", kinds)
        self.assertIn("box", kinds)
        for group in report["all_tags"]:
            self.assertEqual(
                [key for key, _label in group["metrics"]],
                [key for key, _label in tag_analytics.METRICS_BY_KIND[group["kind"]][0]])

    def test_shading_is_normalized_inside_one_tag_not_across_them(self):
        table, index = self.load()
        report = tag_analytics.report(table, index)

        for group in report["all_tags"]:
            for tag in group["tags"]:
                for position in range(len(group["metrics"])):
                    shares = [row["cells"][position]["share"] for row in tag["rows"]
                              if row["cells"][position]["share"] is not None]
                    if not shares:
                        continue
                    # Worst and best of *this tag's* values pin the ends.
                    self.assertAlmostEqual(min(shares), 0.0)
                    self.assertAlmostEqual(max(shares), 1.0)

    def test_a_single_valued_column_is_left_unshaded(self):
        table, index = self.load()
        report = tag_analytics.report(table, index)

        for group in report["all_tags"]:
            for tag in group["tags"]:
                for position in range(len(group["metrics"])):
                    values = [row["cells"][position]["value"] for row in tag["rows"]
                              if row["cells"][position]["value"] is not None]
                    if len(set(values)) > 1:
                        continue
                    # One number is not a spread; shading it would imply a
                    # comparison nobody made.
                    for row in tag["rows"]:
                        self.assertIsNone(row["cells"][position]["share"])


class PersonPageTests(TagAnalyticsSetup):
    """The page itself, which is where a scope mistake actually shows up."""

    def _report(self, table=None, measures=None):
        path = self.root / "eval_matches.json"
        path.write_text(json.dumps(table or _person_table()), encoding="utf-8")
        loaded = tag_analytics.load_table(path)
        document = _person_measures() if measures is None else measures
        persons = tag_analytics.build_persons(loaded, document)
        index = tag_analytics.build_tag_index(
            loaded, _tags(), box_measures=document, persons=persons)
        return loaded, index, tag_analytics.report(loaded, index)

    def _render(self, report):
        from django.template.loader import render_to_string
        return render_to_string("admin/eval_pipelines/tag_analytics.html", {
            "report": report, "sources": [], "subject_name": "eval", "dataset": "ds",
            "fatal": "", "data_url": "/data", "query": "id=1", "title": "t",
        })

    def test_the_person_section_reaches_the_page(self):
        _table, _index, report = self._report()

        html = self._render(report)

        self.assertIn("<h3>Boxes on nobody</h3>", html)
        self.assertIn("correct reject", html)
        self.assertIn("specificity", html)

    def test_an_eval_too_old_for_people_gets_the_reason_not_an_empty_table(self):
        table = _person_table(version=2)
        table["pred"].pop("geom")
        _table, _index, report = self._report(table=table)

        html = self._render(report)

        self.assertFalse(report["persons"]["available"])
        self.assertIn("Build tag analytics data", html)
        self.assertNotIn("<h3>Boxes on nobody</h3>", html)

    def test_person_breakdowns_are_kept_out_of_the_box_section(self):
        _table, _index, report = self._report()

        kinds = {breakdown["kind"] for breakdown in report["breakdowns"]}
        person_kinds = {b["kind"] for b in report["person_breakdowns"]}

        # Otherwise the same tag would render twice, once under a metric set it
        # does not have.
        self.assertNotIn("person", kinds)
        self.assertEqual(person_kinds, {"person"})

    def test_the_all_tags_grid_gains_a_person_table(self):
        _table, _index, report = self._report()

        groups = {group["kind"]: group for group in report["all_tags"]}

        self.assertIn("person", groups)
        self.assertEqual(groups["person"]["population_label"], "persons")
        self.assertIn("specificity",
                      [label for _key, label in groups["person"]["metrics"]])

    def test_a_cross_tab_pairing_a_person_tag_scores_people(self):
        table, index, _report = self._report()

        grid = tag_analytics.cross_tab(
            table, index, tag_analytics.POSE_TAG, "weather", "f1")

        self.assertEqual(grid["kind"], "person")
        self.assertEqual(grid["population_label"], "persons")

    def test_a_person_slice_survives_json_serialization(self):
        from django.core.serializers.json import DjangoJSONEncoder
        table, index, _report = self._report()

        payload = tag_analytics.slice_metrics(
            table, index, [(tag_analytics.POSE_TAG, "standing")])

        # numpy scalars serialize to nothing useful, so the endpoint would 500
        # long after this module looked correct.
        json.dumps(payload, cls=DjangoJSONEncoder)

    def test_comparing_evals_that_disagree_about_the_population_blanks_the_cell(self):
        old = _person_table(version=2)
        old["pred"].pop("geom")
        new_table, new_index, _ = self._report()
        old_table, old_index, _ = self._report(table=old)

        grid = tag_analytics.compare_tag(
            [{"label": "new", "dataset": "ds", "table": new_table, "index": new_index},
             {"label": "old", "dataset": "ds", "table": old_table, "index": old_index}],
            tag_analytics.POSE_TAG, "f1")

        mismatched = [cell for row in grid["rows"] for cell in row["cells"]
                      if cell.get("mismatched_kind")]
        self.assertTrue(mismatched)
        self.assertTrue(all(cell["value"] is None for cell in mismatched))
        self.assertTrue(any("different population" in warning
                            for warning in grid["warnings"]))


class PersonJoinIntegrityTests(TagAnalyticsSetup):
    """Ways the two sidecars can disagree, and what each one costs."""

    def _load(self, measures):
        path = self.root / "eval_matches.json"
        path.write_text(json.dumps(_person_table()), encoding="utf-8")
        table = tag_analytics.load_table(path)
        return table, tag_analytics.build_persons(table, measures)

    def test_a_malformed_person_does_not_shift_the_ones_after_it(self):
        measures = _person_measures()
        # A first person with no box at all. The helmet on img0 row1 still
        # names person 1, and person 1 is still the one lying down.
        measures["images"]["img0.jpg"]["people"].insert(0, {"pose": "sitting"})
        for box in measures["images"]["img0.jpg"]["boxes"]:
            box["person"] += 1
        table, persons = self._load(measures)

        owners = persons.gt_person[:2]

        self.assertEqual(persons.count, 5)
        self.assertEqual([persons.pose[owner] for owner in owners],
                         ["standing", "lying"])

    def test_a_box_naming_a_person_that_is_not_there_lands_on_nobody(self):
        measures = _person_measures()
        measures["images"]["img0.jpg"]["boxes"][0]["person"] = 9
        _table, persons = self._load(measures)

        # Attributed to nobody rather than to whoever happens to be at index 9
        # once the frames are concatenated -- which would be someone in another
        # image entirely.
        self.assertEqual(int(persons.gt_person[0]), -1)

    def test_a_drifted_frame_contributes_neither_people_nor_boxes(self):
        measures = _person_measures()
        for box in measures["images"]["img0.jpg"]["boxes"]:
            box["class_id"] = 7
        table, persons = self._load(measures)

        self.assertEqual(persons.count, 3)
        self.assertEqual(persons.drifted_images, 1)
        self.assertFalse(bool(persons.measured_mask[0]))
        # Its boxes are "not measured", not "on nobody" -- a different fact,
        # calling for a different fix.
        orphans = tag_analytics.person_orphans(table, persons)
        self.assertEqual(orphans["gt_unmeasured"], 2)
        self.assertEqual(orphans["gt_on_nobody"], 1)


class ScoreCutTests(TagAnalyticsSetup):
    """Scoring at a confidence other than the one the eval ran at.

    The match table keeps every prediction down to its score floor, so a
    different operating point is a filter over rows already on disk rather than
    a re-run. These pin the parts of that which are easy to get wrong.
    """

    def test_absent_cut_is_the_evals_own_operating_point(self):
        table, _index = self.load()

        self.assertEqual(tag_analytics.resolve_score_cut(table, None),
                         table.score_threshold)

    def test_a_cut_below_the_floor_clamps_to_it(self):
        # Below the floor there are no stored predictions to read, so honouring
        # the request would report a slice as emptier than it really is.
        table, _index = self.load()

        self.assertEqual(tag_analytics.resolve_score_cut(table, 0.0), table.score_floor)
        self.assertEqual(tag_analytics.resolve_score_cut(table, -5.0), table.score_floor)

    def test_a_cut_above_one_clamps_to_one(self):
        table, _index = self.load()

        self.assertEqual(tag_analytics.resolve_score_cut(table, 4.2), 1.0)

    def test_raising_the_cut_drops_predictions_and_recall(self):
        table, _index = self.load()
        mask = np.ones(table.num_images, dtype=bool)

        low = tag_analytics.image_slice_metrics(table, mask, 0.001)
        high = tag_analytics.image_slice_metrics(table, mask, 0.75)

        self.assertGreater(low["predictions"], high["predictions"])
        self.assertGreater(low["recall"], high["recall"])

    def test_average_precision_does_not_move_with_the_cut(self):
        # AP integrates the whole precision-recall curve down to the score
        # floor, so the operating confidence cannot change it. The page marks
        # those columns "fixed" on the strength of this.
        table, _index = self.load()
        mask = np.ones(table.num_images, dtype=bool)

        low = tag_analytics.image_slice_metrics(table, mask, 0.001)
        high = tag_analytics.image_slice_metrics(table, mask, 0.75)

        self.assertAlmostEqual(low["map50"], high["map50"], places=9)

    def test_a_box_slice_finds_fewer_boxes_as_the_cut_rises(self):
        table, _index = self.load()
        mask = np.ones(table.num_gt, dtype=bool)

        low = tag_analytics.gt_slice_metrics(table, mask, 0.001)
        high = tag_analytics.gt_slice_metrics(table, mask, 0.75)

        self.assertGreaterEqual(low["found"], high["found"])
        self.assertGreaterEqual(low["recall"], high["recall"])


class ScorecardPersonTests(TagAnalyticsSetup):
    """The scorecard over the third population.

    The one-table view and the per-person population were written against each
    other and met in a merge: the table knew two populations, and a person tag
    landing in it would otherwise have been scored as a bag of boxes and
    labelled as one. These pin that it reads the tag's own population instead.
    """

    def load_persons(self, measures=None):
        path = self.root / "eval_matches.json"
        path.write_text(json.dumps(_person_table()), encoding="utf-8")
        loaded = tag_analytics.load_table(path)
        measures = _person_measures() if measures is None else measures
        persons = tag_analytics.build_persons(loaded, measures)
        index = tag_analytics.build_tag_index(
            loaded, {}, box_measures=measures, persons=persons)
        return loaded, index

    def _person_groups(self, card):
        return [group for group in card["groups"] if group["kind"] == "person"]

    def test_a_person_tag_is_counted_in_people_not_boxes(self):
        table, index = self.load_persons()

        card = tag_analytics.scorecard(table, index)
        groups = self._person_groups(card)

        self.assertTrue(groups, "the fixture's person tags reached no group")
        for group in groups:
            self.assertEqual(group["population_label"], "persons")
            # Scored on what people support, not on a box tag's recall.
            self.assertEqual(group["headline_metric"], "f1")

    def test_a_person_row_dashes_the_metrics_people_cannot_answer(self):
        table, index = self.load_persons()

        card = tag_analytics.scorecard(table, index)

        for group in self._person_groups(card):
            for row in group["rows"]:
                if row["empty"]:
                    continue
                # No average precision over a population of binary decisions...
                self.assertIsNone(row["metrics"]["map50"])
                self.assertIsNone(row["metrics"]["map50_95"])
                # ...but precision is real here, which is the whole point of
                # scoring people: a false positive has somebody to belong to.
                self.assertIsNotNone(row["metrics"]["precision"])

    def test_the_slider_moves_a_person_row(self):
        # The per-person decision reads the prediction side at the cut, so
        # raising it past the fixture's false alarm has to change the numbers.
        # A memo keyed on the class alone would answer both cuts identically.
        table, index = self.load_persons()

        low = tag_analytics.scorecard(table, index, table.score_floor)
        high = tag_analytics.scorecard(table, index, 0.99)

        def overalls(card):
            return [group["overall"] for group in self._person_groups(card)]

        self.assertTrue(overalls(low))
        self.assertNotEqual(overalls(low), overalls(high))


class ScorecardTests(TagAnalyticsSetup):
    """Every tag value in one table, for "which slice is worst anywhere"."""

    def test_it_reports_every_usable_tag(self):
        table, index = self.load()

        card = tag_analytics.scorecard(table, index)

        usable = {tag.name for tag in index.tags if tag.usable}
        self.assertEqual({group["name"] for group in card["groups"]}, usable)

    def test_it_says_which_columns_the_slider_moves(self):
        table, index = self.load()

        card = tag_analytics.scorecard(table, index)

        swept = {column["key"]: column["swept"] for column in card["columns"]}
        self.assertFalse(swept["map50"])
        self.assertFalse(swept["map50_95"])
        self.assertTrue(swept["precision"])
        self.assertTrue(swept["recall"])

    def test_it_reports_the_cut_it_actually_used(self):
        table, index = self.load()

        card = tag_analytics.scorecard(table, index, 0.0)

        self.assertEqual(card["score_cut"], table.score_floor)
        self.assertFalse(card["at_eval_threshold"])
        self.assertTrue(tag_analytics.scorecard(table, index)["at_eval_threshold"])

    def test_shading_is_bounded_per_column_within_one_tag(self):
        # A column is shaded against itself: precision and recall move in
        # opposite directions as the cut rises, so one scale for the tag would
        # flatten whichever of them happened to span less.
        table, index = self.load()

        card = tag_analytics.scorecard(table, index)

        for group in card["groups"]:
            for key, bounds in group["bounds"].items():
                if bounds is None:
                    continue
                shades = [row["intensity"][key] for row in group["rows"]
                          if row["intensity"][key] is not None]
                if len(set(shades)) > 1:
                    self.assertAlmostEqual(min(shades), 0.0, places=6)
                    self.assertAlmostEqual(max(shades), 1.0, places=6)

    def test_a_flat_column_is_left_unshaded_rather_than_painted(self):
        table, index = self.load()

        card = tag_analytics.scorecard(table, index)

        for group in card["groups"]:
            for key, bounds in group["bounds"].items():
                if bounds is None or bounds["low"] != bounds["high"]:
                    continue
                self.assertTrue(all(row["intensity"][key] is None
                                    for row in group["rows"]))

    def test_a_frame_slice_with_no_ground_truth_reports_no_metrics(self):
        # mAP and recall over an empty ground-truth set come out 0.0, which
        # reads as a catastrophic score rather than an undefined one. The row
        # stays -- it is where false positives live -- but the numbers go.
        # Ground truth only on img0/img1, so img3 keeps its prediction and has
        # nothing to score it against. Its claim is -1: nothing matched it.
        table = _table()
        table["gt"] = {"image": [0, 0, 1], "class": [0, 0, 0], "row": [0, 1, 0]}
        table["pred"] = {
            "image": [0, 0, 1, 3], "class": [0, 0, 0, 0],
            "score": [0.9, 0.8, 0.7, 0.3], "iou": [0.9, 0.8, 0.1, 0.0],
            "gt": [0, 1, 2, -1],
        }
        loaded, index = self.load(table)

        card = tag_analytics.scorecard(loaded, index)
        crowding = next(g for g in card["groups"] if g["name"] == "auto:crowding")
        bare = [row for row in crowding["rows"] if row["no_ground_truth"]]

        self.assertTrue(bare)
        for row in bare:
            self.assertIsNone(row["headline"])
            self.assertTrue(all(value is None for value in row["metrics"].values()))

    def test_a_box_tag_carries_only_the_metrics_a_box_slice_can_answer(self):
        table, index = self.load(_table_v2())

        card = tag_analytics.scorecard(table, index)
        box_groups = [g for g in card["groups"] if g["kind"] == "box"]

        self.assertTrue(box_groups)
        for group in box_groups:
            for row in group["rows"]:
                if row["empty"]:
                    continue
                self.assertIsNone(row["metrics"]["precision"])
                self.assertIsNone(row["metrics"]["map50"])
                self.assertIsNotNone(row["metrics"]["recall"])


def _random_table(rng, images: int, classes: int = 3, operating: bool = True) -> dict:
    """A match table with every complication a real one has: several classes,
    two IoU thresholds, unmatched predictions, tied scores and a suppressed
    operating set that is a strict subset of the AP set."""
    gt_image, gt_class = [], []
    for image in range(images):
        for _ in range(int(rng.integers(0, 4))):
            gt_image.append(image)
            gt_class.append(int(rng.integers(0, classes)))
    pred = {"image": [], "class": [], "score": [], "iou": [], "gt": []}
    for image in range(images):
        own = [i for i, value in enumerate(gt_image) if value == image]
        for _ in range(int(rng.integers(0, 5))):
            klass = int(rng.integers(0, classes))
            candidates = [i for i in own if gt_class[i] == klass]
            pred["image"].append(image)
            pred["class"].append(klass)
            # Two decimals, so ties are common.
            pred["score"].append(round(float(rng.uniform(0.01, 1.0)), 2))
            if candidates and rng.uniform() < 0.8:
                pred["gt"].append(int(rng.choice(candidates)))
                pred["iou"].append(round(float(rng.uniform(0.3, 1.0)), 6))
            else:
                pred["gt"].append(-1)
                pred["iou"].append(0.0)
    keep = [i for i in range(len(pred["image"])) if i % 3 != 0]
    table = {
        "version": 1,
        "iou_thresholds": [0.5, 0.75],
        "score_threshold": 0.3,
        "score_floor": 0.01,
        "classes": {str(c): f"class{c}" for c in range(classes)},
        "images": [f"img{i}.jpg" for i in range(images)],
        "gt": {"image": gt_image, "class": gt_class, "row": [0] * len(gt_image)},
        "pred": pred,
        "pred_operating": ({key: [values[i] for i in keep] for key, values in pred.items()}
                           if operating else None),
    }
    return table


def _split(table: dict, cut: int) -> tuple[dict, dict]:
    """Images ``[0, cut)`` and ``[cut, n)`` as two tables of their own, the way
    two evals over two halves of the dataset would have written them."""
    halves = []
    for low, high in ((0, cut), (cut, len(table["images"]))):
        gt_keep = [i for i, image in enumerate(table["gt"]["image"]) if low <= image < high]
        gt_new = {old: new for new, old in enumerate(gt_keep)}

        def _block(block):
            if block is None:
                return None
            rows = [i for i, image in enumerate(block["image"]) if low <= image < high]
            return {
                "image": [block["image"][i] - low for i in rows],
                "class": [block["class"][i] for i in rows],
                "score": [block["score"][i] for i in rows],
                "iou": [block["iou"][i] for i in rows],
                "gt": [gt_new[block["gt"][i]] if block["gt"][i] >= 0 else -1 for i in rows],
            }

        halves.append({
            **table,
            "images": table["images"][low:high],
            "gt": {key: [values[i] if key != "image" else values[i] - low for i in gt_keep]
                   for key, values in table["gt"].items()},
            "pred": _block(table["pred"]),
            "pred_operating": _block(table["pred_operating"]),
        })
    return halves[0], halves[1]


class PooledTestSetTests(TagAnalyticsSetup):
    """Several test sets pooled into one: the pool must *be* the union eval."""

    def _load(self, name, table):
        path = self.root / name / "eval_matches.json"
        path.parent.mkdir()
        path.write_text(json.dumps(table), encoding="utf-8")
        return tag_analytics.load_table(path)

    def _whole(self, table):
        return tag_analytics.image_slice_metrics(table, np.ones(table.num_images, dtype=bool))

    def test_two_halves_pooled_score_exactly_as_the_whole(self):
        rng = np.random.default_rng(7)
        for case in range(12):
            with self.subTest(case=case):
                whole = _random_table(rng, images=int(rng.integers(4, 30)),
                                      operating=bool(case % 2))
                first, second = _split(whole, int(rng.integers(1, len(whole["images"]))))
                pooled, problem = tag_analytics.pool_tables([
                    self._load(f"a{case}", first), self._load(f"b{case}", second)])
                self.assertEqual(problem, "")

                expected = self._whole(self._load(f"w{case}", whole))
                actual = self._whole(pooled)
                for key in ("map50", "map50_95", "precision", "recall", "f1"):
                    self.assertAlmostEqual(actual[key], expected[key], places=12, msg=key)
                for key in ("images", "gt", "predictions"):
                    self.assertEqual(actual[key], expected[key], key)
                for got, want in zip(actual["per_class"], expected["per_class"]):
                    self.assertAlmostEqual(got["ap50"], want["ap50"], places=12)
                    self.assertAlmostEqual(got["recall"], want["recall"], places=12)

    def test_the_hand_worked_table_split_in_two_still_scores_its_own_numbers(self):
        first, second = _split(_table(), 2)
        pooled, _problem = tag_analytics.pool_tables([
            self._load("a", first), self._load("b", second)])

        metrics = self._whole(pooled)

        self.assertAlmostEqual(metrics["map50"], 0.55)
        self.assertAlmostEqual(metrics["precision"], 0.75)
        self.assertAlmostEqual(metrics["recall"], 0.6)

    def test_different_class_spaces_are_refused_rather_than_added_up(self):
        pooled, problem = tag_analytics.pool_tables([
            self._load("a", _table()),
            self._load("b", _table(classes={"0": "helmet"}))])

        self.assertIsNone(pooled)
        self.assertIn("class spaces", problem)

    def test_different_operating_confidences_are_refused(self):
        pooled, problem = tag_analytics.pool_tables([
            self._load("a", _table()), self._load("b", _table(score_threshold=0.5))])

        self.assertIsNone(pooled)
        self.assertIn("operating confidences", problem)

    def test_the_breakdown_marks_each_sets_best_and_worst_and_both_summaries(self):
        first, second = _split(_table(), 2)
        breakdown = tag_analytics.test_set_breakdown([
            {"label": "day", "table": self._load("a", first)},
            {"label": "night", "table": self._load("b", second)},
            {"label": "still running", "table": None, "problem": "eval is running"},
        ])

        day, night, running = breakdown["rows"]
        # img0+img1: 3 gt, 2 of 3 predictions correct. img2+img3: 2 gt, 1 of 1.
        self.assertAlmostEqual(day["metrics"]["recall"], 2 / 3)
        self.assertAlmostEqual(night["metrics"]["recall"], 0.5)
        self.assertTrue(day["cells"][3]["best"])
        self.assertTrue(night["cells"][3]["worst"])
        self.assertIsNone(running["metrics"])
        self.assertEqual(breakdown["pooled"]["gt"], 5)
        self.assertAlmostEqual(breakdown["pooled"]["recall"], 0.6)
        self.assertAlmostEqual(breakdown["mean"]["recall"], (2 / 3 + 0.5) / 2)
        self.assertIn("only 2 of 3", breakdown["pooled_problem"])
        self.assertEqual(breakdown["per_class_columns"], ["day", "night"])

    def test_a_set_with_no_ground_truth_has_an_undefined_map_not_a_zero_one(self):
        empty = _table(images=["x.jpg"], gt={"image": [], "class": [], "row": []},
                       pred={"image": [0], "class": [0], "score": [0.9], "iou": [0.0],
                             "gt": [-1]})
        breakdown = tag_analytics.test_set_breakdown([
            {"label": "full", "table": self._load("a", _table())},
            {"label": "empty", "table": self._load("b", empty)},
        ])

        self.assertTrue(breakdown["rows"][1]["cells"][0]["undefined"])
        # So the mean of sets is the one set that has an mAP, not half of it.
        self.assertAlmostEqual(breakdown["mean"]["map50"], 0.55)


class DatasetFolderTests(TagAnalyticsSetup):
    """Frames sliced by the console folder their dataset is filed in."""

    def _index(self, chains, folders, dataset_name="merged"):
        path = self.root / "eval_matches.json"
        path.write_text(json.dumps(_person_table()), encoding="utf-8")
        table = tag_analytics.load_table(path)
        return tag_analytics.build_tag_index(
            table, image_sources=chains, dataset_folders=folders, dataset_name=dataset_name)

    def test_a_merged_frame_takes_its_origin_datasets_folder(self):
        index = self._index(
            {"img0.jpg": ["A"], "img1.jpg": ["A"], "img2.jpg": ["B"], "img3.jpg": ["C"]},
            {"A": "Train / CCTV", "B": "Hard", "merged": "Merges"})

        folder = index.tag(tag_analytics.DATASET_FOLDER_TAG)

        self.assertTrue(folder.usable)
        self.assertEqual(folder.counts["Train / CCTV"], 2)
        self.assertEqual(folder.counts["Hard"], 1)
        self.assertEqual(folder.counts[tag_analytics.NO_FOLDER], 1)
        self.assertNotIn("Merges", folder.counts)

    def test_a_frame_of_a_merge_without_a_chain_is_not_given_the_merges_folder(self):
        index = self._index({"img0.jpg": ["A"], "img1.jpg": ["B"]},
                            {"A": "X", "B": "Y", "merged": "Merges"})

        folder = index.tag(tag_analytics.DATASET_FOLDER_TAG)

        self.assertEqual(folder.counts[tag_analytics.UNMEASURED], 2)
        self.assertNotIn("Merges", folder.counts)

    def test_an_unmerged_dataset_uses_its_own_folder(self):
        index = self._index({}, {"plain": "Val"}, dataset_name="plain")

        folder = index.tag(tag_analytics.DATASET_FOLDER_TAG)

        self.assertEqual(folder.counts["Val"], 4)
        self.assertEqual(folder.status, "collapsed")

    def test_no_folders_offered_leaves_the_tag_out(self):
        self.assertIsNone(self._index({}, None).tag(tag_analytics.DATASET_FOLDER_TAG))


class SourceDatasetTests(TagAnalyticsSetup):
    """Frames of a merged dataset, sliced and filtered by where they came from."""

    CHAINS = {"img0.jpg": ["A"], "img1.jpg": ["A"], "img2.jpg": ["B"], "img3.jpg": ["B", "AB"]}

    def _index(self, chains):
        path = self.root / "eval_matches.json"
        path.write_text(json.dumps(_person_table()), encoding="utf-8")
        table = tag_analytics.load_table(path)
        return table, tag_analytics.build_tag_index(table, image_sources=chains)

    def test_each_frame_is_tagged_with_its_origin(self):
        _table_obj, index = self._index(self.CHAINS)

        source = index.tag(tag_analytics.SOURCE_DATASET_TAG)

        self.assertTrue(source.usable)
        self.assertEqual((source.counts["A"], source.counts["B"]), (2, 2))

    def test_a_re_merged_frame_gets_a_merge_path(self):
        _table_obj, index = self._index(self.CHAINS)

        path = index.tag(tag_analytics.MERGE_PATH_TAG)

        self.assertEqual(path.counts["B → AB"], 1)
        self.assertEqual(path.counts["A"], 2)

    def test_no_merge_path_tag_when_nothing_was_re_merged(self):
        _table_obj, index = self._index({"img0.jpg": ["A"], "img1.jpg": ["B"]})

        self.assertIsNone(index.tag(tag_analytics.MERGE_PATH_TAG))

    def test_without_references_the_tag_says_how_to_get_them(self):
        _table_obj, index = self._index({})

        source = index.tag(tag_analytics.SOURCE_DATASET_TAG)

        self.assertFalse(source.usable)
        self.assertIn("Fill image sources", source.status_detail)

    def test_a_subset_table_scores_exactly_like_the_slice_it_keeps(self):
        table, _index = self._index(self.CHAINS)
        for keep in ([True, True, False, False], [False, False, True, True],
                     [True, False, False, True]):
            mask = np.array(keep)
            subset = tag_analytics.subset_table(table, mask)

            whole = tag_analytics.image_slice_metrics(subset, np.ones(subset.num_images, dtype=bool))
            sliced = tag_analytics.image_slice_metrics(table, mask)

            for key in ("predictions", "gt", "precision", "recall", "map50"):
                self.assertEqual(whole[key], sliced[key], (keep, key))
            self.assertEqual(subset.images, [name for name, k in zip(table.images, keep) if k])
            # Prediction geometry follows its predictions.
            self.assertEqual(subset.op_geom_row.size, int(np.count_nonzero(
                mask[table.op_image[table.op_geom_row]])))


def _with_pose_geometry(document: dict) -> dict:
    """``_person_measures`` as a version 3 pass writes it: posture angles too.

    One person per posture shape, plus the gaps that matter: img2's lying
    person had their hips hidden, so no torso angle or hip flexion -- which
    has to read as "not measured", never as upright.
    """
    document = json.loads(json.dumps(document))
    document["version"] = 3
    geometry = [{"name": key, "kind": "numeric"}
                for _tag, key, _label, _unit in tag_analytics.POSE_GEOMETRY_TAGS]
    document["person_measures"] = [*document["person_measures"], *geometry]
    document["measures"] = [{"name": "pose", "kind": "categorical",
                             "choices": ["standing", "sitting", "lying", "(no person)"]},
                            *geometry]
    angles = {
        ("img0.jpg", 0): {"torso angle": 4.0, "hip flexion": 176.0, "keypoint visibility": 1.0},
        ("img0.jpg", 1): {"torso angle": 86.0, "hip flexion": 171.0, "keypoint visibility": 0.82},
        ("img1.jpg", 0): {"torso angle": 9.0, "hip flexion": 168.0, "keypoint visibility": 0.94},
        ("img2.jpg", 0): {"keypoint visibility": 0.35},
        ("img3.jpg", 0): {"torso angle": 2.0, "hip flexion": 179.0, "keypoint visibility": 0.88},
    }
    for filename, entry in document["images"].items():
        for position, person in enumerate(entry["people"]):
            person.update(angles[(filename, position)])
        for box in entry["boxes"]:
            if box["person"] is not None:
                box["values"].update(angles[(filename, box["person"])])
    return document


class PoseGeometryTests(TagAnalyticsSetup):
    """The posture angles under each pose label, as measured tags with curves."""

    def _index(self, measures, persons=True):
        path = self.root / "eval_matches.json"
        path.write_text(json.dumps(_person_table()), encoding="utf-8")
        loaded = tag_analytics.load_table(path)
        built = tag_analytics.build_persons(loaded, measures) if persons else None
        return tag_analytics.build_tag_index(
            loaded, {}, box_measures=measures, persons=built)

    def test_each_angle_becomes_a_person_scope_measured_tag(self):
        index = self._index(_with_pose_geometry(_person_measures()))

        for tag, _key, _label, _unit in tag_analytics.POSE_GEOMETRY_TAGS:
            definition = index.tag(tag)
            self.assertEqual(definition.scope, tag_analytics.PERSON_SCOPE, tag)
            self.assertIsNotNone(definition.raw, tag)
            self.assertTrue(definition.usable, tag)

    def test_a_hidden_hip_is_unmeasured_rather_than_upright(self):
        index = self._index(_with_pose_geometry(_person_measures()))

        torso = index.tag(tag_analytics.TORSO_ANGLE_TAG)

        # Five people, one with no torso angle. Had the gap become 0 degrees it
        # would sit in the most-upright bucket beside the standing people.
        self.assertEqual(int(np.count_nonzero(torso.raw_valid)), 4)
        self.assertEqual(torso.counts[tag_analytics.UNMEASURED], 1)
        visibility = index.tag(tag_analytics.KEYPOINT_VISIBILITY_TAG)
        self.assertEqual(int(np.count_nonzero(visibility.raw_valid)), 5)

    def test_the_angles_draw_as_curves(self):
        from training.services import tag_curves

        index = self._index(_with_pose_geometry(_person_measures()))

        drawable = {entry["name"] for entry in tag_curves.curve_tags(index)}

        for tag, _key, _label, _unit in tag_analytics.POSE_GEOMETRY_TAGS:
            self.assertIn(tag, drawable)

    def test_without_people_the_angles_stay_box_scope(self):
        index = self._index(_with_pose_geometry(_person_measures()), persons=False)

        torso = index.tag(tag_analytics.TORSO_ANGLE_TAG)

        self.assertEqual(torso.scope, tag_analytics.tag_values.REGION)
        # img0's two helmets have a torso angle under them; the helmet on the
        # floor is its own observation; img2's sits on the hidden-hip person.
        self.assertEqual(int(np.count_nonzero(torso.raw_valid)), 2)
        self.assertEqual(torso.counts[tag_analytics.NO_PERSON], 1)
        self.assertEqual(torso.counts[tag_analytics.UNMEASURED], 1)

    def test_a_sidecar_from_before_the_angles_asks_for_a_rerun(self):
        index = self._index(_person_measures())

        for tag, _key, _label, _unit in tag_analytics.POSE_GEOMETRY_TAGS:
            definition = index.tag(tag)
            self.assertEqual(definition.status, "unavailable", tag)
            self.assertEqual(definition.status_detail,
                             tag_analytics.NO_POSE_GEOMETRY_DETAIL, tag)

    def test_with_no_box_measures_the_angles_ask_for_the_pass(self):
        path = self.root / "eval_matches.json"
        path.write_text(json.dumps(_person_table()), encoding="utf-8")
        index = tag_analytics.build_tag_index(tag_analytics.load_table(path), {})

        torso = index.tag(tag_analytics.TORSO_ANGLE_TAG)

        self.assertEqual(torso.status_detail, tag_analytics.NO_BOX_MEASURES_DETAIL)

    def test_the_sidecar_keys_match_the_producer(self):
        # friendy_chachkalica/ml/build_measures.py POSE_GEOMETRY writes these;
        # the two sides cannot import each other, so both pin the literals.
        self.assertEqual(
            [key for _tag, key, _label, _unit in tag_analytics.POSE_GEOMETRY_TAGS],
            ["torso angle", "hip flexion", "keypoint visibility"])


class MatchIouTests(TagAnalyticsSetup):
    """The page's match-IoU slider: every single-threshold number re-scored at
    another IoU, from the per-prediction IoUs the table already holds."""

    def test_the_eval_own_iou_is_the_unchanged_base_table(self):
        table, _index = self.load()
        self.assertIs(tag_analytics.at_iou(table, None), table)
        self.assertIs(tag_analytics.at_iou(table, 0.5), table)
        self.assertEqual(table.primary_iou, 0.5)

    def test_a_looser_iou_turns_the_near_miss_into_a_match(self):
        table, _index = self.load()
        loose = tag_analytics.at_iou(table, 0.05)

        metrics = tag_analytics.image_slice_metrics(loose, np.ones(4, dtype=bool))
        boxes = tag_analytics.gt_slice_metrics(loose, np.ones(5, dtype=bool))

        # The 0.70 box at IoU 0.10 now finds gt2: four of four predictions win.
        self.assertAlmostEqual(metrics["precision"], 1.0)
        self.assertAlmostEqual(metrics["recall"], 0.8)
        self.assertAlmostEqual(boxes["recall"], 0.8)
        self.assertEqual(metrics["iou"], 0.05)

    def test_a_stricter_iou_drops_the_loose_match(self):
        table, _index = self.load()
        strict = tag_analytics.at_iou(table, 0.7)

        metrics = tag_analytics.image_slice_metrics(strict, np.ones(4, dtype=bool))

        # Only the 0.90 and 0.80 IoU boxes survive.
        self.assertAlmostEqual(metrics["precision"], 0.5)
        self.assertAlmostEqual(metrics["recall"], 0.4)
        # The base table is untouched by scoring a view.
        base = tag_analytics.image_slice_metrics(table, np.ones(4, dtype=bool))
        self.assertAlmostEqual(base["recall"], 0.6)

    def test_the_report_labels_the_iou_and_skips_the_stored_check(self):
        table, index = self.load()
        view = tag_analytics.at_iou(table, 0.3)

        report = tag_analytics.report(view, index, {"map50": 0.55, "precision": 0.75})

        self.assertIsNone(report["check"])
        self.assertEqual(report["ap_label"], "mAP@0.30")
        self.assertTrue(report["iou_what_if"])
        self.assertFalse(report["at_default_iou"])
        self.assertEqual(dict(report["frame_metrics"])["map50"], "mAP@0.30")

    def test_the_report_scores_at_a_confidence_cut(self):
        table, index = self.load()
        cut = min(1.0, table.score_threshold + 0.3)

        at_eval = tag_analytics.report(table, index, {"map50": 0.55})
        moved = tag_analytics.report(table, index, {"map50": 0.55}, cut)

        self.assertTrue(at_eval["at_eval_cut"])
        self.assertFalse(moved["at_eval_cut"])
        self.assertAlmostEqual(moved["score_cut"], cut)
        self.assertIsNone(moved["check"])
        mask = np.ones(table.num_images, dtype=bool)
        self.assertEqual(moved["overall"],
                         tag_analytics.image_slice_metrics(table, mask, cut))
        # Rows and their baseline move together, so deltas stay comparable.
        breakdown = moved["breakdowns"][0]
        expected = tag_analytics.tag_breakdown(
            table, index, index.tag(breakdown["name"]), cut)
        self.assertEqual(breakdown["rows"], expected["rows"])

    def test_views_are_reused_and_capped(self):
        table, _index = self.load()
        first = tag_analytics.at_iou(table, 0.3)
        self.assertIs(tag_analytics.at_iou(table, 0.3), first)
        for value in (0.35, 0.4, 0.45, 0.55, 0.6):
            tag_analytics.at_iou(table, value)
        self.assertLessEqual(len(table.cache["iou_views"]), 4)
        self.assertIsNot(tag_analytics.at_iou(table, 0.3), first)

    def test_out_of_range_iou_is_clamped(self):
        table, _index = self.load()
        self.assertEqual(tag_analytics.at_iou(table, 0.0001).primary_iou,
                         tag_analytics.MIN_MATCH_IOU)
        self.assertEqual(tag_analytics.at_iou(table, 0.999).primary_iou,
                         tag_analytics.MAX_MATCH_IOU)


def _dense_curve_stats(scores, ious, gts, gt_count, threshold, score_cut):
    """The cumulative-sum curve ``_curve_stats`` used to compute, kept as the
    reference its sparse version has to reproduce float for float."""
    if scores.size == 0:
        return {"ap": 0.0, "precision": 0.0, "recall": 0.0}
    tp = tag_analytics._true_positives(ious, gts, threshold)
    tp_cum, fp_cum = np.cumsum(tp), np.cumsum(1.0 - tp)
    precision_curve = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)
    recall_curve = tp_cum / max(gt_count, 1)
    cut = int(np.count_nonzero(scores >= score_cut))
    precision = float(precision_curve[cut - 1]) if cut else 0.0
    recall = float(recall_curve[cut - 1]) if cut and gt_count > 0 else 0.0
    ap = (tag_analytics._average_precision(recall_curve, precision_curve)
          if gt_count > 0 else 0.0)
    return {"ap": ap, "precision": precision, "recall": recall}


class SparseCurveTests(TestCase):
    def test_the_sparse_curve_is_the_dense_one_exactly(self):
        rng = np.random.default_rng(7)
        for _ in range(3000):
            n, gt_count = int(rng.integers(0, 200)), int(rng.integers(0, 40))
            scores = np.sort(rng.random(n))[::-1]
            ious = np.minimum(rng.random(n) * rng.choice([0.6, 1.0, 1.5]), 1.0)
            gts = rng.integers(-1, max(gt_count, 1), n)
            threshold = float(rng.choice([0.3, 0.5, 0.75, 0.95]))
            cut = float(rng.random())
            self.assertEqual(
                tag_analytics._curve_stats(scores, ious, gts, gt_count, threshold, cut),
                _dense_curve_stats(scores, ious, gts, gt_count, threshold, cut))


class CodedFrameTagTests(TagAnalyticsSetup):
    """A video eval's clip tag: one code per frame instead of a sidecar entry
    per frame, held coded and scored off grouped rows."""

    def _coded(self):
        table, plain = self.load()
        codes = np.array([0, 1, 0, -1], dtype=np.int32)
        tags = {"tags": [{"name": "clip", "scope": "frame", "widget": "radio",
                          "choices": ["a", "b", "c"]}], "images": {}}
        index = tag_analytics.build_tag_index(
            table, tags, frame_codes={"clip": (codes, ["a", "b", "c"])})
        return table, index, codes

    def test_masks_read_like_the_dense_ones(self):
        _table, index, codes = self._coded()
        masks = index.image_masks
        self.assertIsInstance(masks, tag_analytics.MaskTable)
        np.testing.assert_array_equal(masks[("clip", "a")], codes == 0)
        np.testing.assert_array_equal(masks[("clip", tag_analytics.UNANSWERED)], codes < 0)
        self.assertIn(("clip", "c"), masks)
        self.assertFalse(masks[("clip", "c")].any())
        self.assertEqual(tag_analytics.mask_rows(masks, ("clip", "a"), [0, 1, 2]).tolist(),
                         [True, False, True])
        definition = index.tag("clip")
        self.assertEqual((definition.answered, definition.total), (3, 4))
        self.assertEqual(definition.counts["a"], 2)
        self.assertNotIn(("clip", "a"),
                         tag_analytics.without_tags(index, ["clip"]).image_masks)

    def test_a_coded_value_scores_as_its_mask_does(self):
        table, index, _codes = self._coded()
        for value in ("a", "b", "c"):
            fast = tag_analytics.slice_metrics(table, index, [("clip", value)])
            image_mask, gt_mask, _person, _kind = tag_analytics.resolve_clauses(
                table, index, [("clip", value)])
            slow = tag_analytics.image_slice_metrics(table, image_mask)
            slow["boxes"] = tag_analytics.gt_slice_metrics(table, gt_mask)
            self.assertEqual(json.dumps(fast, sort_keys=True), json.dumps(slow, sort_keys=True))

    def test_the_index_survives_a_pickle(self):
        import pickle

        table, index, codes = self._coded()
        tag_analytics.slice_metrics(table, index, [("clip", "a")])  # fills the row groups
        again = pickle.loads(pickle.dumps(index))
        np.testing.assert_array_equal(again.image_masks[("clip", "b")], codes == 1)
