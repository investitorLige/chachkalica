"""The scope bar: narrowing an eval to a section before anything is scored.

Same hand-worked four-image table as ``tests_tag_analytics`` (see ``_table``
there): gt0/gt1 on img0 (occluded no/yes) found at 0.90/0.80, gt2 on img1
(no) missed by a 0.70 box at IoU 0.10, gt3 on img2 (yes) never predicted, gt4
on img3 (untagged) found at 0.30 / IoU 0.60. img0-1 are rain, img2-3 sun.
"""

import numpy as np

from training.services import tag_analytics as ta
from training.tests_tag_analytics import TagAnalyticsSetup, _table_v2


class ScopeParseTests(TagAnalyticsSetup):
    def test_conditions_are_parsed_and_checked_for_shape(self):
        self.assertEqual(ta.parse_scope('[["weather","=","rain"],["x",">","3"]]'),
                         [("weather", "=", "rain"), ("x", ">", 3.0)])
        self.assertEqual(ta.parse_scope(""), [])
        self.assertEqual(ta.parse_scope("[]"), [])
        for bad in ("{", '{"a":1}', '[["a","~","b"]]', '[["a",">","big"]]',
                    '[["a","between",[1]]]', '[["a","in",[]]]', '[["a","="]]'):
            with self.assertRaises(ta.ScopeError, msg=bad):
                ta.parse_scope(bad)


class FrameScopeTests(TagAnalyticsSetup):
    def test_a_frame_condition_is_exactly_the_frame_slice(self):
        table, index = self.load()

        scoped, summary = ta.apply_scope(table, index, [("weather", "=", "rain")])

        whole = ta.image_slice_metrics(scoped, np.ones(scoped.num_images, dtype=bool))
        sliced = ta.slice_metrics(table, index, [("weather", "rain")])
        for key in ("predictions", "gt", "precision", "recall", "map50"):
            self.assertEqual(whole[key], sliced[key], key)
        self.assertEqual(summary["after"]["images"], 2)
        self.assertEqual(summary["ignored_predictions"], 0)

    def test_not_and_one_of(self):
        table, index = self.load()

        _s, not_rain = ta.apply_scope(table, index, [("weather", "!=", "rain")])
        _s, both = ta.apply_scope(table, index, [("weather", "in", ["rain", "sun"])])

        self.assertEqual(not_rain["after"]["images"], 2)
        self.assertEqual(both["after"]["images"], 4)


class BoxScopeTests(TagAnalyticsSetup):
    def test_out_of_scope_boxes_and_the_predictions_on_them_are_ignored(self):
        table, index = self.load()

        scoped, summary = ta.apply_scope(table, index, [("occluded", "=", "yes")])

        # Kept: gt1, gt3. The 0.90 box on gt0 and the 0.30 one on gt4 found
        # out-of-scope boxes and leave; the 0.70 box only grazed gt2 (IoU 0.1),
        # so it stays a false alarm. Every frame stays.
        self.assertEqual(summary["after"], {"images": 4, "gt": 2, "predictions": 2})
        self.assertEqual(summary["ignored_predictions"], 2)
        m = ta.image_slice_metrics(scoped, np.ones(4, dtype=bool))
        self.assertAlmostEqual(m["precision"], 0.5)
        self.assertAlmostEqual(m["recall"], 0.5)
        self.assertAlmostEqual(m["map50"], 0.5)

    def test_box_recall_matches_the_existing_box_slice(self):
        table, index = self.load()
        for value in ("yes", "no"):
            scoped, _summary = ta.apply_scope(table, index, [("occluded", "=", value)])
            boxes = ta.gt_slice_metrics(scoped, np.ones(scoped.num_gt, dtype=bool))
            sliced = ta.slice_metrics(table, index, [("occluded", value)])
            self.assertEqual((boxes["gt"], boxes["found"]), (sliced["gt"], sliced["found"]), value)

    def test_only_frames_with_a_matching_box(self):
        table, index = self.load()

        scoped, summary = ta.apply_scope(table, index, [("occluded", "=", "yes")],
                                         frames_with_match=True)

        # img0 and img2 hold an occluded box; img1's grazing false alarm goes with img1.
        self.assertEqual(scoped.images, ["img0.jpg", "img2.jpg"])
        self.assertTrue(summary["frames_with_match"])
        m = ta.image_slice_metrics(scoped, np.ones(2, dtype=bool))
        self.assertAlmostEqual(m["precision"], 1.0)
        self.assertAlmostEqual(m["recall"], 0.5)

    def test_frame_and_box_conditions_combine(self):
        table, index = self.load()

        scoped, summary = ta.apply_scope(
            table, index, [("weather", "=", "rain"), ("occluded", "=", "no")])

        # Rain frames img0-1; of their boxes, gt0 and gt2 are not occluded.
        self.assertEqual(summary["after"]["images"], 2)
        self.assertEqual(summary["after"]["gt"], 2)


class NumericScopeTests(TagAnalyticsSetup):
    def test_a_measured_tag_scopes_by_its_raw_value(self):
        table, index = self.load(_table_v2())
        options = {o["name"]: o for o in ta.scope_options(index)}
        numeric = [o for o in options.values() if o["numeric"] and o["kind"] == "box"]
        self.assertTrue(numeric, "the v2 table has box extents, so some box measure is numeric")
        tag = numeric[0]
        definition = index.tag(tag["name"])
        cut = float(np.median(definition.raw[definition.raw_valid]))

        _s, above = ta.apply_scope(table, index, [(tag["name"], ">", cut)])
        _s, between = ta.apply_scope(table, index, [(tag["name"], "between", [tag["min"], tag["max"]])])

        expected = int(np.count_nonzero((definition.raw > cut) & definition.raw_valid))
        self.assertEqual(above["after"]["gt"], expected)
        self.assertEqual(between["after"]["gt"], int(np.count_nonzero(definition.raw_valid)))

    def test_a_named_tag_refuses_a_number(self):
        table, index = self.load()
        with self.assertRaises(ta.ScopeError):
            ta.apply_scope(table, index, [("weather", ">", 1.0)])


class ScopeErrorTests(TagAnalyticsSetup):
    def test_unknown_tags_values_and_empty_scopes_are_named(self):
        table, index = self.load()
        for conditions in ([("nope", "=", "x")], [("weather", "=", "snow")],
                           [("weather", "=", "rain"), ("weather", "=", "sun")]):
            with self.assertRaises(ta.ScopeError, msg=conditions):
                ta.apply_scope(table, index, conditions)

    def test_options_cover_frame_and_box_tags(self):
        _table, index = self.load()
        names = {o["name"]: o["kind"] for o in ta.scope_options(index)}
        self.assertEqual(names.get("weather"), "frame")
        self.assertEqual(names.get("occluded"), "box")
