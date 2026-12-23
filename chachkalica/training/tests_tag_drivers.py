"""What drives errors: the regression view of tag analytics.

Most tests here plant an effect in synthetic data and check each section finds
it -- and finds nothing where nothing was planted. The four-image fixtures of
``tests_tag_analytics`` cover the join to a real match table: the outcome per
row must agree with the slice numbers that module already proves.
"""

import json

import numpy as np
from django.test import SimpleTestCase

from training.services import tag_analytics as ta
from training.services import tag_drivers as td
from training.tests_tag_analytics import TagAnalyticsSetup, _table_v2


def _numeric(key, values, valid=None, log=False):
    values = np.asarray(values, dtype=np.float64)
    return td.Feature(key=key, label=key, kind="numeric", raw=values,
                      valid=np.ones(values.size, bool) if valid is None else valid, log=log)


def _design(y, features):
    return td.Design(population="miss", y=np.asarray(y, dtype=np.float64), features=features,
                     rows=len(y), sampled=False, class_name="", score_cut=0.5, iou=0.5,
                     notes=[], skipped=[])


def _planted(n=4000, seed=0):
    """``size`` drives misses hard, ``noise`` not at all, ``mood`` (a category) a bit."""
    rng = np.random.default_rng(seed)
    size = rng.lognormal(mean=-2.3, sigma=0.6, size=n)
    noise = rng.normal(size=n)
    mood = rng.integers(0, 3, size=n)
    eta = -0.5 - 2.0 * (np.log10(size) + 1.0) / 0.26 + 0.6 * (mood == 2)
    y = (rng.random(n) < 1 / (1 + np.exp(-eta))).astype(float)
    features = [_numeric("size", size, log=True), _numeric("noise", noise),
                td.Feature(key="mood", label="mood", kind="categorical",
                           levels=["calm", "fine", "grim"], codes=mood, reference=0)]
    return _design(y, features)


class NumericHelperTests(SimpleTestCase):
    def test_spearman_is_one_for_any_increasing_relation(self):
        x = np.linspace(1, 10, 50)
        self.assertAlmostEqual(td._spearman(x, x ** 3), 1.0)
        self.assertAlmostEqual(td._spearman(x, -np.log(x)), -1.0)

    def test_ties_share_their_average_rank(self):
        np.testing.assert_allclose(td._rank(np.array([3.0, 1.0, 3.0, 2.0])), [2.5, 0, 2.5, 1])

    def test_auc_is_half_for_a_useless_score_and_one_for_a_perfect_one(self):
        y = np.array([0, 0, 1, 1], dtype=float)
        self.assertEqual(td._auc(y, np.array([0.1, 0.2, 0.8, 0.9])), 1.0)
        self.assertEqual(td._auc(y, np.full(4, 0.5)), 0.5)

    def test_chi_square_tail_is_close_to_the_textbook_values(self):
        self.assertAlmostEqual(td._chi2_sf(3.841, 1), 0.05, delta=0.005)
        self.assertAlmostEqual(td._chi2_sf(10.83, 1), 0.001, delta=0.0005)
        self.assertAlmostEqual(td._chi2_sf(7.815, 3), 0.05, delta=0.005)

    def test_logistic_fit_recovers_known_coefficients(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=20000)
        y = (rng.random(x.size) < 1 / (1 + np.exp(-(0.3 + 1.2 * x)))).astype(float)

        beta, covariance, _ = td.fit_logistic(np.column_stack([np.ones(x.size), x]), y)

        np.testing.assert_allclose(beta, [0.3, 1.2], atol=0.06)
        self.assertLess(np.sqrt(covariance[1, 1]), 0.03)

    def test_values_read_in_the_measures_own_units(self):
        self.assertEqual(td.format_value(31.6, "px"), "32 px")
        self.assertEqual(td.format_value(0.066, "fraction"), "6.6%")
        self.assertEqual(td.format_value(2.0), "2")


class TrendTests(SimpleTestCase):
    def test_a_planted_slope_is_called_clear_and_points_the_right_way(self):
        design = _planted()

        result = td.trend(design.feature("size"), design.y, float(design.y.mean()))

        self.assertEqual(result["smooth"]["verdict"], "clear")
        self.assertEqual(result["smooth"]["shape"], "falling")
        self.assertGreater(result["smooth"]["start"], result["smooth"]["end"] + 0.2)

    def test_pure_noise_is_not_called_a_trend(self):
        design = _planted()

        result = td.trend(design.feature("noise"), design.y, float(design.y.mean()))

        self.assertEqual(result["smooth"]["verdict"], "none")

    def test_every_bin_carries_an_interval_around_its_rate(self):
        design = _planted()

        result = td.trend(design.feature("size"), design.y, float(design.y.mean()))

        self.assertEqual(sum(b["n"] for b in result["bins"]), design.y.size)
        for b in result["bins"]:
            self.assertTrue(b["low"] <= b["rate"] <= b["high"])

    def test_two_values_still_get_a_verdict_without_a_curve(self):
        rng = np.random.default_rng(2)
        crowded = rng.integers(1, 3, size=2000).astype(float)
        y = (rng.random(2000) < np.where(crowded == 2, 0.6, 0.35)).astype(float)

        result = td.trend(_numeric("crowding", crowded), y, float(y.mean()))

        self.assertIsNone(result["smooth"])
        self.assertEqual(result["test"]["verdict"], "clear")
        self.assertEqual(result["test"]["shape"], "rising")


class RegressionTests(SimpleTestCase):
    def test_the_planted_driver_leads_and_noise_crosses_one(self):
        result = td.regression(_planted())

        by_feature = {(e["feature"], e["level"]): e for e in result["effects"]}
        size = by_feature[("size", None)]
        self.assertEqual(result["effects"][0]["feature"], "size")
        self.assertLess(size["high"], 1)                 # bigger -> fewer misses
        self.assertGreater(size["rate_from"], size["rate_to"])
        noise = by_feature[("noise", None)]
        self.assertTrue(noise["low"] < 1 < noise["high"])
        self.assertGreater(by_feature[("mood", "grim")]["low"], 1)

    def test_rates_average_every_real_row_moved_to_each_state(self):
        # Brute force the counterfactual: rebuild the design with every row set
        # to "from", then to "to", predict, average. A three-level tag catches
        # a row on one level being handed a second; a half-measured value
        # catches the "not measured" contrast.
        rng = np.random.default_rng(7)
        n = 3000
        size = rng.lognormal(3, 0.6, n)
        valid = rng.random(n) < 0.7
        light = np.where(valid, rng.normal(100, 25, n), 0.0)
        codes = rng.integers(0, 3, n)
        eta = -0.3 - 1.2 * (np.log10(size) - 1.3) + 0.02 * (light - 100) * valid \
            + np.array([0.0, 0.8, -0.6])[codes] + 0.5 * ~valid
        y = (rng.random(n) < 1 / (1 + np.exp(-eta))).astype(float)
        occlusion = td.Feature(key="occlusion", label="occlusion", kind="categorical",
                               levels=["none", "partial", "heavy"], codes=codes,
                               reference=int(np.argmax(np.bincount(codes))))
        features = [_numeric("size", size, log=True), _numeric("light", light, valid=valid),
                    occlusion]
        design = _design(y, features)
        X, columns, scaling = td._matrix(design, features)
        beta, covariance, _ = td.fit_logistic(X, y, l2=1.0)
        effects = td._effects(design, features, X, columns, scaling, beta, covariance)

        def averaged(Xc):
            return float(td._sigmoid(Xc @ beta).mean())

        at = {(c.feature, c.level, c.missing): i for i, c in enumerate(columns, start=1)}
        for level in occlusion.levels:
            if level == occlusion.levels[occlusion.reference]:
                continue
            Xf = X.copy()
            for other in occlusion.levels:
                if (other_key := ("occlusion", other, False)) in at:
                    Xf[:, at[other_key]] = 0.0
            Xt = Xf.copy()
            Xt[:, at[("occlusion", level, False)]] = 1.0
            effect = effects[("occlusion", level, False)]
            self.assertAlmostEqual(effect["rate_from"], averaged(Xf), places=4)
            self.assertAlmostEqual(effect["rate_to"], averaged(Xt), places=4)

        value, flag = at[("light", None, False)], at[("light", None, True)]
        Xf, Xt = X.copy(), X.copy()
        Xf[:, flag] = 0.0
        Xt[:, flag] = 1.0
        Xt[:, value] = scaling["light"][2]
        effect = effects[("light", None, True)]
        self.assertAlmostEqual(effect["rate_from"], averaged(Xf), places=4)
        self.assertAlmostEqual(effect["rate_to"], averaged(Xt), places=4)

        mean, sd, _ = scaling["size"]
        q25, q75 = np.quantile(np.log10(size), [0.25, 0.75])
        Xf, Xt = X.copy(), X.copy()
        Xf[:, at[("size", None, False)]] = (q25 - mean) / sd
        Xt[:, at[("size", None, False)]] = (q75 - mean) / sd
        effect = effects[("size", None, False)]
        self.assertAlmostEqual(effect["rate_from"], averaged(Xf), places=4)
        self.assertAlmostEqual(effect["rate_to"], averaged(Xt), places=4)
        self.assertGreater(effect["rate_from"], effect["rate_to"])

    def test_a_proxy_that_only_rides_on_the_driver_is_flagged(self):
        # ``shadow`` carries no effect of its own: alone it looks strong only
        # because it tracks ``size``. Held next to size it should collapse.
        design = _planted()
        rng = np.random.default_rng(3)
        size = design.feature("size").raw
        shadow = np.log10(size) + rng.normal(scale=0.08, size=size.size)
        design.features.append(_numeric("shadow", shadow))

        result = td.regression(design)

        shadow_row = next(e for e in result["effects"] if e["feature"] == "shadow")
        self.assertTrue(shadow_row["confounded"])
        self.assertLess(shadow_row["alone"]["odds_ratio"], 0.7)

    def test_mostly_unmeasured_measures_stay_out_of_the_joint_model(self):
        design = _planted()
        valid = np.zeros(design.y.size, bool)
        valid[:100] = True
        design.features.append(_numeric("rare", np.arange(design.y.size), valid=valid))

        result = td.regression(design)

        self.assertNotIn("rare", {e["feature"] for e in result["effects"]})
        self.assertEqual(result["left_out"][0]["label"], "rare")


class CurveTests(SimpleTestCase):
    def test_a_hill_survives_adjustment_where_the_straight_line_flattens_it(self):
        rng = np.random.default_rng(11)
        n = 5000
        light = rng.uniform(40, 160, n)
        size = rng.lognormal(3, 0.5, n)
        eta = -0.8 + 1.6 * np.exp(-((light - 100) / 25) ** 2) - 1.0 * (np.log10(size) - 1.3)
        y = (rng.random(n) < 1 / (1 + np.exp(-eta))).astype(float)
        design = _design(y, [_numeric("light", light), _numeric("size", size, log=True)])

        result = td.curves(design)

        by_key = {c["key"]: c for c in result["curves"]}
        hill = by_key["light"]
        self.assertEqual(hill["shape"], "peaks in the middle")
        self.assertLess(hill["p_curved"], 0.001)
        self.assertEqual(hill["verdict"], "clear")
        straight_swing = max(hill["straight"]) - min(hill["straight"])
        self.assertLess(straight_swing, hill["swing"] / 3)   # the straight model misses it
        for rate, low, high in zip(hill["rate"], hill["low"], hill["high"]):
            self.assertTrue(low <= rate <= high)
        self.assertEqual(by_key["size"]["shape"], "falling")

    def test_frames_of_copied_boxes_widen_the_band(self):
        # Five identical boxes per frame are one piece of evidence, not five:
        # counted by frame the band must be about sqrt(5) wider than by box.
        rng = np.random.default_rng(12)
        frames = 800
        light = np.repeat(rng.uniform(40, 160, frames), 5)
        y = np.repeat((rng.random(frames) < 1 / (1 + np.exp(-(light[::5] - 100) / 30))), 5).astype(float)
        by_box = _design(y, [_numeric("light", light)])
        by_frame = _design(y, [_numeric("light", light)])
        by_frame.groups = np.repeat(np.arange(frames), 5)

        def width(result):
            curve = result["curves"][0]
            middle = len(curve["x"]) // 2
            return curve["high"][middle] - curve["low"][middle]

        ratio = width(td.curves(by_frame)) / width(td.curves(by_box))
        self.assertGreater(ratio, 1.8)
        self.assertLess(ratio, 2.8)

    def test_frame_covariance_is_the_model_one_when_every_row_is_its_own_frame(self):
        rng = np.random.default_rng(13)
        X = np.column_stack([np.ones(3000), rng.normal(size=3000)])
        y = (rng.random(3000) < 1 / (1 + np.exp(-(0.3 + 0.8 * X[:, 1])))).astype(float)
        beta, bread, _ = td.fit_logistic(X, y)

        robust = td.frame_covariance(X, y, beta, bread, np.arange(3000))

        np.testing.assert_allclose(np.sqrt(np.diag(robust)), np.sqrt(np.diag(bread)), rtol=0.1)


class ModelTests(SimpleTestCase):
    def test_bootstrap_bands_bracket_the_curve_and_repeat_exactly(self):
        design = _planted(n=2000)
        design.groups = np.arange(2000) // 4
        store = {}
        result = td.boosted(design, store)

        bands = td.booster_bands(design, store)

        self.assertTrue(bands["available"])
        self.assertTrue(bands["by_frame"])
        self.assertEqual(bands["frames"], 500)
        size = next(c for c in result["curves"] if c["feature"] == "size")
        band = bands["curves"]["size"]
        inside = sum(lo - 0.02 <= r <= hi + 0.02 for r, lo, hi in zip(size["rate"], band["low"], band["high"]))
        self.assertGreaterEqual(inside, 0.8 * len(size["rate"]))
        self.assertGreater(band["low"][0], band["high"][-1])   # the fall is outside the noise
        mood = next(c for c in result["curves"] if c["feature"] == "mood")
        self.assertEqual(len(bands["curves"]["mood"]["low"]), len(mood["bars"]))
        self.assertEqual(td.booster_bands(design, store), bands)

    def test_the_model_beats_a_coin_and_leans_on_the_planted_driver(self):
        design = _planted()
        store = {}

        result = td.boosted(design, store)

        self.assertGreater(result["auc"], 0.75)
        self.assertEqual(result["importance"][0]["feature"], "size")
        noise = next(i for i in result["importance"] if i["feature"] == "noise")
        self.assertLess(noise["drop"], 0.02)

    def test_partial_dependence_falls_with_the_driver(self):
        design = _planted()

        result = td.boosted(design, {})

        size = next(c for c in result["curves"] if c["feature"] == "size")
        self.assertGreater(size["rate"][0], size["rate"][-1] + 0.3)

    def test_the_pair_heatmap_has_a_cell_per_grid_point(self):
        design = _planted()
        store = {}
        td.boosted(design, store)

        pair = td.pair_heatmap(design, store, "size", "noise")

        self.assertEqual(len(pair["model"]), len(pair["y"]["values"]))
        self.assertEqual(len(pair["model"][0]), len(pair["x"]["values"]))
        observed = sum(c["n"] for row in pair["observed"]["cells"] for c in row)
        self.assertEqual(observed, design.y.size)

    def test_a_pair_of_one_measure_is_refused(self):
        design = _planted()
        store = {}
        td.boosted(design, store)

        with self.assertRaises(ValueError):
            td.pair_heatmap(design, store, "size", "size")


class RuleTests(SimpleTestCase):
    def test_the_worst_slice_is_small_boxes_and_holds_its_minimum(self):
        result = td.rules(_planted())

        worst = result["leaves"][0]
        self.assertTrue(any(c.startswith("size <") for c in worst["conditions"]))
        self.assertGreater(worst["lift"], 1.5)
        self.assertTrue(all(leaf["n"] >= result["min_leaf"] for leaf in result["leaves"]))
        self.assertEqual(sum(leaf["n"] for leaf in result["leaves"]), result["rows"])

    def test_noise_alone_is_not_carved_into_slices(self):
        rng = np.random.default_rng(4)
        y = (rng.random(3000) < 0.3).astype(float)
        design = _design(y, [_numeric("noise", rng.normal(size=3000))])

        result = td.rules(design)

        self.assertEqual(len(result["leaves"]), 1)

    def test_one_categorical_reads_as_one_condition(self):
        rng = np.random.default_rng(5)
        mood = rng.integers(0, 3, size=3000)
        y = (rng.random(3000) < np.array([0.1, 0.3, 0.7])[mood]).astype(float)
        design = _design(y, [td.Feature(key="mood", label="mood", kind="categorical",
                                        levels=["calm", "fine", "grim"], codes=mood,
                                        reference=0)])

        result = td.rules(design)

        for leaf in result["leaves"]:
            self.assertEqual(len(leaf["conditions"]), 1, leaf["conditions"])


    def test_each_slice_keeps_the_rows_it_counted(self):
        design = _planted()
        store = {}

        result = td.rules(design, store)

        self.assertEqual(len(store["rule_rows"]), len(result["leaves"]))
        for leaf, rows in zip(result["leaves"], store["rule_rows"]):
            self.assertEqual(rows.size, leaf["n"])
            self.assertEqual(int(design.y[rows].sum()), leaf["events"])


class CorrelationTests(SimpleTestCase):
    def test_tangled_measures_are_named(self):
        design = _planted()
        size = design.feature("size").raw
        design.features.append(_numeric("area", size ** 2))

        result = td.correlation(design, "missed")

        self.assertEqual(result["labels"][-1], "missed")
        self.assertIn({"a": "size", "b": "area", "rho": 1.0}, result["tangled"])


class MatchTableTests(TagAnalyticsSetup):
    def test_each_row_is_a_ground_truth_box_and_misses_match_recall(self):
        table, index = self.load(table=_table_v2())

        design = td.build_design(table, index, "miss")

        recall = ta.gt_slice_metrics(table, np.ones(table.num_gt, dtype=bool))["recall"]
        self.assertEqual(design.y.size, table.num_gt)
        self.assertAlmostEqual(1 - design.y.mean(), recall)
        self.assertIn(ta.BOX_SIZE_TAG, {f.key for f in design.features})

    def test_false_alarm_rows_are_the_kept_predictions(self):
        table, index = self.load(table=_table_v2())

        design = td.build_design(table, index, "false_alarm")

        metrics = ta.image_slice_metrics(table, np.ones(table.num_images, dtype=bool))
        self.assertEqual(design.y.size, metrics["predictions"])
        self.assertAlmostEqual(1 - design.y.mean(), metrics["precision"])

    def test_a_tiny_eval_still_returns_a_plain_json_report(self):
        table, index = self.load(table=_table_v2())

        for population in td.POPULATIONS:
            report = td.report(table, index, population)
            json.dumps(report)
            self.assertFalse(report["model"]["available"])

    def test_a_slice_lists_its_boxes_or_predictions(self):
        table, index = self.load(table=_table_v2())
        store = td._stored(table, index, "miss", None)
        design = store["design"]
        store["rule_rows"] = [np.arange(design.y.size)]
        store["report"]["rules"]["leaves"] = [{"conditions": ["everything"]}]

        page = td.rule_members(table, index, "miss", None, 0)

        self.assertEqual(page["kind"], "box")
        self.assertEqual(page["total"], table.num_gt)
        self.assertEqual(page["errors"], int(design.y.sum()))
        with self.assertRaises(ValueError):
            td.rule_members(table, index, "miss", None, 1)

        store = td._stored(table, index, "false_alarm", None)
        store["rule_rows"] = [np.arange(store["design"].y.size)]
        store["report"]["rules"]["leaves"] = [{"conditions": ["everything"]}]
        page = td.rule_members(table, index, "false_alarm", None, 0)

        self.assertEqual(page["kind"], "prediction")
        self.assertEqual(page["errors"], int(store["design"].y.sum()))
        json.dumps(page)


class ImportanceTests(SimpleTestCase):
    def test_a_bucket_that_splits_outcomes_outranks_one_that_does_not(self):
        y = np.array([1.0] * 100 + [0.0] * 100)
        split = [np.arange(200) < 100, np.arange(200) >= 100]
        mixed = [np.arange(200) % 2 == 0, np.arange(200) % 2 == 1]

        self.assertGreater(td._bucket_effect(y, split), 0.8)
        self.assertAlmostEqual(td._bucket_effect(y, mixed), 0.0)

    def test_a_tiny_lucky_bucket_is_pulled_back_towards_the_overall_rate(self):
        y = np.zeros(400)
        y[:200] = 1
        lucky = np.zeros(400, dtype=bool)
        lucky[:5] = True  # five boxes, all missed
        broad = np.arange(400) < 150  # 150 boxes, all missed

        self.assertLess(td._bucket_effect(y, [lucky, ~lucky]),
                        td._bucket_effect(y, [broad, ~broad]))

    def test_no_errors_or_no_successes_rank_nothing(self):
        self.assertEqual(td._bucket_effect(np.zeros(10), [np.ones(10, bool)]), 0.0)
        self.assertEqual(td._bucket_effect(np.ones(10), [np.ones(10, bool)]), 0.0)


class RankTagsTests(TagAnalyticsSetup):
    def test_usable_tags_come_first_in_falling_importance(self):
        table, index = self.load(table=_table_v2())

        scores = td.rank_tags(table, index)

        usable = [d for d in index.tags if d.usable]
        self.assertEqual(index.tags[:len(usable)], usable)
        ranked = [scores[d.name] for d in usable]
        self.assertEqual(ranked, sorted(ranked, reverse=True))

    def test_every_tag_has_a_glossary_entry_under_its_shown_name(self):
        table, index = self.load(table=_table_v2())

        glossary = ta.tag_glossary(index)

        for definition in index.tags:
            if definition.source == "auto":
                self.assertTrue(glossary.get(definition.display), definition.name)
        self.assertIn("class", glossary)
