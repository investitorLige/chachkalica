"""Hand-marked incident segments as ground truth for a video eval's alerts."""

import json

from django.contrib.auth import get_user_model
from django.urls import reverse

from videos.models import VideoSegment
from videos.services import video_analytics, video_segments
from videos.services.video_analytics import Rule
from videos.tests_video_matches import VideoMatchBase


class SegmentScoringTests(VideoMatchBase):
    """The fixture's armed clip alerts at 0.5 over 0–0.6 s and 0.9–1.2 s.
    Marked here: one gun incident over 0–0.4 s. The first alert catches it at
    once; the second lands on a quiet stretch and is a false alarm."""

    SEGMENTS = video_segments.SEGMENTS_GT

    def _mark(self, complete=True):
        VideoSegment.objects.create(video=self.armed, label="gun", start=0.0, end=0.4)
        self.armed.incidents_marked = complete
        self.armed.save()

    def test_alerts_scored_against_marked_incidents(self):
        self._mark()
        lab = video_analytics.report(self.run, Rule(conf=0.5), gt=self.SEGMENTS)["labelled"]
        self.assertEqual(lab["kind"], "segments")
        self.assertEqual((lab["incidents"], lab["caught"]), (1, 1))
        self.assertEqual(lab["latency"]["median"], 0.0)
        self.assertEqual(lab["false_alarms"], 1)
        self.assertAlmostEqual(lab["quiet_hours"], 0.8 / 3600, places=7)
        # Negative clip's gun + the late alert on the armed clip.
        self.assertEqual(lab["all_false_alarms"], 2)
        self.assertEqual(lab["tracks"], [])

    def _compare_at_half(self, gt=None):
        out = video_analytics.compare_rules(self.run, [Rule(conf=0.5)], gt=gt)
        return {p["conf"]: p for p in out["variants"][0]["points"]}[0.5]

    def test_false_time_counts_only_false_events(self):
        # 0–0.4 s marked: the first alert (0–0.6 s) catches it, so its 0.2 s
        # overhang is not false; the second (0.9–1.2 s) is false in full.
        negatives = self._compare_at_half()
        self._mark()
        both = self._compare_at_half(self.SEGMENTS)
        self.assertEqual(both["false_alarms"] - negatives["false_alarms"], 1)
        self.assertAlmostEqual(both["false_alert_s"] - negatives["false_alert_s"], 0.3, places=2)

    def test_no_false_events_means_no_false_time(self):
        # Both alerts catch something; each runs past its incident, which
        # used to show as false alerting time beside zero false alarms.
        VideoSegment.objects.create(video=self.armed, label="gun", start=0.0, end=0.4)
        VideoSegment.objects.create(video=self.armed, label="gun", start=0.95, end=1.0)
        self.armed.incidents_marked = True
        self.armed.save()
        negatives = self._compare_at_half()
        both = self._compare_at_half(self.SEGMENTS)
        self.assertEqual(both["false_alarms"], negatives["false_alarms"])
        self.assertAlmostEqual(both["false_alert_s"], negatives["false_alert_s"], places=2)
        self.assertEqual(both["event_recall"], 1.0)

    def test_an_incomplete_clip_is_not_ground_truth(self):
        self._mark(complete=False)
        lab = video_analytics.report(self.run, Rule(conf=0.5), gt=self.SEGMENTS)["labelled"]
        self.assertEqual(lab["clips"], 0)
        self.assertEqual(lab["false_alarms"], 0)

    def test_segments_on_a_negative_clip_are_ignored(self):
        VideoSegment.objects.create(video=self.empty, label="gun", start=0.0, end=0.4)
        self.empty.incidents_marked = True
        self.empty.save()
        lab = video_analytics.report(self.run, Rule(conf=0.5), gt=self.SEGMENTS)["labelled"]
        self.assertEqual(lab["incidents"], 0)
        self.assertEqual(lab["all_false_alarms"], 1)

    def test_class_filter_and_gap_apply(self):
        VideoSegment.objects.create(video=self.armed, label="gun", start=0.0, end=0.2)
        VideoSegment.objects.create(video=self.armed, label="gun", start=0.5, end=0.7)
        VideoSegment.objects.create(video=self.armed, label="knife", start=1.0, end=1.1)
        self.armed.incidents_marked = True
        self.armed.save()
        lab = video_analytics.report(
            self.run, Rule(conf=0.5, gap=0.3, classes=frozenset({"gun"})),
            gt=self.SEGMENTS)["labelled"]
        self.assertEqual(lab["incidents"], 1)   # the two guns merged, the knife filtered

    def test_choice_and_endpoint(self):
        get_user_model().objects.create_superuser("admin", "a@b.co", "pw")
        self.client.login(username="admin", password="pw")
        url = reverse("admin:videos_videoevalrun_analytics_data", args=[self.run.pk])
        self.assertEqual(self.client.get(url, {"gt": self.SEGMENTS}).status_code, 400)
        self._mark()
        body = self.client.get(url, {"gt": self.SEGMENTS}).json()
        self.assertEqual(body["labelled"]["caught"], 1)
        page = self.client.get(reverse("admin:videos_videoevalrun_analytics",
                                       args=[self.run.pk]))
        self.assertContains(page, '<option value="@segments">marked incidents</option>')


    def test_search_goals_agree_with_the_rule_comparison(self):
        # Each goal's best is the brute-force best over compare_rules, which
        # scores one rule at a time with events(); the numbers it reports for
        # a setting are the ones compare_rules gives that setting.
        self._mark()
        max_n = 3
        found = video_analytics.search_rules(self.run, Rule(conf=0.5), gt=self.SEGMENTS,
                                             max_n=max_n, top=10**6,
                                             max_per_hour=4000.0, min_recall=1.0)
        variants, _ = video_analytics.parse_variants(
            ", ".join(f"{k}/{n}" for n in range(1, max_n + 1) for k in range(1, n + 1)),
            Rule(conf=0.5))
        swept = video_analytics.compare_rules(self.run, variants, gt=self.SEGMENTS)
        points = {(v["k"], v["n"], p["conf"]): p for v in swept["variants"] for p in v["points"]}
        hours = swept["variants"][0]["quiet_hours"]
        self.assertTrue(found["has_truth"])
        self.assertEqual(found["incidents"], 1)
        for goal, hits in found["goals"].items():
            for h in hits:
                p = points[(h["k"], h["n"], h["conf"])]
                for key in ("false_alarms", "event_recall", "median_latency"):
                    self.assertEqual(h[key], p[key], (goal, key, h))
                self.assertAlmostEqual(h["false_alert_s"], p["false_alert_s"], places=2)
        recall = lambda p: p["event_recall"] or 0  # noqa: E731
        silent = [p for p in points.values() if p["false_alarms"] == 0]
        top = found["goals"]["silent"][0]
        self.assertEqual(top["false_alarms"], 0)
        self.assertEqual(top["event_recall"], max(recall(p) for p in silent))
        under = [p for p in points.values() if p["false_alarms"] <= 4000.0 * hours]
        self.assertTrue(all(h["false_alarms"] <= 4000.0 * hours for h in found["goals"]["under_rate"]))
        self.assertEqual(found["goals"]["under_rate"][0]["event_recall"], max(recall(p) for p in under))
        caught_all = [p for p in points.values() if recall(p) >= 1.0]
        self.assertTrue(all(h["event_recall"] == 1.0 for h in found["goals"]["least_noise"]))
        self.assertAlmostEqual(found["goals"]["least_noise"][0]["false_alert_s"],
                               min(p["false_alert_s"] for p in caught_all), places=2)
        near = video_analytics.SEARCH_FASTEST_SHARE * max(
            (round(recall(p) * found["incidents"]) for p in silent), default=0)
        fastest = [p["median_latency"] for p in silent if p["median_latency"] is not None
                   and round(recall(p) * found["incidents"]) >= near]
        if fastest:
            self.assertEqual(found["goals"]["fastest"][0]["median_latency"], min(fastest))
            self.assertEqual(found["goals"]["fastest"][0]["false_alarms"], 0)
        else:
            self.assertEqual(found["goals"]["fastest"], [])
        # Alert-precision goals: every hit raises alerts, at most the share of
        # them false, and the first catches the most of any of them.
        for share in video_analytics.SEARCH_FALSE_SHARES:
            hits = found["goals"][f"false_share_{int(round(share * 100))}"]
            for h in hits:
                self.assertGreater(h["alerts"], 0)
                self.assertLessEqual(h["false_alarms"], share * h["alerts"] + 1e-9)
                self.assertEqual(h["alert_precision"],
                                 round((h["alerts"] - h["false_alarms"]) / h["alerts"], 4))
            if hits:
                self.assertEqual(hits[0]["event_recall"], max(recall(h) for h in hits))
        # A silent rule that raises alerts is also within every share.
        if any(h["alerts"] for h in found["goals"]["silent"]):
            self.assertTrue(found["goals"]["false_share_5"])

    def test_goals_that_need_incidents_are_empty_without_truth(self):
        found = video_analytics.search_rules(self.run, Rule(conf=0.5), max_n=2)
        self.assertFalse(found["has_truth"])
        self.assertEqual([found["goals"][g] for g in ("under_rate", "least_noise", "fastest",
                                                      "false_share_5", "false_share_10")],
                         [[], [], [], [], []])
        self.assertEqual(found["goals"]["silent"], found["best"] or found["fewest"])

    def test_best_endpoint(self):
        get_user_model().objects.create_superuser("admin", "a@b.co", "pw")
        self.client.login(username="admin", password="pw")
        self._mark()
        url = reverse("admin:videos_videoevalrun_analytics_best", args=[self.run.pk])
        body = self.client.get(url, {"gt": self.SEGMENTS, "max_n": "3", "max_per_hour": "2",
                                     "min_recall": "0.5"}).json()
        self.assertEqual((body["max_n"], body["max_per_hour"], body["min_recall"]), (3, 2.0, 0.5))
        self.assertEqual(set(body["goals"]), {"silent", "under_rate", "least_noise", "fastest",
                                             "false_share_5", "false_share_10"})
        for bad in ({"min_recall": "2"}, {"max_n": "99"}, {"max_per_hour": "x"}, {"gt": "nobody"}):
            self.assertEqual(self.client.get(url, bad).status_code, 400, bad)


class SegmentParsingTests(VideoMatchBase):
    def test_parse(self):
        clean, error = video_segments.parse(
            [{"label": "gun", "start": "2", "end": 9}, {"label": " knife ", "start": 0, "end": 1}],
            duration=5.0)
        self.assertIsNone(error)
        self.assertEqual([(s["label"], s["start"], s["end"]) for s in clean],
                         [("knife", 0.0, 1.0), ("gun", 2.0, 5.0)])   # sorted, end clamped
        for bad, message in (
                ([{"label": "", "start": 0, "end": 1}], "choose a class"),
                ([{"label": "gun", "start": 2, "end": 1}], "start < end"),
                ([{"label": "gun", "start": "x", "end": 1}], "numbers"),
                ([{"label": "gun", "start": 6, "end": 7}], "after the clip's end"),
                ("nope", "Expected a list")):
            self.assertIn(message, video_segments.parse(bad, duration=5.0)[1])

    def test_class_choices_come_from_test_sets_and_existing_labels(self):
        VideoSegment.objects.create(video=self.armed, label="fight", start=0, end=1)
        self.assertEqual(video_segments.class_choices(self.armed), ["gun", "knife", "fight"])


class SegmentEditorTests(VideoMatchBase):
    def setUp(self):
        super().setUp()
        get_user_model().objects.create_superuser("admin", "a@b.co", "pw")
        self.client.login(username="admin", password="pw")
        self.url = reverse("admin:videos_video_segments", args=[self.armed.pk])

    def _post(self, payload):
        return self.client.post(self.url, json.dumps(payload), content_type="application/json")

    def test_page_renders(self):
        resp = self.client.get(self.url)
        self.assertContains(resp, "Mark incidents")
        self.assertContains(resp, "video_segments.js")
        self.assertContains(resp, '<option value="gun">gun</option>')

    def test_save_replaces_the_set_and_clamps_to_the_clip(self):
        VideoSegment.objects.create(video=self.armed, label="old", start=0, end=0.1)
        resp = self._post({"segments": [{"label": "gun", "start": 0.2, "end": 5}],
                           "complete": True})
        self.assertEqual(resp.status_code, 200)
        (segment,) = VideoSegment.objects.filter(video=self.armed)
        self.assertEqual((segment.label, segment.start, segment.end), ("gun", 0.2, 1.2))
        self.assertEqual(segment.created_by.username, "admin")
        self.armed.refresh_from_db()
        self.assertTrue(self.armed.incidents_marked)

    def test_bad_payload_changes_nothing(self):
        VideoSegment.objects.create(video=self.armed, label="old", start=0, end=0.1)
        resp = self._post({"segments": [{"label": "gun", "start": 1, "end": 0.5}]})
        self.assertEqual(resp.status_code, 400)
        self.assertEqual(VideoSegment.objects.get(video=self.armed).label, "old")
        resp = self.client.post(self.url, "{", content_type="application/json")
        self.assertEqual(resp.status_code, 400)

    def test_video_list_and_change_page(self):
        resp = self.client.get(reverse("admin:videos_video_changelist"))
        self.assertContains(resp, "mark…")
        resp = self.client.get(reverse("admin:videos_video_change", args=[self.armed.pk]))
        self.assertContains(resp, "Incident segments")
        self.assertContains(resp, "incidents_marked")
