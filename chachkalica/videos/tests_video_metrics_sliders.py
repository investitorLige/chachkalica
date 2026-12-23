"""The video matrix's confidence and IoU sliders: per-confidence alert rules
added to already-scored runs without re-scoring them, and frame metrics
re-scored at another IoU by the metrics worker, never inside web."""

from unittest import mock

from django.contrib.auth import get_user_model

from console import eval_metrics
from videos.models import VideoEvalRun
from videos.tests_video_eval import VideoEvalBase

FOUND = {
    "incidents": 4, "quiet_hours": 2.0, "silent_found": True, "best_recall": 1.0,
    "best": [{"k": 2, "n": 3, "conf": 0.8, "window_s": 1.0, "caught": 2,
              "event_recall": 0.5, "median_latency": 1.2}],
    "fewest": [], "goals": {},
    "by_conf": [
        {"conf": 0.5, "silent": None, "fewest": {"k": 1, "n": 1},
         "under_rate": {"k": 1, "n": 1, "conf": 0.5, "event_recall": 1.0, "median_latency": 0.4,
                        "per_hour": 0.5, "alerts": 9}},
        {"conf": 0.8, "silent": {"k": 2, "n": 3, "conf": 0.8, "event_recall": 0.5,
                                 "median_latency": 1.2, "per_hour": 0.0, "alerts": 2},
         "fewest": None, "under_rate": None},
    ],
}


class SliderBase(VideoEvalBase):
    def setUp(self):
        super().setUp()
        user = get_user_model().objects.create_superuser("vs", "vs@example.com", "pw")
        self.client.force_login(user)
        self.run = self._run([self._video("a")], status=VideoEvalRun.OK,
                             results={"1": {"frames_scored": 4, "frames_with_detection": 1}})
        eval_metrics.cache.clear()

    def _store(self, metrics):
        key = eval_metrics._video_metrics_key(self.run)[0]
        eval_metrics._store_metrics(self.run, key, metrics)
        eval_metrics.cache.clear()


class AlertByConfTests(SliderBase):
    def test_by_conf_is_trimmed_to_what_the_slider_reads(self):
        rows = eval_metrics._alert_by_conf(FOUND)
        self.assertEqual([r["conf"] for r in rows], [0.5, 0.8])
        self.assertIsNone(rows[0]["silent"])
        self.assertEqual(rows[0]["under"]["event_recall"], 1.0)
        self.assertNotIn("alerts", rows[0]["under"])
        self.assertEqual(rows[1]["silent"]["median_latency"], 1.2)

    def test_old_scores_are_served_and_backfilled_in_the_worker(self):
        self._store({"incidents": 4, "silent_recall": 0.5})
        with mock.patch("django_rq.get_queue") as get_queue:
            r = self.client.get(f"/api/video-evals/{self.run.pk}/metrics")
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(body["silent_recall"], 0.5)
        self.assertTrue(body["alert_by_conf_pending"])
        enqueue = get_queue.return_value.enqueue
        self.assertEqual(enqueue.call_args.kwargs["job_id"], f"video-alertconf-{self.run.pk}")

    def test_backfill_keeps_the_scores_and_their_key(self):
        self._store({"incidents": 4, "silent_recall": 0.5})
        with mock.patch("videos.services.video_analytics.search_rules", return_value=FOUND):
            eval_metrics.score_video_alert_conf(self.run.pk)
        eval_metrics.cache.clear()
        stored = eval_metrics.stored_video_metrics(self.run)
        self.assertEqual(stored["silent_recall"], 0.5)
        self.assertEqual(len(stored["alert_by_conf"]), 2)
        with mock.patch("django_rq.get_queue") as get_queue:
            body = self.client.get(f"/api/video-evals/{self.run.pk}/metrics").json()
        self.assertNotIn("alert_by_conf_pending", body)
        get_queue.assert_not_called()


class AtIouTests(SliderBase):
    def _get(self, iou="0.3"):
        return self.client.get(f"/api/video-evals/{self.run.pk}/at-iou?iou={iou}")

    def test_unscored_run_queues_its_whole_score_first(self):
        with mock.patch("django_rq.get_queue") as get_queue:
            r = self._get()
        self.assertEqual(r.status_code, 202)
        enqueue = get_queue.return_value.enqueue
        self.assertEqual(enqueue.call_args.kwargs["job_id"], f"video-metrics-{self.run.pk}")

    def test_new_iou_is_queued_not_scored_in_web(self):
        self._store({"annotator": "ann", "map50": 0.4, "silent_recall": 0.5})
        with mock.patch("django_rq.get_queue") as get_queue, \
                mock.patch.object(eval_metrics, "table_metrics") as score:
            r = self._get()
        self.assertEqual(r.status_code, 202)
        score.assert_not_called()
        enqueue = get_queue.return_value.enqueue
        self.assertEqual(enqueue.call_args.kwargs["job_id"], f"video-iou-{self.run.pk}-0_30")
        self.assertEqual(enqueue.call_args.args[1:], (self.run.pk, 0.3))

    def test_scored_iou_overlays_frame_metrics_and_keeps_alerts(self):
        self._store({"annotator": "ann", "map50": 0.4, "silent_recall": 0.5})
        frame = {"map50": 0.2, "images": 10, "precision": 0.7}
        with mock.patch.object(eval_metrics, "_video_metrics_key",
                               return_value=(eval_metrics._video_metrics_key(self.run)[0], None, [], "ann")), \
                mock.patch("videos.services.video_matches.ensure"), \
                mock.patch("training.services.tag_analytics.load_table"), \
                mock.patch("training.services.tag_analytics.at_iou") as at_iou, \
                mock.patch.object(eval_metrics, "table_metrics", return_value=frame):
            at_iou.return_value.num_images = 10
            eval_metrics.score_video_at_iou(self.run.pk, 0.3)
        eval_metrics.cache.clear()  # a fresh web process: only the files are left
        body = self._get().json()
        self.assertEqual(body["metrics"]["map50"], 0.2)
        self.assertEqual(body["metrics"]["frames"], 10)
        self.assertEqual(body["metrics"]["silent_recall"], 0.5)
        self.assertEqual(body["iou"], 0.3)

    def test_vlm_run_has_no_boxes_to_rematch(self):
        self._store({"annotator": "ann", "per_frame": True, "map50": 0.5})
        with mock.patch("django_rq.get_queue") as get_queue:
            body = self._get().json()
        self.assertEqual(body["metrics"]["map50"], 0.5)
        get_queue.assert_not_called()


GRID = {"confs": [0.5, 0.8], "max_n": 3, "gap": 0.0, "quiet_hours": 2.0, "incidents": 4,
        "rows": [[0.5, 2, 3, 3, 4, 0.6, 5.0, 7], [0.8, 2, 3, 0, 2, 1.2, 0.0, 2],
                 [0.5, 1, 1, 9, 4, 0.4, 20.0, 13], [0.8, 1, 1, 1, 3, 0.5, 1.0, 4]]}


class AtRuleTests(SliderBase):
    def _get(self, k=2, n=3):
        return self.client.get(f"/api/video-evals/{self.run.pk}/at-rule?k={k}&n={n}")

    def test_unscored_run_queues_its_whole_score_first(self):
        with mock.patch("django_rq.get_queue") as get_queue:
            r = self._get()
        self.assertEqual(r.status_code, 202)
        self.assertEqual(get_queue.return_value.enqueue.call_args.kwargs["job_id"], f"video-metrics-{self.run.pk}")

    def test_run_scored_before_the_grid_is_searched_again_in_the_worker(self):
        self._store({"incidents": 4, "silent_recall": 0.5, "alert_by_conf": []})
        with mock.patch("django_rq.get_queue") as get_queue, \
                mock.patch("videos.services.video_analytics.search_rules") as search:
            r = self._get()
        self.assertEqual(r.status_code, 202)
        search.assert_not_called()
        self.assertEqual(get_queue.return_value.enqueue.call_args.kwargs["job_id"], f"video-alertgrid-{self.run.pk}")
        # Cheap: ahead of the long whole-run and IoU scores.
        self.assertTrue(get_queue.return_value.enqueue.call_args.kwargs["at_front"])

    def test_the_rule_is_read_at_every_swept_confidence(self):
        self._store({"incidents": 4, "silent_recall": 0.5, "alert_by_conf": []})
        with mock.patch("videos.services.video_analytics.search_rules", return_value={**FOUND, "grid": GRID}):
            eval_metrics.score_video_alert_grid(self.run.pk)
        eval_metrics.cache.clear()  # a fresh web process: only the files are left
        body = self._get().json()
        self.assertEqual((body["k"], body["n"], body["max_n"]), (2, 3, 3))
        self.assertEqual([e["conf"] for e in body["by_conf"]], [0.5, 0.8])
        low, high = body["by_conf"]
        self.assertEqual((low["event_recall"], low["false_alarms"], low["per_hour"]), (1.0, 3, 1.5))
        self.assertAlmostEqual(low["alert_precision"], 4 / 7, places=4)
        self.assertEqual((high["event_recall"], high["median_latency"], high["false_alarms"]), (0.5, 1.2, 0))
        # The stored scores are kept as they were.
        self.assertEqual(eval_metrics.stored_video_metrics(self.run)["silent_recall"], 0.5)

    def test_a_rule_past_the_search_is_refused(self):
        self._store({"incidents": 4, "alert_by_conf": []})
        key = eval_metrics._video_metrics_key(self.run)[0]
        eval_metrics._store_alert_grid(self.run, key, GRID)
        self.assertIn("up to n = 3", self._get(2, 5).json()["error"])
        self.assertEqual(self._get(3, 2).status_code, 400)


    def test_max_n_picks_the_best_rule_at_each_confidence(self):
        self._store({"incidents": 4, "alert_by_conf": []})
        key = eval_metrics._video_metrics_key(self.run)[0]
        eval_metrics._store_alert_grid(self.run, key, GRID)

        def by_conf(cap):
            body = self.client.get(f"/api/video-evals/{self.run.pk}/at-rule?max_n={cap}").json()
            return body["k"], body["n"], [(e["conf"], e["k"], e["n"], e["caught"], e["false_alarms"])
                                          for e in body["by_conf"]]

        # n ≤ 3: fewest false alarms first (0.5: 2/3 raises 3, 1/1 raises 9), then most caught.
        self.assertEqual(by_conf(3), (None, 3, [(0.5, 2, 3, 4, 3), (0.8, 2, 3, 2, 0)]))
        # n ≤ 1: only 1/1 is left.
        self.assertEqual(by_conf(1), (None, 1, [(0.5, 1, 1, 4, 9), (0.8, 1, 1, 3, 1)]))
        # Past the search: capped at the grid's own max n.
        self.assertEqual(by_conf(9)[1], 3)
        self.assertEqual(self.client.get(f"/api/video-evals/{self.run.pk}/at-rule?max_n=0").status_code, 400)

    def test_share_goals_under_the_rule(self):
        self._store({"incidents": 4, "alert_by_conf": []})
        key = eval_metrics._video_metrics_key(self.run)[0]
        eval_metrics._store_alert_grid(self.run, key, GRID)
        # Only 2/3 @0.8 raises no false alarm; 1/1 is 25% false at best.
        share = self.client.get(f"/api/video-evals/{self.run.pk}/at-rule?max_n=3").json()["at_share"]
        self.assertEqual({p: (e["k"], e["n"], e["conf"], e["caught"]) for p, e in share.items()},
                         {"5": (2, 3, 0.8, 2), "10": (2, 3, 0.8, 2)})
        self.assertEqual(self._get(1, 1).json()["at_share"], {"5": None, "10": None})
        # A looser share takes the rule that catches more.
        best = eval_metrics.best_under_share(GRID, 0.30)
        self.assertEqual((best["k"], best["n"], best["conf"], best["caught"]), (1, 1, 0.8, 3))


class AtFaRateTests(SliderBase):
    def _get(self, per_hour):
        return self.client.get(f"/api/video-evals/{self.run.pk}/at-fa-rate?per_hour={per_hour}")

    def test_unscored_run_queues_its_whole_score_first(self):
        with mock.patch("django_rq.get_queue") as get_queue:
            r = self._get(1)
        self.assertEqual(r.status_code, 202)
        self.assertEqual(get_queue.return_value.enqueue.call_args.kwargs["job_id"], f"video-metrics-{self.run.pk}")

    def test_most_caught_under_the_rate_over_every_rule_and_confidence(self):
        self._store({"incidents": 4, "alert_by_conf": []})
        key = eval_metrics._video_metrics_key(self.run)[0]
        eval_metrics._store_alert_grid(self.run, key, GRID)

        def best(per_hour):
            b = self._get(per_hour).json()["best"]
            return b and (b["k"], b["n"], b["conf"], b["caught"], b["false_alarms"])

        # 2 quiet hours: 0/h → silent only; 0.5/h → ≤ 1 false alarm; 1.5/h → ≤ 3.
        self.assertEqual(best(0), (2, 3, 0.8, 2, 0))
        self.assertEqual(best(0.5), (1, 1, 0.8, 3, 1))
        self.assertEqual(best(1.5), (2, 3, 0.5, 4, 3))
        # Both catch all 4: the faster one wins.
        body = self._get(5).json()
        self.assertEqual((body["best"]["k"], body["best"]["n"], body["best"]["median_latency"]), (1, 1, 0.4))
        self.assertEqual((body["best"]["event_recall"], body["best"]["per_hour"]), (1.0, 4.5))

    def test_nothing_under_the_rate(self):
        self._store({"incidents": 4, "alert_by_conf": []})
        key = eval_metrics._video_metrics_key(self.run)[0]
        eval_metrics._store_alert_grid(self.run, key, {**GRID, "rows": [r for r in GRID["rows"] if r[3]]})
        self.assertIsNone(self._get(0).json()["best"])
        self.assertEqual(self._get("x").status_code, 400)
        self.assertEqual(self._get(-1).status_code, 400)

    def test_a_picked_rule_or_confidence_pins_that_part_of_the_search(self):
        self._store({"incidents": 4, "alert_by_conf": []})
        key = eval_metrics._video_metrics_key(self.run)[0]
        eval_metrics._store_alert_grid(self.run, key, GRID)

        def best(qs):
            b = self.client.get(f"/api/video-evals/{self.run.pk}/at-fa-rate?per_hour=1.5&{qs}").json()["best"]
            return b and (b["k"], b["n"], b["conf"], b["caught"], b["over"])

        # Rule pinned: its best confidence under 3 false alarms.
        self.assertEqual(best("k=1&n=1"), (1, 1, 0.8, 3, False))
        # Confidence pinned (0.52 → the 0.5 step): its best rule under the rate.
        self.assertEqual(best("conf=0.52"), (2, 3, 0.5, 4, False))
        # Both pinned: that setting, even over the rate.
        self.assertEqual(best("k=1&n=1&conf=0.5"), (1, 1, 0.5, 4, True))
        self.assertIn("up to n = 3", self.client.get(
            f"/api/video-evals/{self.run.pk}/at-fa-rate?per_hour=1&k=2&n=5").json()["error"])
        # n ≤ 1: only 1/1 is searched, at its best confidence under the rate.
        self.assertEqual(best("max_n=1"), (1, 1, 0.8, 3, False))
        body = self.client.get(f"/api/video-evals/{self.run.pk}/at-fa-rate?per_hour=1.5&max_n=1").json()
        self.assertEqual(body["rule"], {"k": None, "n": 1})
        # Pinned to the 0.5 step, no rule fits at 0/h.
        self.assertIsNone(self.client.get(
            f"/api/video-evals/{self.run.pk}/at-fa-rate?per_hour=0&conf=0.5").json()["best"])


TRACK_GRID = {**GRID, "rows": [[0.5, 2, 3, 0, 3, 0.9, 0.0, 3], [0.8, 2, 3, 0, 1, 1.5, 0.0, 1],
                               [0.5, 1, 1, 2, 4, 0.4, 3.0, 6], [0.8, 1, 1, 0, 2, 0.5, 0.0, 2]]}


class PerTrackMatrixTests(SliderBase):
    """The matrix's count toggle: ``?count=tracks`` reads a second grid,
    searched per tracked object, on DeepStream runs only."""

    def _get(self, path):
        return self.client.get(f"/api/video-evals/{self.run.pk}/{path}")

    def test_a_trainer_run_is_refused_per_track_without_queueing(self):
        self._store({"incidents": 4, "alert_by_conf": []})
        with mock.patch("django_rq.get_queue") as get_queue:
            rule = self._get("at-rule?k=2&n=3&count=tracks").json()
            fa = self._get("at-fa-rate?per_hour=1&count=tracks").json()
        self.assertIn("no tracker ids", rule["error"])
        self.assertTrue(rule["untracked"])
        self.assertIn("no tracker ids", fa["error"])
        get_queue.assert_not_called()

    def test_the_tracked_grid_is_queued_apart_and_kept_apart(self):
        self.run.backend = VideoEvalRun.DEEPSTREAM
        self.run.save()
        self._store({"incidents": 4, "silent_recall": 0.5, "alert_by_conf": []})
        key = eval_metrics._video_metrics_key(self.run)[0]
        eval_metrics._store_alert_grid(self.run, key, GRID)
        with mock.patch("django_rq.get_queue") as get_queue:
            r = self._get("at-rule?k=2&n=3&count=tracks")
        self.assertEqual(r.status_code, 202)
        enqueue = get_queue.return_value.enqueue
        self.assertEqual(enqueue.call_args.kwargs["job_id"], f"video-alertgrid-{self.run.pk}-tracks")
        self.assertEqual(enqueue.call_args.args[1:], (self.run.pk, True))

        with mock.patch("videos.services.video_analytics.search_rules",
                        return_value={**FOUND, "grid": TRACK_GRID}) as search:
            eval_metrics.score_video_alert_grid(self.run.pk, True)
        self.assertTrue(search.call_args.args[1].per_track)
        eval_metrics.cache.clear()
        tracked = self._get("at-rule?k=2&n=3&count=tracks").json()
        framed = self._get("at-rule?k=2&n=3").json()
        self.assertTrue(tracked["per_track"])
        self.assertFalse(framed["per_track"])
        self.assertEqual([e["false_alarms"] for e in tracked["by_conf"]], [0, 0])
        self.assertEqual([e["false_alarms"] for e in framed["by_conf"]], [3, 0])
        best = self._get("at-fa-rate?per_hour=1&count=tracks").json()["best"]
        self.assertEqual((best["k"], best["n"], best["conf"], best["caught"]), (1, 1, 0.5, 4))
        # The run's own (per-frame) scores are untouched.
        self.assertEqual(eval_metrics.stored_video_metrics(self.run)["silent_recall"], 0.5)
