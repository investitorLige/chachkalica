"""Video eval metrics are scored by the metrics worker, never inside web, and
the auto-resume watcher restarts after a kill that left its key behind."""

from unittest import mock

from django.contrib.auth import get_user_model

from console import eval_metrics
from videos.models import VideoEvalRun
from videos.services import recovery
from videos.tests_video_eval import VideoEvalBase


class VideoMetricsStoreTests(VideoEvalBase):
    def setUp(self):
        super().setUp()
        user = get_user_model().objects.create_superuser("vm", "vm@example.com", "pw")
        self.client.force_login(user)
        self.run = self._run([self._video("a")], status=VideoEvalRun.OK,
                             results={"1": {"frames_scored": 4, "frames_with_detection": 1}})
        returns = {"_frame_metrics": {"_frame_metrics": 1}, "_alert_metrics": ({"_alert_metrics": 1}, None)}
        for name, value in returns.items():
            patcher = mock.patch.object(eval_metrics, name, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)
        eval_metrics.cache.clear()

    def _get(self):
        return self.client.get(f"/api/video-evals/{self.run.pk}/metrics")

    def test_unscored_run_is_queued_not_scored_in_web(self):
        with mock.patch("django_rq.get_queue") as get_queue, \
                mock.patch.object(eval_metrics, "video_metrics") as score:
            response = self._get()
        self.assertEqual(response.status_code, 202)
        self.assertTrue(response.json()["pending"])
        score.assert_not_called()
        get_queue.assert_called_with(eval_metrics.METRICS_QUEUE)
        enqueue = get_queue.return_value.enqueue
        enqueue.assert_called_once()
        self.assertEqual(enqueue.call_args.kwargs["job_id"], f"video-metrics-{self.run.pk}")

    def test_the_matrix_reads_stored_scores_only(self):
        # ?score=0 (the matrix): an unscored run is reported, not queued, so
        # opening the page pulls no prediction files off the data machine.
        with mock.patch.object(eval_metrics, "_job_active", return_value=False), \
                mock.patch("django_rq.get_queue") as get_queue:
            response = self.client.get(f"/api/video-evals/{self.run.pk}/metrics?score=0")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"unscored": True})
        get_queue.return_value.enqueue.assert_not_called()

    def test_the_matrix_polls_a_run_already_being_scored(self):
        with mock.patch.object(eval_metrics, "_job_active", return_value=True), \
                mock.patch("django_rq.get_queue"):
            response = self.client.get(f"/api/video-evals/{self.run.pk}/metrics?score=0")
        self.assertEqual(response.status_code, 202)
        self.assertTrue(response.json()["pending"])

    def test_scored_run_is_read_back_from_disk(self):
        eval_metrics.score_video_eval(self.run.pk)
        self.assertTrue(eval_metrics._metrics_path(self.run).is_file())
        eval_metrics.cache.clear()  # a fresh web process: only the file is left
        with mock.patch("django_rq.get_queue") as get_queue:
            response = self._get()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["_alert_metrics"], 1)
        get_queue.assert_not_called()

    def test_stale_file_is_not_served(self):
        eval_metrics.score_video_eval(self.run.pk)
        eval_metrics.cache.clear()
        with mock.patch.object(eval_metrics, "_video_metrics_key",
                               return_value=("other-key", None, [], None)):
            self.assertIsNone(eval_metrics.stored_video_metrics(self.run))


class WatcherRestartTests(VideoEvalBase):
    def _queue(self, scheduled=(), queued=()):
        queue = mock.MagicMock()
        queue.get_job_ids.return_value = list(queued)
        jobs = {i: mock.Mock(func_name=recovery.WATCH_JOB) for i in [*scheduled, *queued]}
        queue.job_class.fetch_many.side_effect = lambda ids, connection: [jobs.get(i) for i in ids]
        registry = mock.patch("rq.registry.ScheduledJobRegistry")
        reg = registry.start()
        self.addCleanup(registry.stop)
        reg.return_value.get_job_ids.return_value = list(scheduled)
        return queue

    def test_stale_key_without_a_scheduled_sweep_restarts_the_chain(self):
        queue = self._queue()
        queue.connection.set.return_value = True  # the key was cleared, so nx wins
        with mock.patch.object(recovery, "_queue", return_value=queue):
            recovery.ensure_watching()
        queue.connection.delete.assert_called_once_with(recovery.WATCH_KEY)
        queue.enqueue_in.assert_called_once()

    def test_scheduled_sweep_is_left_alone(self):
        queue = self._queue(scheduled=["w1"])
        queue.connection.set.return_value = False
        with mock.patch.object(recovery, "_queue", return_value=queue):
            recovery.ensure_watching()
        queue.connection.delete.assert_not_called()
        queue.enqueue_in.assert_not_called()

    def test_schedule_next_does_not_double_the_chain(self):
        queue = self._queue(scheduled=["w1"])
        recovery.schedule_next(queue)
        queue.enqueue_in.assert_not_called()
