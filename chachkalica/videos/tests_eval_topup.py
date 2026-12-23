"""Topping up a video eval with clips added to its test set
(``videos.services.eval_topup``)."""

from unittest import mock

from django.contrib.admin.helpers import ACTION_CHECKBOX_NAME
from django.contrib.auth import get_user_model
from django.urls import reverse

from videos import jobs
from videos.models import VideoEvalRun
from videos.services import eval_topup, video_eval, video_matches
from videos.tests_video_eval import VideoEvalBase, _box


class TopUpTests(VideoEvalBase):
    def _finished(self, videos, **fields):
        run = self._run(videos, frame_stride=1, **fields)
        with mock.patch("training.services.runner.predict_image",
                        return_value={"boxes": [_box("gun", 0.9)]}):
            jobs.run_video_eval(run.pk)
        run.refresh_from_db()
        self.assertEqual(run.status, VideoEvalRun.OK)
        return run

    def test_a_run_is_current_until_its_set_gains_a_clip(self):
        first = self._video("a")
        run = self._finished([first])
        self.assertIsNone(eval_topup.staleness(run))

        second = self._video("b")
        run.test_set.videos.add(second)
        self.assertEqual(eval_topup.staleness(run), {"added": [second.pk], "negatives": []})
        self.assertIn("1 new clip", eval_topup.describe(eval_topup.staleness(run)))

    def test_top_up_scores_only_the_new_clip_and_keeps_the_rest(self):
        first = self._video("a")
        run = self._finished([first])
        before = video_eval.predictions_path(run, first.pk).read_text()
        second = self._video("b", frames=12)
        run.test_set.videos.add(second)

        done = eval_topup.top_up(run)
        self.assertTrue(done["needs_scoring"])
        self.assertEqual(set(run.videos.values_list("pk", flat=True)), {first.pk, second.pk})
        with mock.patch("training.services.runner.predict_image",
                        return_value={"boxes": []}) as predict:
            jobs.run_video_eval(run.pk, resume=True)

        self.assertEqual(predict.call_count, 12)  # the new clip only
        self.assertEqual(video_eval.predictions_path(run, first.pk).read_text(), before)
        run.refresh_from_db()
        self.assertEqual(run.status, VideoEvalRun.OK)
        self.assertEqual(set(run.results), {str(first.pk), str(second.pk)})
        self.assertEqual(run.frames_processed, 24)
        self.assertEqual(run.frames_total, 24)
        self.assertIsNone(eval_topup.staleness(run))

    def test_new_negative_clip_joins_the_runs_negatives(self):
        first = self._video("a")
        run = self._finished([first])
        neg = self._video("n")
        run.test_set.videos.add(neg)
        run.test_set.negative_videos.add(neg)
        eval_topup.top_up(run)
        self.assertEqual(list(run.negative_videos.values_list("pk", flat=True)), [neg.pk])
        with mock.patch("training.services.runner.predict_image",
                        return_value={"boxes": []}):
            jobs.run_video_eval(run.pk, resume=True)
        run.refresh_from_db()
        self.assertTrue(run.results[str(neg.pk)]["negative"])
        self.assertFalse(run.results[str(first.pk)]["negative"])

    def test_a_changed_negative_mark_is_applied_without_scoring(self):
        first = self._video("a")
        run = self._finished([first])
        table = video_matches.scoring_dir(run, "someone") / video_matches.MATCH_TABLE_NAME
        table.parent.mkdir(parents=True)
        table.write_text("{}")
        finished = run.finished_at
        run.test_set.negative_videos.add(first)
        self.assertEqual(eval_topup.staleness(run)["negatives"], [first.pk])

        done = eval_topup.top_up(run)
        self.assertFalse(done["needs_scoring"])
        run.refresh_from_db()
        self.assertTrue(run.results[str(first.pk)]["negative"])
        self.assertEqual(list(run.negative_videos.values_list("pk", flat=True)), [first.pk])
        self.assertFalse(table.exists())  # rebuilt against the new mark
        self.assertGreater(run.finished_at, finished)  # cache keys move on
        self.assertIsNone(eval_topup.staleness(run))

    def test_clips_removed_from_the_set_stay_in_the_run(self):
        first, second = self._video("a"), self._video("b")
        run = self._finished([first, second])
        run.test_set.videos.remove(second)
        self.assertIsNone(eval_topup.staleness(run))
        self.assertEqual(eval_topup.topup_problem(run), "it already covers its test set")

    def test_running_runs_are_not_topped_up(self):
        run = self._run([self._video("a")])
        run.test_set.videos.add(self._video("b"))
        self.assertEqual(eval_topup.topup_problem(run), "it is queued")


class TopUpAdminTests(VideoEvalBase):
    def setUp(self):
        super().setUp()
        self.admin_user = get_user_model().objects.create_superuser("admin", "a@x.y", "pw")
        self.client.force_login(self.admin_user)

    def _finished(self, videos):
        run = self._run(videos, frame_stride=1)
        with mock.patch("training.services.runner.predict_image",
                        return_value={"boxes": []}):
            jobs.run_video_eval(run.pk)
        run.refresh_from_db()
        return run

    def test_add_to_test_set_then_top_up_from_the_set(self):
        first = self._video("a")
        run = self._finished([first])
        new = self._video("b")
        response = self.client.post(reverse("admin:videos_video_changelist"), {
            "action": "add_to_test_set", ACTION_CHECKBOX_NAME: [new.pk],
            "apply": "1", "test_set": run.test_set_id}, follow=True)
        self.assertContains(response, "1 finished eval(s) of the set are now stale")
        self.assertIn(new, run.test_set.videos.all())

        with mock.patch("videos.admin._queue") as queue:
            self.client.post(reverse("admin:videos_videotestset_changelist"), {
                "action": "top_up_evals", ACTION_CHECKBOX_NAME: [run.test_set_id]})
        queue.return_value.enqueue.assert_called_once()
        args, kwargs = queue.return_value.enqueue.call_args
        self.assertEqual(args, (jobs.run_video_eval, run.pk))
        self.assertTrue(kwargs["resume"])
        run.refresh_from_db()
        self.assertEqual(run.status, VideoEvalRun.QUEUED)
        self.assertIn(new, run.videos.all())

    def test_run_action_skips_current_runs(self):
        run = self._finished([self._video("a")])
        with mock.patch("videos.admin._queue") as queue:
            response = self.client.post(reverse("admin:videos_videoevalrun_changelist"), {
                "action": "top_up_runs", ACTION_CHECKBOX_NAME: [run.pk]}, follow=True)
        queue.return_value.enqueue.assert_not_called()
        self.assertContains(response, "already covers its test set")
