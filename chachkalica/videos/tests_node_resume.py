"""Node video evals that survive a crash, a lost worker or a resume: only the
clips not finished yet are sent again, and a job still running is adopted."""

import json
from unittest import mock

from training.models import BuildNode
from videos import jobs
from videos.models import VideoEvalRun
from videos.services import recovery
from videos.services import video_eval as ve
from videos.tests_video_eval import VideoEvalBase


def _write_done(run, video_ids, frames=4):
    """What a node leaves after finishing ``video_ids``: one whole file each and
    a progress.json listing them."""
    out = ve.run_dir(run)
    out.mkdir(parents=True, exist_ok=True)
    for vid in video_ids:
        lines = [json.dumps({"kind": "header", "video_id": vid, "fps": 10.0, "stride": 1})]
        lines += [json.dumps({"f": i, "b": [["gun", 0.9, 0.5, 0.5, 0.1, 0.1]]})
                  for i in range(frames)]
        ve.predictions_path(run, vid).write_text("\n".join(lines) + "\n")
    (out / "progress.json").write_text(json.dumps(
        {"videos_done": list(video_ids), "frames_processed": frames * len(video_ids)}))


class FakeNode:
    """The build node, scripted per launch: ``plan`` is a list of
    ``(outcome, clips it finishes)``; outcome is "ok", "crash" or "running"."""

    def __init__(self, run, plan):
        self.run, self.plan = run, list(plan)
        self.sent: list[list[int]] = []
        self.status = {"status": "unknown"}
        self.stops = 0

    def stage(self, node, payload, request_path, request, out):
        self.sent.append([v["id"] for v in request["videos"]])

    def launch(self, run, fn, **kwargs):
        outcome, count = self.plan.pop(0)
        ids = self.sent[-1][:count]
        _write_done(self.run, ids)  # as if pulled back by NodeSync
        self.status = {
            "status": {"ok": "ok", "crash": "error"}.get(outcome, outcome),
            "returncode": -11 if outcome == "crash" else 0,
            "progress": {"videos_done": ids, "frames_processed": 4 * len(ids)},
            "log_tail": "Fatal Python error: Segmentation fault",
        }

    def fetch(self, run):
        return self.status

    def stop(self, run):
        self.stops += 1
        return {}


class NodeResumeTests(VideoEvalBase):
    def setUp(self):
        super().setUp()
        self.node = BuildNode.objects.create(name="n32", base_url="http://n32:8300")
        self.clips = [self._video(name, frames=4) for name in "abc"]
        self.run = self._run(self.clips, frame_stride=1, node=self.node)
        self.ids = [c.pk for c in self.clips]

    def _go(self, fake, *, resume=False):
        sync = mock.MagicMock()
        with mock.patch("training.services.compute.stage_payload", side_effect=fake.stage), \
                mock.patch("training.services.compute.release"), \
                mock.patch("training.services.compute.pull"), \
                mock.patch("training.services.compute.NodeSync", return_value=sync), \
                mock.patch("training.jobs._launch", side_effect=fake.launch), \
                mock.patch("training.services.runner.fetch_video_eval_status",
                           side_effect=fake.fetch), \
                mock.patch("training.services.runner.stop_video_eval", side_effect=fake.stop), \
                mock.patch.object(ve, "NODE_POLL_INTERVAL", 0):
            return ve.run_video_eval(self.run, resume=resume)

    def test_a_crash_relaunches_with_only_the_unfinished_clips(self):
        fake = FakeNode(self.run, [("crash", 1), ("ok", 2)])
        result = self._go(fake)
        self.assertFalse(result["cancelled"])
        self.assertEqual(fake.sent, [self.ids, self.ids[1:]])
        self.run.refresh_from_db()
        self.assertEqual(set(self.run.results), {str(i) for i in self.ids})
        self.assertEqual(self.run.frames_processed, 12)
        self.assertEqual(self.run.last_error, "")

    def test_crashes_without_progress_give_up(self):
        plan = [("crash", 0)] * (ve.NODE_CRASH_RETRIES + 1)
        fake = FakeNode(self.run, plan)
        with self.assertRaisesRegex(RuntimeError, "gave up after"):
            self._go(fake)
        self.assertEqual(len(fake.sent), ve.NODE_CRASH_RETRIES + 1)

    def test_a_crash_that_moved_on_resets_the_count(self):
        plan = [("crash", 0)] * ve.NODE_CRASH_RETRIES + [("crash", 1)] \
            + [("crash", 0)] * (ve.NODE_CRASH_RETRIES - 1) + [("ok", 2)]
        fake = FakeNode(self.run, plan)
        self._go(fake)
        self.run.refresh_from_db()
        self.assertEqual(len(self.run.results), 3)

    def test_an_ordinary_failure_is_not_retried(self):
        fake = FakeNode(self.run, [("crash", 0)])
        original = fake.launch

        def launch(run, fn, **kw):
            original(run, fn, **kw)
            fake.status["returncode"] = 1  # a Python error, not a signal
        fake.launch = launch
        with self.assertRaisesRegex(RuntimeError, "exit code 1"):
            self._go(fake)
        self.assertEqual(len(fake.sent), 1)

    def test_resume_counts_clips_whose_files_came_back(self):
        # The job died on 11-28 with clip a done and pulled, but no summary.
        _write_done(self.run, self.ids[:1])
        fake = FakeNode(self.run, [("ok", 2)])
        self._go(fake, resume=True)
        self.assertEqual(fake.sent, [self.ids[1:]])
        self.run.refresh_from_db()
        self.assertEqual(len(self.run.results), 3)

    def test_resume_adopts_a_job_the_node_is_still_running(self):
        fake = FakeNode(self.run, [])
        _write_done(self.run, self.ids)
        fake.status = {"status": "ok", "progress": {"videos_done": self.ids,
                                                    "frames_processed": 12}}
        calls = iter([{"status": "running"}])
        fake.fetch = lambda run: next(calls, fake.status)
        self._go(fake, resume=True)
        self.assertEqual(fake.sent, [])  # nothing staged or launched
        self.run.refresh_from_db()
        self.assertEqual(len(self.run.results), 3)

    def test_a_fresh_run_stops_a_stale_job_and_ignores_old_files(self):
        _write_done(self.run, self.ids[:2])
        fake = FakeNode(self.run, [("ok", 3)])
        calls = iter([{"status": "running"}])
        original = fake.fetch
        fake.fetch = lambda run: next(calls, None) or original(run)
        self._go(fake)
        self.assertEqual(fake.stops, 1)
        self.assertEqual(fake.sent, [self.ids])


class FrameCountTests(VideoEvalBase):
    def test_frames_in_takes_a_generator(self):
        summaries = [{"frames_scored": 5, "errors": 1}, {"frames_scored": 3}]
        self.assertEqual(ve._frames_in(s for s in summaries), (9, 1))


class RecoveryTests(VideoEvalBase):
    def setUp(self):
        super().setUp()
        self.queue = mock.MagicMock()
        self.queue.connection.incr.return_value = 1
        clip = self._video("a")
        self.run = self._run([clip])

    def _recover(self, live=()):
        with mock.patch.object(recovery, "live_run_ids", return_value=set(live)):
            return recovery.recover(self.queue, recheck=0)

    def test_a_running_row_without_a_job_is_resumed(self):
        VideoEvalRun.objects.filter(pk=self.run.pk).update(status=VideoEvalRun.RUNNING)
        self.assertEqual(self._recover(), [self.run.pk])
        self.queue.enqueue.assert_called_once_with(
            recovery.RUN_JOB, self.run.pk, resume=True,
            job_timeout=jobs.VIDEO_EVAL_JOB_TIMEOUT)
        self.run.refresh_from_db()
        self.assertEqual(self.run.status, VideoEvalRun.QUEUED)

    def test_a_run_with_a_live_job_is_left_alone(self):
        VideoEvalRun.objects.filter(pk=self.run.pk).update(status=VideoEvalRun.RUNNING)
        self.assertEqual(self._recover(live=[self.run.pk]), [])
        self.queue.enqueue.assert_not_called()

    def test_finished_runs_are_never_touched(self):
        VideoEvalRun.objects.filter(pk=self.run.pk).update(status=VideoEvalRun.ERROR)
        self.assertEqual(self._recover(), [])

    def test_an_orphan_that_was_stopping_is_cancelled(self):
        VideoEvalRun.objects.filter(pk=self.run.pk).update(
            status=VideoEvalRun.CANCEL_REQUESTED)
        self._recover()
        self.run.refresh_from_db()
        self.assertEqual(self.run.status, VideoEvalRun.CANCELLED)
        self.queue.enqueue.assert_not_called()

    def test_gives_up_after_the_limit(self):
        VideoEvalRun.objects.filter(pk=self.run.pk).update(status=VideoEvalRun.RUNNING)
        self.queue.connection.incr.return_value = recovery.AUTO_RESUME_LIMIT + 1
        self._recover()
        self.run.refresh_from_db()
        self.assertEqual(self.run.status, VideoEvalRun.ERROR)
        self.queue.enqueue.assert_not_called()

    def test_a_timeout_leaves_the_run_for_the_watcher(self):
        from rq.timeouts import JobTimeoutException

        with mock.patch.object(jobs.video_eval, "run_video_eval",
                               side_effect=JobTimeoutException("12h")):
            with self.assertRaises(JobTimeoutException):
                jobs.run_video_eval(self.run.pk)
        self.run.refresh_from_db()
        self.assertEqual(self.run.status, VideoEvalRun.RUNNING)
