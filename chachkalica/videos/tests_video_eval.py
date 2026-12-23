"""Video evals: a model over a video test set, every prediction kept."""

import json
import os
from pathlib import Path
from unittest import mock

import numpy as np
from django.contrib.admin.helpers import ACTION_CHECKBOX_NAME
from django.contrib.auth import get_user_model
from django.urls import reverse

from training.models import TrainedModel
from videos import jobs
from videos.models import Video, VideoEvalRun, VideoTestSet
from videos.services import video_eval
from videos.tests import VideosBase


def _write_clip(path, frames=12, size=(64, 48), fps=10.0):
    """A real, decodable clip: frame i is a flat grey of luma 20·i."""
    import cv2

    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    for i in range(frames):
        writer.write(np.full((size[1], size[0], 3), min(255, 20 * i), dtype=np.uint8))
    writer.release()


def _box(cls, conf):
    return {"class_name": cls, "confidence": conf, "cx": 0.5, "cy": 0.5, "w": 0.2, "h": 0.3}


def _per_frame_batches(payload, image_paths, ts=None):
    """``runner.predict_images`` as the trainer answers it, one frame at a time
    through ``runner.predict_image`` — so a test mocks the per-frame answer and
    the batched loop is still what runs. Like the real endpoint, one failed
    frame fails the whole batch call."""
    from training.services import runner

    return [runner.predict_image({**payload, "image_path": p}).get("boxes") or []
            for p in image_paths]


class VideoEvalBase(VideosBase):
    def setUp(self):
        super().setUp()
        patcher = mock.patch("training.services.runner.predict_images",
                             side_effect=_per_frame_batches)
        self.predict_images = patcher.start()
        self.addCleanup(patcher.stop)
        self.checkpoint = self.root / "best.pt"
        self.checkpoint.write_bytes(b"x")
        self.tm = TrainedModel.objects.create(
            name="m", arch="yolox", checkpoint_path=str(self.checkpoint))

    def _video(self, name, *, negative=False, frames=12):
        """``negative`` clips are marked negative in every set :meth:`_run`
        makes (negative is per test set)."""
        _write_clip(self.root / f"{name}.avi", frames=frames)
        video = Video.objects.create(name=name, filename=f"{name}.avi", status=Video.READY)
        if negative:
            self.__dict__.setdefault("negative_clips", set()).add(video.pk)
        return video

    def _run(self, videos, **fields):
        test_set = VideoTestSet.objects.create(
            name=f"set {VideoTestSet.objects.count()}")
        test_set.videos.set(videos)
        test_set.negative_videos.set(
            [v for v in videos if v.pk in getattr(self, "negative_clips", ())])
        run = VideoEvalRun.objects.create(
            test_set=test_set, test_set_name_snapshot="set",
            **{"model_source": VideoEvalRun.TRAINED, "trained_model": self.tm,
               "score_threshold": 0.5, "prediction_floor": 0.05,
               "frame_stride": 5, **fields})
        run.snapshot_videos(videos, test_set)
        return run


class RunVideoEvalTests(VideoEvalBase):
    def test_scores_strided_frames_and_keeps_boxes_down_to_the_floor(self):
        clip = self._video("clip")
        run = self._run([clip])
        answers = iter([
            {"boxes": [_box("gun", 0.9), _box("gun", 0.1)]},
            {"boxes": []},
            {"boxes": [_box("knife", 0.6)]},
        ])
        with mock.patch("training.services.runner.predict_image",
                        side_effect=lambda payload: next(answers)) as predict:
            result = video_eval.run_video_eval(run)

        self.assertFalse(result["cancelled"])
        # The floor, not the operating threshold, is what the trainer is asked for.
        self.assertEqual(predict.call_args.args[0]["score_threshold"], 0.05)

        header, frames = video_eval.read_predictions(
            video_eval.predictions_path(run, clip.pk))
        self.assertEqual(header["video_id"], clip.pk)
        self.assertEqual(header["stride"], 5)
        self.assertEqual([f["f"] for f in frames], [0, 5, 10])
        self.assertAlmostEqual(frames[1]["t"], 0.5)
        self.assertEqual(len(frames[0]["b"]), 2)  # the 0.1 box is kept
        self.assertEqual(frames[0]["b"][0], ["gun", 0.9, 0.5, 0.5, 0.2, 0.3])
        self.assertIn("brightness", frames[0])
        self.assertGreater(frames[2]["brightness"], frames[0]["brightness"])

        run.refresh_from_db()
        self.assertEqual(run.frames_total, 3)
        self.assertEqual(run.frames_processed, 3)
        summary = run.results[str(clip.pk)]
        self.assertEqual(summary["frames_scored"], 3)
        self.assertEqual(summary["frames_with_detection"], 2)
        self.assertEqual(summary["boxes_at_operating"], 2)  # 0.1 is under 0.5
        self.assertEqual(summary["per_class"],
                         {"gun": {"frames": 1, "boxes": 1},
                          "knife": {"frames": 1, "boxes": 1}})

    def test_a_vlm_run_turns_each_named_class_into_a_full_frame_box(self):
        from vlm.models import VlmModel

        clip = self._video("clip")
        model = VlmModel.objects.create(name="qwen", weights="org/qwen", prompt="p")
        run = self._run([clip], model_source=VideoEvalRun.VLM, trained_model=None,
                        vlm_model=model, vlm_config_snapshot=model.config(),
                        vlm_prompt="Which of: gun, knife?", vlm_classes=["gun", "knife"],
                        prediction_floor=0.5)
        answers = iter([{"text": "gun", "latency_ms": 7}, {"text": "none"},
                        {"text": "A knife and a gun."}])
        with mock.patch("vlm.services.backend.infer",
                        side_effect=lambda path, config, prompt: next(answers)) as infer, \
                mock.patch("training.services.runner.predict_image") as predict:
            video_eval.run_video_eval(run)

        predict.assert_not_called()
        self.assertEqual(infer.call_args.args[2], "Which of: gun, knife?")
        header, frames = video_eval.read_predictions(
            video_eval.predictions_path(run, clip.pk))
        self.assertEqual(header["vlm"]["classes"], ["gun", "knife"])
        self.assertEqual(frames[0]["b"], [["gun", 1.0, 0.5, 0.5, 1.0, 1.0]])
        self.assertEqual(frames[0]["text"], "gun")
        self.assertEqual(frames[1]["b"], [])
        self.assertEqual([b[0] for b in frames[2]["b"]], ["gun", "knife"])
        run.refresh_from_db()
        self.assertEqual(run.results[str(clip.pk)]["frames_with_detection"], 2)

    def test_a_scored_vlm_run_stores_p_yes_as_the_box_confidence(self):
        from vlm.models import VlmModel

        clip = self._video("clip")
        model = VlmModel.objects.create(name="qwen", weights="org/qwen", prompt="p")
        run = self._run([clip], model_source=VideoEvalRun.VLM, trained_model=None,
                        vlm_model=model, vlm_config_snapshot=model.config(),
                        vlm_prompt="Is there a {class}?", vlm_classes=["gun", "knife"],
                        vlm_scored=True, score_threshold=0.5, prediction_floor=0.1)
        scores = iter([0.9, 0.05, 0.2, 0.7, 0.01, 0.02])

        def infer(path, config, prompt, mode="text"):
            self.assertEqual(mode, "yesno")
            return {"text": "yes", "score": next(scores), "latency_ms": 3}

        with mock.patch("vlm.services.backend.infer", side_effect=infer) as call:
            video_eval.run_video_eval(run)

        self.assertEqual(call.call_args_list[0].args[2], "Is there a gun?")
        self.assertEqual(call.call_args_list[1].args[2], "Is there a knife?")
        header, frames = video_eval.read_predictions(
            video_eval.predictions_path(run, clip.pk))
        self.assertTrue(header["vlm"]["scored"])
        # Below the floor (0.05 knife) is no box, but the score is kept.
        self.assertEqual(frames[0]["b"], [["gun", 0.9, 0.5, 0.5, 1.0, 1.0]])
        self.assertEqual(frames[0]["s"], {"gun": 0.9, "knife": 0.05})
        self.assertEqual([b[:2] for b in frames[1]["b"]], [["gun", 0.2], ["knife", 0.7]])
        self.assertEqual(frames[2]["b"], [])
        run.refresh_from_db()
        # At the 0.5 operating point only frames 0 and 1 alert.
        self.assertEqual(run.results[str(clip.pk)]["frames_with_detection"], 2)

    def test_a_vlm_run_on_a_build_node_sends_frames_there(self):
        from training.models import BuildNode
        from vlm.models import VlmModel

        clip = self._video("clip", frames=6)
        node = BuildNode.objects.create(name="n1", base_url="http://n1:8300")
        model = VlmModel.objects.create(name="qwen", weights="org/qwen", prompt="p")
        run = self._run([clip], model_source=VideoEvalRun.VLM, trained_model=None,
                        vlm_model=model, vlm_config_snapshot=model.config(),
                        vlm_prompt="?", vlm_classes=["gun"], node=node)
        with mock.patch("vlm.services.backend.prepare_node") as prepare, \
                mock.patch("vlm.services.backend.infer_on_node",
                           return_value={"text": "gun"}) as remote, \
                mock.patch("vlm.services.backend.unload_node") as unload, \
                mock.patch("vlm.services.backend.infer") as local:
            video_eval.run_video_eval(run)
        prepare.assert_called_once()
        self.assertEqual(remote.call_count, 2)
        self.assertEqual(remote.call_args.args[0], node)
        local.assert_not_called()
        unload.assert_called_once_with(node)
        _header, frames = video_eval.read_predictions(
            video_eval.predictions_path(run, clip.pk))
        self.assertEqual(frames[0]["b"], [["gun", 1.0, 0.5, 0.5, 1.0, 1.0]])

    def test_negative_flag_is_carried_into_the_summary(self):
        clip = self._video("empty", negative=True)
        run = self._run([clip])
        with mock.patch("training.services.runner.predict_image",
                        return_value={"boxes": []}):
            video_eval.run_video_eval(run)
        run.refresh_from_db()
        self.assertTrue(run.results[str(clip.pk)]["negative"])
        self.assertEqual(run.results[str(clip.pk)]["detection_frame_rate"], 0.0)

    def test_a_failed_frame_is_recorded_not_dropped(self):
        clip = self._video("clip")
        run = self._run([clip])

        def predict(payload):
            # By frame, not by call order: the failed batch is retried a frame
            # at a time, so the good frames are asked twice.
            if Path(payload["image_path"]).stem == "1":
                raise RuntimeError("boom")
            return {"boxes": []}

        with mock.patch("training.services.runner.predict_image", side_effect=predict):
            video_eval.run_video_eval(run)
        _header, frames = video_eval.read_predictions(
            video_eval.predictions_path(run, clip.pk))
        self.assertEqual(frames[1], {"f": 5, "t": 0.5, "error": "boom"})
        run.refresh_from_db()
        self.assertEqual(run.errors_count, 1)
        self.assertEqual(run.results[str(clip.pk)]["errors"], 1)

    def test_gives_up_after_consecutive_failures(self):
        clip = self._video("long", frames=40)
        run = self._run([clip], frame_stride=1)
        with mock.patch("training.services.runner.predict_image",
                        side_effect=RuntimeError("down")):
            with self.assertRaisesRegex(RuntimeError, "in a row failed"):
                video_eval.run_video_eval(run)

    def test_stop_keeps_what_was_scored(self):
        first, second = self._video("a", frames=30), self._video("b", frames=30)
        run = self._run([first, second], frame_stride=1)

        def predict(payload):
            # Pressed during the first clip; seen at the next progress check.
            VideoEvalRun.objects.filter(pk=run.pk).update(
                status=VideoEvalRun.CANCEL_REQUESTED)
            return {"boxes": []}

        with mock.patch("training.services.runner.predict_image", side_effect=predict):
            result = video_eval.run_video_eval(run)
        self.assertTrue(result["cancelled"])
        run.refresh_from_db()
        # Checked after the first batch that crosses PROGRESS_EVERY.
        self.assertEqual(run.frames_processed, 16)
        self.assertEqual(list(run.results), [str(first.pk)])

    def test_resume_keeps_finished_clips_and_scores_the_rest(self):
        first, second = self._video("a", frames=12), self._video("b", frames=12)
        run = self._run([first, second], frame_stride=1)
        with mock.patch("training.services.runner.predict_image",
                        return_value={"boxes": [_box("gun", 0.9)]}):
            video_eval.run_video_eval(run)
        run.refresh_from_db()
        # As if the worker died during the second clip.
        del run.results[str(second.pk)]
        run.save(update_fields=["results"])
        before = video_eval.predictions_path(run, first.pk).read_text()
        with mock.patch("training.services.runner.predict_image",
                        return_value={"boxes": []}) as predict:
            video_eval.run_video_eval(run, resume=True)
        self.assertEqual(predict.call_count, 12)  # the second clip only
        self.assertEqual(video_eval.predictions_path(run, first.pk).read_text(), before)
        run.refresh_from_db()
        self.assertEqual(set(run.results), {str(first.pk), str(second.pk)})
        self.assertEqual(run.frames_processed, 24)

    def test_frames_go_to_the_trainer_in_batches_per_clip(self):
        first, second = self._video("a", frames=40), self._video("b", frames=5)
        run = self._run([first, second], frame_stride=1)
        with mock.patch("training.services.runner.predict_image",
                        return_value={"boxes": [_box("gun", 0.9)]}):
            video_eval.run_video_eval(run)
        sizes = [len(c.args[1]) for c in self.predict_images.call_args_list]
        # A batch never spans two clips.
        self.assertEqual(sizes, [16, 16, 8, 5])
        _header, frames = video_eval.read_predictions(
            video_eval.predictions_path(run, first.pk))
        self.assertEqual([f["f"] for f in frames], list(range(40)))
        self.assertTrue(all(f["b"] for f in frames))
        # Scratch frames are cleaned up.
        self.assertFalse((video_eval.evals_dir() / f".{run.pk}_frames").exists())

    def test_missing_file_fails_before_any_inference(self):
        clip = self._video("gone")
        (self.root / "gone.avi").unlink()
        run = self._run([clip])
        with mock.patch("training.services.runner.predict_image") as predict:
            with self.assertRaisesRegex(RuntimeError, "missing on disk"):
                video_eval.run_video_eval(run)
        predict.assert_not_called()


class VideoEvalJobTests(VideoEvalBase):
    def test_success_lands_on_ok(self):
        run = self._run([self._video("clip")])
        with mock.patch("training.services.runner.predict_image",
                        return_value={"boxes": []}):
            jobs.run_video_eval(run.pk)
        run.refresh_from_db()
        self.assertEqual(run.status, VideoEvalRun.OK)
        self.assertIsNotNone(run.finished_at)

    def test_stopped_while_queued_never_runs(self):
        run = self._run([self._video("clip")], status=VideoEvalRun.CANCEL_REQUESTED)
        with mock.patch("training.services.runner.predict_image") as predict:
            jobs.run_video_eval(run.pk)
        predict.assert_not_called()
        run.refresh_from_db()
        self.assertEqual(run.status, VideoEvalRun.CANCELLED)

    def test_failure_lands_on_error(self):
        run = self._run([self._video("clip")], frame_stride=1)
        with mock.patch("training.services.runner.predict_image",
                        side_effect=RuntimeError("down")):
            with self.assertRaises(RuntimeError):
                jobs.run_video_eval(run.pk)
        run.refresh_from_db()
        self.assertEqual(run.status, VideoEvalRun.ERROR)

    def test_deleting_the_run_removes_its_predictions(self):
        run = self._run([self._video("clip")])
        with mock.patch("training.services.runner.predict_image",
                        return_value={"boxes": []}):
            jobs.run_video_eval(run.pk)
        directory = video_eval.run_dir(run)
        self.assertTrue(directory.is_dir())
        run.delete()
        self.assertFalse(directory.exists())


class EvaluateActionTests(VideoEvalBase):
    def setUp(self):
        super().setUp()
        get_user_model().objects.create_superuser("admin", "a@b.co", "pw")
        self.client.login(username="admin", password="pw")
        self.clip = self._video("clip")
        self.empty = self._video("empty", negative=True)
        self.test_set = VideoTestSet.objects.create(name="footage")
        self.test_set.videos.set([self.clip, self.empty])
        self.test_set.negative_videos.set([self.empty])
        self.url = reverse("admin:videos_videotestset_changelist")

    def _post(self, **extra):
        return self.client.post(self.url, {
            "action": "evaluate",
            ACTION_CHECKBOX_NAME: [str(self.test_set.pk)],
            **extra,
        }, follow=True)

    def test_step_one_asks_for_model_type(self):
        resp = self._post()
        self.assertContains(resp, 'name="model_source"')
        self.assertContains(resp, "footage")

    def test_vlm_step_two_then_apply_queues_a_vlm_run(self):
        from vlm.models import VlmModel

        self.test_set.classes_text = "gun\nknife"
        self.test_set.save()
        model = VlmModel.objects.create(name="qwen", weights="org/qwen", prompt="p")
        with mock.patch("vlm.weights_catalog.is_cached", return_value=True):
            resp = self._post(configure="1", model_source=VideoEvalRun.VLM)
            self.assertTemplateUsed(resp, "admin/vlm/eval_vlm.html")
            self.assertIn("gun, knife", resp.context["vlm_prompt"])
            with mock.patch("videos.admin._queue") as queue:
                self._post(apply="1", model_source=VideoEvalRun.VLM,
                           vlm_model=str(model.pk), vlm_prompt="Name it.",
                           frame_stride="10")
        run = VideoEvalRun.objects.get()
        self.assertEqual(run.model_source, VideoEvalRun.VLM)
        self.assertEqual(run.vlm_classes, ["gun", "knife"])
        self.assertEqual(run.vlm_prompt, "Name it.")
        self.assertEqual(run.frame_stride, 10)
        self.assertEqual(set(run.videos.all()), {self.clip, self.empty})
        queue.return_value.enqueue.assert_called_once()

    def test_vlm_apply_confidence_scored_keeps_the_question_and_every_score(self):
        from vlm.models import VlmModel

        self.test_set.classes_text = "gun"
        self.test_set.save()
        model = VlmModel.objects.create(name="qwen", weights="org/qwen", prompt="p")
        with mock.patch("vlm.weights_catalog.is_cached", return_value=True):
            resp = self._post(configure="1", model_source=VideoEvalRun.VLM)
            self.assertTrue(resp.context["scored"])
            self.assertContains(resp, 'name="yesno_prompt"')
            with mock.patch("videos.admin._queue"):
                self._post(apply="1", model_source=VideoEvalRun.VLM,
                           vlm_model=str(model.pk), vlm_prompt="Name it.",
                           scored="on", yesno_prompt="A {class} here?",
                           score_threshold="0.3", frame_stride="10")
        run = VideoEvalRun.objects.get()
        self.assertTrue(run.vlm_scored)
        self.assertEqual(run.vlm_prompt, "A {class} here?")
        self.assertEqual(run.score_threshold, 0.3)
        self.assertEqual(run.prediction_floor, 0.0)

    def test_vlm_apply_confidence_scored_needs_class_in_the_question(self):
        from vlm.models import VlmModel

        self.test_set.classes_text = "gun"
        self.test_set.save()
        model = VlmModel.objects.create(name="qwen", weights="org/qwen", prompt="p")
        with mock.patch("vlm.weights_catalog.is_cached", return_value=True), \
                mock.patch("videos.admin._queue"):
            self._post(apply="1", model_source=VideoEvalRun.VLM,
                       vlm_model=str(model.pk), vlm_prompt="Name it.",
                       scored="on", yesno_prompt="Anything?", frame_stride="10")
        self.assertFalse(VideoEvalRun.objects.exists())

    def test_step_two_has_floor_and_stride(self):
        resp = self._post(configure="1", model_source=VideoEvalRun.TRAINED)
        self.assertContains(resp, 'name="prediction_floor"')
        self.assertContains(resp, 'name="frame_stride"')
        self.assertContains(resp, "The operating point")
        self.assertContains(resp, "negative")

    @mock.patch("videos.admin._queue")
    def test_apply_creates_run_with_a_snapshot_of_the_set(self, queue):
        resp = self._post(apply="1", model_source=VideoEvalRun.TRAINED,
                          trained_model=str(self.tm.pk), pipeline="raw",
                          score_threshold="0.4", prediction_floor="0.02",
                          frame_stride="3")
        run = VideoEvalRun.objects.get()
        self.assertEqual(run.score_threshold, 0.4)
        self.assertEqual(run.prediction_floor, 0.02)
        self.assertEqual(run.frame_stride, 3)
        self.assertEqual(run.model_label_snapshot, "m")
        self.assertEqual(run.test_set_name_snapshot, "footage")
        self.assertEqual(set(run.videos.all()), {self.clip, self.empty})
        queue.return_value.enqueue.assert_called_once_with(
            jobs.run_video_eval, run.pk, job_timeout=jobs.VIDEO_EVAL_JOB_TIMEOUT)
        self.assertEqual(resp.redirect_chain[-1][0],
                         reverse("admin:videos_videoevalrun_change", args=[run.pk]))

        # Later membership changes do not rewrite what the run covers.
        self.test_set.videos.remove(self.empty)
        self.assertEqual(run.videos.count(), 2)

    @mock.patch("videos.admin._queue")
    def test_floor_above_threshold_is_refused(self, queue):
        resp = self._post(apply="1", model_source=VideoEvalRun.TRAINED,
                          trained_model=str(self.tm.pk), pipeline="raw",
                          score_threshold="0.3", prediction_floor="0.5")
        self.assertContains(resp, "must not be above the score threshold")
        self.assertFalse(VideoEvalRun.objects.exists())
        queue.return_value.enqueue.assert_not_called()

    def test_empty_set_is_refused(self):
        self.test_set.videos.clear()
        resp = self._post()
        self.assertContains(resp, "has no videos yet")

    def test_run_page_shows_the_per_clip_table(self):
        run = self._run([self.clip])
        with mock.patch("training.services.runner.predict_image",
                        return_value={"boxes": [_box("gun", 0.9)]}):
            jobs.run_video_eval(run.pk)
        resp = self.client.get(reverse("admin:videos_videoevalrun_change", args=[run.pk]))
        self.assertContains(resp, "frames with a detection")
        self.assertContains(resp, "gun 3")
        resp = self.client.get(reverse("admin:videos_videoevalrun_changelist"))
        self.assertContains(resp, "3 / 3")

    def test_stop_action_flags_running_runs(self):
        run = self._run([self.clip], status=VideoEvalRun.RUNNING)
        done = self._run([self.clip], status=VideoEvalRun.OK)
        self.client.post(reverse("admin:videos_videoevalrun_changelist"), {
            "action": "stop_runs", ACTION_CHECKBOX_NAME: [str(run.pk), str(done.pk)],
        })
        run.refresh_from_db()
        done.refresh_from_db()
        self.assertEqual(run.status, VideoEvalRun.CANCEL_REQUESTED)
        self.assertEqual(done.status, VideoEvalRun.OK)

    def test_mark_negative_action_is_per_test_set(self):
        other = VideoTestSet.objects.create(name="people")
        other.videos.set([self.clip])
        url = reverse("admin:videos_video_changelist")
        form = self.client.post(url, {
            "action": "mark_negative", ACTION_CHECKBOX_NAME: [str(self.clip.pk)]})
        self.assertContains(form, "footage")
        self.assertContains(form, "people")
        self.client.post(url, {
            "action": "mark_negative", ACTION_CHECKBOX_NAME: [str(self.clip.pk)],
            "apply": "1", "test_sets": [str(self.test_set.pk)]})
        self.assertIn(self.clip.pk, self.test_set.negative_ids())
        self.assertNotIn(self.clip.pk, other.negative_ids())
        self.client.post(url, {
            "action": "unmark_negative", ACTION_CHECKBOX_NAME: [str(self.clip.pk)],
            "apply": "1", "test_sets": [str(self.test_set.pk)]})
        self.assertNotIn(self.clip.pk, self.test_set.negative_ids())

    def test_make_test_set_action(self):
        extra = self._video("extra")
        url = reverse("admin:videos_video_changelist")
        resp = self.client.post(url, {
            "action": "make_test_set", ACTION_CHECKBOX_NAME: [str(extra.pk)],
            "apply": "1", "name": "combined", "selected_negative": "1",
            "include_sets": [str(self.test_set.pk)]})
        self.assertEqual(resp.status_code, 302)
        made = VideoTestSet.objects.get(name="combined")
        self.assertEqual(set(made.videos.values_list("pk", flat=True)),
                         {self.clip.pk, self.empty.pk, extra.pk})
        # The included set's negatives come along, the selected clips join them.
        self.assertEqual(made.negative_ids(), {self.empty.pk, extra.pk})
        self.assertEqual(made.class_names(), self.test_set.class_names())
        # A taken name is refused.
        self.client.post(url, {
            "action": "make_test_set", ACTION_CHECKBOX_NAME: [str(extra.pk)],
            "apply": "1", "name": "combined"})
        self.assertEqual(VideoTestSet.objects.filter(name="combined").count(), 1)

    def test_negative_in_one_set_is_not_negative_in_another(self):
        other = VideoTestSet.objects.create(name="people")
        other.videos.set([self.empty])
        run = VideoEvalRun.objects.create(
            test_set=other, model_source=VideoEvalRun.TRAINED, trained_model=self.tm,
            frame_stride=5)
        run.snapshot_videos([self.empty], other)
        with mock.patch("training.services.runner.predict_image",
                        return_value={"boxes": []}):
            video_eval.run_video_eval(run)
        run.refresh_from_db()
        self.assertFalse(run.results[str(self.empty.pk)]["negative"])


# ---------------------------------------------------------------- analytics
from videos.services import video_analytics  # noqa: E402
from videos.services.video_analytics import Rule  # noqa: E402


def _frames(peaks, *, stride=1, fps=10.0, cls="gun", area=(0.2, 0.3)):
    """Frame records whose single box has confidence ``peaks[i]`` (None = a
    frame the model failed on, 0 = no box)."""
    out = []
    for i, p in enumerate(peaks):
        record = {"f": i * stride, "t": round(i * stride / fps, 4)}
        if p is None:
            record["error"] = "boom"
        else:
            record["b"] = [[cls, p, 0.5, 0.5, *area]] if p else []
        out.append(record)
    return out


HEADER = {"fps": 10.0, "stride": 1, "frame_count": 0}


class AlertRuleTests(VideoEvalBase):
    def _events(self, peaks, rule, header=HEADER, **frame_kw):
        frames = _frames(peaks, **frame_kw)
        return video_analytics.events(
            header, frames, video_analytics.eligible_peaks(frames, rule), rule)

    def test_consecutive_positive_frames_are_one_event(self):
        found = self._events([0, 0.9, 0.8, 0, 0, 0.7], Rule(conf=0.5))
        self.assertEqual([(e["start"], e["end"], e["frames"]) for e in found],
                         [(0.1, 0.3, 2), (0.5, 0.6, 1)])
        self.assertEqual(found[0]["peak"], 0.9)
        self.assertEqual(found[0]["peak_f"], 1)

    def test_k_of_n_suppresses_isolated_spikes(self):
        peaks = [0.9, 0, 0, 0.9, 0.9, 0, 0]
        self.assertEqual(len(self._events(peaks, Rule(conf=0.5))), 2)
        found = self._events(peaks, Rule(conf=0.5, k=2, n=3))
        # Fires from the second of the pair, and keeps firing while two of the
        # last three are still positive.
        self.assertEqual([(e["start"], e["frames"]) for e in found], [(0.4, 2)])

    def test_gap_merges_nearby_events(self):
        peaks = [0.9, 0, 0, 0.9]
        # The first event ends at 0.1 s, the second starts at 0.3 s.
        self.assertEqual(len(self._events(peaks, Rule(conf=0.5, gap=0.2))), 1)
        self.assertEqual(len(self._events(peaks, Rule(conf=0.5, gap=0.15))), 2)

    def test_class_and_area_filters(self):
        peaks = [0.9, 0.9]
        self.assertEqual(self._events(peaks, Rule(conf=0.5, classes=frozenset({"knife"}))), [])
        self.assertEqual(self._events(peaks, Rule(conf=0.5, min_area=0.1)), [])
        self.assertEqual(len(self._events(peaks, Rule(conf=0.5, min_area=0.05))), 1)

    def test_failed_frames_never_fire(self):
        self.assertEqual(self._events([None, None], Rule(conf=0.0)), [])

    def test_stride_sets_the_event_tail(self):
        found = self._events([0.9], Rule(conf=0.5), header={"fps": 10.0, "stride": 5},
                             stride=5)
        self.assertEqual((found[0]["start"], found[0]["end"]), (0.0, 0.5))

    def test_duration_is_capped_at_the_clip(self):
        header = {"fps": 10.0, "stride": 5, "frame_count": 12}
        self.assertEqual(video_analytics.duration_s(header, _frames([0, 0, 0], stride=5)), 1.2)

    def test_parse_rule(self):
        rule, error = video_analytics.parse_rule(
            {"conf": "0.3", "k": "2", "n": "4", "classes": "gun,knife"}, default_conf=0.5)
        self.assertIsNone(error)
        self.assertEqual((rule.conf, rule.k, rule.n), (0.3, 2, 4))
        self.assertEqual(rule.classes, frozenset({"gun", "knife"}))
        self.assertEqual(video_analytics.parse_rule({}, default_conf=0.5)[0].conf, 0.5)
        self.assertEqual(video_analytics.parse_rule({"k": "3", "n": "2"}, default_conf=0.5)[1],
                         "k must not exceed n.")
        self.assertEqual(video_analytics.parse_rule({"conf": "2"}, default_conf=0.5)[1],
                         "Invalid conf.")

    def test_parse_rule_reads_the_match_iou(self):
        self.assertEqual(video_analytics.parse_rule({}, default_conf=0.5)[0].iou, 0.5)
        self.assertEqual(video_analytics.parse_rule({"iou": "0.3"}, default_conf=0.5)[0].iou, 0.3)
        self.assertEqual(video_analytics.parse_rule({"iou": "1.5"}, default_conf=0.5)[1],
                         "Invalid iou.")

    def test_track_is_found_only_when_the_overlap_clears_the_rule_iou(self):
        from videos.services import video_labels
        labels = {"frames_count": 1, "tracks": [
            {"id": "t1", "label": "gun", "keyframes": [[0, True, 0.2, 0.2, 0.2, 0.2]]}]}
        _tid, _label, cx, cy, w, h = video_labels.expand(labels, frames=[0])[0][0]
        # Same size, shifted half a width: IoU 1/3.
        frames = [{"f": 0, "t": 0.0, "b": [["gun", 0.9, cx + w / 2, cy, w, h]]}]
        header = {"fps": 10.0, "stride": 1}

        strict = video_analytics.track_metrics(header, frames, labels, Rule(conf=0.5))
        loose = video_analytics.track_metrics(header, frames, labels, Rule(conf=0.5, iou=0.3))

        self.assertEqual(strict[0]["recall"], 0.0)
        self.assertEqual(loose[0]["recall"], 1.0)


class AnalyticsReportTests(VideoEvalBase):
    def _scored_run(self):
        """One negative and one unlabelled clip, 12 frames at stride 1, 10 fps."""
        negative = self._video("empty", negative=True)
        other = self._video("street")
        run = self._run([negative, other], frame_stride=1)
        answers = {
            # Negative: a 0.9 spike at frames 2-3, a 0.3 blip at frame 8.
            negative.pk: [0, 0, 0.9, 0.9, 0, 0, 0, 0, 0.3, 0, 0, 0],
            other.pk: [0.8] * 12,
        }
        calls = {"video": None, "i": 0}

        def predict(payload):
            peaks = answers[calls["video"]]
            p = peaks[calls["i"]]
            calls["i"] += 1
            return {"boxes": [_box("gun", p)] if p else []}

        real_open = video_eval.predictions_path

        def tracking_path(run_, video_id):
            calls["video"], calls["i"] = video_id, 0
            return real_open(run_, video_id)

        with mock.patch("training.services.runner.predict_image", side_effect=predict), \
                mock.patch.object(video_eval, "predictions_path", side_effect=tracking_path):
            video_eval.run_video_eval(run)
        run.refresh_from_db()
        return run, negative, other

    def test_false_alarms_per_hour_on_negative_clips_only(self):
        run, negative, other = self._scored_run()
        report = video_analytics.report(run, Rule(conf=0.5))
        neg = report["negative"]
        self.assertEqual(neg["clips"], 1)
        self.assertEqual(neg["false_alarms"], 1)
        self.assertAlmostEqual(neg["hours"], 1.2 / 3600, places=6)
        self.assertEqual(neg["per_hour"], round(1 / (1.2 / 3600), 2))
        self.assertEqual(neg["by_class"], {"gun": 1})
        clips = {c["video_id"]: c for c in report["clips"]}
        self.assertEqual(clips[other.pk]["alerts"], 1)
        self.assertEqual(clips[other.pk]["alert_share"], 1.0)
        self.assertEqual(clips[negative.pk]["events"][0]["classes"], ["gun"])
        # Per clip: every alert on a negative clip is a false alarm; an
        # unlabelled clip has nothing to judge its alerts against.
        self.assertEqual(clips[negative.pk]["false_alarms"], 1)
        self.assertEqual(clips[negative.pk]["false_alarms_per_hour"], neg["per_hour"])
        self.assertIsNone(clips[other.pk]["false_alarms"])
        self.assertIsNone(clips[other.pk]["false_alarms_per_hour"])
        self.assertEqual(report["classes"], ["gun"])

    def test_sweep_counts_more_false_alarms_lower_down(self):
        run, _negative, _other = self._scored_run()
        sweep = {p["conf"]: p["false_alarms"]
                 for p in video_analytics.report(run, Rule(conf=0.5))["negative"]["sweep"]}
        self.assertEqual(sweep[0.05], 2)   # the 0.3 blip counts
        self.assertEqual(sweep[0.5], 1)
        self.assertEqual(sweep[0.95], 0)

    def test_compare_rules_matches_the_report_for_each_variant(self):
        run, _negative, _other = self._scored_run()
        base = Rule(conf=0.5)
        variants, error = video_analytics.parse_variants("1/1, 2/2, 1/4@0.5", base)
        self.assertIsNone(error)
        out = video_analytics.compare_rules(run, variants)
        # Only the negative clip has anything to judge alerts against.
        self.assertEqual(out["clips"], 1)
        self.assertEqual([(v["k"], v["n"], v["gap"], v["current"]) for v in out["variants"]],
                         [(1, 1, 0.0, True), (2, 2, 0.0, False), (1, 4, 0.5, False)])
        for v, rule in zip(out["variants"], variants):
            expected = {p["conf"]: p["false_alarms"]
                        for p in video_analytics.report(run, rule)["negative"]["sweep"]}
            self.assertEqual({p["conf"]: p["false_alarms"] for p in v["points"]}, expected)
        at = {(v["k"], v["n"]): {p["conf"]: p for p in v["points"]} for v in out["variants"]}
        # 1 of 1 at 0.5: frames 2-3 alert, 0.2 s of 1.2 s quiet footage.
        self.assertEqual(at[1, 1][0.5]["false_alert_s"], 0.2)
        self.assertAlmostEqual(at[1, 1][0.5]["alert_share"], 0.2 / 1.2, places=4)
        # 2 of 2 needs both spike frames: fires on frame 3 only.
        self.assertEqual(at[2, 2][0.5]["false_alert_s"], 0.1)
        # 1 of 4 at 0.05 holds each alert three frames longer, and the gap
        # merges the spike and the blip — more alerting time, fewer events.
        self.assertEqual(at[1, 1][0.05]["false_alarms"], 2)
        self.assertEqual(at[1, 4][0.05]["false_alarms"], 1)
        self.assertGreater(at[1, 4][0.05]["false_alert_s"], at[1, 1][0.05]["false_alert_s"])
        self.assertIsNone(at[1, 1][0.5]["event_recall"])

    def test_parse_variants(self):
        base = Rule(conf=0.5, k=2, n=3, gap=1.0)
        rules, error = video_analytics.parse_variants("2/3, 1/1; 5/10@2s, ", base)
        self.assertIsNone(error)
        self.assertEqual([(r.k, r.n, r.gap) for r in rules],
                         [(2, 3, 1.0), (1, 1, 1.0), (5, 10, 2.0)])
        self.assertIsNotNone(video_analytics.parse_variants("3/2", base)[1])
        self.assertIsNotNone(video_analytics.parse_variants("abc", base)[1])
        self.assertIsNotNone(video_analytics.parse_variants("5", base)[1])
        many = ", ".join(f"1/{n}" for n in range(2, 12))
        self.assertIsNotNone(video_analytics.parse_variants(many, base)[1])

    def test_views(self):
        run, negative, _other = self._scored_run()
        get_user_model().objects.create_superuser("admin", "a@b.co", "pw")
        self.client.login(username="admin", password="pw")

        page = self.client.get(reverse("admin:videos_videoevalrun_analytics", args=[run.pk]))
        self.assertContains(page, "False alarms per hour against confidence")
        self.assertContains(page, "video_eval_analytics.js")

        data_url = reverse("admin:videos_videoevalrun_analytics_data", args=[run.pk])
        body = self.client.get(data_url, {"conf": "0.5", "k": "1", "n": "1"}).json()
        self.assertEqual(body["negative"]["false_alarms"], 1)
        self.assertEqual(self.client.get(data_url, {"k": "5", "n": "2"}).status_code, 400)

        rules_url = reverse("admin:videos_videoevalrun_analytics_rules", args=[run.pk])
        body = self.client.get(rules_url, {"conf": "0.5", "variants": "1/1, 2/3"}).json()
        self.assertEqual([(v["k"], v["n"]) for v in body["variants"]], [(1, 1), (2, 3)])
        self.assertEqual(self.client.get(rules_url, {"variants": "9/3"}).status_code, 400)

        frames = self.client.get(
            reverse("admin:videos_videoevalrun_analytics_frames", args=[run.pk]),
            {"video": negative.pk}).json()
        self.assertEqual(len(frames["frames"]), 12)
        self.assertAlmostEqual(frames["interval"], 0.1)

        thumb = self.client.get(
            reverse("admin:videos_videoevalrun_analytics_thumb", args=[run.pk]),
            {"video": negative.pk, "f": "2", "conf": "0.5"})
        self.assertEqual(thumb["Content-Type"], "image/jpeg")
        self.assertTrue(thumb.content.startswith(b"\xff\xd8"))

        self.assertEqual(self.client.get(
            reverse("admin:videos_videoevalrun_analytics_frames", args=[run.pk]),
            {"video": "999"}).status_code, 404)

        change = self.client.get(reverse("admin:videos_videoevalrun_change", args=[run.pk]))
        self.assertContains(change, "alerts &amp; false alarms")


class FastScoringTests(AnalyticsReportTests):
    """The whole-run array scoring against the frame-by-frame reference."""

    def test_collapsed_pairs_fire_like_firing_runs(self):
        """The search's streak-collapsed pairing gives the same firing
        stretches as :func:`_firing_runs` for every k of n, on dense and
        sparse positives across clip boundaries."""
        from types import SimpleNamespace

        rng = np.random.default_rng(3)
        sizes = np.array([40, 1, 25, 60, 3])
        first = np.concatenate(([0], np.cumsum(sizes)[:-1]))
        A = SimpleNamespace(clip=np.repeat(np.arange(len(sizes)), sizes), last=first + sizes - 1)
        for density in (0.1, 0.5, 0.9, 1.0):
            P = np.flatnonzero(rng.random(sizes.sum()) < density)
            cP = A.clip[P]
            for k in range(1, 8):
                pairs = video_analytics._pairs(A, P, cP, k)
                for n in range(k, 12):
                    want = video_analytics._firing_runs(A, P, k, n)
                    got = video_analytics._runs_for_n(pairs, n)
                    np.testing.assert_array_equal(got[0], want[0], err_msg=f"{density} {k}/{n}")
                    np.testing.assert_array_equal(got[1], want[1], err_msg=f"{density} {k}/{n}")

    def _random_run(self, clips=6, frames=300, stride=3, seed=7):
        rng = np.random.default_rng(seed)
        videos = [self._video(f"r{i}", negative=bool(i % 2)) for i in range(clips)]
        run = self._run(videos, frame_stride=stride)
        run.results = {}
        for i, video in enumerate(videos):
            path = video_eval.predictions_path(run, video.pk)
            path.parent.mkdir(parents=True, exist_ok=True)
            lines = [json.dumps({"video_id": video.pk, "video_name": video.name, "fps": 30.0,
                                 "stride": stride, "frame_count": frames * stride})]
            for j in range(frames):
                f = j * stride
                record = {"f": f, "t": round(f / 30.0, 4)}
                if rng.random() < 0.02:
                    record["error"] = "boom"
                else:
                    record["b"] = [[str(rng.choice(["gun", "knife"])), round(float(rng.random()), 4),
                                    0.5, 0.5, round(float(rng.random()) * 0.2, 4), 0.1]
                                   for _ in range(int(rng.integers(0, 3)))]
                lines.append(json.dumps(record))
            path.write_text("\n".join(lines) + "\n")
            run.results[str(video.pk)] = {"name": video.name, "negative": bool(i % 2), "fps": 30.0}
        run.prediction_floor = 0.05
        run.save()
        return run

    def _reference(self, run, rule, conf):
        """False alarms and false seconds on negative clips via events()."""
        count, seconds = 0, 0.0
        for video_id, path in video_analytics.clip_files(run):
            if not run.results[str(video_id)]["negative"]:
                continue
            header, frames = video_analytics.load(path)
            found = video_analytics.events(
                header, frames, video_analytics.eligible_peaks(frames, rule), rule, conf=conf)
            count += len(found)
            seconds += sum(e["end"] - e["start"] for e in found)
        return count, round(seconds, 2)

    def test_the_rule_comparison_matches_the_frame_by_frame_events(self):
        run = self._random_run()
        base = Rule(conf=0.5, gap=0.2, min_area=0.01, classes=frozenset({"gun"}))
        variants, _ = video_analytics.parse_variants("1/1, 2/3, 3/5@0.5, 4/4", base)
        for variant in video_analytics.compare_rules(run, variants)["variants"]:
            rule = next(v for v in variants if (v.k, v.n, v.gap) ==
                        (variant["k"], variant["n"], variant["gap"]))
            for point in variant["points"]:
                self.assertEqual((point["false_alarms"], point["false_alert_s"]),
                                 self._reference(run, rule, point["conf"]),
                                 (rule, point["conf"]))

    def test_report_events_match_the_frame_by_frame_events(self):
        run = self._random_run(seed=11)
        rule = Rule(conf=0.4, k=2, n=3, gap=0.3)
        report = video_analytics.report(run, rule)
        for clip in report["clips"]:
            header, frames = video_analytics.load(
                video_eval.predictions_path(run, clip["video_id"]))
            peaks = video_analytics.eligible_peaks(frames, rule)
            expected = video_analytics.events(header, frames, peaks, rule)
            indices = [f["f"] for f in frames]
            for event in expected:
                event["classes"] = video_analytics.event_classes(frames, indices, event, rule,
                                                                 rule.conf)
                event["peak"] = round(event["peak"], 4)
            self.assertEqual(clip["events"], expected)
            self.assertEqual(clip["timeline"], video_analytics.timeline(frames, peaks))

    def test_the_array_cache_follows_the_prediction_file(self):
        from videos.services import video_arrays

        run = self._random_run(clips=2, frames=20)
        video_id, path = video_analytics.clip_files(run)[0]
        first = video_arrays.clip_columns(path)
        self.assertTrue(video_arrays.cache_path(path).is_file())
        self.assertEqual(len(first["f"]), 20)
        # Rewritten (as a resumed or still-running eval does): read again.
        lines = path.read_text().splitlines()[:11]
        path.write_text("\n".join(lines) + "\n")
        os.utime(path, ns=(1, 1))
        self.assertEqual(len(video_arrays.clip_columns(path)["f"]), 10)

    def test_the_page_report_leaves_timelines_to_the_clip_endpoint(self):
        run, negative, _other = self._scored_run()
        get_user_model().objects.create_superuser("admin", "a@b.co", "pw")
        self.client.login(username="admin", password="pw")
        data_url = reverse("admin:videos_videoevalrun_analytics_data", args=[run.pk])
        full = self.client.get(data_url, {"conf": "0.5"}).json()
        lean = self.client.get(data_url, {"conf": "0.5", "timeline": "0"}).json()
        self.assertTrue(all(c["timeline"] is None for c in lean["clips"]))
        one = self.client.get(reverse("admin:videos_videoevalrun_analytics_timeline", args=[run.pk]),
                              {"video": negative.pk, "conf": "0.5"}).json()
        clip = next(c for c in full["clips"] if c["video_id"] == negative.pk)
        self.assertEqual(one["timeline"], clip["timeline"])
        self.assertEqual(one["error_times"], clip["error_times"])


# ------------------------------------------------------------- head to head
from videos.services import video_compare  # noqa: E402


class VideoCompareTests(VideoEvalBase):
    """Two runs over the same clips, paired under one rule."""

    def _scored(self, videos, answers, **fields):
        run = self._run(videos, frame_stride=1, **fields)
        calls = {"video": None, "i": 0}

        def predict(payload):
            p = answers[calls["video"]][calls["i"]]
            calls["i"] += 1
            return {"boxes": [_box("gun", p)] if p else []}

        real_open = video_eval.predictions_path

        def tracking_path(run_, video_id):
            calls["video"], calls["i"] = video_id, 0
            return real_open(run_, video_id)

        with mock.patch("training.services.runner.predict_image", side_effect=predict), \
                mock.patch.object(video_eval, "predictions_path", side_effect=tracking_path):
            video_eval.run_video_eval(run)
        run.refresh_from_db()
        # The job wrapper, not run_video_eval, marks a run finished.
        run.status = VideoEvalRun.OK
        run.save(update_fields=["status"])
        return run

    def setUp(self):
        super().setUp()
        self.negative = self._video("empty", negative=True)
        self.street = self._video("street")
        # A fires twice on the negative clip; B once.
        self.a = self._scored([self.negative, self.street], {
            self.negative.pk: [0, 0.9, 0, 0, 0, 0.9, 0, 0, 0, 0, 0, 0],
            self.street.pk: [0.8] * 12})
        self.b = self._scored([self.negative, self.street], {
            self.negative.pk: [0, 0.9, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            self.street.pk: [0.8] * 12})

    def test_the_same_clips_are_comparable(self):
        problems, warnings = video_compare.comparability(self.a, self.b)
        self.assertEqual(problems, [])
        self.assertEqual(warnings, [])

    def test_different_clips_are_refused(self):
        other = self._scored([self.negative], {self.negative.pk: [0] * 12})
        problems, _warnings = video_compare.comparability(self.a, other)
        self.assertTrue(any("different clips" in p for p in problems))

    def test_false_alarms_are_compared_under_one_rule(self):
        out = video_compare.compare(self.a, self.b, Rule(conf=0.5), Rule(conf=0.5), None)
        self.assertEqual(out["clips"], 2)
        self.assertEqual(out["summary"]["a"]["negative_false_alarms"], 2)
        self.assertEqual(out["summary"]["b"]["negative_false_alarms"], 1)
        rows = {r["key"]: r for r in out["overview"]["rows"]}
        self.assertEqual(rows["negative_false_alarms"]["better"], "b")
        self.assertIn("fewer false alarms", out["overview"]["verdict"])
        self.assertIsNone(out["incidents"])
        clips = {r["video_id"]: r for r in out["clip_rows"]}
        self.assertEqual((clips[self.negative.pk]["false_a"], clips[self.negative.pk]["false_b"]),
                         (2, 1))

    def test_rule_variants_are_swept_for_both_models(self):
        out, error = video_compare.compare_rule_variants(
            self.a, self.b, Rule(conf=0.5), Rule(conf=0.5), "2/3", None)
        self.assertIsNone(error)
        self.assertEqual([(v["k"], v["n"]) for v in out["a"]], [(1, 1), (2, 3)])
        self.assertEqual([(v["k"], v["n"]) for v in out["b"]], [(1, 1), (2, 3)])
        at = lambda variant: next(p for p in variant["points"] if p["conf"] == 0.5)  # noqa: E731
        # The street clip has no ground truth here, so only the negative clip scores.
        self.assertEqual(out["clips"], 1)
        self.assertEqual((at(out["a"][0])["false_alarms"], at(out["b"][0])["false_alarms"]), (2, 1))
        # Isolated single-frame hits never make 2 of 3.
        self.assertEqual((at(out["a"][1])["false_alarms"], at(out["b"][1])["false_alarms"]), (0, 0))
        _out, error = video_compare.compare_rule_variants(
            self.a, self.b, Rule(conf=0.5), Rule(conf=0.5), "3/2", None)
        self.assertIn("k ≤ n", error)

    def test_the_search_agrees_with_the_rule_comparison(self):
        base = Rule(conf=0.5)
        found = video_analytics.search_rules(self.a, base, max_n=4, top=10**6)
        silent = {(r["k"], r["n"], r["conf"]) for r in found["best"]}
        self.assertEqual(found["rules_tried"], 10)
        self.assertEqual(found["fewest"], [])   # there is a silent setting
        variants, _ = video_analytics.parse_variants("1/2, 2/3, 3/4", base)
        checked = 0
        for variant in video_analytics.compare_rules(self.a, variants)["variants"]:
            for point in variant["points"]:
                key = (variant["k"], variant["n"], point["conf"])
                self.assertEqual(key in silent, point["false_alarms"] == 0, key)
                checked += point["false_alarms"] > 0
        self.assertTrue(checked)   # some settings do raise false alarms
        # One row per confidence, each the best silent setting at that confidence.
        self.assertEqual(len(found["by_conf"]), found["confidences"])
        for row in found["by_conf"]:
            at_conf = [r for r in found["best"] if r["conf"] == row["conf"]]
            if at_conf:
                self.assertEqual(row["silent"], at_conf[0])
                self.assertIsNone(row["fewest"])
            else:
                self.assertIsNone(row["silent"])
                self.assertIsNotNone(row["fewest"])
                self.assertGreater(row["fewest"]["false_alarms"], 0)
        self.assertEqual(found["best"][0], next(r["silent"] for r in found["by_conf"]
                                                if r["conf"] == found["best"][0]["conf"]))

    def test_a_vlm_run_alerts_on_single_frames_only(self):
        self.a.model_source = VideoEvalRun.VLM
        self.a.save(update_fields=["model_source"])
        found = video_analytics.search_rules(self.a, Rule(conf=0.5, k=2, n=3), max_n=4)
        self.assertTrue(found["single_frame"])
        self.assertEqual((found["max_n"], found["rules_tried"]), (1, 1))
        self.assertTrue(all((r["k"], r["n"]) == (1, 1) for r in found["best"] + found["fewest"]))
        variants, _ = video_analytics.parse_variants("2/3, 3/4@5", Rule(conf=0.5))
        swept = video_analytics.compare_rules(self.a, variants)["variants"]
        # Every k of n collapses to 1 of 1; only the gap still makes a new rule.
        self.assertEqual([(v["k"], v["n"], v["gap"]) for v in swept], [(1, 1, 0.0), (1, 1, 5.0)])
        report = video_analytics.report(self.a, Rule(conf=0.5, k=2, n=3))
        self.assertEqual((report["rule"]["k"], report["rule"]["n"]), (1, 1))
        # Head to head: the VLM side is 1 of 1, the detector side keeps the shared rule.
        rule_a, rule_b, error = video_compare.rules_from({"k": "2", "n": "3"}, self.a, self.b)
        self.assertIsNone(error)
        self.assertEqual(((rule_a.k, rule_a.n), (rule_b.k, rule_b.n)), ((1, 1), (2, 3)))
        out, _ = video_compare.compare_rule_variants(
            self.a, self.b, rule_a, rule_b, "2/3", None)
        self.assertEqual(len(out["a"]), len(out["b"]))

    def test_the_best_silent_setting_for_each_model(self):
        out = video_compare.best_rules(self.a, self.b, Rule(conf=0.5), Rule(conf=0.5), None,
                                       max_n=3)
        # A's two isolated hits are silenced by any k ≥ 2; with no ground truth
        # the most sensitive silent setting is the lowest confidence, shortest window.
        best_a = out["a"]["best"][0]
        self.assertEqual(best_a["false_alarms"], 0)
        self.assertEqual((best_a["k"], best_a["n"], best_a["conf"]),
                         (2, 2, self.a.prediction_floor))
        self.assertTrue(all(r["false_alarms"] == 0 for r in out["b"]["best"]))

    def test_each_model_gets_its_own_confidence(self):
        rule_a, rule_b, error = video_compare.rules_from(
            {"conf_a": "0.3", "conf_b": "0.7", "k": "2", "n": "3"}, self.a, self.b)
        self.assertIsNone(error)
        self.assertEqual((rule_a.conf, rule_b.conf), (0.3, 0.7))
        self.assertEqual((rule_a.k, rule_a.n, rule_b.k, rule_b.n), (2, 3, 2, 3))

    def test_incidents_are_paired(self):
        ra = {"clips": [{"video_id": 1, "name": "c", "incidents": [
            {"video_id": 1, "start": 0.0, "end": 1.0, "classes": ["gun"], "caught": True, "latency": 0.1},
            {"video_id": 1, "start": 2.0, "end": 3.0, "classes": ["gun"], "caught": False, "latency": None},
        ]}]}
        rb = {"clips": [{"video_id": 1, "name": "c", "incidents": [
            {"video_id": 1, "start": 0.0, "end": 1.0, "classes": ["gun"], "caught": True, "latency": 0.3},
            {"video_id": 1, "start": 2.0, "end": 3.0, "classes": ["gun"], "caught": True, "latency": 0.2},
        ]}]}
        out = video_compare.paired_incidents(ra, rb)
        self.assertEqual((out["both"], out["only_b"], out["only_a"], out["neither"]), (1, 1, 0, 0))
        self.assertEqual(out["rows"][0]["outcome"], "only_b")   # disagreements first

    def test_the_action_and_the_page(self):
        from django.contrib.auth import get_user_model
        user = get_user_model().objects.create_superuser("vc", "vc@example.com", "pw")
        self.client.force_login(user)
        response = self.client.post(reverse("admin:videos_videoevalrun_changelist"), {
            "action": "compare_two_runs", ACTION_CHECKBOX_NAME: [self.b.pk, self.a.pk]})
        self.assertEqual(response.status_code, 302)
        self.assertIn(f"a={self.a.pk}&b={self.b.pk}", response["Location"])
        page = self.client.get(response["Location"])
        self.assertEqual(page.status_code, 200)
        self.assertContains(page, "B · CHALLENGER")
        data = self.client.get(reverse("admin:videos_videoevalrun_compare_data"),
                               {"a": self.a.pk, "b": self.b.pk, "conf_a": "0.5", "conf_b": "0.5"})
        self.assertEqual(data.status_code, 200)
        self.assertEqual(data.json()["summary"]["b"]["negative_false_alarms"], 1)
        rules = self.client.get(reverse("admin:videos_videoevalrun_compare_rules"),
                                {"a": self.a.pk, "b": self.b.pk, "variants": "2/3"})
        self.assertEqual(rules.status_code, 200)
        self.assertEqual(len(rules.json()["b"]), 2)
        best = self.client.get(reverse("admin:videos_videoevalrun_compare_best"),
                               {"a": self.a.pk, "b": self.b.pk, "max_n": "5"})
        self.assertEqual(best.status_code, 200)
        self.assertEqual(best.json()["a"]["rules_tried"], 15)
        self.assertEqual(self.client.get(reverse("admin:videos_videoevalrun_compare_best"),
                                         {"a": self.a.pk, "b": self.b.pk, "max_n": "99"}
                                         ).status_code, 400)
        bad = self.client.get(reverse("admin:videos_videoevalrun_compare_rules"),
                              {"a": self.a.pk, "b": self.b.pk, "variants": "x"})
        self.assertEqual(bad.status_code, 400)


class AnalyticsSectionTests(AnalyticsReportTests):
    """The section bar: some clips, at a stride the run did not run at."""

    def test_scoring_at_a_coarser_stride_thins_the_stored_frames(self):
        run, negative, _other = self._scored_run()
        with video_analytics.scored_at(2, run) as (view,):
            self.assertEqual(view.frame_stride, 2)
            header, frames = video_analytics.load(video_eval.predictions_path(run, negative.pk))
            report = video_analytics.report(view, Rule(conf=0.5))
        self.assertEqual(header["stride"], 2)
        self.assertEqual([f["f"] for f in frames], list(range(0, 12, 2)))
        # The 0.9 spike covers frames 2-3; frame 2 survives the thinning.
        self.assertEqual(report["negative"]["false_alarms"], 1)
        # Outside the block the run reads as it ran.
        _h, frames = video_analytics.load(video_eval.predictions_path(run, negative.pk))
        self.assertEqual(len(frames), 12)

    def test_a_stride_must_be_a_multiple_of_each_runs_own(self):
        run, _n, _o = self._scored_run()
        run.frame_stride = 3
        self.assertIsNone(video_analytics.stride_problem(6, run))
        self.assertIn("multiple of 3", video_analytics.stride_problem(4, run))
        self.assertIsNone(video_analytics.stride_problem(None, run))

    def test_the_clip_filter_narrows_by_kind_name_and_id(self):
        run, negative, other = self._scored_run()
        f = video_analytics.clip_filter
        self.assertEqual(f(run, {}), (None, None))
        self.assertEqual(f(run, {"clip_kind": "negative"}), ({negative.pk}, None))
        self.assertEqual(f(run, {"clip_q": "STREET|nothing"}), ({other.pk}, None))
        self.assertEqual(f(run, {"clips": f"{negative.pk},{other.pk}", "clip_kind": "positive"}),
                         ({other.pk}, None))
        self.assertIsNotNone(f(run, {"clip_q": "zzz"})[1])
        self.assertIsNotNone(f(run, {"clip_kind": "maybe"})[1])

    def test_the_data_endpoint_scores_only_the_section(self):
        run, negative, _other = self._scored_run()
        self.client.force_login(get_user_model().objects.create_superuser("s", "s@x.y", "pw"))
        url = reverse("admin:videos_videoevalrun_analytics_data", args=[run.pk])

        body = self.client.get(url, {"conf": "0.5", "clip_kind": "negative", "stride": "2"}).json()
        self.assertEqual([c["video_id"] for c in body["clips"]], [negative.pk])
        self.assertEqual(body["clips"][0]["stride"], 2)

        bad = self.client.get(url, {"stride": "x"})
        self.assertEqual(bad.status_code, 400)
