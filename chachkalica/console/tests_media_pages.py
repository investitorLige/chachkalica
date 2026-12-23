import json
from unittest import mock

from django.contrib.auth import get_user_model
from django.test import TestCase, override_settings
from django.urls import include, path

from fleetsite import urls as site_urls

# Until the console's urls include console.media_pages, mount it here.
urlpatterns = [path("api/", include("console.media_pages")), *site_urls.urlpatterns]


@override_settings(ROOT_URLCONF=__name__)
class MediaPagesTests(TestCase):
    def setUp(self):
        self.user = get_user_model().objects.create_superuser("ops", "ops@example.com", "pw")
        self.client.force_login(self.user)

    def _video(self, **kw):
        """``negative=True`` makes the clip negative in a test set of its own
        (negative is per test set)."""
        from videos.models import Video, VideoTestSet  # noqa: PLC0415

        negative = kw.pop("negative", False)
        video = Video.objects.create(name=kw.pop("name", "clip-1"), filename="clip-1.mp4", **kw)
        if negative:
            test_set = VideoTestSet.objects.create(name=f"neg {video.pk}")
            test_set.videos.add(video)
            test_set.negative_videos.add(video)
        return video

    def test_signed_out_is_401(self):
        self.client.logout()
        self.assertEqual(self.client.get("/api/media/videos/1/play").status_code, 401)

    def test_unknown_rows_are_404_json(self):
        for url in ("/api/media/videos/999999/play", "/api/media/videos/abc/play",
                    "/api/media/inference/999999/play", "/api/media/vlm/999999/play",
                    "/api/media/cameras/999999/live", "/api/media/videos/999999/segments"):
            r = self.client.get(url)
            self.assertEqual(r.status_code, 404, url)
            self.assertIn("error", r.json())

    def test_video_play_context(self):
        video = self._video(negative=True)
        body = self.client.get(f"/api/media/videos/{video.pk}/play").json()
        self.assertEqual(body["name"], "clip-1")
        self.assertTrue(body["negative"])
        self.assertFalse(body["exists"])
        self.assertEqual(body["label_sources"], [])
        self.assertEqual(body["urls"]["stream"], f"/admin/videos/video/stream/?video={video.pk}")
        self.assertEqual(body["urls"]["classic"], f"/admin/videos/video/play/?video={video.pk}")

    def test_inference_play_picks_the_marketing_tab_for_renders(self):
        from videos.models import InferenceJob  # noqa: PLC0415

        video = self._video()
        plain = InferenceJob.objects.create(video=video, model_source=InferenceJob.EXPORTED,
                                            artifact_path="m.onnx", frames_total=10, frames_processed=4)
        render = InferenceJob.objects.create(video=video, model_source=InferenceJob.EXPORTED,
                                             artifact_path="m.onnx", render_style={"box_style": "corners"})
        body = self.client.get(f"/api/media/inference/{plain.pk}/play").json()
        self.assertEqual(body["resource"], "videos.inferencejob")
        self.assertFalse(body["marketing"])
        self.assertEqual(body["model_label"], "m.onnx")
        self.assertEqual(body["frames_processed"], 4)
        self.assertEqual(body["urls"]["stream"], f"/admin/videos/inferencejob/stream/?job={plain.pk}")
        body = self.client.get(f"/api/media/inference/{render.pk}/play").json()
        self.assertEqual(body["resource"], "videos.marketingvideo")
        self.assertTrue(body["urls"]["classic"].startswith("/admin/videos/marketingvideo/play/"))

    def test_vlm_play_context(self):
        from vlm.models import VlmVideo  # noqa: PLC0415

        video = VlmVideo.objects.create(name="v1", filename="v1.mp4", source_fps=25.0, width=640, height=480)
        body = self.client.get(f"/api/media/vlm/{video.pk}/play").json()
        self.assertEqual(body["width"], 640)
        self.assertEqual(body["runs"], [])
        self.assertEqual(body["urls"]["stream"], f"/admin/vlm/vlmvideo/stream/?video={video.pk}")

    def test_segments_get_and_save_through_the_classic_view(self):
        video = self._video()
        url = f"/api/media/videos/{video.pk}/segments"
        body = self.client.get(url).json()
        self.assertEqual(body["segments"], [])
        self.assertTrue(body["can_change"])
        r = self.client.post(url, data=json.dumps({
            "segments": [{"label": "fall", "start": 3, "end": 5.5, "note": "x"},
                         {"label": "fire", "start": 1, "end": 2}],
            "complete": True,
        }), content_type="application/json")
        self.assertEqual(r.status_code, 200, r.content)
        saved = r.json()
        self.assertTrue(saved["complete"])
        self.assertEqual([s["label"] for s in saved["segments"]], ["fire", "fall"])
        video.refresh_from_db()
        self.assertTrue(video.incidents_marked)
        self.assertEqual(sorted(self.client.get(url).json()["classes"]), ["fall", "fire"])

    def test_segments_rejects_a_bad_segment(self):
        video = self._video()
        r = self.client.post(f"/api/media/videos/{video.pk}/segments",
                             data=json.dumps({"segments": [{"label": "fall", "start": 4, "end": 2}]}),
                             content_type="application/json")
        self.assertEqual(r.status_code, 400)
        self.assertIn("start", r.json()["error"])
        self.assertEqual(video.segments.count(), 0)

    def test_camera_live_reads_the_cached_boxes_when_annotated(self):
        from cameras.models import Camera  # noqa: PLC0415

        cam = Camera.objects.create(name="gate", rtsp_url="rtsp://x/1")
        boxes = [{"class_name": "person", "confidence": 0.91, "xyxy": [1, 2, 3, 4]}]
        with mock.patch("cameras.services.frame_cache.get_boxes", return_value=boxes) as get:
            raw = self.client.get(f"/api/media/cameras/{cam.pk}/live").json()
            get.assert_not_called()
            ann = self.client.get(f"/api/media/cameras/{cam.pk}/live?annotated=1").json()
        self.assertEqual(raw["boxes"], [])
        self.assertIsNone(raw["inference"])
        self.assertEqual(raw["urls"]["mjpeg"], f"/admin/cameras/camera/mjpeg/?camera={cam.pk}")
        self.assertEqual(ann["boxes"], [{"class_name": "person", "confidence": 0.91}])
        self.assertTrue(ann["urls"]["mjpeg"].endswith("&annotated=1"))

    def _run(self, **kw):
        from videos.models import VideoEvalRun  # noqa: PLC0415

        return VideoEvalRun.objects.create(
            test_set_name_snapshot="set", model_source=VideoEvalRun.EXPORTED,
            artifact_path=kw.pop("artifact_path", "/tmp/x.pt"), score_threshold=0.4,
            prediction_floor=0.05, frame_stride=3, **kw)

    def test_compare_reports_why_two_runs_cannot_be_compared(self):
        a, b = self._run(), self._run(artifact_path="/tmp/y.pt")
        body = self.client.get(f"/api/media/video-evals/compare?a={a.pk}&b={b.pk}").json()
        self.assertEqual(body["a"]["pk"], a.pk)
        self.assertTrue(body["problems"])
        self.assertEqual(body["gt_choices"], [])
        self.assertEqual(body["urls"]["data"], "/admin/videos/videoevalrun/compare/data/")
        self.assertEqual(body["urls"]["rules"], "/admin/videos/videoevalrun/compare/rules/")
        self.assertEqual(body["urls"]["best"], "/admin/videos/videoevalrun/compare/best/")
        self.assertTrue(body["default_variants"])
        self.assertEqual(body["a"]["analytics"], f"/admin/videos/videoevalrun/{a.pk}/analytics/")

    def test_compare_ids_orders_older_run_first(self):
        older, newer = self._run(), self._run(artifact_path="/tmp/y.pt")
        body = self.client.get(f"/api/media/video-evals/compare?ids={newer.pk},{older.pk}").json()
        self.assertEqual((body["a"]["pk"], body["b"]["pk"]), (older.pk, newer.pk))
        r = self.client.get(f"/api/media/video-evals/compare?ids={older.pk}")
        self.assertEqual(r.status_code, 400)
        self.assertEqual(self.client.get("/api/media/video-evals/compare?a=1&b=").status_code, 404)

    def test_watch_serves_a_clips_predictions_as_top_left_boxes(self):
        import tempfile  # noqa: PLC0415
        from pathlib import Path  # noqa: PLC0415

        run = self._run()
        quiet = self._video(name="a-quiet")
        busy = self._video(name="b-busy", negative=True)
        run.videos.set([quiet, busy])
        run.negative_videos.set([busy])
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "preds.jsonl"
            out.write_text("\n".join(json.dumps(r) for r in [
                {"kind": "header", "fps": 25, "frame_count": 100, "stride": 3},
                {"f": 0, "t": 0, "b": [["gun", 0.9, 0.5, 0.5, 0.2, 0.4]]},
                {"f": 3, "t": 0.12, "error": "boom"},
                {"f": 6, "t": 0.24, "b": []},
            ]) + "\n")
            missing = Path(tmp) / "nope.jsonl"
            with mock.patch("videos.services.video_eval.predictions_path",
                            side_effect=lambda _r, vid: out if vid == busy.pk else missing):
                body = self.client.get(f"/api/media/video-evals/{run.pk}/watch").json()
                picked = self.client.get(
                    f"/api/media/video-evals/{run.pk}/watch?video={quiet.pk}").json()
            r = self.client.get(f"/api/media/video-evals/{run.pk}/watch?video=999999")
        self.assertEqual([c["name"] for c in body["clips"]], ["a-quiet", "b-busy"])
        self.assertEqual([c["has_predictions"] for c in body["clips"]], [False, True])
        clip = body["clip"]  # defaults to the first clip with predictions
        self.assertEqual(clip["pk"], busy.pk)
        self.assertEqual((clip["fps"], clip["frames"], clip["stride"]), (25, 100, 3))
        self.assertEqual(clip["classes"], ["gun"])
        self.assertEqual(clip["predictions"], {"0": [["gun", 0.9, 0.4, 0.3, 0.2, 0.4]], "6": []})
        self.assertEqual(clip["error_frames"], [3])
        self.assertEqual(clip["stream"], f"/admin/videos/video/stream/?video={busy.pk}")
        self.assertEqual(body["score_threshold"], 0.4)
        self.assertFalse(body["vlm"])
        self.assertEqual(picked["clip"]["pk"], quiet.pk)
        self.assertEqual(picked["clip"]["predictions"], {})
        self.assertEqual(r.status_code, 404)
        self.assertEqual(self.client.get("/api/media/video-evals/999999/watch").status_code, 404)
