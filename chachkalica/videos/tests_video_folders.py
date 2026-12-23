"""The video matrix's folder rows: one video eval split by the Videos-tab
folder its clips are in, from the eval's own stored predictions, with every
folder read at the rule and confidence the whole set uses."""

from unittest import mock

from django.contrib.auth import get_user_model
from django.contrib.contenttypes.models import ContentType

from admin_folders.models import AdminFolder
from admin_folders.services import move_to_folder
from console import eval_metrics
from console.summary import folder_parts
from videos.models import Video, VideoEvalRun
from videos.tests_video_matches import VideoMatchBase


class FolderSplitTests(VideoMatchBase):
    def setUp(self):
        super().setUp()
        self.client.force_login(get_user_model().objects.create_superuser("vf", "vf@example.com", "pw"))
        VideoEvalRun.objects.filter(pk=self.run.pk).update(status=VideoEvalRun.OK)
        self.run.refresh_from_db()
        eval_metrics.cache.clear()
        self._file("pistol", self.armed)
        self._file("meva", self.empty)

    def _file(self, name, *videos):
        folder, _ = AdminFolder.objects.get_or_create(
            content_type=ContentType.objects.get_for_model(Video), name=name, parent=None, section=None)
        move_to_folder(Video, None, list(videos), folder)

    def _score(self, *variants):
        eval_metrics.video_metrics(self.run)
        for variant in variants:
            eval_metrics.score_video_folders(self.run.pk, variant)
        eval_metrics.cache.clear()  # a fresh web process: only the files are left

    def _get(self, path):
        with mock.patch("django_rq.get_queue") as get_queue:
            r = self.client.get(f"/api/video-evals/{self.run.pk}/{path}")
        self.queued = [c.kwargs["job_id"] for c in get_queue.return_value.enqueue.call_args_list]
        return r

    def test_nothing_is_scored_in_web(self):
        self.assertEqual(self._get("parts").status_code, 202)
        self.assertEqual(self.queued, [f"video-metrics-{self.run.pk}"])
        self._score()
        self.assertEqual(self._get("parts").status_code, 202)
        self.assertEqual(self.queued, [f"video-folders-{self.run.pk}-alerts", f"video-folders-{self.run.pk}-frame"])

    def test_alerts_are_served_before_the_frame_metrics(self):
        self._score("alerts")
        body = self._get("parts").json()
        self.assertTrue(body["frame_pending"])
        self.assertEqual(self.queued, [f"video-folders-{self.run.pk}-frame"])
        self.assertEqual(set(body["parts"]), {"pistol", "meva"})
        self.assertNotIn("map50", body["parts"]["pistol"])

    def test_folders_add_up_to_the_whole_set(self):
        self._score("alerts", "frame")
        whole = eval_metrics.stored_video_metrics(self.run)
        body = self._get("parts").json()
        self.assertFalse(body["frame_pending"])
        self.assertEqual(self.queued, [])
        pistol, meva = body["parts"]["pistol"], body["parts"]["meva"]
        self.assertEqual((pistol["clips"], meva["clips"]), (1, 1))
        self.assertEqual((pistol["frames"], meva["frames"]), (4, 2))
        self.assertEqual((pistol["targets"], meva["targets"]), (4, 0))
        self.assertTrue(meva["negative"])
        self.assertEqual(pistol["f1_conf"], whole["f1_conf"])
        for side in ("tp", "fp"):
            self.assertEqual([a + b for a, b in zip(pistol["sweep"][side], meva["sweep"][side])],
                             whole["sweep"][side])
        self.assertEqual(pistol["incidents"] + meva["incidents"], whole["incidents"])
        # Every setting: caught, false alarms and alerts split between the folders.
        grid = eval_metrics.stored_alert_grid(self.run)
        folders = eval_metrics.stored_video_folders(self.run, "alerts")
        reads = [eval_metrics._grid_reader(f["grid"]) for f in folders.values()]
        self.assertTrue(grid["rows"])
        for row in grid["rows"]:
            setting = eval_metrics._grid_entry(grid, row)
            got = [read(setting) for read in reads]
            for field in ("caught", "false_alarms", "alerts"):
                self.assertEqual(sum(g[field] for g in got), setting[field], (field, setting))

    def test_folders_are_read_at_the_whole_sets_rule(self):
        self._score("alerts")
        key = eval_metrics._video_metrics_key(self.run)[0]
        whole = {**eval_metrics.stored_video_metrics(self.run),
                 "catch_1fah_rule": {"k": 1, "n": 1, "conf": 0.5, "per_hour": 1.0}}
        eval_metrics._store_metrics(self.run, key, whole)
        parts = self._get("parts").json()["parts"]
        for part in parts.values():
            rule = part["catch_1fah_rule"]
            self.assertEqual((rule["k"], rule["n"], rule["conf"]), (1, 1, 0.5))
        self.assertEqual(parts["pistol"]["catch_1fah"], 1.0)
        self.assertIsNone(parts["meva"]["catch_1fah"])      # nothing to catch there,
        self.assertEqual(parts["meva"]["catch_1fah_rule"]["false_alarms"], 1)  # only to raise

    def test_a_picked_rule_and_budget_split_too(self):
        self._score("alerts")
        body = self._get("at-rule?k=1&n=1&split=1").json()
        self.assertEqual(set(body["parts"]), {"pistol", "meva"})
        for i, e in enumerate(body["by_conf"]):
            mine = [p["by_conf"][i] for p in body["parts"].values()]
            self.assertEqual({m["conf"] for m in mine}, {e["conf"]})
            self.assertEqual(sum(m["false_alarms"] for m in mine), e["false_alarms"])
        body = self._get("at-fa-rate?per_hour=100000&split=1").json()
        best = body["best"]
        for part in body["parts"].values():
            self.assertEqual([part["best"][k] for k in ("k", "n", "conf")], [best[k] for k in ("k", "n", "conf")])
        self.assertEqual(sum(p["best"]["caught"] for p in body["parts"].values()), best["caught"])
        # Unsplit answers are as before.
        self.assertNotIn("parts", self._get("at-rule?k=1&n=1").json())

    def test_another_iou_is_scored_apart(self):
        self._score("alerts", "frame")
        self.assertTrue(self._get("parts?iou=0.1").json()["frame_pending"])
        self.assertEqual(self.queued, [f"video-folders-{self.run.pk}-iou0_10"])
        eval_metrics.score_video_folders(self.run.pk, "iou0.10")
        body = self._get("parts?iou=0.1").json()
        self.assertFalse(body["frame_pending"])
        self.assertEqual(body["parts"]["pistol"]["targets"], 4)

    def test_slices_survive_a_negatives_only_bucket(self):
        # ``alert_by_conf`` in the stored metrics is a list, not a confidence.
        self._score()
        self.assertTrue(eval_metrics.stored_video_metrics(self.run)["alert_by_conf"])
        zero = eval_metrics.video_slices(self.run)["crowding"]["buckets"][0]["metrics"]
        self.assertTrue(zero["negative"])

    def test_moving_a_clip_scores_again(self):
        self._score("alerts", "frame")
        self._file("pistol", self.empty)
        self.assertEqual(self._get("parts").status_code, 202)
        self._score("alerts", "frame")
        self.assertEqual(list(self._get("parts").json()["parts"]), ["pistol"])

    def test_which_test_sets_open(self):
        loose = self._video("loose")
        ids = {self.armed.pk, self.empty.pk}
        self.assertEqual(folder_parts({"both": ids, "one": {self.armed.pk}, "none": {loose.pk},
                                       "some": {self.armed.pk, loose.pk}}),
                         {"both": ["meva", "pistol"], "some": ["(no folder)", "pistol"]})
