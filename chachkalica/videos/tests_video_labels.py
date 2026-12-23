"""Dense video labels: Label Studio tracking projects, sync, and interpolation."""

import json
from unittest import mock

from django.contrib.admin.helpers import ACTION_CHECKBOX_NAME
from django.contrib.auth import get_user_model
from django.test import TestCase
from django.urls import reverse

from fleet.models import Annotator
from videos import jobs
from videos.models import VideoAnnotationProject, VideoTestSet
from videos.services import video_labels
from videos.tests_video_eval import VideoEvalBase


def _point(frame, x, *, enabled=True, y=20.0, w=10.0, h=20.0, rotation=0):
    return {"frame": frame, "enabled": enabled, "rotation": rotation,
            "x": x, "y": y, "width": w, "height": h, "time": (frame - 1) / 10}


#: One track as Label Studio exports it: drawn at frame 1, moved by frame 11,
#: switched off at 21, back on at 31 and left on.
GUN_TRACK = {
    "id": "trk1", "type": "videorectangle", "from_name": "box", "to_name": "video",
    "origin": "manual",
    "value": {
        "framesCount": 50, "duration": 5.0, "labels": ["gun"],
        "sequence": [_point(11, 30.0), _point(1, 10.0),  # out of order on purpose
                     _point(21, 30.0, enabled=False), _point(31, 50.0)],
    },
}


class TrackParsingTests(TestCase):
    def test_keyframes_are_zero_based_fractions_in_frame_order(self):
        tracks, unlabelled = video_labels.tracks_from_result([GUN_TRACK])
        self.assertEqual(unlabelled, 0)
        self.assertEqual(tracks[0]["label"], "gun")
        self.assertEqual(tracks[0]["keyframes"][:2],
                         [[0, True, 0.1, 0.2, 0.1, 0.2, 0.0],
                          [10, True, 0.3, 0.2, 0.1, 0.2, 0.0]])
        self.assertEqual(tracks[0]["keyframes"][2][:2], [20, False])

    def test_label_from_a_separate_labels_item(self):
        item = json.loads(json.dumps(GUN_TRACK))
        del item["value"]["labels"]
        labels = {"id": "trk1", "type": "labels", "value": {"labels": ["knife"]}}
        tracks, _ = video_labels.tracks_from_result([item, labels])
        self.assertEqual(tracks[0]["label"], "knife")

    def test_a_track_without_a_label_is_dropped_and_counted(self):
        item = json.loads(json.dumps(GUN_TRACK))
        del item["value"]["labels"]
        tracks, unlabelled = video_labels.tracks_from_result([item])
        self.assertEqual((tracks, unlabelled), ([], 1))

    def test_rotated_box_is_scored_by_its_bounds(self):
        item = json.loads(json.dumps(GUN_TRACK))
        item["value"]["sequence"] = [_point(1, 50.0, y=50.0, w=10.0, h=20.0, rotation=90)]
        tracks, _ = video_labels.tracks_from_result([item])
        self.assertEqual(tracks[0]["keyframes"][0][6], 90.0)  # stored as drawn
        cx, cy, w, h = video_labels.box_at(tracks[0], 0)
        # 90° about the top-left corner swings the box to the left of it:
        # bounds x 0.3–0.5, y 0.5–0.6.
        self.assertAlmostEqual(cx, 0.4)
        self.assertAlmostEqual(cy, 0.55)
        self.assertAlmostEqual(w, 0.2)
        self.assertAlmostEqual(h, 0.1)

    def test_rotation_interpolates_along_the_shorter_turn(self):
        item = json.loads(json.dumps(GUN_TRACK))
        item["value"]["sequence"] = [
            _point(1, 50.0, y=50.0, w=10.0, h=10.0, rotation=170),
            _point(11, 50.0, y=50.0, w=10.0, h=10.0, rotation=-170)]
        tracks, _ = video_labels.tracks_from_result([item])
        # Halfway is 180°, not 0°: the box hangs up-left of its corner.
        cx, cy, _w, _h = video_labels.box_at(tracks[0], 5)
        self.assertAlmostEqual(cx, 0.45)
        self.assertAlmostEqual(cy, 0.45)


class InterpolationTests(TestCase):
    def setUp(self):
        tracks, _ = video_labels.tracks_from_result([GUN_TRACK])
        self.track = tracks[0]

    def at(self, frame, count=50):
        box = video_labels.box_at(self.track, frame, count)
        return None if box is None else tuple(round(v, 6) for v in box)

    def test_rules(self):
        self.assertEqual(self.at(0), (0.15, 0.3, 0.1, 0.2))      # first keyframe
        self.assertEqual(self.at(5), (0.25, 0.3, 0.1, 0.2))      # halfway to frame 10
        self.assertEqual(self.at(10), (0.35, 0.3, 0.1, 0.2))
        self.assertEqual(self.at(15), (0.35, 0.3, 0.1, 0.2))     # held until switched off
        self.assertEqual(self.at(20), (0.35, 0.3, 0.1, 0.2))     # shown on the off frame…
        self.assertIsNone(self.at(21))                           # …and gone after it
        self.assertIsNone(self.at(29))
        self.assertEqual(self.at(30), (0.55, 0.3, 0.1, 0.2))     # back on
        self.assertEqual(self.at(49), (0.55, 0.3, 0.1, 0.2))     # held to the end
        self.assertIsNone(self.at(50))                           # past the clip

    def test_nothing_before_the_first_keyframe(self):
        self.track["keyframes"][0][0] = 3
        self.assertIsNone(self.at(2))

    def test_expand(self):
        document = {"frames_count": 50, "tracks": [self.track]}
        frames = video_labels.expand(document)
        self.assertEqual(sorted(frames), [*range(0, 21), *range(30, 50)])
        self.assertEqual(frames[0][0][:2], ["trk1", "gun"])
        self.assertEqual(sorted(video_labels.expand(document, frames=[5, 25])), [5])


class AnnotationBase(VideoEvalBase):
    def setUp(self):
        super().setUp()
        self.annotator = Annotator.objects.create(username="ana", port=8501)
        self.clip = self._video("clip")
        self.other = self._video("other")
        self.test_set = VideoTestSet.objects.create(name="footage", classes_text="gun\nknife\n")
        self.test_set.videos.set([self.clip, self.other])
        self.project = VideoAnnotationProject.objects.create(
            test_set=self.test_set, annotator=self.annotator)


class SetupTests(AnnotationBase):
    @mock.patch("videos.services.video_labels.lsapi")
    def test_creates_project_and_one_task_per_clip(self, lsapi):
        lsapi.find_projects_by_title.return_value = []
        lsapi.create_project.return_value = 7
        lsapi.list_project_tasks.return_value = []
        result = video_labels.setup_project(self.project, "http://fleet:9000/")

        self.assertEqual(result, {"project_id": 7, "created": True, "imported": 2, "already": 0})
        config = lsapi.create_project.call_args.kwargs["label_config"]
        self.assertIn('frameRate="$fps"', config)
        self.assertIn('<VideoRectangle name="box" toName="video"/>', config)
        self.assertIn('<Label value="knife"/>', config)
        lsapi.update_project_label_config.assert_not_called()

        tasks = lsapi.import_tasks.call_args.kwargs["tasks"]
        data = tasks[0]["data"]
        self.assertEqual(data["video_id"], self.clip.pk)
        self.assertEqual(data["fps"], 10.0)
        self.assertEqual(data["frames"], 12)
        self.assertTrue(data["video"].startswith("http://fleet:9000/videos/ls/"))
        self.project.refresh_from_db()
        self.assertEqual(self.project.ls_project_id, 7)
        self.assertEqual(self.project.title, "footage (video) — ana")

    @mock.patch("videos.services.video_labels.lsapi")
    def test_rerun_imports_only_new_clips_and_pushes_the_config(self, lsapi):
        self.project.ls_project_id = 7
        self.project.save()
        lsapi.list_project_tasks.return_value = [{"data": {"video_id": self.clip.pk}}]
        result = video_labels.setup_project(self.project, "http://fleet:9000")
        self.assertEqual(result["imported"], 1)
        lsapi.create_project.assert_not_called()
        lsapi.update_project_label_config.assert_called_once()
        tasks = lsapi.import_tasks.call_args.kwargs["tasks"]
        self.assertEqual([t["data"]["video_id"] for t in tasks], [self.other.pk])

    def test_refuses_a_set_without_classes(self):
        self.test_set.classes_text = ""
        self.test_set.save()
        with self.assertRaisesRegex(RuntimeError, "list the classes"):
            video_labels.setup_project(self.project, "http://fleet:9000")

    @mock.patch("videos.services.video_labels.lsapi")
    def test_job_records_failure_on_the_row(self, lsapi):
        lsapi.find_projects_by_title.side_effect = RuntimeError("container down")
        with self.assertRaises(RuntimeError):
            jobs.setup_video_annotation(self.project.pk, "http://fleet:9000")
        self.project.refresh_from_db()
        self.assertEqual(self.project.last_status, "error")
        self.assertIn("container down", self.project.last_error)


class SyncTests(AnnotationBase):
    def setUp(self):
        super().setUp()
        self.project.ls_project_id = 7
        self.project.save()

    def _tasks(self):
        return [
            {"data": {"video_id": self.clip.pk, "name": "clip", "fps": 10.0, "frames": 12},
             "annotations": [
                 {"id": 1, "result": [], "was_cancelled": False},
                 {"id": 2, "result": [GUN_TRACK], "was_cancelled": False},
             ]},
            {"data": {"video_id": self.other.pk, "name": "other", "fps": 10.0, "frames": 12},
             "annotations": []},
        ]

    @mock.patch("videos.services.video_labels.lsapi")
    def test_writes_a_label_file_per_labelled_clip(self, lsapi):
        stale = video_labels.labels_path("ana", self.other.pk)
        stale.parent.mkdir(parents=True, exist_ok=True)
        stale.write_text("{}")
        lsapi.fetch_project_annotations.return_value = self._tasks()

        summary = jobs.sync_video_annotation(self.project.pk)

        document = video_labels.load_labels("ana", self.clip.pk)
        self.assertEqual(document["frames_count"], 50)   # Label Studio's own count
        self.assertEqual(document["fps"], 10.0)
        self.assertEqual(document["classes"], ["gun", "knife"])
        self.assertEqual(len(document["tracks"]), 1)
        self.assertFalse(stale.exists())   # no annotation any more -> no file
        self.assertEqual(summary[str(self.clip.pk)]["labelled_frames"], 41)
        self.assertEqual(summary[str(self.other.pk)]["status"], "not labelled")
        self.project.refresh_from_db()
        self.assertEqual(self.project.last_status, "ok")
        self.assertIsNotNone(self.project.last_synced_at)

    @mock.patch("videos.services.video_labels.lsapi")
    def test_flags_labels_outside_the_class_list(self, lsapi):
        tasks = self._tasks()
        track = json.loads(json.dumps(GUN_TRACK))
        track["value"]["labels"] = ["pistol"]
        tasks[0]["annotations"][1]["result"] = [track]
        lsapi.fetch_project_annotations.return_value = tasks
        summary = video_labels.sync_project(self.project)
        self.assertEqual(summary[str(self.clip.pk)]["unknown_classes"], ["pistol"])


class StreamViewTests(AnnotationBase):
    def test_streams_with_range_and_cors_without_login(self):
        url = video_labels.stream_url(self.clip, "")
        resp = self.client.get(url, HTTP_RANGE="bytes=0-9")
        self.assertEqual(resp.status_code, 206)
        self.assertEqual(resp["Access-Control-Allow-Origin"], "*")
        self.assertEqual(b"".join(resp.streaming_content),
                         self.clip.path().read_bytes()[:10])

    def test_rejects_a_forged_token(self):
        url = reverse("video-ls-stream", args=["not-a-token", "clip.avi"])
        self.assertEqual(self.client.get(url).status_code, 404)


class AdminTests(AnnotationBase):
    def setUp(self):
        super().setUp()
        get_user_model().objects.create_superuser("admin", "a@b.co", "pw")
        self.client.login(username="admin", password="pw")
        self.url = reverse("admin:videos_videotestset_changelist")

    def _post(self, **extra):
        return self.client.post(self.url, {
            "action": "set_up_annotation",
            ACTION_CHECKBOX_NAME: [str(self.test_set.pk)], **extra}, follow=True)

    def test_form_prefills_this_server(self):
        resp = self._post()
        self.assertContains(resp, 'name="base_url"')
        self.assertContains(resp, "http://testserver")
        self.assertContains(resp, "ana")

    @mock.patch("videos.admin._queue")
    def test_apply_queues_one_setup_per_annotator(self, queue):
        second = Annotator.objects.create(username="bo", port=8502)
        self._post(apply="1", annotators=[str(self.annotator.pk), str(second.pk)],
                   base_url="http://10.0.0.5:9000")
        self.assertEqual(VideoAnnotationProject.objects.count(), 2)
        self.assertEqual(queue.return_value.enqueue.call_count, 2)
        call = queue.return_value.enqueue.call_args_list[0]
        self.assertEqual(call.args[0], jobs.setup_video_annotation)
        self.assertEqual(call.args[2], "http://10.0.0.5:9000")

    def test_set_without_classes_is_refused(self):
        self.test_set.classes_text = ""
        self.test_set.save()
        resp = self._post()
        self.assertContains(resp, "Give every set its classes")

    @mock.patch("videos.admin._queue")
    def test_sync_action(self, queue):
        self.project.ls_project_id = 7
        self.project.save()
        self.client.post(reverse("admin:videos_videoannotationproject_changelist"), {
            "action": "sync", ACTION_CHECKBOX_NAME: [str(self.project.pk)]})
        queue.return_value.enqueue.assert_called_once_with(
            jobs.sync_video_annotation, self.project.pk)

    def test_project_page_renders_the_summary(self):
        self.project.ls_project_id = 7
        self.project.sync_summary = {str(self.clip.pk): {
            "name": "clip", "status": "labelled", "tracks": 1, "keyframes": 4,
            "labelled_frames": 40, "unlabelled_tracks": 1, "unknown_classes": []}}
        self.project.save()
        resp = self.client.get(reverse("admin:videos_videoannotationproject_change",
                                       args=[self.project.pk]))
        self.assertContains(resp, "frames with a box")
        self.assertContains(resp, "1 track(s) with no label dropped")
        resp = self.client.get(reverse("admin:videos_videoannotationproject_changelist"))
        self.assertContains(resp, "1 / 2")
        self.assertContains(resp, "/projects/7")
