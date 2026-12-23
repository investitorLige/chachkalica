"""The console's video box labeller: drafts stay out of the labels tree evals
scan; a clip saved as done is a label document in the Label Studio sync format."""

import json
import tempfile
from pathlib import Path
from unittest import mock

from django.contrib.auth import get_user_model
from django.test import TestCase, override_settings
from django.urls import include, path

from fleetsite import urls as site_urls
from videos.models import Video, VideoTestSet
from videos.services import video_boxes, video_labels

urlpatterns = [path("api/", include("console.media_pages")), *site_urls.urlpatterns]

PROBE = {"fps": 30.0, "frames": 100, "width": 640, "height": 360}


def _track(label="gun", keyframes=None, **kw):
    return {"id": kw.get("id", "a"), "label": label,
            "keyframes": keyframes or [[0, True, 0.1, 0.2, 0.3, 0.4, 0], [50, False, 0.2, 0.2, 0.3, 0.4, 0]]}


class ParseTracksTests(TestCase):
    def test_sorts_dedupes_and_clamps(self):
        tracks = video_boxes.parse_tracks([_track(keyframes=[
            [10, True, 0.9, 0.5, 0.5, 0.2, 0], [2, True, -0.1, 0.1, 0.2, 0.2, 0], [10, True, 0.5, 0.5, 0.1, 0.1, 0]])], 100)
        kfs = tracks[0]["keyframes"]
        self.assertEqual([k[0] for k in kfs], [2, 10])
        self.assertEqual(kfs[0][2], 0.0)  # x clamped into the frame
        self.assertEqual(kfs[1][2:6], [0.5, 0.5, 0.1, 0.1])  # last write for a frame wins

    def test_rejects_bad_input(self):
        for items, needle in (
            ([_track(label="")], "class"),
            ([_track(keyframes=[[100, True, 0.1, 0.1, 0.1, 0.1, 0]])], "outside"),
            ([_track(keyframes=[[1, True, 0.1, 0.1, 0, 0.1, 0]])], "empty"),
            ([_track(keyframes=[[1, True, "x", 0.1, 0.1, 0.1, 0]])], "number"),
            ("nope", "list"),
        ):
            with self.assertRaisesRegex(ValueError, needle):
                video_boxes.parse_tracks(items, 100)

    def test_duplicate_ids_are_made_unique(self):
        tracks = video_boxes.parse_tracks([_track(id="a"), _track(id="a")], 100)
        self.assertEqual(len({t["id"] for t in tracks}), 2)


@override_settings(ROOT_URLCONF=__name__)
class BoxesApiTests(TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        for target in ("videos.services.video_boxes.videos_root", "videos.services.video_labels.videos_root"):
            patcher = mock.patch(target, return_value=root)
            patcher.start()
            self.addCleanup(patcher.stop)
        for target, value in (("videos.services.video_labels.probe", PROBE),
                              ("videos.models.Video.exists", True)):
            patcher = mock.patch(target, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.addCleanup(self.tmp.cleanup)
        self.root = root
        self.user = get_user_model().objects.create_superuser("ops", "ops@example.com", "pw")
        self.client.force_login(self.user)
        self.video = Video.objects.create(name="clip", filename="clip.mp4")
        self.url = f"/api/media/videos/{self.video.pk}/boxes"

    def _post(self, tracks, done):
        return self.client.post(self.url, data=json.dumps({"tracks": tracks, "done": done}),
                                content_type="application/json")

    def test_get_offers_test_set_and_classes_txt_classes(self):
        (self.root / "classes.txt").write_text("gun\nknife\n")
        VideoTestSet.objects.create(name="s", classes_text="person\ngun").videos.add(self.video)
        body = self.client.get(self.url).json()
        self.assertEqual(body["classes"], ["person", "gun", "knife"])
        self.assertEqual((body["fps"], body["frames"]), (30.0, 100))
        self.assertEqual(body["tracks"], [])
        self.assertFalse(body["done"])
        self.assertEqual(body["annotator"], "ops")

    def test_draft_stays_out_of_the_labels_tree(self):
        r = self._post([_track()], done=False)
        self.assertEqual(r.status_code, 200, r.content)
        self.assertIsNone(video_labels.load_labels("ops", self.video.pk))
        self.assertTrue(video_boxes.draft_path("ops", self.video.pk).is_file())
        body = self.client.get(self.url).json()
        self.assertFalse(body["done"])
        self.assertEqual(body["tracks"][0]["label"], "gun")

    def test_done_writes_a_label_document_evals_read(self):
        self._post([_track()], done=False)
        r = self._post([_track()], done=True)
        self.assertEqual(r.status_code, 200, r.content)
        self.assertFalse(video_boxes.draft_path("ops", self.video.pk).exists())
        doc = video_labels.load_labels("ops", self.video.pk)
        self.assertEqual((doc["fps"], doc["frames_count"], doc["classes"]), (30.0, 100, ["gun"]))
        boxes = video_labels.expand(doc)
        self.assertEqual(sorted(boxes)[:1], [0])
        self.assertEqual(max(boxes), 50)  # shown on the disabling keyframe, gone after
        self.assertTrue(self.client.get(self.url).json()["done"])

    def test_back_to_draft_withdraws_only_its_own_document(self):
        self._post([_track()], done=True)
        self._post([_track()], done=False)
        self.assertIsNone(video_labels.load_labels("ops", self.video.pk))
        # A document someone else wrote (sync, import) is never removed.
        other = video_labels.labels_path("ops", self.video.pk)
        other.write_text(json.dumps({"tracks": [], "source": "import"}))
        self._post([_track()], done=False)
        self.assertTrue(other.is_file())

    def test_bad_track_is_400_and_writes_nothing(self):
        r = self._post([_track(label="")], done=True)
        self.assertEqual(r.status_code, 400)
        self.assertIn("class", r.json()["error"])
        self.assertIsNone(video_labels.load_labels("ops", self.video.pk))

    def test_classic_url_forwards_to_the_console(self):
        r = self.client.get(f"/admin/videos/video/{self.video.pk}/boxes/")
        self.assertRedirects(r, f"/app/video-boxes/{self.video.pk}", fetch_redirect_response=False)

