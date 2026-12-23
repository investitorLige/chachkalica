"""Importing a folder of COCO-labelled clips, and scoring through a class map."""

import json
import tempfile
from pathlib import Path
from unittest import mock

from django.contrib.admin.helpers import ACTION_CHECKBOX_NAME
from django.contrib.auth import get_user_model
from django.contrib.contenttypes.models import ContentType
from django.core.management import call_command
from django.urls import reverse

from videos.models import Video, VideoEvalRun, VideoTestSet
from videos.services import video_analytics, video_import, video_labels, video_matches
from admin_folders.models import AdminFolder
from training.services import tag_analytics
from videos.services.video_analytics import Rule
from videos.tests_video_eval import VideoEvalBase, _write_clip
from videos.tests_video_matches import VideoMatchBase


def _coco(frames, boxes, category="Handgun", size=(64, 48)):
    """``boxes``: ``{frame: [x, y, w, h] in pixels}``, frames 0-based."""
    return {
        "categories": [{"id": 1, "name": category}],
        "images": [{"id": i + 1, "width": size[0], "height": size[1],
                    "file_name": "video.mp4"} for i in range(frames)],
        "annotations": [{"id": n, "image_id": f + 1, "category_id": 1, "bbox": box}
                        for n, (f, box) in enumerate(sorted(boxes.items()), start=1)],
    }


class TracksFromCocoTests(VideoEvalBase):
    def test_one_track_per_run_of_frames_hidden_after_its_last_box(self):
        tracks, frames, classes = video_import.tracks_from_coco(_coco(
            12, {2: [0, 0, 32, 24], 3: [1, 0, 32, 24], 4: [2, 0, 32, 24],
                 8: [0, 0, 16, 12]}))
        self.assertEqual((frames, classes), (12, ["Handgun"]))
        self.assertEqual(len(tracks), 2)  # the gap 5–7 splits it
        first, second = tracks
        self.assertEqual([k[0] for k in first["keyframes"]], [2, 3, 4])
        self.assertEqual([k[1] for k in first["keyframes"]], [True, True, False])
        self.assertEqual(first["keyframes"][0][2:6], [0.0, 0.0, 0.5, 0.5])
        document = {"frames_count": 12, "tracks": tracks}
        visible = video_labels.expand(document)
        self.assertEqual(sorted(visible), [2, 3, 4, 8])
        self.assertAlmostEqual(visible[3][0][2], (1 + 16) / 64)  # cx, exact per frame
        self.assertAlmostEqual(visible[8][0][4], 0.25)

    def test_boxes_are_clamped_to_the_frame(self):
        tracks, _, _ = video_import.tracks_from_coco(_coco(2, {0: [-4, 40, 20, 20]}))
        _f, _on, x, y, w, h, _r = tracks[0]["keyframes"][0]
        self.assertEqual((x, y), (0.0, round(40 / 48, 6)))
        self.assertAlmostEqual(x + w, 16 / 64, places=5)
        self.assertAlmostEqual(y + h, 1.0, places=5)


class ImportSourceTests(VideoEvalBase):
    def setUp(self):
        super().setUp()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.source = Path(self.tmp.name) / "Gun_Action"
        for folder, clip, labels in (
                ("Handgun", "PAH1", _coco(12, {0: [0, 0, 32, 24], 1: [0, 0, 32, 24]})),
                ("Handgun", "PAH2", None),
                ("Handgun", "PAH3", _coco(9, {0: [0, 0, 8, 8]})),          # wrong length
                ("Machine_Gun", "PAW1", _coco(12, {5: [0, 0, 8, 8]}, "Machine_Gun")),
                ("No_Gun", "N1", None)):
            clip_dir = self.source / folder / clip
            clip_dir.mkdir(parents=True)
            _write_clip(clip_dir / "video.mp4")
            if labels is not None:
                (clip_dir / "label.json").write_text(json.dumps(labels))

    def test_imports_clips_ground_truth_negatives_and_a_test_set(self):
        summary = video_import.import_source(self.source, log=lambda *_: None)
        self.assertEqual((summary["clips"], summary["labelled"], summary["negative"]),
                         (5, 2, 1))
        self.assertEqual(summary["unlabelled"], ["Handgun · PAH2"])
        self.assertEqual(len(summary["skipped_labels"]), 1)
        self.assertEqual(summary["classes"], ["Handgun", "Machine_Gun"])

        video = Video.objects.get(name="Handgun · PAH1")
        self.assertEqual(video.filename, "Gun_Action/Handgun/PAH1.mp4")
        self.assertTrue(video.exists())
        self.assertEqual(video.path().stat().st_ino,
                         (self.source / "Handgun/PAH1/video.mp4").stat().st_ino)
        negatives = VideoTestSet.objects.get(name="Gun_Action").negative_ids()
        self.assertIn(Video.objects.get(name="No_Gun · N1").pk, negatives)
        self.assertNotIn(Video.objects.get(name="Handgun · PAH2").pk, negatives)

        document = video_labels.load_labels("Gun_Action", video.pk)
        self.assertEqual((document["frames_count"], document["annotator"]), (12, "Gun_Action"))
        self.assertEqual(sorted(video_labels.expand(document)), [0, 1])

        test_set = VideoTestSet.objects.get(name="Gun_Action")
        self.assertEqual(test_set.videos.count(), 5)
        self.assertEqual(test_set.class_names(), ["Handgun", "Machine_Gun"])

        # Re-running refreshes in place.
        video_import.import_source(self.source, log=lambda *_: None)
        self.assertEqual(Video.objects.filter(filename__startswith="Gun_Action/").count(), 5)
        self.assertEqual(VideoTestSet.objects.filter(name="Gun_Action").count(), 1)

    def test_folders_rename_and_move_an_older_import_in_place(self):
        video_import.import_source(self.source, log=lambda *_: None)
        pistol = Video.objects.get(name="Handgun · PAH1")
        # As the first version of the importer left it.
        legacy = Path("Gun_Action/Handgun/PAH1.mp4")
        pistol.path().rename(self.root / legacy)
        pistol.filename, pistol.name = str(legacy), "Gun_Action/Handgun/PAH1"
        pistol.save()

        summary = video_import.import_source(
            self.source, folder_names={"Handgun": "pistol", "No_Gun": "no_pistol(hands)"},
            log=lambda *_: None)
        pistol.refresh_from_db()
        self.assertEqual((pistol.name, pistol.filename),
                         ("pistol · PAH1", "Gun_Action/pistol/PAH1.mp4"))
        self.assertTrue(pistol.exists())
        self.assertFalse((self.root / legacy).exists())
        self.assertFalse((self.root / "Gun_Action/Handgun").exists())
        self.assertGreaterEqual(summary["moved"], 1)
        self.assertEqual(AdminFolder.objects.get(name="no_pistol(hands)").items.count(), 1)
        self.assertEqual(Video.objects.filter(filename__startswith="Gun_Action/").count(), 5)
        # Labels are keyed by pk, so they follow the row.
        self.assertIsNotNone(video_labels.load_labels("Gun_Action", pistol.pk))

    def test_clips_are_filed_in_admin_folders(self):
        video_import.import_source(self.source, folder_names={"Handgun": "pistol"},
                                   log=lambda *_: None)
        get_user_model().objects.create_superuser("admin", "a@b.co", "pw")
        self.client.login(username="admin", password="pw")
        url = reverse("admin:videos_video_changelist")
        pistol = AdminFolder.objects.get(name="pistol")
        self.assertEqual(pistol.items.count(), 3)
        page = self.client.get(url, {"folder": pistol.pk})
        self.assertContains(page, "pistol · PAH1")
        self.assertNotContains(page, "No_Gun · N1")
        # Re-filing under a new name moves rather than duplicates.
        video_import.import_source(self.source, folder_names={"Handgun": "handguns"},
                                   log=lambda *_: None)
        self.assertEqual(pistol.items.count(), 0)
        self.assertEqual(AdminFolder.objects.get(name="handguns").items.count(), 3)
        self.assertEqual(Video.objects.filter(filename__startswith="Gun_Action/").count(), 5)

    def test_command(self):
        call_command("import_video_dataset", str(self.source), "--test-set", "ga",
                     stdout=open("/dev/null", "w"))
        self.assertEqual(VideoTestSet.objects.get(name="ga").videos.count(), 5)


class ClassMapScoringTests(VideoMatchBase):
    """The fixture's labels say ``gun``; renamed ``Handgun`` here, they score
    nothing against the model's ``gun`` until the run maps them back."""

    def setUp(self):
        super().setUp()
        path = video_labels.labels_path("ana", self.armed.pk)
        document = json.loads(path.read_text())
        for track in document["tracks"]:
            track["label"] = "Handgun"
        path.write_text(json.dumps(document))
        self.run.test_set.classes_text = "Handgun\nknife"
        self.run.test_set.save()

    def test_unmapped_labels_score_nothing(self):
        lab = video_analytics.report(self.run, Rule(conf=0.5, classes=frozenset({"gun"})),
                                     gt="ana")["labelled"]
        self.assertEqual(lab["incidents"], 0)
        with self.assertRaisesMessage(ValueError, "share no name"):
            self.run.test_set.classes_text = "Handgun"
            self.run.test_set.save()
            video_matches.build(self.run, "ana")

    def test_the_map_puts_labels_in_the_model_space(self):
        self.run.class_map = {"Handgun": "gun", "knife": None}
        self.run.save()
        lab = video_analytics.report(self.run, Rule(conf=0.5, classes=frozenset({"gun"})),
                                     gt="ana")["labelled"]
        self.assertEqual((lab["incidents"], lab["caught"]), (1, 1))
        summary = video_matches.build(self.run, "ana")
        table = json.loads((video_matches.scoring_dir(self.run, "ana")
                            / video_matches.MATCH_TABLE_NAME).read_text())
        self.assertEqual(list(table["classes"].values()), ["gun"])
        self.assertTrue(summary)

    @mock.patch("videos.admin._queue")
    def test_wizard_stores_the_posted_map(self, _queue):
        get_user_model().objects.create_superuser("admin", "a@b.co", "pw")
        self.client.login(username="admin", password="pw")
        url = reverse("admin:videos_videotestset_changelist")
        resp = self.client.post(url, {
            "action": "evaluate", ACTION_CHECKBOX_NAME: [self.run.test_set.pk],
            "model_source": VideoEvalRun.TRAINED, "trained_model": self.tm.pk,
            "pipeline": "raw", "score_threshold": "0.5", "prediction_floor": "0.05",
            "frame_stride": "5", "apply": "1", "class_map__Handgun": "gun",
            "class_map__knife": ""})
        self.assertEqual(resp.status_code, 302, resp.content[:2000])
        run = VideoEvalRun.objects.latest("pk")
        self.assertEqual(run.class_map, {"Handgun": "gun", "knife": None})

    def test_check_classes_endpoint_reads_the_test_set(self):
        get_user_model().objects.create_superuser("admin", "a@b.co", "pw")
        self.client.login(username="admin", password="pw")
        body = self.client.post(reverse("class-sync"), {
            "model_source": VideoEvalRun.TRAINED, "trained_model": self.tm.pk,
            "video_test_set": self.run.test_set.pk}).json()
        self.assertEqual(body["dataset_classes"], ["Handgun", "knife"])
        self.assertEqual(body["suggested"], {"Handgun": None, "knife": "knife"})


class OneClassWithTagTests(ImportSourceTests):
    def test_every_box_is_gun_and_keeps_its_kind_as_a_tag(self):
        summary = video_import.import_source(
            self.source, as_class="gun", tag_name="weapon_type",
            tag_values={"Machine_Gun": "rifle", "Handgun": "handgun"}, log=lambda *_: None)
        self.assertEqual(summary["classes"], ["gun"])
        self.assertEqual(VideoTestSet.objects.get(name="Gun_Action").class_names(), ["gun"])
        rifle = Video.objects.get(name="Machine_Gun · PAW1")
        (track,) = video_labels.load_labels("Gun_Action", rifle.pk)["tracks"]
        self.assertEqual((track["label"], track["tags"]), ("gun", {"weapon_type": "rifle"}))


class TrackTagSliceTests(VideoMatchBase):
    def test_a_track_tag_becomes_a_box_slice(self):
        self._labels(self.armed, [{"id": "t1", "label": "gun", "tags": {"weapon_type": "rifle"},
                                   "keyframes": [[0, True, 0.1, 0.1, 0.2, 0.2, 0.0]]}])
        table, index, _sources = self._loaded()
        definition = index.tag("weapon_type")
        self.assertIsNotNone(definition)
        self.assertEqual(definition.counts.get("rifle"), 4)
        rifle = tag_analytics.slice_metrics(table, index, [("weapon_type", "rifle")])
        self.assertAlmostEqual(rifle["recall"], 0.5)


class PlayerOverlayTests(VideoMatchBase):
    def test_play_page_carries_the_label_boxes(self):
        self._labels(self.armed, [{"id": "t1", "label": "gun", "tags": {"weapon_type": "rifle"},
                                   "keyframes": [[2, True, 0.1, 0.1, 0.2, 0.2, 0.0],
                                                 [3, False, 0.1, 0.1, 0.2, 0.2, 0.0]]}])
        (source,) = video_labels.overlay_sources(self.armed)
        self.assertEqual(source["name"], "ana")
        self.assertEqual(sorted(source["boxes"]), [2, 3])
        self.assertEqual(source["boxes"][2][0], ["gun", 0.1, 0.1, 0.2, 0.2, "rifle"])
        get_user_model().objects.create_superuser("admin", "a@b.co", "pw")
        self.client.login(username="admin", password="pw")
        page = self.client.get(reverse("admin:videos_video_play"), {"video": self.armed.pk})
        self.assertContains(page, 'id="vp-label-data"')
        self.assertContains(page, "video_player.js")
        page = self.client.get(reverse("admin:videos_video_play"), {"video": self.empty.pk})
        self.assertNotContains(page, "video_player.js")


class FolderTagTests(VideoMatchBase):
    def test_a_clips_folder_is_a_frame_slice(self):
        from admin_folders.services import move_to_folder

        folder = AdminFolder.objects.create(
            content_type=ContentType.objects.get_for_model(Video), name="no_pistol(hands)")
        move_to_folder(Video, None, [self.empty], folder)
        table, index, _sources = self._loaded()
        hands = tag_analytics.slice_metrics(table, index, [("folder", "no_pistol(hands)")])
        self.assertEqual((hands["gt"], hands["predictions"]), (0, 1))   # the negative clip
        self.assertEqual(index.tag("folder").counts.get("no_pistol(hands)"), 2)
