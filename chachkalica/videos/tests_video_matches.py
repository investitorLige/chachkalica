"""A video eval scored per frame against tracked labels, through Tag analytics."""

import json
import os
import time
from unittest import mock

import numpy as np
from django.contrib.auth import get_user_model
from django.urls import reverse

from training.services import tag_analytics
from videos.services import video_eval, video_labels, video_matches, video_tag_analysis
from videos.tests_video_eval import VideoEvalBase

GUN = [0.1, 0.1, 0.2, 0.2]     # x, y, w, h — the tracked box
SHIFTED = [0.25, 0.25, 0.2, 0.2]
ELSEWHERE = [0.6, 0.6, 0.2, 0.2]


def _box(cls, conf, x, y, w, h):
    return [cls, conf, x + w / 2, y + h / 2, w, h]


class VideoMatchBase(VideoEvalBase):
    """Two clips scored at stride 3 with an operating threshold of 0.5.

    ``armed`` has one gun tracked through frames 0–11. The model finds it at
    frames 0 and 9, puts a box beside it at 3 (IoU < 0.5: a miss *and* a false
    positive), says nothing at 6, and calls a knife in empty space at 9.
    ``empty`` is negative: a confident gun at 0 is a false positive, a 0.3 one at
    3 is under the operating point, and frame 6 failed.

    At 0.5: five predictions, two right → precision 0.4; four labelled boxes,
    two found → recall 0.5.
    """

    def setUp(self):
        super().setUp()
        self.tm.classes = ["gun", "knife", "person"]
        self.tm.save()
        self.armed = self._video("armed")
        self.empty = self._video("empty", negative=True)
        self.run = self._run([self.armed, self.empty], frame_stride=3)
        self.run.test_set.classes_text = "gun\nknife"
        self.run.test_set.save()

        self._predictions(self.armed, [
            {"f": 0, "t": 0.0, "b": [_box("gun", 0.9, *GUN)], "brightness": 10.0, "contrast": 5.0},
            {"f": 3, "t": 0.3, "b": [_box("gun", 0.8, *SHIFTED)], "brightness": 60.0, "contrast": 5.0},
            {"f": 6, "t": 0.6, "b": [], "brightness": 120.0, "contrast": 5.0},
            {"f": 9, "t": 0.9, "b": [_box("gun", 0.6, *GUN), _box("knife", 0.7, *ELSEWHERE),
                                     _box("person", 0.99, *ELSEWHERE)],
             "brightness": 180.0, "contrast": 5.0},
        ])
        self._predictions(self.empty, [
            {"f": 0, "t": 0.0, "b": [_box("gun", 0.95, *ELSEWHERE)], "brightness": 30.0},
            {"f": 3, "t": 0.3, "b": [_box("gun", 0.3, *ELSEWHERE)], "brightness": 30.0},
            {"f": 6, "t": 0.6, "error": "boom"},
        ])
        self._labels(self.armed, [{"id": "t1", "label": "gun",
                                   "keyframes": [[0, True, *GUN, 0.0]]}])

    def _predictions(self, video, frames):
        path = video_eval.predictions_path(self.run, video.pk)
        path.parent.mkdir(parents=True, exist_ok=True)
        header = {"kind": "header", "version": 1, "video_id": video.pk,
                  "video_name": video.name, "fps": 10.0, "width": 64, "height": 48,
                  "frame_count": 12, "stride": 3, "floor": 0.05,
                  "box_fields": video_eval.BOX_FIELDS}
        path.write_text("\n".join(json.dumps(r) for r in [header, *frames]) + "\n")
        self.run.results[str(video.pk)] = {"name": video.name,
                                           "negative": video == self.empty}
        self.run.save()

    def _labels(self, video, tracks):
        path = video_labels.labels_path("ana", video.pk)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"version": 1, "video_id": video.pk, "fps": 10.0,
                                    "frames_count": 12, "classes": ["gun", "knife"],
                                    "tracks": tracks}))

    def _loaded(self):
        target = video_tag_analysis.VideoTagTarget(self.run, "ana")
        loaded, problem = video_tag_analysis.load(target)
        self.assertIsNone(problem)
        return loaded


class MatchTableTests(VideoMatchBase):
    def test_reproduces_the_hand_count(self):
        table, _index, _sources = self._loaded()
        self.assertEqual(table.version, 4)
        self.assertTrue(table.has_gt_boxes)
        self.assertEqual(table.classes, {0: "gun", 1: "knife"})   # person is not scored
        # Four frames of the labelled clip, two of the negative one: the failed
        # frame has no answer to score.
        self.assertEqual(table.num_images, 6)
        self.assertEqual(table.num_gt, 4)
        whole = tag_analytics.image_slice_metrics(table, np.ones(table.num_images, dtype=bool))
        self.assertEqual(whole["predictions"], 5)
        self.assertAlmostEqual(whole["precision"], 0.4)
        self.assertAlmostEqual(whole["recall"], 0.5)

    def test_a_lower_cut_reaches_the_stored_floor(self):
        table, _index, _sources = self._loaded()
        whole = tag_analytics.image_slice_metrics(
            table, np.ones(table.num_images, dtype=bool), score_cut=0.05)
        self.assertEqual(whole["predictions"], 6)                   # the 0.3 one joins

    def test_clip_and_track_tags_and_measures(self):
        table, index, _sources = self._loaded()
        negative = tag_analytics.slice_metrics(table, index, [("clip", "empty")])
        self.assertEqual((negative["gt"], negative["predictions"]), (0, 1))
        self.assertEqual(negative["precision"], 0.0)
        track = tag_analytics.slice_metrics(table, index, [("track", "armed #1 (gun)")])
        self.assertAlmostEqual(track["recall"], 0.5)
        self.assertIsNotNone(index.tag(tag_analytics.BRIGHTNESS_TAG))
        self.assertTrue(index.tag(tag_analytics.BRIGHTNESS_TAG).usable)

    def test_frame_quality_and_local_quality_after_the_pass(self):
        from training.services import local_quality
        from videos.services import video_measures

        _table, index, sources = self._loaded()
        self.assertFalse(index.tag("auto:dark share").usable)
        self.assertFalse(index.tag(local_quality.tag_name("sharpness")).usable)
        self.assertEqual({s["key"]: s["state"] for s in sources}["video_local_quality"],
                         "missing")

        result = video_measures.measure(self.run, "ana")
        self.assertEqual(result["frames"], 6)
        self.assertEqual(result["boxes"], 4)
        self.assertEqual(result["skipped"], 0)

        table, index, sources = self._loaded()
        states = {s["key"]: s["state"] for s in sources}
        self.assertEqual(states["video_measures"], "ok")
        self.assertEqual(states["video_local_quality"], "ok")
        quality = video_measures.load_frame_quality(self.run, "ana")["images"]
        self.assertEqual(len(quality), 6)
        self.assertIn("entropy", next(iter(quality.values())))
        # The test clip is flat, so only measures that vary across it split it.
        self.assertTrue(index.tag("auto:dark share").usable)
        self.assertNotIn("predate", index.tag("auto:entropy").status_detail)
        self.assertTrue(index.tag(local_quality.tag_name("luminance")).usable)
        # Brightness still comes from the eval itself.
        self.assertTrue(index.tag(tag_analytics.BRIGHTNESS_TAG).usable)
        self.assertEqual(video_measures.progress(self.run, "ana")["state"], "ok")

    def test_rebuilds_when_labels_change(self):
        self._loaded()
        table_path = video_matches.scoring_dir(self.run, "ana") / video_matches.MATCH_TABLE_NAME
        self.assertFalse(video_matches.is_stale(self.run, "ana"))
        # The annotator switches the track off from frame 6.
        self._labels(self.armed, [{"id": "t1", "label": "gun", "keyframes": [
            [0, True, *GUN, 0.0], [6, False, *GUN, 0.0]]}])
        later = time.time() + 5
        os.utime(video_labels.labels_path("ana", self.armed.pk), (later, later))
        self.assertTrue(video_matches.is_stale(self.run, "ana"))
        table, _index, _sources = self._loaded()
        # Visible at 0 and 3, and on the switching-off frame 6 itself.
        self.assertEqual(table.num_gt, 3)
        self.assertTrue(table_path.is_file())

    def test_no_shared_class_scores_the_footage_as_negative(self):
        # A car model on gun-labelled footage: no car is in it, so every frame
        # is a negative for the model's own classes rather than an error.
        self.tm.classes = ["car"]
        self.tm.save()
        table, _index, _sources = self._loaded()
        self.assertEqual(table.classes, {0: "car"})
        self.assertEqual(table.num_images, 6)
        self.assertEqual(table.num_gt, 0)

    def test_labelled_annotators(self):
        self.assertEqual(video_matches.labelled_annotators(self.run), ["ana"])


class AllSourcesTests(VideoMatchBase):
    """Two label sources with no clip in common, scored as one table.

    ``street`` is labelled by a second source (``meva``) with people only, so
    under a gun/knife model it is a negative; ``unlabelled`` has no labels from
    anybody and is not marked negative, and scores as a negative too.
    """

    def setUp(self):
        super().setUp()
        self.street = self._video("street")
        self.unlabelled = self._video("unlabelled")
        self._predictions(self.street, [
            {"f": 0, "t": 0.0, "b": [_box("gun", 0.9, *ELSEWHERE)]},
            {"f": 3, "t": 0.3, "b": []},
        ])
        self._predictions(self.unlabelled, [
            {"f": 0, "t": 0.0, "b": [_box("knife", 0.8, *ELSEWHERE)]},
        ])
        path = video_labels.labels_path("meva", self.street.pk)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"version": 1, "video_id": self.street.pk, "fps": 10.0,
                                    "frames_count": 12, "classes": ["person"],
                                    "tracks": [{"id": "p1", "label": "person",
                                                "keyframes": [[0, True, *GUN, 0.0]]}]}))

    def _all(self):
        target = video_tag_analysis.VideoTagTarget(self.run, video_matches.ALL_SOURCES)
        loaded, problem = video_tag_analysis.load(target)
        self.assertIsNone(problem)
        return loaded

    def test_one_table_over_every_source(self):
        self.assertEqual(video_matches.labelled_annotators(self.run), ["ana", "meva"])
        self.assertEqual(video_matches.scoring_annotator(self.run), video_matches.ALL_SOURCES)
        table, index, sources = self._all()
        # armed 4 + empty 2 + street 2 + unlabelled 1; only ana's gun is ground truth.
        self.assertEqual(table.num_images, 9)
        self.assertEqual(table.num_gt, 4)
        whole = tag_analytics.image_slice_metrics(table, np.ones(table.num_images, dtype=bool))
        # The street gun and the unlabelled knife join the false positives.
        self.assertEqual(whole["predictions"], 7)
        self.assertAlmostEqual(whole["recall"], 0.5)
        self.assertIsNotNone(index.tag(video_matches.SOURCE_TAG))
        self.assertIn("meva: 1 clip(s)", sources[0]["detail"])

    def test_one_annotator_still_leaves_out_other_sources_clips(self):
        table, _index, _sources = self._loaded()
        self.assertEqual(table.num_images, 6)

    def test_a_single_link_into_tag_analytics(self):
        from videos import admin as vadmin

        links = vadmin._scoring_links(self.run)
        self.assertEqual(len(links), 1)
        self.assertIn("all label sources", links[0]["label"])
        self.assertIn(f"{self.run.pk}%3A{video_matches.ALL_SOURCES}", links[0]["url"])
        target = video_tag_analysis.resolve(f"{self.run.pk}:{video_matches.ALL_SOURCES}")
        self.assertEqual(target.username, video_matches.ALL_SOURCES)

    def test_a_second_load_is_served_from_memory(self):
        first = self._all()
        with mock.patch.object(video_tag_analysis, "_build") as build:
            second = self._all()
        build.assert_not_called()
        self.assertIs(first[1], second[1])


class TagAnalyticsPageTests(VideoMatchBase):
    def setUp(self):
        super().setUp()
        get_user_model().objects.create_superuser("admin", "a@b.co", "pw")
        self.client.login(username="admin", password="pw")
        self.query = {"kind": "video", "eval": f"{self.run.pk}:ana"}

    def test_page_renders_with_vlm_switched_off(self):
        resp = self.client.get(reverse("admin:eval_pipelines_combinedeval_tag_analytics"),
                               self.query)
        self.assertEqual(resp.status_code, 200)
        self.assertContains(resp, "video test set")
        self.assertContains(resp, "Not available for video")
        self.assertContains(resp, "vlm: null")

    def test_unknown_run_is_404(self):
        resp = self.client.get(reverse("admin:eval_pipelines_combinedeval_tag_analytics"),
                               {"kind": "video", "eval": "999:ana"})
        self.assertEqual(resp.status_code, 404)

    def test_slice_endpoint(self):
        resp = self.client.get(reverse("admin:eval_pipelines_combinedeval_tag_analytics_data"),
                               {**self.query, "mode": "slice",
                                "clauses": json.dumps([["clip", "armed"]])})
        self.assertEqual(resp.status_code, 200)
        self.assertAlmostEqual(resp.json()["recall"], 0.5)

    def test_frame_tiles_are_cut_from_the_clip(self):
        url = reverse("admin:eval_pipelines_combinedeval_tag_image")
        name = video_matches.frame_name(self.armed.pk, 0)
        for extra in ({"gt_row": "0", "state": "found"}, {"full": "1"}, {}):
            resp = self.client.get(url, {**self.query, "image": name, **extra})
            self.assertEqual(resp.status_code, 200, extra)
            self.assertTrue(resp.content.startswith(b"\xff\xd8"))
        self.assertTrue((video_matches.scoring_dir(self.run, "ana") / "frames" / name).is_file())
        resp = self.client.get(url, {**self.query, "image": "v999_000000.jpg"})
        self.assertEqual(resp.status_code, 404)

    def test_vlm_is_refused(self):
        resp = self.client.post(
            reverse("admin:eval_pipelines_combinedeval_tag_vlm", kwargs={"action": "verify"})
            + "?kind=video&eval=" + f"{self.run.pk}:ana")
        self.assertEqual(resp.status_code, 400)

    def test_measuring_queues_the_video_pass(self):
        from videos import jobs as video_jobs

        url = (reverse("admin:eval_pipelines_combinedeval_tag_measure")
               + "?kind=video&eval=" + f"{self.run.pk}:ana")
        with mock.patch("django_rq.get_queue") as queue:
            resp = self.client.post(url)
            self.assertEqual(resp.status_code, 302)
            queue.return_value.enqueue.assert_called_once()
            args = queue.return_value.enqueue.call_args.args
            self.assertEqual(args, (video_jobs.measure_video_eval, self.run.pk, "ana"))
            # A second press while the first is in flight queues nothing.
            self.client.post(url)
            queue.return_value.enqueue.assert_called_once()

    def test_run_pages_link_here(self):
        resp = self.client.get(reverse("admin:videos_videoevalrun_change", args=[self.run.pk]))
        self.assertContains(resp, "tag analytics — labels by ana")
        resp = self.client.get(reverse("admin:videos_videoevalrun_analytics",
                                       args=[self.run.pk]))
        self.assertContains(resp, "kind=video")


# ------------------------------------------------- step 5: incidents and tracks
from django.test import TestCase  # noqa: E402

from videos.services import video_analytics  # noqa: E402
from videos.services.video_analytics import Rule  # noqa: E402
from videos.tests_video_labels import GUN_TRACK  # noqa: E402


class VisibleSpanTests(TestCase):
    def test_matches_frame_by_frame_expansion(self):
        tracks, _ = video_labels.tracks_from_result([GUN_TRACK])
        spans = video_analytics.visible_spans(tracks[0], 50)
        self.assertEqual(spans, [(0, 20), (30, 49)])
        expanded = sorted(video_labels.expand({"frames_count": 50, "tracks": tracks}))
        self.assertEqual(expanded, [f for a, b in spans for f in range(a, b + 1)])

    def test_incidents_close_gaps_up_to_the_rule_gap(self):
        labels = {"frames_count": 12, "tracks": [{"id": "t", "label": "gun", "keyframes": [
            [0, True, *GUN, 0.0], [3, False, *GUN, 0.0], [9, True, *GUN, 0.0]]}]}
        apart = video_analytics.incidents(labels, 10.0, Rule())
        self.assertEqual([(i["start"], i["end"]) for i in apart], [(0.0, 0.4), (0.9, 1.2)])
        joined = video_analytics.incidents(labels, 10.0, Rule(gap=0.5))
        self.assertEqual([(i["start"], i["end"]) for i in joined], [(0.0, 1.2)])
        self.assertEqual(video_analytics.incidents(labels, 10.0,
                                                   Rule(classes=frozenset({"knife"}))), [])


class LabelledReportTests(VideoMatchBase):
    """Same fixture. At 0.5 the armed clip alerts over 0–0.6 s and 0.9–1.2 s,
    both inside its one incident (the gun is on screen throughout), so the
    incident is caught at once and nothing there is a false alarm. The negative
    clip's 0.95 gun is the only false alarm, over its 0.9 s of footage."""

    def test_incidents_false_alarms_and_tracks(self):
        lab = video_analytics.report(self.run, Rule(conf=0.5), gt="ana")["labelled"]
        self.assertEqual((lab["incidents"], lab["caught"]), (1, 1))
        self.assertEqual(lab["event_recall"], 1.0)
        self.assertEqual(lab["latency"]["median"], 0.0)
        self.assertEqual(lab["false_alarms"], 0)
        self.assertEqual(lab["all_false_alarms"], 1)
        self.assertAlmostEqual(lab["all_quiet_hours"], 0.9 / 3600, places=7)
        self.assertEqual(lab["all_per_hour"], round(1 / (0.9 / 3600), 2))

        (track,) = lab["tracks"]
        # Found at 0 and 9; at 3 the box beside it overlaps too little, at 6
        # there is none.
        self.assertEqual(track["recall"], 0.5)
        self.assertEqual(track["time_to_detect"], 0.0)
        self.assertEqual(track["dropouts"], 1)
        self.assertAlmostEqual(track["longest_miss_s"], 0.6)
        self.assertEqual(lab["track_summary"]["found"], 1)

    def test_latency_when_only_a_late_frame_fires(self):
        # Only the 0.99 box at frame 9 clears 0.95: the alert comes 0.9 s in.
        lab = video_analytics.report(self.run, Rule(conf=0.95), gt="ana")["labelled"]
        self.assertEqual(lab["caught"], 1)
        self.assertAlmostEqual(lab["latency"]["median"], 0.9)
        # ...and the track itself is never found: that box is a person.
        self.assertIsNone(lab["tracks"][0]["time_to_detect"])

    def test_alert_on_an_empty_stretch_is_a_false_alarm(self):
        # The gun leaves at frame 3 and never returns; the knife at 9 now fires
        # into an empty frame.
        self._labels(self.armed, [{"id": "t1", "label": "gun", "keyframes": [
            [0, True, *GUN, 0.0], [3, False, *GUN, 0.0]]}])
        lab = video_analytics.report(
            self.run, Rule(conf=0.5, classes=frozenset({"gun", "knife"})), gt="ana")["labelled"]
        self.assertEqual(lab["false_alarms"], 1)
        self.assertAlmostEqual(lab["quiet_hours"], (1.2 - 0.4) / 3600, places=7)

    def test_operating_curve_is_swept_over_confidence(self):
        operating = {p["conf"]: p for p in video_analytics.report(
            self.run, Rule(conf=0.5, classes=frozenset({"gun"})), gt="ana")["labelled"]["operating"]}
        self.assertEqual(operating[0.5]["event_recall"], 1.0)
        self.assertEqual(operating[0.5]["false_alarms"], 1)   # the negative clip's gun
        # The labelled gun peaks at 0.9 and is lost above it; the negative
        # clip's 0.95 still fires at exactly 0.95.
        self.assertEqual(operating[0.9]["event_recall"], 1.0)
        self.assertEqual(operating[0.95]["event_recall"], 0.0)
        self.assertEqual(operating[0.95]["false_alarms"], 1)

    def test_no_gt_means_no_labelled_section(self):
        self.assertIsNone(video_analytics.report(self.run, Rule())["labelled"])

    def test_endpoint(self):
        get_user_model().objects.create_superuser("admin", "a@b.co", "pw")
        self.client.login(username="admin", password="pw")
        url = reverse("admin:videos_videoevalrun_analytics_data", args=[self.run.pk])
        body = self.client.get(url, {"gt": "ana"}).json()
        self.assertEqual(body["labelled"]["caught"], 1)
        self.assertEqual(self.client.get(url, {"gt": "bob"}).status_code, 400)
        page = self.client.get(reverse("admin:videos_videoevalrun_analytics",
                                       args=[self.run.pk]))
        self.assertContains(page, '<option value="ana">labels by ana</option>')
        self.assertContains(page, 'data-gt-default="ana"')
