"""Per-track alerting (``Rule.per_track``) on DeepStream runs, and the
DeepStream backend's routing — the ds-eval service itself is mocked."""

import hashlib
import json
import threading
import time
from types import SimpleNamespace
from unittest import mock

import numpy as np

from videos.models import VideoEvalRun
from videos.services import ds_eval, video_analytics, video_eval
from videos.services.video_analytics import Rule
from videos.tests_video_eval import VideoEvalBase


def _write(run, video, frames, *, fps=30.0, stride=1, deepstream=True):
    """A clip's prediction file: ``frames`` is ``[(boxes, tids)]`` per scored frame."""
    path = video_eval.predictions_path(run, video.pk)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = {"kind": "header", "video_id": video.pk, "video_name": video.name, "fps": fps,
              "stride": stride, "frame_count": len(frames) * stride, "floor": 0.05}
    if deepstream:
        header.update(backend="deepstream", tracker={"name": "nvsort", "sha1": "x"})
    lines = [json.dumps(header)]
    for j, (boxes, tids) in enumerate(frames):
        f = j * stride
        record = {"f": f, "t": round(f / fps, 4), "b": boxes}
        if deepstream:
            record["tid"] = tids
        lines.append(json.dumps(record))
    path.write_text("\n".join(lines) + "\n")


def _gun(conf, cx=0.5):
    return ["gun", conf, cx, 0.5, 0.1, 0.1]


class TrackedFiringRunsTests(VideoEvalBase):
    def test_tracked_firing_runs_match_a_per_track_brute_force(self):
        """Per target, frame i fires when k of its hits lie in (i - n, i]; the
        stretches of all targets are merged. Checked against that definition,
        and the search's collapsed pairing against the direct one."""
        rng = np.random.default_rng(5)
        sizes = np.array([60, 1, 40, 80])
        first = np.concatenate(([0], np.cumsum(sizes)[:-1]))
        A = SimpleNamespace(clip=np.repeat(np.arange(len(sizes)), sizes),
                            last=first + sizes - 1)
        for density in (0.05, 0.3, 0.8):
            hits = []
            for c, size in enumerate(sizes):
                for target in range(3):
                    for i in np.flatnonzero(rng.random(size) < density):
                        hits.append(((c << 32) | target, first[c] + i))
            hits.sort()
            key = np.asarray([h[0] for h in hits], dtype=np.int64)
            P = np.asarray([h[1] for h in hits], dtype=np.int64)
            for k in range(1, 5):
                pairs = video_analytics._pairs(A, P, key, k, tracked=True)
                for n in range(k, 8):
                    want = np.zeros(sizes.sum(), dtype=bool)
                    for target in np.unique(key):
                        mine = P[key == target]
                        for i in range(sizes.sum()):
                            if A.clip[i] != A.clip[mine[0]]:
                                continue
                            want[i] |= ((mine <= i) & (mine > i - n)).sum() >= k
                    lo, hi = video_analytics._firing_runs(A, P, k, n, key)
                    got = np.zeros(sizes.sum(), dtype=bool)
                    for a, b in zip(lo, hi):
                        got[a:b + 1] = True
                    np.testing.assert_array_equal(got, want, err_msg=f"{density} {k}/{n}")
                    # Maximal: no two stretches touch inside a clip.
                    for j in range(1, len(lo)):
                        self.assertTrue(lo[j] > hi[j - 1] + 1 or A.clip[lo[j]] != A.clip[hi[j - 1]])
                    slo, shi = video_analytics._runs_for_n(pairs, n, tracked=True)
                    np.testing.assert_array_equal(slo, lo, err_msg=f"{density} {k}/{n}")
                    np.testing.assert_array_equal(shi, hi, err_msg=f"{density} {k}/{n}")


class TrackedAlertTests(VideoEvalBase):
    def _run_with(self, frames, *, negative=True, backend=VideoEvalRun.DEEPSTREAM):
        video = self._video("clip", negative=negative)
        run = self._run([video], frame_stride=1, backend=backend)
        _write(run, video, frames, deepstream=backend == VideoEvalRun.DEEPSTREAM)
        run.results = {str(video.pk): {"name": video.name, "negative": negative, "fps": 30.0}}
        run.save()
        return run

    def test_scattered_boxes_alert_per_frame_but_not_per_track(self):
        # A box on every frame, but a different object each time.
        frames = [([_gun(0.9, cx=0.1 + 0.08 * i)], [i]) for i in range(10)]
        run = self._run_with(frames)
        per_frame = video_analytics.report(run, Rule(conf=0.5, k=2, n=3))
        per_track = video_analytics.report(run, Rule(conf=0.5, k=2, n=3, per_track=True))
        self.assertEqual(per_frame["negative"]["false_alarms"], 1)
        self.assertEqual(per_track["negative"]["false_alarms"], 0)
        self.assertEqual(per_track["tracking"]["targets"], 10)
        self.assertEqual(per_track["tracking"]["alerting"], 0)

    def test_one_object_in_view_alerts_per_track(self):
        frames = [([_gun(0.9)], [7]) if 3 <= i < 8 else ([], []) for i in range(12)]
        run = self._run_with(frames)
        report = video_analytics.report(run, Rule(conf=0.5, k=3, n=4, per_track=True))
        self.assertEqual(report["negative"]["false_alarms"], 1)
        event = report["clips"][0]["events"][0]
        # Fires once the 3rd hit (frame 5) is in, until frame 7 + n - 1.
        self.assertAlmostEqual(event["start"], 5 / 30.0, places=3)
        self.assertEqual(report["tracking"]["alerting"], 1)

    def test_untracked_boxes_never_count_per_track(self):
        frames = [([_gun(0.9)], [-1]) for _ in range(10)]
        run = self._run_with(frames)
        report = video_analytics.report(run, Rule(conf=0.5, k=1, n=1, per_track=True))
        self.assertEqual(report["negative"]["false_alarms"], 0)

    def test_search_and_comparison_agree_per_track(self):
        rng = np.random.default_rng(9)
        frames = []
        for i in range(300):
            boxes, tids = [], []
            for target in range(4):
                if rng.random() < 0.25:
                    boxes.append(_gun(round(float(rng.random()), 4), cx=0.2 * target + 0.1))
                    tids.append(target)
            frames.append((boxes, tids))
        run = self._run_with(frames)
        base = Rule(conf=0.5, gap=0.1, per_track=True)
        found = video_analytics.search_rules(run, base, max_n=6, grid=True)
        rows = {(r[0], r[1], r[2]): r[3] for r in found["grid"]["rows"]}
        variants, _ = video_analytics.parse_variants("2/3, 3/5, 4/6", base)
        checked = 0
        for variant in video_analytics.compare_rules(run, variants)["variants"]:
            for point in variant["points"]:
                key = (point["conf"], variant["k"], variant["n"])
                if key in rows:
                    self.assertEqual(point["false_alarms"], rows[key], key)
                    checked += 1
        self.assertGreater(checked, 10)

    def test_a_trainer_run_refuses_per_track(self):
        run = self._run_with([([_gun(0.9)], [1])], backend=VideoEvalRun.TRAINER_BACKEND)
        self.assertIn("no tracker ids", video_analytics.track_problem(run, Rule(per_track=True)))
        self.assertIsNone(video_analytics.track_problem(run, Rule()))


class DeepStreamRoutingTests(VideoEvalBase):
    def test_only_raw_trained_local_runs_are_eligible(self):
        clip = self._video("clip")
        run = self._run([clip])
        self.assertIsNone(ds_eval.ineligible(run))
        run.pipeline = "batch_detect"
        self.assertIn("pipeline", ds_eval.ineligible(run))

    def test_person_pipelines_without_tiling_are_eligible_with_a_detector(self):
        clip = self._video("clip")
        run = self._run([clip])
        for pipeline in ("people_detect_first", "people_gate_full"):
            run.pipeline = pipeline
            run.detector_checkpoint = "models/people/dfine/detector.engine"
            self.assertIsNone(ds_eval.ineligible(run))
            run.detector_checkpoint = ""
            self.assertIn("detector", ds_eval.ineligible(run))
        for pipeline in ("batch_people", "people_gate_batch", "chain"):
            run.pipeline = pipeline
            self.assertIn("pipeline", ds_eval.ineligible(run))

    def test_a_person_pipeline_sends_the_detector_and_the_crop_geometry(self):
        clip = self._video("clip")
        run = self._run([clip], backend=VideoEvalRun.DEEPSTREAM, pipeline="people_detect_first",
                        detector_checkpoint="models/people/dfine/detector.engine",
                        detector_expand_ratio=0.4, detector_min_box_size=224.0)
        out = video_eval.run_dir(run)
        out.mkdir(parents=True, exist_ok=True)
        sent = {}

        def started(path, body=None, **_kw):
            if path == "/video_evals":
                sent.update(body)
                _write(run, clip, [([_gun(0.9)], [3])], stride=5)
                return SimpleNamespace(status_code=202, text="")
            return SimpleNamespace(status_code=200, text="")

        states = iter([{"status": "ok", "progress": {
            "videos_done": [clip.pk], "frames_processed": 1, "pipeline": "people_detect_first",
            "detector": "det_dfine_x", "regions": 4, "regions_inferred": 4}}])
        engine = SimpleNamespace(path=str(out / "repo" / "m"))
        with mock.patch.object(ds_eval, "ensure_onnx", return_value=out / "model.onnx"), \
                mock.patch.object(ds_eval, "ensure_detector_onnx",
                                  return_value=("det_dfine_x", out / "det.onnx")), \
                mock.patch.object(ds_eval, "ensure_engine", return_value=engine) as build, \
                mock.patch.object(ds_eval, "model_name", return_value="m"), \
                mock.patch.object(ds_eval, "_probe", return_value={"fps": 10.0}), \
                mock.patch.object(ds_eval._Target, "post", side_effect=started), \
                mock.patch.object(ds_eval._Target, "status", side_effect=lambda _id: next(states)), \
                mock.patch.object(ds_eval.time, "sleep"):
            result = ds_eval.run_eval(run, [clip], 5, out)
        self.assertEqual(build.call_count, 2)
        self.assertEqual(build.call_args_list[1].kwargs, {"detector": True})
        self.assertEqual(sent["pipeline"], "people_detect_first")
        self.assertEqual(sent["detector"]["name"], "det_dfine_x")
        self.assertEqual(sent["detector"]["score_threshold"], ds_eval.DETECTOR_SCORE_THRESHOLD)
        self.assertEqual(sent["regions"], {"expand_ratio": 0.4, "min_box_size": 224.0,
                                           "min_person_box_area": 0.0, "merge_nms_iou": 0.5})
        self.assertEqual(result["regions_inferred"], 4)

    def test_a_raw_run_sends_no_detector(self):
        clip = self._video("clip")
        run = self._run([clip], backend=VideoEvalRun.DEEPSTREAM,
                        detector_checkpoint="models/people/dfine/detector.engine")
        out = video_eval.run_dir(run)
        out.mkdir(parents=True, exist_ok=True)
        sent = {}

        def started(path, body=None, **_kw):
            if path == "/video_evals":
                sent.update(body)
                _write(run, clip, [([], [])], stride=5)
            return SimpleNamespace(status_code=202, text="")

        states = iter([{"status": "ok", "progress": {"videos_done": [clip.pk]}}])
        with mock.patch.object(ds_eval, "ensure_onnx", return_value=out / "model.onnx"), \
                mock.patch.object(ds_eval, "ensure_detector_onnx") as det, \
                mock.patch.object(ds_eval, "ensure_engine",
                                  return_value=SimpleNamespace(path=str(out / "r" / "m"))), \
                mock.patch.object(ds_eval, "model_name", return_value="m"), \
                mock.patch.object(ds_eval, "_probe", return_value={"fps": 10.0}), \
                mock.patch.object(ds_eval._Target, "post", side_effect=started), \
                mock.patch.object(ds_eval._Target, "status", side_effect=lambda _id: next(states)), \
                mock.patch.object(ds_eval.time, "sleep"):
            ds_eval.run_eval(run, [clip], 5, out)
        det.assert_not_called()
        self.assertEqual(sent["pipeline"], "raw")
        self.assertNotIn("detector", sent)

    def test_the_detector_onnx_is_the_standard_one_beside_the_engine(self):
        root = video_eval.evals_dir().parent / "dettest"
        root.mkdir(parents=True, exist_ok=True)
        engine = root / "detector.engine"
        engine.write_bytes(b"plan")
        (root / "detector.trt.onnx").write_bytes(b"fp16 graph")
        (root / "detector.trt.meta.json").write_text("{}")
        self.assertIsNone(ds_eval._detector_source(engine))  # never the prepared graph
        (root / "detector.onnx").write_bytes(b"graph")
        (root / "detector.meta.json").write_text(json.dumps({"arch": "dfine"}))
        self.assertEqual(ds_eval._detector_source(engine), root / "detector.onnx")
        self.assertTrue(ds_eval.detector_name(engine, root / "detector.onnx")
                        .startswith("det_dfine_"))

    def test_a_deepstream_run_goes_to_the_service(self):
        clip = self._video("clip")
        run = self._run([clip], backend=VideoEvalRun.DEEPSTREAM)

        def fake_run(run_, videos, stride, out, **_kw):
            self.assertEqual([v.pk for v in videos], [clip.pk])
            self.assertEqual(stride, 5)
            return {"cancelled": False, "backend": "deepstream"}

        with mock.patch.object(ds_eval, "run_eval", side_effect=fake_run) as call, \
                mock.patch("training.services.runner.predict_images") as trainer:
            result = video_eval.run_video_eval(run)
        call.assert_called_once()
        trainer.assert_not_called()
        self.assertEqual(result["backend"], "deepstream")

    def test_the_service_is_followed_and_clips_are_summarized(self):
        clip = self._video("clip", negative=True)
        run = self._run([clip], backend=VideoEvalRun.DEEPSTREAM)
        out = video_eval.run_dir(run)
        out.mkdir(parents=True, exist_ok=True)

        def started(path, body=None, **_kw):
            if path == "/video_evals":
                _write(run, clip, [([_gun(0.9)], [3]), ([], [])], stride=5)
                return SimpleNamespace(status_code=202, text="")
            return SimpleNamespace(status_code=200, text="")

        states = iter([
            {"status": "running", "progress": {"videos_done": [], "frames_processed": 1}},
            {"status": "ok", "progress": {"videos_done": [clip.pk], "frames_processed": 2,
                                          "fps": 400.0, "model": "m"}},
        ])
        engine = SimpleNamespace(path=str(out / "repo" / "m"))
        with mock.patch.object(ds_eval, "ensure_onnx", return_value=out / "model.onnx"), \
                mock.patch.object(ds_eval, "ensure_engine", return_value=engine), \
                mock.patch.object(ds_eval, "model_name", return_value="m"), \
                mock.patch.object(ds_eval, "_probe", return_value={"fps": 10.0}), \
                mock.patch.object(ds_eval._Target, "post", side_effect=started), \
                mock.patch.object(ds_eval._Target, "status", side_effect=lambda _id: next(states)), \
                mock.patch.object(ds_eval.time, "sleep"):
            result = ds_eval.run_eval(run, [clip], 5, out)
        run.refresh_from_db()
        self.assertFalse(result["cancelled"])
        self.assertEqual(run.results[str(clip.pk)]["frames_scored"], 2)
        self.assertEqual(run.frames_processed, 2)


class DeepStreamOnNodeTests(VideoEvalBase):
    """A DeepStream run on a build node: staged there, engine built there,
    followed through the node's /ds proxy, files brought back by the sync."""

    def setUp(self):
        super().setUp()
        from training.models import BuildNode

        self.node = BuildNode.objects.create(name="gpu2", base_url="http://10.0.0.9:8300")

    def _patches(self, run, clip, posts, states, *, sync=None):
        out = video_eval.run_dir(run)
        out.mkdir(parents=True, exist_ok=True)

        def post(path, body=None, **_kw):
            posts.append((path, body))
            if path == "/video_evals":
                _write(run, clip, [([_gun(0.9)], [3]), ([], [])], stride=5)
                return SimpleNamespace(status_code=202, text="")
            return SimpleNamespace(status_code=200, text="{}")

        sync = sync or mock.MagicMock()
        return out, sync, [
            mock.patch.object(ds_eval, "_node_ready"),
            mock.patch.object(ds_eval, "_node_boot", return_value="boot-1"),
            mock.patch.object(ds_eval, "_stage_on_node"),
            mock.patch.object(ds_eval, "ensure_onnx", return_value=out / "model.onnx"),
            mock.patch.object(ds_eval, "ensure_engine"),
            mock.patch.object(ds_eval, "model_name", return_value="m"),
            mock.patch.object(ds_eval, "_probe", return_value={"fps": 10.0}),
            mock.patch.object(ds_eval._Target, "post", side_effect=post),
            mock.patch.object(ds_eval._Target, "status", side_effect=lambda _id: next(states)),
            mock.patch("training.services.compute.release"),
            mock.patch("training.services.compute.pull"),
            mock.patch("training.services.compute.NodeSync", return_value=sync),
            mock.patch.object(ds_eval.time, "sleep"),
        ]

    def test_a_node_run_builds_there_and_brings_the_files_back(self):
        clip = self._video("clip")
        run = self._run([clip], backend=VideoEvalRun.DEEPSTREAM, node=self.node)
        self.assertIsNone(ds_eval.ineligible(run))
        posts = []
        states = iter([{"status": "ok", "progress": {"videos_done": [clip.pk],
                                                      "frames_processed": 2}}])
        out, sync, patches = self._patches(run, clip, posts, states)
        for p in patches:
            p.start()
        self.addCleanup(mock.patch.stopall)
        target = ds_eval._Target(self.node)
        self.assertEqual(target.url, "http://10.0.0.9:8300/ds")

        result = ds_eval.run_eval(run, [clip], 5, out)

        ds_eval.ensure_engine.assert_not_called()  # the node builds its own
        ds_eval._stage_on_node.assert_called_once()
        paths = [p for p, _ in posts]
        self.assertEqual(paths, ["/models/build", "/video_evals"])
        self.assertEqual(posts[0][1]["name"], "m")
        self.assertEqual(posts[1][1]["model"]["repo"], posts[0][1]["repo"])
        sync.collect.assert_called_once()
        run.refresh_from_db()
        self.assertEqual(result["node"], "gpu2")
        self.assertEqual(run.results[str(clip.pk)]["frames_scored"], 2)

    def test_the_build_request_carries_the_onnx_identity(self):
        clip = self._video("clip")
        run = self._run([clip], backend=VideoEvalRun.DEEPSTREAM, node=self.node)
        posts = []
        states = iter([{"status": "ok", "progress": {"videos_done": [clip.pk],
                                                      "frames_processed": 2}}])
        out, sync, patches = self._patches(run, clip, posts, states)
        for p in patches:
            p.start()
        self.addCleanup(mock.patch.stopall)
        (out / "model.onnx").write_bytes(b"onnx bytes")

        ds_eval.run_eval(run, [clip], 5, out)

        expect = posts[0][1]["expect"]
        self.assertEqual(expect["size"], 10)
        self.assertEqual(expect["sha256"], hashlib.sha256(b"onnx bytes").hexdigest())

    def test_a_node_reboot_during_the_build_fails_fast(self):
        clip = self._video("clip")
        run = self._run([clip], backend=VideoEvalRun.DEEPSTREAM, node=self.node)
        posts = []
        out, sync, patches = self._patches(run, clip, posts, iter([]))
        hang = threading.Event()
        self.addCleanup(hang.set)

        def post(path, body=None, **_kw):
            posts.append((path, body))
            hang.wait(10)  # the connection a reboot left open
            return SimpleNamespace(status_code=200, text="{}")

        patches += [
            mock.patch.object(ds_eval._Target, "post", side_effect=post),
            # A new boot id once the build request is in flight.
            mock.patch.object(ds_eval, "_node_boot",
                              side_effect=lambda _n: "boot-2" if posts else "boot-1"),
            mock.patch.object(ds_eval, "BOOT_WATCH_S", 0.01),
        ]
        for p in patches:
            p.start()
        self.addCleanup(mock.patch.stopall)

        started = time.monotonic()
        with self.assertRaisesRegex(RuntimeError, "rebooted during the engine build"):
            ds_eval.run_eval(run, [clip], 5, out)
        self.assertLess(time.monotonic() - started, 5)
        self.assertEqual([p for p, _ in posts], ["/models/build"])

    def test_a_resumed_node_run_adopts_the_eval_still_running(self):
        clip = self._video("clip")
        run = self._run([clip], backend=VideoEvalRun.DEEPSTREAM, node=self.node)
        posts = []
        states = iter([
            {"status": "running"},  # the adoption check
            {"status": "ok", "progress": {"videos_done": [clip.pk], "frames_processed": 2}},
        ])
        out, sync, patches = self._patches(run, clip, posts, states)
        for p in patches:
            p.start()
        self.addCleanup(mock.patch.stopall)
        _write(run, clip, [([_gun(0.9)], [3]), ([], [])], stride=5)

        ds_eval.run_eval(run, [clip], 5, out, resume=True)

        self.assertEqual(posts, [])  # nothing staged, built or started again
        ds_eval._stage_on_node.assert_not_called()
        run.refresh_from_db()
        self.assertIn(str(clip.pk), run.results)

    def test_a_node_stop_is_forwarded(self):
        clip = self._video("clip")
        run = self._run([clip], backend=VideoEvalRun.DEEPSTREAM, node=self.node)
        posts = []

        def states_gen():
            VideoEvalRun.objects.filter(pk=run.pk).update(status=VideoEvalRun.CANCEL_REQUESTED)
            yield {"status": "running", "progress": {}}
            yield {"status": "error", "progress": {}, "returncode": -15}

        out, sync, patches = self._patches(run, clip, posts, states_gen())
        for p in patches:
            p.start()
        self.addCleanup(mock.patch.stopall)
        result = ds_eval.run_eval(run, [clip], 5, out)
        self.assertTrue(result["cancelled"])
        self.assertIn(f"/video_evals/run{run.pk}/stop", [p for p, _ in posts])


class DeepStreamLocalAdoptTests(VideoEvalBase):
    def test_a_resumed_local_run_adopts_the_eval_still_running(self):
        clip = self._video("clip")
        run = self._run([clip], backend=VideoEvalRun.DEEPSTREAM)
        out = video_eval.run_dir(run)
        out.mkdir(parents=True, exist_ok=True)
        _write(run, clip, [([_gun(0.9)], [3]), ([], [])], stride=5)
        states = iter([
            {"status": "running"},
            {"status": "ok", "progress": {"videos_done": [clip.pk], "frames_processed": 2}},
        ])
        with mock.patch.object(ds_eval._Target, "post") as post, \
                mock.patch.object(ds_eval._Target, "status", side_effect=lambda _id: next(states)), \
                mock.patch.object(ds_eval, "ensure_engine") as build, \
                mock.patch.object(ds_eval.time, "sleep"):
            ds_eval.run_eval(run, [clip], 5, out, resume=True)
        post.assert_not_called()
        build.assert_not_called()
        run.refresh_from_db()
        self.assertIn(str(clip.pk), run.results)
