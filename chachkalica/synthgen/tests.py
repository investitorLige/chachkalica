import io
import json
import tarfile
import tempfile
from pathlib import Path
from unittest import mock

from django.contrib.auth import get_user_model
from django.test import TestCase

from fleet.models import Dataset, FleetSettings, ImageSource
from synthgen import demo
from synthgen.models import SynthFrame, SynthMigration, SynthRun
from synthgen.services import analysis, manifest, migrate, sync
from training.models import BuildNode


def _parsed():
    run_text, frames_text = demo.manifest_texts()
    return manifest.parse(run_text, frames_text)


class ManifestTests(TestCase):
    def test_demo_run_buckets_match_the_engineers_report(self):
        p = _parsed()
        self.assertEqual(p.problems, [])
        self.assertEqual(len(p.frames), 100)
        buckets = [f["bucket"] for f in p.frames]
        self.assertEqual((buckets.count("missed"), buckets.count("low"), buckets.count("known")), (15, 78, 7))

    def test_bad_lines_are_reported_not_fatal(self):
        frames = "\n".join([
            json.dumps({"file": "images/a.png", "detections": [{"cls": "gun", "conf": 0.9, "box": [1, 2, 3, 4]}]}),
            "{not json",
            json.dumps({"file": "../etc/passwd"}),
            json.dumps({"file": "images/a.png"}),
            json.dumps({"file": "images/b.png", "detections": [{"cls": "gun", "conf": 0.5, "box": [5, 5, 1, 1]}]}),
            json.dumps({"file": "images/c.png", "failed": True}),
        ])
        p = manifest.parse(json.dumps({"title": "t", "detector": {"threshold": 0.35}}), frames)
        self.assertEqual([f["key"] for f in p.frames], ["a", "b", "c"])
        self.assertEqual([f["bucket"] for f in p.frames], ["known", "missed", "failed"])
        self.assertEqual(len(p.problems), 4)

    def test_detections_under_the_threshold_or_of_another_class_are_a_miss(self):
        meta = {"detector": {"threshold": 0.35, "classes": ["gun"]}}
        rec = {"detections": [{"cls": "gun", "conf": 0.2, "box": [0, 0, 1, 1]},
                              {"cls": "knife", "conf": 0.9, "box": [0, 0, 1, 1]}]}
        self.assertEqual(manifest.score_of(rec, meta), 0.0)
        self.assertEqual(manifest.bucket_of(0.0, False, 0.85), "missed")


class AnalysisTests(TestCase):
    def setUp(self):
        p = _parsed()
        self.meta, self.frames = p.meta, p.frames
        self.cuts, self.member, self.size = analysis.slices(self.frames, self.meta, {"gun"})
        self.by_key = {c["key"]: {r["key"]: r for r in c["rows"]} for c in self.cuts}

    def test_weapon_and_aim_match_the_report(self):
        weapon = self.by_key["attr:weapon"]
        self.assertEqual((weapon["small pistol"]["missed"], weapon["small pistol"]["n"]), (9, 34))
        self.assertEqual((weapon["revolver"]["missed"], weapon["revolver"]["n"]), (5, 36))
        self.assertEqual((weapon["semi-automatic pistol"]["missed"], weapon["semi-automatic pistol"]["n"]), (1, 30))
        aim = self.by_key["attr:aim"]
        self.assertEqual((aim["lowered"]["missed"], aim["lowered"]["n"]), (9, 51))
        self.assertEqual((aim["raised"]["missed"], aim["raised"]["n"]), (6, 49))

    def test_band(self):
        band = analysis.band_summary(self.frames, self.meta)
        self.assertEqual((band["outside"], band["lo"], band["hi"], band["median"]), (96, 42, 66, 54))
        rows = self.by_key["band:target_height_pct"]
        self.assertEqual(rows["inside 20–45%"]["n"], 4)

    def test_size_slices_put_misses_without_a_box_in_unknown(self):
        width = self.by_key["size:width"]
        self.assertEqual(width[analysis.UNKNOWN]["n"], 15)
        self.assertEqual(width[analysis.UNKNOWN]["missed"], 15)
        self.assertEqual(sum(r["n"] for r in width.values()), 100)
        self.assertEqual(self.size["up_001"]["source"], "detection")

    def test_dataset_labels_give_missed_frames_a_size(self):
        boxes = {"up_004": [{"cls": "", "box": [0.4, 0.5, 0.45, 0.55]}]}
        cuts, _member, size = analysis.slices(self.frames, self.meta, {"gun"}, boxes)
        self.assertEqual(size["up_004"]["source"], "dataset")
        self.assertAlmostEqual(size["up_004"]["width_pct"], 5.0)

    def test_numeric_attrs_and_metrics_are_binned(self):
        self.assertIn("attr:people", self.by_key)  # 2, 3, 4: one row each
        self.assertEqual(set(self.by_key["attr:people"]), {"2", "3", "4"})
        self.assertLessEqual(len(self.by_key["metric:target_height_pct"]), analysis.QUANTILE_BINS)


def _node(**kw):
    return BuildNode.objects.create(
        name="gen34", base_url="192.0.2.34", token="t", in_gpu_pool=False,
        last_health={"synth": {"enabled": True}}, **kw)


def _fake_node_api(folder="07.12.2026_aimed_100", digest="d1"):
    run_text, frames_text = demo.manifest_texts()
    return {
        "list_runs": mock.patch("synthgen.services.node.list_runs", return_value=[
            {"id": folder, "has_manifest": True, "digest": digest, "images": 100},
            {"id": "half_done", "has_manifest": False, "missing": ["run.json"], "images": 3},
        ]),
        "get_run": mock.patch("synthgen.services.node.get_run", return_value={
            "id": folder, "digest": digest, "run": run_text, "frames": frames_text}),
    }


class SyncTests(TestCase):
    def test_sync_creates_runs_and_keeps_rejections(self):
        node = _node()
        patches = _fake_node_api()
        with patches["list_runs"], patches["get_run"] as get_run:
            sync.sync_node(node)
            run = SynthRun.objects.get(folder="07.12.2026_aimed_100")
            self.assertEqual((run.frame_count, run.missed, run.low, run.known), (100, 15, 78, 7))
            self.assertEqual(run.signal_pct, 93.0)
            self.assertEqual(SynthRun.objects.get(folder="half_done").status, SynthRun.NO_MANIFEST)
            run.frames.filter(key="up_001").update(rejected=True)
            sync.sync_node(node)  # same digest: not fetched again
            self.assertEqual(get_run.call_count, 1)
            sync.sync_node(node, force=True)
            self.assertTrue(run.frames.get(key="up_001").rejected)

    def test_vanished_run_is_marked_gone(self):
        node = _node()
        patches = _fake_node_api()
        with patches["list_runs"], patches["get_run"]:
            sync.sync_node(node)
        with mock.patch("synthgen.services.node.list_runs", return_value=[]):
            sync.sync_node(node)
        self.assertEqual(SynthRun.objects.get(folder="07.12.2026_aimed_100").status, SynthRun.GONE)

    def test_nodes_without_synth_are_skipped(self):
        BuildNode.objects.create(name="plain", base_url="10.0.0.9", last_health={})
        with mock.patch("synthgen.services.node.list_runs") as lr:
            out = sync.sync_all()
        lr.assert_not_called()
        self.assertEqual(out["nodes"], 0)


class _InlineQueue:
    def enqueue(self, fn, *args, **kwargs):
        kwargs.pop("job_timeout", None)
        return fn(*args, **kwargs)


class ApiAndMigrateTests(TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        fs = FleetSettings.load()
        fs.source_dir = str(Path(self.tmp.name) / "source")
        fs.save()
        (Path(self.tmp.name) / "source").mkdir()
        self.run_dir = demo.write(Path(self.tmp.name) / "node" / "07.12.2026_aimed_100")
        self.node = _node()
        patches = _fake_node_api()
        with patches["list_runs"], patches["get_run"]:
            sync.sync_node(self.node)
        self.run = SynthRun.objects.get(folder="07.12.2026_aimed_100")
        user = get_user_model().objects.create_user("staff", password="x", is_staff=True)
        self.client.force_login(user)
        cache = mock.patch("synthgen.services.images.cache_root", return_value=Path(self.tmp.name) / "cache")
        cache.start()
        self.addCleanup(cache.stop)

    def _archive(self, node, folder, files, dest):
        with tarfile.open(dest, "w") as tar:
            for f in files:
                tar.add(str(self.run_dir / f), arcname=f)

    def test_report(self):
        r = self.client.get(f"/api/synth/runs/{self.run.pk}")
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual((body["missed"], body["low"], body["known"]), (15, 78, 7))
        self.assertEqual(len(body["frames"]), 100)
        self.assertIn("attr:weapon", body["frames"][0]["slices"])
        self.assertEqual(body["band"]["outside"], 96)
        self.assertEqual(body["default_class"], "gun")
        self.assertEqual([h["pk"] for h in body["history"]], [self.run.pk])

    def test_reject(self):
        pks = list(self.run.frames.values_list("pk", flat=True)[:3])
        r = self.client.post(f"/api/synth/runs/{self.run.pk}", {"action": "reject", "frames": pks, "value": True},
                             content_type="application/json")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["counts"]["rejected"], 3)

    def test_migrate_into_a_new_dataset(self):
        self.run.frames.filter(key="up_002").update(rejected=True)  # a low one
        with mock.patch("synthgen.console_api.django_rq.get_queue", return_value=_InlineQueue()), \
                mock.patch("synthgen.services.node.download_archive", side_effect=self._archive):
            r = self.client.post(f"/api/synth/runs/{self.run.pk}", {
                "action": "migrate", "dataset_name": "synth_aimed", "new_dataset": True,
                "buckets": ["missed", "low"], "class_name": "gun",
            }, content_type="application/json")
        self.assertEqual(r.status_code, 200, r.content)
        m = SynthMigration.objects.get()
        self.assertEqual((m.status, m.copied, m.labelled, m.unlabelled), ("done", 92, 77, 15))
        folder = Path(self.tmp.name) / "source" / "synth_aimed"
        self.assertEqual(len(list((folder / "images").iterdir())), 92)
        self.assertEqual(len(list((folder / "labels").iterdir())), 77)
        # A missed frame has no label file: empty would mean "no gun".
        self.assertFalse((folder / "labels" / "07.12.2026_aimed_100__up_004.txt").exists())
        label = (folder / "labels" / "07.12.2026_aimed_100__up_001.txt").read_text().splitlines()
        self.assertEqual(label[0], "2048 1168")
        self.assertEqual(label[1].split()[0], "0")
        self.assertEqual((folder / "classes.txt").read_text(), "gun\n")
        ds = Dataset.objects.get(name="synth_aimed")
        self.assertTrue(ds.has_labels)
        self.assertEqual(ImageSource.objects.filter(dataset_name="synth_aimed",
                                                    origin="synth-07.12.2026_aimed_100").count(), 92)
        side = json.loads((folder / "synthetic.json").read_text())["images"]
        self.assertEqual(side["07.12.2026_aimed_100__up_004.png"]["bucket"], "missed")
        self.assertEqual(self.run.frames.exclude(migrated_dataset="").count(), 92)

        # Again into the same (now existing) dataset: nothing copied twice.
        with mock.patch("synthgen.console_api.django_rq.get_queue", return_value=_InlineQueue()), \
                mock.patch("synthgen.services.node.download_archive", side_effect=self._archive) as dl:
            r = self.client.post(f"/api/synth/runs/{self.run.pk}", {
                "action": "migrate", "dataset_name": "synth_aimed", "new_dataset": False,
                "buckets": ["missed", "low"], "class_name": "gun",
            }, content_type="application/json")
        self.assertEqual(r.status_code, 200, r.content)
        dl.assert_not_called()

        # The report now sizes nothing new (labels came from detections) but reads the dataset.
        body = self.client.get(f"/api/synth/runs/{self.run.pk}").json()
        self.assertEqual(body["counts"]["migrated"], 92)

    def test_migrate_refuses_a_taken_name_or_missing_class(self):
        Dataset.objects.create(name="taken")
        r = self.client.post(f"/api/synth/runs/{self.run.pk}", {
            "action": "migrate", "dataset_name": "taken", "new_dataset": True, "buckets": ["missed"]},
            content_type="application/json")
        self.assertEqual(r.status_code, 400)
        (Path(self.tmp.name) / "source" / "taken" / "images").mkdir(parents=True)
        (Path(self.tmp.name) / "source" / "taken" / "classes.txt").write_text("knife\n")
        r = self.client.post(f"/api/synth/runs/{self.run.pk}", {
            "action": "migrate", "dataset_name": "taken", "new_dataset": False, "buckets": ["missed"]},
            content_type="application/json")
        self.assertEqual(r.status_code, 400)
        self.assertIn("no class 'gun'", r.json()["error"])

    def test_thumbnail_is_cached_after_the_first_fetch(self):
        frame = self.run.frames.first()
        with mock.patch("synthgen.services.node.get_file", return_value=(b"\xff\xd8jpeg", "image/jpeg")) as gf:
            for _ in range(2):
                r = self.client.get(f"/api/synth/frames/{frame.pk}/image?thumb=1")
                self.assertEqual(r.status_code, 200)
        self.assertEqual(gf.call_count, 1)


class PoolTests(TestCase):
    def test_node_out_of_the_pool_is_not_usable(self):
        from training.models import TrainingSettings
        from training.services import scheduler

        node = _node()
        slot = scheduler._node_slot(node, TrainingSettings.load(), None)
        self.assertFalse(slot.usable)
        self.assertEqual(slot.reason, "kept out of the GPU pool")


# ── launching ────────────────────────────────────────────────────────────────

from synthgen.models import SynthJob  # noqa: E402
from synthgen.services import launch  # noqa: E402


def _launch_node(**kw):
    return BuildNode.objects.create(
        name="gen34", base_url="192.0.2.34", token="t", in_gpu_pool=False,
        last_health={"synth": {"enabled": True, "jobs": {"enabled": True, "runner": {"alive": True}}}}, **kw)


PROMPT = {"template": "CCTV, {scene}, a {weapon}", "negative": "blurry {scene}",
          "attributes": {"scene": ["garage", "lobby", "street"], "weapon": ["pistol", "rifle"]}}


class ExpandTests(TestCase):
    def test_grid_is_every_combination_times_repeats(self):
        out = launch.expand({**PROMPT, "mode": "grid", "repeats": 2}, {"seed": 100})
        self.assertEqual((out["total"], out["combinations"]), (12, 6))
        self.assertEqual(len(out["frames"]), 12)
        f = out["frames"][0]
        self.assertEqual(f, {"id": "f0001", "prompt": "CCTV, garage, a pistol", "negative_prompt": "blurry garage",
                             "seed": 100, "attrs": {"scene": "garage", "weapon": "pistol"}})
        self.assertEqual(out["frames"][-1]["seed"], 111)
        combos = {tuple(sorted(f["attrs"].items())) for f in out["frames"]}
        self.assertEqual(len(combos), 6)

    def test_random_is_seeded_and_repeatable(self):
        a = launch.expand({**PROMPT, "mode": "random", "count": 40, "seed_mode": "random"}, {"seed": 7})
        b = launch.expand({**PROMPT, "mode": "random", "count": 40, "seed_mode": "random"}, {"seed": 7})
        self.assertEqual(a["frames"], b["frames"])
        self.assertEqual(len(a["frames"]), 40)
        self.assertEqual(len({f["seed"] for f in a["frames"]}), 40)

    def test_missing_and_unused_attributes_are_reported(self):
        out = launch.expand({"template": "a {weapon} in {place}", "attributes": {"weapon": ["x"], "light": ["day"]}}, {})
        self.assertEqual(out["missing"], ["place"])
        self.assertEqual(out["unused"], ["light"])
        self.assertEqual(out["frames"], [])

    def test_other_braces_survive(self):
        self.assertEqual(launch.fill("{a} {not a slot} {{b}}", {"a": "1"}), "1 {not a slot} {{b}}")

    def test_too_many_is_reported_not_raised(self):
        out = launch.expand({"template": "{a}", "attributes": {"a": ["x"]}, "mode": "random", "count": launch.MAX_FRAMES + 1}, {})
        self.assertEqual(out["frames"], [])
        self.assertEqual(out["total"], launch.MAX_FRAMES + 1)


class LaunchApiTests(TestCase):
    def setUp(self):
        self.node = _launch_node()
        user = get_user_model().objects.create_user("staff", password="x", is_staff=True)
        self.client.force_login(user)
        self.submit = mock.patch("synthgen.services.node.submit_job", return_value={"state": "queued"})
        self.submitted = self.submit.start()
        self.addCleanup(self.submit.stop)
        lj = mock.patch("synthgen.services.node.list_jobs", return_value={"runner": {"alive": True}, "jobs": []})
        lj.start()
        self.addCleanup(lj.stop)

    def _generate(self, **kw):
        body = {"kind": "generate", "node": self.node.pk, "run": {"title": "Aimed round 9", "round": 9, "tags": "a, b"},
                "generator": {"steps": 8, "cfg": 1, "width": 1024, "height": 576, "seed": 3},
                "prompt": {**PROMPT, "mode": "grid"}, **kw}
        return self.client.post("/api/synth/jobs", body, content_type="application/json")

    def test_context_and_preview(self):
        ctx = self.client.get("/api/synth/launch?kind=generate").json()
        self.assertEqual(ctx["nodes"][0]["pk"], self.node.pk)
        self.assertTrue(ctx["nodes"][0]["runner"]["alive"])
        self.assertIn("{scene}", ctx["defaults"]["prompt"]["template"])
        r = self.client.post("/api/synth/launch/preview", {"prompt": {**PROMPT, "mode": "grid"}, "generator": {"seed": 1}},
                             content_type="application/json").json()
        self.assertEqual(r["total"], 6)
        self.assertEqual(len(r["sample"]), 6)

    def test_generate_sends_the_expanded_frames(self):
        r = self._generate()
        self.assertEqual(r.status_code, 200, r.content)
        job = SynthJob.objects.get()
        self.assertEqual((job.kind, job.frame_count, job.status), ("generate", 6, "queued"))
        self.assertRegex(job.folder, r"^\d\d\.\d\d\.\d{4}_aimed_round_9$")
        node, job_id, kind, params = self.submitted.call_args.args
        self.assertEqual((node.pk, kind, job_id), (self.node.pk, "generate", job.job_id))
        self.assertEqual(params["run"]["tags"], ["a", "b"])
        self.assertEqual(len(params["frames"]), 6)
        self.assertEqual(params["prompt"]["dimensions"], ["scene", "weapon"])
        self.assertEqual(params["generator"]["model"], launch.GENERATOR_DEFAULTS["model"])

    def test_generate_refusals(self):
        self.assertIn("no values", self._generate(prompt={"template": "{x}", "attributes": {}}).json()["error"])
        SynthRun.objects.create(node=self.node, folder="taken")
        self.assertIn("already exists", self._generate(folder="taken").json()["error"])
        self.assertIn("letters", self._generate(folder="../x").json()["error"])
        self.node.last_health = {"synth": {"enabled": True}}
        self.node.save()
        self.assertIn("reinstall", self._generate().json()["error"])
        self.submitted.assert_not_called()

    def test_score_a_run_and_follow_it_to_the_end(self):
        run = SynthRun.objects.create(node=self.node, folder="11.12.2026_x", title="x", meta={"scored": False})
        body = {"kind": "score", "run": run.pk, "detector": {"name": "detector_a", "weights": "w.pth", "threshold": 0.35,
                                                              "classes": "gun"}, "known_at": 0.85}
        r = self.client.post("/api/synth/jobs", body, content_type="application/json")
        self.assertEqual(r.status_code, 200, r.content)
        job = SynthJob.objects.get()
        self.assertEqual((job.kind, job.run_id, job.params["detector"]["classes"]), ("score", run.pk, ["gun"]))
        # A second job on the same set waits for this one.
        self.assertIn("already has a job", self.client.post("/api/synth/jobs", body, content_type="application/json").json()["error"])

        running = {"id": job.job_id, "state": "running", "status": {"started": "2026-12-11T10:00:00+0000"},
                   "progress": {"done": 4, "total": 10}, "log": "scoring 10\n"}
        SynthJob.objects.filter(pk=job.pk).update(refreshed_at=None)  # past the 2 s throttle
        with mock.patch("synthgen.services.node.get_job", return_value=running):
            body = self.client.get(f"/api/synth/jobs/{job.pk}").json()
        self.assertEqual((body["status"], body["progress"]["done"], body["log"]), ("running", 4, "scoring 10\n"))

        done = {**running, "state": "done", "status": {**running["status"], "finished": "2026-12-11T10:05:00+0000", "exit_code": 0}}
        job.refreshed_at = None
        job.save()
        with mock.patch("synthgen.services.node.get_job", return_value=done), \
                mock.patch("synthgen.services.sync.sync_run") as sync_run:
            body = self.client.get(f"/api/synth/jobs/{job.pk}").json()
            sync_run.assert_called_once()
        job.refresh_from_db()
        self.assertEqual((job.status, job.exit_code, job.synced), ("done", 0, True))
        with mock.patch("synthgen.services.node.get_job") as gj:  # settled: the node is not asked again
            self.client.get(f"/api/synth/jobs/{job.pk}")
            gj.assert_not_called()

    def test_finished_generation_links_its_run(self):
        self._generate()
        job = SynthJob.objects.get()
        listed = {"runner": {}, "jobs": [{"id": job.job_id, "state": "done", "status": {"exit_code": 0}}]}
        with mock.patch("synthgen.services.node.list_jobs", return_value=listed), \
                mock.patch("synthgen.services.sync.sync_run") as sync_run:
            self.assertEqual(launch.refresh_active(), 1)
            sync_run.assert_called_once()
        job.refresh_from_db()
        self.assertEqual(job.run.folder, job.folder)

    def test_a_job_the_node_forgot_is_lost(self):
        self._generate()
        with mock.patch("synthgen.services.node.list_jobs", return_value={"runner": {}, "jobs": []}):
            launch.refresh_active()
        self.assertEqual(SynthJob.objects.get().status, SynthJob.LOST)

    def test_cancel(self):
        self._generate()
        job = SynthJob.objects.get()
        with mock.patch("synthgen.services.node.cancel_job") as cj, \
                mock.patch("synthgen.services.node.get_job", return_value={"state": "queued", "cancel_requested": True}):
            r = self.client.post(f"/api/synth/jobs/{job.pk}", {"action": "cancel"}, content_type="application/json")
        self.assertEqual(r.status_code, 200)
        cj.assert_called_once()
        self.assertTrue(r.json()["cancel_requested"])


    def test_preview_renders_a_spread_of_frames_into_a_throwaway_folder(self):
        SynthRun.objects.create(node=self.node, folder="taken")
        # No title and a taken folder are fine for a preview; the frames are spread over the set.
        r = self._generate(run={}, folder="taken", preview=3)
        self.assertEqual(r.status_code, 200, r.content)
        job = SynthJob.objects.get()
        self.assertTrue(r.json()["preview"])
        self.assertTrue(job.folder.startswith(launch.PREVIEW_PREFIX))
        self.assertEqual(job.frame_count, 3)
        params = self.submitted.call_args.args[3]
        self.assertEqual([f["id"] for f in params["frames"]], ["f0001", "f0003", "f0006"])
        self.assertEqual(params["preview"], {"for_folder": "taken", "of_total": 6})
        self.assertEqual(launch.preview_picks(100, 12)[:3], [0, 9, 18])
        self.assertEqual(launch.preview_picks(2, 12), [0, 1])
        self.assertIn("kept for previews", self._generate(folder="preview_x").json()["error"])

        # Done: it is not filed as a run, and its images come straight from the box.
        listed = {"runner": {}, "jobs": [{"id": job.job_id, "state": "done", "status": {"exit_code": 0}}]}
        with mock.patch("synthgen.services.node.list_jobs", return_value=listed), \
                mock.patch("synthgen.services.sync.sync_run") as sync_run:
            launch.refresh_active()
            sync_run.assert_not_called()
        job.refresh_from_db()
        self.assertEqual((job.status, job.run_id, job.synced), ("done", None, True))
        frames = "\n".join(json.dumps({"id": f["id"], "file": f"images/{f['id']}.png", "prompt": f["prompt"],
                                       "seed": f["seed"]}) for f in params["frames"])
        with mock.patch("synthgen.services.node.get_run", return_value={"run": json.dumps({"scored": False}), "frames": frames}):
            body = self.client.get(f"/api/synth/jobs/{job.pk}/frames").json()
        self.assertEqual([f["file"] for f in body["frames"]], ["images/f0001.png", "images/f0003.png", "images/f0006.png"])
        with mock.patch("synthgen.services.node.get_file", return_value=(b"jpg", "image/jpeg")) as gf:
            r = self.client.get(f"/api/synth/jobs/{job.pk}/file?path=images/f0001.png&thumb=1")
        self.assertEqual(r.content, b"jpg")
        self.assertEqual(gf.call_args.args[1:], (job.folder, "images/f0001.png"))
        self.assertEqual(self.client.get(f"/api/synth/jobs/{job.pk}/file?path=../x").status_code, 400)

    def test_hidden_runs_stay_hidden_through_a_sync(self):
        run = SynthRun.objects.create(node=self.node, folder="old_run", status=SynthRun.NO_MANIFEST, hidden=True)
        with mock.patch("synthgen.services.node.list_runs", return_value=[
                {"id": "old_run", "has_manifest": False, "missing": ["run.json"], "images": 5}]):
            sync.sync_node(self.node)
        run.refresh_from_db()
        self.assertEqual((run.hidden, run.image_count, SynthRun.objects.count()), (True, 0, 1))
        with mock.patch("synthgen.services.node.list_runs", return_value=[]):
            sync.sync_node(self.node)
        run.refresh_from_db()
        self.assertEqual(run.status, SynthRun.NO_MANIFEST)  # not marked gone either
        self.assertEqual(self.client.get(f"/api/synth/runs/{run.pk}").status_code, 404)

    def test_sync_does_not_list_preview_folders(self):
        with mock.patch("synthgen.services.node.list_runs", return_value=[
                {"id": "preview_20261215-1000_abc", "has_manifest": False, "missing": ["run.json"], "images": 2}]):
            sync.sync_node(self.node)
        self.assertFalse(SynthRun.objects.exists())


class UnscoredRunTests(TestCase):
    def test_a_generated_set_is_unscored_until_scored(self):
        frames = "\n".join(json.dumps({"id": f"f{i}", "file": f"images/f{i}.png", "attrs": {"weapon": "pistol"}})
                           for i in range(3))
        p = manifest.parse(json.dumps({"title": "t", "scored": False}), frames)
        self.assertEqual({f["bucket"] for f in p.frames}, {"unscored"})
        self.assertEqual(analysis.score_histogram(p.frames, 0.85)[0]["n"], 0)
        cuts, _, _ = analysis.slices(p.frames, p.meta, {"gun"})
        self.assertTrue(all(not c["rows"] for c in cuts))
        node = _launch_node()
        run = SynthRun.objects.create(node=node, folder="f")
        sync.apply(run, p)
        self.assertEqual((run.frame_count, run.missed, run.signal_pct), (3, 0, None))


class McpTests(TestCase):
    """/mcp/synth: the console's synth API as MCP tools, behind a bearer token."""

    _archive = ApiAndMigrateTests._archive

    def setUp(self):
        ApiAndMigrateTests.setUp(self)
        from synthgen.mcp import new_token

        self.user = get_user_model().objects.get(username="staff")
        self.token_row, self.token = new_token(self.user, "test")
        self.client.logout()  # the token alone must be enough

    def _rpc(self, method, params=None, *, token=None, id_=1):
        msg = {"jsonrpc": "2.0", "method": method, "params": params or {}}
        if id_ is not None:
            msg["id"] = id_
        return self.client.post("/mcp/synth", json.dumps(msg), content_type="application/json",
                                headers={"Authorization": f"Bearer {token or self.token}"})

    def _tool(self, name, **args):
        r = self._rpc("tools/call", {"name": name, "arguments": args})
        self.assertEqual(r.status_code, 200)
        return r.json()["result"]

    def _data(self, name, **args):
        res = self._tool(name, **args)
        self.assertFalse(res.get("isError"), res)
        return json.loads(res["content"][0]["text"])

    def test_auth(self):
        self.assertEqual(self._rpc("ping", token="nope").status_code, 401)
        self.assertEqual(self.client.post("/mcp/synth", "{}", content_type="application/json").status_code, 401)
        self.assertEqual(self._rpc("ping").json()["result"], {})
        self.token_row.revoked = True
        self.token_row.save()
        self.assertEqual(self._rpc("ping").status_code, 401)

    def test_handshake(self):
        init = self._rpc("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                        "clientInfo": {"name": "t", "version": "0"}}).json()["result"]
        self.assertEqual(init["protocolVersion"], "2025-06-18")
        self.assertIn("tools", init["capabilities"])
        self.assertEqual(self._rpc("notifications/initialized", id_=None).status_code, 202)
        names = {t["name"] for t in self._rpc("tools/list").json()["result"]["tools"]}
        self.assertTrue({"list_runs", "get_run", "list_frames", "migrate_run", "launch_generation"} <= names)
        self.assertEqual(self._rpc("nope/nope").json()["error"]["code"], -32601)

    def test_runs_and_frames(self):
        runs = self._data("list_runs")["runs"]
        self.assertIn(self.run.pk, [r["pk"] for r in runs])
        rep = self._data("get_run", run=self.run.pk)
        self.assertEqual((rep["missed"], rep["low"], rep["known"]), (15, 78, 7))
        self.assertNotIn("frames", rep)
        missed = self._data("list_frames", run=self.run.pk, bucket="missed", limit=5)
        self.assertEqual(missed["total"], 15)
        self.assertEqual(len(missed["frames"]), 5)
        self.assertNotIn("detections", missed["frames"][0])
        name, value = next(iter(missed["frames"][0]["slices"].items()))
        sliced = self._data("list_frames", run=self.run.pk, slice=f"{name}={value}")
        self.assertTrue(all(f["slices"][name] == value for f in sliced["frames"]))

    def test_reject_and_image(self):
        pks = list(self.run.frames.values_list("pk", flat=True)[:2])
        self.assertEqual(self._data("reject_frames", run=self.run.pk, frames=pks)["counts"]["rejected"], 2)
        self.assertEqual(self._data("list_frames", run=self.run.pk, rejected=True)["total"], 2)
        with mock.patch("synthgen.services.node.get_file", return_value=(b"\xff\xd8jpeg", "image/jpeg")):
            img = self._tool("get_frame_image", frame=pks[0])["content"][0]
        self.assertEqual((img["type"], img["mimeType"]), ("image", "image/jpeg"))

    def test_guards(self):
        Dataset.objects.create(name="existing", storage_type=Dataset.LOCAL)
        res = self._tool("migrate_run", run=self.run.pk, dataset_name="existing", new_dataset=False)
        self.assertTrue(res["isError"])
        self.assertIn("confirm", res["content"][0]["text"])
        self.assertTrue(self._tool("hide_run", run=self.run.pk)["isError"])
        self._data("hide_run", run=self.run.pk, confirm=True)
        self.assertTrue(SynthRun.objects.get(pk=self.run.pk).hidden)
        self.assertTrue(self._tool("get_run", run=self.run.pk)["isError"])  # gone from the lists

    def test_migrate_via_mcp(self):
        with mock.patch("synthgen.console_api.django_rq.get_queue", return_value=_InlineQueue()), \
                mock.patch("synthgen.services.node.download_archive", side_effect=self._archive):
            out = self._data("migrate_run", run=self.run.pk, dataset_name="synth_mcp", buckets=["missed"])
        self.assertIn("Migrating 15", out["messages"][0]["text"])
        self.assertTrue(Dataset.objects.filter(name="synth_mcp").exists())

    def test_expand_prompt(self):
        out = self._data("expand_prompt", prompt={**PROMPT, "mode": "grid"}, generator={"seed": 1})
        self.assertEqual(out["total"], 6)


# ── export (camera degradation) and LoRA training ───────────────────────────

from synthgen.services import degrade, training  # noqa: E402


class DegradeTests(TestCase):
    def test_presets_and_validation(self):
        self.assertIsNone(degrade.resolve(None))
        self.assertEqual(degrade.resolve("cctv_720p")["height"], 720)
        self.assertEqual(degrade.resolve(True)["preset"], degrade.DEFAULT)
        self.assertEqual(degrade.resolve({"bitrate_kbps": 900})["height"], 720)
        for bad in ("vhs", {"codec": "av1"}, {"height": 10}, {"bitrate_kbps": [1, 2]}):
            with self.assertRaises(degrade.ExportError):
                degrade.resolve(bad)

    def test_each_frame_draws_its_own_settings_repeatably(self):
        p = degrade.resolve("cctv_mixed")
        a, b = degrade.concrete(p, "run/f1"), degrade.concrete(p, "run/f1")
        self.assertEqual(a, b)
        seen = {degrade.concrete(p, f"run/f{i}")["height"] for i in range(40)}
        self.assertEqual(seen, {720, 1080})
        rates = [degrade.concrete(p, f"run/f{i}")["bitrate_kbps"] for i in range(40)]
        self.assertTrue(all(1000 <= r <= 3000 for r in rates))

    def test_degrade_downscales_and_never_upscales(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__("shutil").rmtree(tmp, ignore_errors=True))
        src = demo.write(tmp / "run") / "images"
        first = next(src.iterdir())
        w, h = degrade.degrade(first, tmp / "a.png", degrade.concrete(degrade.resolve({"height": 144}), "k"))
        self.assertEqual(h, 144)
        _w0, h0 = degrade.image_size(first)
        _w, h2 = degrade.degrade(first, tmp / "b.png", degrade.concrete(degrade.resolve("cctv_1080p"), "k"))
        self.assertEqual(h2, h0)
        self.assertNotEqual((tmp / "a.png").read_bytes()[:100], first.read_bytes()[:100])


class ExportMigrateTests(TestCase):
    setUp = ApiAndMigrateTests.setUp
    _archive = ApiAndMigrateTests._archive

    def test_migrate_with_export(self):
        queue = mock.MagicMock(wraps=_InlineQueue())
        with mock.patch("synthgen.console_api.django_rq.get_queue", return_value=queue), \
                mock.patch("synthgen.services.node.download_archive", side_effect=self._archive):
            r = self.client.post(f"/api/synth/runs/{self.run.pk}", {
                "action": "migrate", "dataset_name": "synth_cam", "new_dataset": True, "buckets": ["known"],
                "export": {"preset": "cctv_720p", "height": 144},
            }, content_type="application/json")
        self.assertEqual(r.status_code, 200, r.content)
        self.assertIn("degraded as cctv_720p", r.json()["messages"][0]["text"])
        from synthgen import jobs

        self.assertIs(queue.enqueue.call_args[0][0], jobs.migrate_export_job)
        m = SynthMigration.objects.get()
        self.assertEqual((m.status, m.copied), ("done", 7))
        folder = Path(self.tmp.name) / "source" / "synth_cam"
        img = next((folder / "images").iterdir())
        w, h = degrade.image_size(img)
        self.assertEqual(h, 144)
        label = (folder / "labels" / f"{img.stem}.txt").read_text().splitlines()
        self.assertEqual(label[0], f"{w} {h}")  # the degraded size, not the render's
        side = json.loads((folder / "synthetic.json").read_text())["images"]
        self.assertEqual(side[img.name]["export"]["height"], 144)

    def test_bad_export_is_refused_before_queueing(self):
        r = self.client.post(f"/api/synth/runs/{self.run.pk}", {
            "action": "migrate", "dataset_name": "x_cam", "new_dataset": True, "export": "vhs"},
            content_type="application/json")
        self.assertEqual(r.status_code, 400)
        self.assertFalse(SynthMigration.objects.exists())


class TrainingTests(TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        fs = FleetSettings.load()
        fs.source_dir = str(Path(self.tmp.name) / "source")
        fs.save()
        images = Path(self.tmp.name) / "source" / "real_cctv" / "images"
        images.mkdir(parents=True)
        for i in range(12):
            (images / f"cam_{i:02d}.jpg").write_bytes(b"\xff\xd8jpeg%d" % i)
        self.ds = Dataset.objects.create(name="real_cctv", storage_type=Dataset.LOCAL)
        self.node = _launch_node()
        user = get_user_model().objects.create_user("staff", password="x", is_staff=True)
        self.client.force_login(user)
        cache = mock.patch("synthgen.services.images.cache_root", return_value=Path(self.tmp.name) / "cache")
        cache.start()
        self.addCleanup(cache.stop)
        self.uploads = []
        put = mock.patch("synthgen.services.node.put_data", side_effect=self._put)
        put.start()
        self.addCleanup(put.stop)
        self.submit = mock.patch("synthgen.services.node.submit_job", return_value={"state": "queued"})
        self.submitted = self.submit.start()
        self.addCleanup(self.submit.stop)
        q = mock.patch("synthgen.services.training.django_rq.get_queue", return_value=_InlineQueue())
        q.start()
        self.addCleanup(q.stop)

    def _put(self, node, job_id, tar_path):
        with tarfile.open(tar_path) as tar:
            self.uploads.append({m.name: tar.extractfile(m).read() for m in tar})
        return {"files": len(self.uploads[-1])}

    def _train(self, **kw):
        body = {"kind": "train", "node": self.node.pk, "name": "style_cam", "dataset": "real_cctv", **kw}
        return self.client.post("/api/synth/jobs", body, content_type="application/json")

    def test_stage_then_queue(self):
        r = self._train(limit=8, lora={"trigger": "cctvframe", "caption": "{trigger}, night", "steps": 300},
                        captions={"cam_00.jpg": "special"})
        self.assertEqual(r.status_code, 200, r.content)
        job = SynthJob.objects.get(kind=SynthJob.TRAIN)
        self.assertEqual(job.status, SynthJob.QUEUED)
        self.assertEqual(job.frame_count, 8)
        files = self.uploads[0]
        self.assertEqual(len([n for n in files if n.endswith(".jpg")]), 8)
        caps = {n: v.decode() for n, v in files.items() if n.endswith(".txt")}
        self.assertTrue(all(v in ("cctvframe, night", "special") for v in caps.values()))
        args = self.submitted.call_args[0]
        self.assertEqual((args[1], args[2]), (job.job_id, "train"))
        self.assertEqual(args[3]["lora"]["steps"], 300)
        self.assertTrue(job.job_id.startswith("train-"))

    def test_refusals(self):
        self.assertEqual(self._train(name="bad name").status_code, 400)
        self.assertEqual(self._train(dataset="nope").status_code, 400)
        self.assertEqual(self._train(images=["cam_00.jpg"]).status_code, 400)  # too few
        self.assertEqual(self._train(images=["missing.jpg"] * 5).status_code, 400)
        self.assertEqual(self._train().status_code, 200)
        self.assertIn("already", self._train().json()["error"])  # same name again

    def test_cancel_while_staging_never_reaches_the_node(self):
        with mock.patch("synthgen.services.training.django_rq.get_queue") as q:
            self._train()
        job = SynthJob.objects.get(kind=SynthJob.TRAIN)
        self.assertEqual(job.status, SynthJob.STAGING)
        self.assertEqual(self.client.post(f"/api/synth/jobs/{job.pk}", {"action": "cancel"},
                                          content_type="application/json").status_code, 200)
        training.stage(SynthJob.objects.get(pk=job.pk))
        self.assertEqual(SynthJob.objects.get(pk=job.pk).status, SynthJob.CANCELLED)
        self.submitted.assert_not_called()

    def test_finished_training_offers_its_lora(self):
        self._train()
        job = SynthJob.objects.get(kind=SynthJob.TRAIN)
        launch.apply_state(job, {"state": "done", "status": {"exit_code": 0},
                                 "result": {"file": "style_cam.safetensors", "trigger": "cctvframe"}})
        job.save()
        loras = self.client.get("/api/synth/loras").json()["loras"]
        self.assertEqual([(l["name"], l["file"]) for l in loras], [("style_cam", "style_cam.safetensors")])
        ctx = self.client.get("/api/synth/launch?kind=train").json()
        self.assertEqual(ctx["datasets"][0]["name"], "real_cctv")
        self.assertEqual(ctx["loras"][0]["file"], "style_cam.safetensors")


class McpExportTrainTests(TestCase):
    setUp = ApiAndMigrateTests.setUp
    _archive = ApiAndMigrateTests._archive
    _rpc, _tool, _data = McpTests._rpc, McpTests._tool, McpTests._data

    def _token(self):
        from synthgen.mcp import new_token

        _row, self.token = new_token(get_user_model().objects.get(username="staff"), "t")
        self.client.logout()

    def test_preview_export_and_migrate_with_export(self):
        self._token()
        frame = self.run.frames.first()
        data = (self.run_dir / frame.file).read_bytes()
        with mock.patch("synthgen.services.node.get_file", return_value=(data, "image/png")):
            res = self._tool("preview_export", frame=frame.pk, export={"height": 144})
        self.assertFalse(res.get("isError"), res)
        self.assertEqual(res["content"][0]["type"], "image")
        self.assertIn('"height": 144', res["content"][1]["text"])
        with mock.patch("synthgen.console_api.django_rq.get_queue", return_value=_InlineQueue()), \
                mock.patch("synthgen.services.node.download_archive", side_effect=self._archive):
            out = self._data("migrate_run", run=self.run.pk, dataset_name="synth_mcp_cam", buckets=["known"],
                             export={"height": 144})
        self.assertIn("degraded", out["messages"][0]["text"])
        self.assertEqual(SynthMigration.objects.get().export["height"], 144)
