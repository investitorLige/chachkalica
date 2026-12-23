import json
import tempfile
from pathlib import Path
from unittest import mock

from django.contrib.auth import get_user_model
from django.test import TestCase, override_settings
from django.urls import include, path

from console import training_pages
from fleet.models import DatasetInferenceResult, DatasetInferenceRun
from fleetsite import urls as site_urls
from training.models import Experiment, RunResult, TrainingRun

# The lead wires training_pages.urlpatterns into console/urls.py; until then
# mount them here so the tests exercise the real URL patterns.
urlpatterns = [path("api/", include(training_pages.urlpatterns)), *site_urls.urlpatterns]


@override_settings(ROOT_URLCONF=__name__)
class _Base(TestCase):
    def setUp(self):
        self.user = get_user_model().objects.create_superuser("ops", "ops@example.com", "pw")
        self.client.force_login(self.user)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def post(self, url, body):
        return self.client.post(url, data=json.dumps(body), content_type="application/json")


class TrainingReportTests(_Base):
    def test_report_carries_epochs_and_hard_image_caption(self):
        exp = Experiment.objects.create(name="exp-a", epochs=12)
        out = self.root / "out"
        (out / "r0").mkdir(parents=True)
        (out / "r0" / "history.yaml").write_text(
            "- epoch: 1\n  lr: 0.001\n  train: {loss: 1.5}\n  val: {loss: 1.2}\n"
            "  val_map: {map50: 0.4, map50_95: 0.2}\n  is_best: true\n"
            "  best_metric: val_map50\n  best_metric_score: 0.4\n")
        (out / "r0" / "val_hard_images.json").write_text(json.dumps({
            "metric": "difficulty", "iou_threshold": 0.5, "score_threshold": 0.3,
            "images": [{"image_name": "a.jpg", "image_path": "/x/a.jpg"}]}))
        run = TrainingRun.objects.create(experiment=exp, status="running", output_dir=str(out))
        r = self.client.get(f"/api/training/runs/{run.pk}/report")
        self.assertEqual(r.status_code, 200)
        d = r.json()
        self.assertEqual(d["report"]["total_epochs"], 12)
        self.assertEqual(d["report"]["runs"][0]["run_name"], "r0")
        self.assertEqual(d["report"]["runs"][0]["epochs"][0]["lr"], 0.001)
        self.assertEqual(d["report"]["runs"][0]["hard_image_count"], 1)
        self.assertEqual(d["hard_images"]["metric"], "difficulty")
        self.assertEqual(d["hard_images"]["score_threshold"], 0.3)
        self.assertTrue(d["urls"]["metrics"].endswith("/training/trainingrun/report/metrics/"))

    def test_fine_tuning_run_resolves_through_its_own_admin(self):
        exp = Experiment.objects.create(name="ft", is_finetune=True)
        run = TrainingRun.objects.create(experiment=exp, status="ok")
        d = self.client.get(f"/api/training/runs/{run.pk}/report").json()
        self.assertEqual(d["resource"], "training.finetuningrun")
        self.assertIn("/training/finetuningrun/report/", d["urls"]["classic"])

    def test_unknown_run_is_404(self):
        self.assertEqual(self.client.get("/api/training/runs/999/report").status_code, 404)


class CropReviewTests(_Base):
    def setUp(self):
        super().setUp()
        out = self.root / "out"
        cache = out / "_person_crops_cache"
        ds = cache / "train" / "helmets__abc"
        (ds / "images").mkdir(parents=True)
        (ds / "labels").mkdir()
        (ds / "images" / "c1.jpg").write_bytes(b"jpg")
        (ds / "labels" / "c1.txt").write_text("0 0.5 0.5 0.2 0.2\n")
        (ds / "summary.json").write_text(json.dumps({"frames": 4, "person_crops": 2, "classes": {"0": "helmet"}}))
        (ds / "manifest.jsonl").write_text(
            json.dumps({"crop_image": "images/c1.jpg", "crop_label": "labels/c1.txt", "labels": 1,
                        "source_image_path": "/src/f1.jpg", "crop_size": [100, 200], "offset": [5, 6]}) + "\n"
            + json.dumps({"crop_image": "images/c2.jpg", "crop_label": "", "labels": 0, "full_frame": True,
                          "source_image_path": "/src/f2.jpg"}) + "\n")
        (cache / "crops_ready.json").write_text(json.dumps({"datasets": [
            {"role": "train", "name": "helmets", "dir_name": "helmets__abc"}]}))
        exp = Experiment.objects.create(name="exp-crops")
        self.run = TrainingRun.objects.create(experiment=exp, status=TrainingRun.AWAITING_REVIEW, output_dir=str(out))
        self.cache = cache

    def test_get_lists_datasets_stats_filters_and_cards(self):
        d = self.client.get(f"/api/training/runs/{self.run.pk}/crops").json()
        self.assertTrue(d["awaiting_review"])
        self.assertEqual(d["datasets"][0]["key"], "train/helmets__abc")
        self.assertEqual(d["selected"]["summary"]["frames"], 4)
        self.assertEqual(d["matched"], 2)
        self.assertEqual(d["cards"][0]["boxes"][0]["name"], "helmet")
        self.assertIn("crop-review/image/", d["cards"][0]["image_url"])
        self.assertEqual({f["key"] for f in d["filters"]} >= {"all", "person", "full_frame"}, True)
        d = self.client.get(f"/api/training/runs/{self.run.pk}/crops?filter=full_frame").json()
        self.assertEqual(d["matched"], 1)
        self.assertTrue(d["cards"][0]["entry"]["full_frame"])

    def test_reject_goes_through_the_classic_decision(self):
        d = self.post(f"/api/training/runs/{self.run.pk}/crops", {"decision": "reject"}).json()
        self.assertTrue(d["ok"])
        self.assertEqual(d["status"], TrainingRun.ERROR)
        self.assertFalse(self.cache.exists())
        self.assertTrue(any("rejected" in m["text"] for m in d["messages"]))

    def test_approve_queues_training(self):
        from training.services import scheduler

        d = self.post(f"/api/training/runs/{self.run.pk}/crops", {"decision": "approve"}).json()
        self.assertEqual(d["status"], TrainingRun.QUEUED)
        self.assertIsNotNone(scheduler.active_job(self.run))

    def test_bad_decision_is_400(self):
        r = self.post(f"/api/training/runs/{self.run.pk}/crops", {"decision": "maybe"})
        self.assertEqual(r.status_code, 400)


class BestEpochStatsTests(_Base):
    def test_best_epoch_entry_and_metrics(self):
        run_dir = self.root / "r0"
        run_dir.mkdir()
        (run_dir / "history.yaml").write_text("- epoch: 1\n  lr: 0.01\n- epoch: 2\n  lr: 0.005\n  is_best: true\n")
        run = TrainingRun.objects.create(status="ok")
        rr = RunResult.objects.create(run=run, run_name="r0", run_dir=str(run_dir), best_epoch=2,
                                      model_arch="yolox", val_metrics={"map50": 0.61})
        d = self.client.get(f"/api/training/results/{rr.pk}/best-epoch").json()
        self.assertEqual(d["entry"]["epoch"], 2)
        self.assertIn("lr: 0.005", d["entry_yaml"])
        self.assertEqual(d["val"]["map50"], 0.61)
        self.assertEqual(d["test"], None)
        self.assertEqual(d["test_yaml"], "")


class InferenceReportTests(_Base):
    def setUp(self):
        super().setUp()
        self.run = DatasetInferenceRun.objects.create(
            dataset_name_snapshot="helmets", model_source=DatasetInferenceRun.TRAINED,
            status=DatasetInferenceRun.RUNNING, images_total=3, images_processed=2,
            timings={"fps": 31.2, "timing_source": "model", "model_ms": {"mean": 30, "p50": 29, "p90": 40},
                     "stage_share": {"forward_ms": 0.7, "preprocess_ms": 0.3},
                     "stage_ms_mean": {"forward_ms": 21.0}},
        )
        DatasetInferenceResult.objects.create(run=self.run, seq=1, image_filename="a.jpg", detections=2, model_ms=28.0)
        DatasetInferenceResult.objects.create(run=self.run, seq=2, image_filename="b.jpg", detections=0, error="boom")

    def test_report_has_rows_stages_and_geometry(self):
        d = self.client.get(f"/api/datasets/inference-runs/{self.run.pk}/report").json()
        self.assertEqual([r["seq"] for r in d["rows"]], [1, 2])
        self.assertEqual(d["last_seq"], 2)
        self.assertEqual(d["stage_rows"][0]["name"], "forward")
        self.assertEqual(d["geometry"][0]["label"], "pipeline")
        self.assertFalse(d["run"]["terminal"])
        self.assertTrue(d["urls"]["progress"].endswith("/fleet/datasetinferencerun/report-progress/"))

    def test_only_detections_filters(self):
        d = self.client.get(f"/api/datasets/inference-runs/{self.run.pk}/report?only=detections").json()
        self.assertEqual([r["seq"] for r in d["rows"]], [1])
        self.assertTrue(d["only_detections"])
        self.assertFalse(d["live_append"])

    def test_cancel_asks_the_run_to_stop(self):
        d = self.post(f"/api/datasets/inference-runs/{self.run.pk}/cancel", {}).json()
        self.assertTrue(d["ok"])
        self.run.refresh_from_db()
        self.assertEqual(self.run.status, DatasetInferenceRun.CANCEL_REQUESTED)
        self.assertEqual(d["run"]["status"], DatasetInferenceRun.CANCEL_REQUESTED)

    def test_cancel_is_post_only(self):
        self.assertEqual(self.client.get(f"/api/datasets/inference-runs/{self.run.pk}/cancel").status_code, 405)
