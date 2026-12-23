"""Tests for the two-stage (crop → review → train) people_detect_first flow.

Covers the dispatch in ``training.jobs.run_training``, reconcile's handling of a
run in its crop stage, the ``full_frame_fallback`` YAML knob, and the admin
review page's approve/reject + file-serving guards. The trainer is mocked; the
crop cache is faked on a temp dir with the layout the trainer writes.
"""

import json
import shutil
import tempfile
from pathlib import Path
from unittest import mock

import yaml
from django.contrib.auth.models import User
from django.test import TestCase
from django.urls import reverse

from training import jobs, pipelines
from training.models import Experiment, TrainingRun
from training.services import config_gen, crop_review, reconcile


def _write_crop_cache(output_dir: Path) -> Path:
    """Fake what ``precompute_person_crops`` leaves behind for one train dataset."""
    root = output_dir / crop_review.CACHE_DIRNAME
    dataset = root / "train" / "toy"
    (dataset / "images").mkdir(parents=True)
    (dataset / "labels").mkdir()
    (dataset / "images" / "a__p0.jpg").write_bytes(b"\xff\xd8fake")
    (dataset / "labels" / "a__p0.txt").write_text("0 0.5 0.5 0.2 0.2\n")
    (dataset / "images" / "b__full.jpg").write_bytes(b"\xff\xd8fake")
    (dataset / "labels" / "b__full.txt").write_text("")
    records = [
        {"crop_image": "images/a__p0.jpg", "crop_label": "labels/a__p0.txt",
         "source_image_path": "/data/a.jpg", "offset": [0, 0], "crop_size": [50, 50],
         "source_frame_size": [100, 100], "full_frame": False, "labels": 1,
         "source_labels": 2, "source_labels_dropped": 1},
        {"crop_image": "images/b__full.jpg", "crop_label": "labels/b__full.txt",
         "source_image_path": "/data/b.jpg", "offset": [0, 0], "crop_size": [100, 100],
         "source_frame_size": [100, 100], "full_frame": True, "labels": 0,
         "source_labels": 0, "source_labels_dropped": 0},
    ]
    (dataset / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    (dataset / "summary.json").write_text(json.dumps({
        "classes": {"0": "helmet"}, "frames": 2, "person_crops": 1, "full_frames": 1,
        "labels_total": 2, "labels_dropped": 1, "full_frame_fallback": True,
    }))
    (root / crop_review.READY_FILENAME).write_text(json.dumps({
        "pipeline": "people_detect_first",
        "datasets": [{"role": "train", "name": "toy", "dir": str(dataset)}],
    }))
    return dataset


class _RunMixin:
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.experiment = Experiment.objects.create(
            name="pdf", pipeline=pipelines.PEOPLE_DETECT_FIRST)
        config = self.tmp / "run.yaml"
        config.write_text(yaml.safe_dump({"pipeline": {"name": "people_detect_first"}}))
        self.output_dir = self.tmp / "out"
        self.output_dir.mkdir()
        self.run = TrainingRun.objects.create(
            experiment=self.experiment, status=TrainingRun.QUEUED,
            config_yaml_path=str(config), output_dir=str(self.output_dir))


class PipelineBlockTests(TestCase):
    def test_fallback_emitted_only_when_ticked_for_people_detect_first(self):
        exp = Experiment(name="x", pipeline=pipelines.PEOPLE_DETECT_FIRST)
        self.assertNotIn("full_frame_fallback", config_gen.pipeline_block(exp))
        exp.full_frame_fallback = True
        self.assertTrue(config_gen.pipeline_block(exp)["full_frame_fallback"])

    def test_fallback_not_emitted_for_other_pipelines(self):
        exp = Experiment(name="x", pipeline=pipelines.BATCH_PEOPLE, full_frame_fallback=True)
        self.assertNotIn("full_frame_fallback", config_gen.pipeline_block(exp))


class RunTrainingDispatchTests(_RunMixin, TestCase):
    def test_unapproved_people_detect_first_run_only_crops_then_awaits_review(self):
        def finish_cropping(*_args, **_kwargs):
            _write_crop_cache(self.output_dir)
            return {"status": "running"}

        with mock.patch.object(jobs.runner, "launch", side_effect=finish_cropping) as launch, \
             mock.patch.object(jobs.runner, "fetch_status", return_value={"status": "ok"}), \
             mock.patch.object(jobs, "finalize_success") as fin:
            result = jobs.run_training(self.run.pk)

        launch.assert_called_once()
        self.assertTrue(launch.call_args.kwargs.get("crop_only"))
        fin.assert_not_called()
        self.assertEqual(result["status"], TrainingRun.AWAITING_REVIEW)
        self.run.refresh_from_db()
        self.assertEqual(self.run.status, TrainingRun.AWAITING_REVIEW)
        self.assertIsNone(self.run.finished_at)

    def test_resume_of_unapproved_run_still_goes_through_review(self):
        with mock.patch.object(jobs.runner, "launch") as launch, \
             mock.patch.object(jobs.runner, "fetch_status", return_value={"status": "error"}):
            jobs.run_training(self.run.pk, resume=True)
        self.assertTrue(launch.call_args.kwargs.get("crop_only"))

    def test_clean_exit_without_ready_marker_is_an_error(self):
        with mock.patch.object(jobs.runner, "launch"), \
             mock.patch.object(jobs.runner, "fetch_status", return_value={"status": "ok"}):
            jobs.run_training(self.run.pk)
        self.run.refresh_from_db()
        self.assertEqual(self.run.status, TrainingRun.ERROR)

    def test_approved_run_trains(self):
        self.run.crops_approved_at = "2026-01-01T00:00:00Z"
        self.run.save(update_fields=["crops_approved_at"])
        with mock.patch.object(jobs.runner, "launch") as launch, \
             mock.patch.object(jobs.runner, "fetch_status", return_value={"status": "ok"}), \
             mock.patch.object(jobs, "finalize_success", return_value={"status": "ok"}) as fin:
            jobs.run_training(self.run.pk)
        self.assertFalse(launch.call_args.kwargs.get("crop_only"))
        fin.assert_called_once()

    def test_other_pipelines_skip_review(self):
        Path(self.run.config_yaml_path).write_text(
            yaml.safe_dump({"pipeline": {"name": "batch_people"}}))
        with mock.patch.object(jobs.runner, "launch") as launch, \
             mock.patch.object(jobs.runner, "fetch_status", return_value={"status": "ok"}), \
             mock.patch.object(jobs, "finalize_success", return_value={"status": "ok"}):
            jobs.run_training(self.run.pk)
        self.assertFalse(launch.call_args.kwargs.get("crop_only"))


class ReconcileCropStageTests(_RunMixin, TestCase):
    def test_finished_crop_stage_moves_to_review_without_ingesting(self):
        self.run.status = TrainingRun.CROPPING
        self.run.save(update_fields=["status"])
        _write_crop_cache(self.output_dir)
        with mock.patch.object(reconcile.runner, "fetch_status", return_value={"status": "ok"}), \
             mock.patch.object(reconcile.jobs, "finalize_success") as fin:
            self.assertEqual(reconcile.reconcile_run(self.run), TrainingRun.AWAITING_REVIEW)
        fin.assert_not_called()
        self.run.refresh_from_db()
        self.assertEqual(self.run.status, TrainingRun.AWAITING_REVIEW)

    def test_queued_run_with_live_job_ignores_the_old_crop_job(self):
        with mock.patch.object(reconcile, "_has_live_job", return_value=True), \
             mock.patch.object(reconcile.runner, "fetch_status",
                               return_value={"status": "ok"}) as fetch, \
             mock.patch.object(reconcile.jobs, "finalize_success") as fin:
            self.assertEqual(reconcile.reconcile_run(self.run), "pending")
        fetch.assert_not_called()
        fin.assert_not_called()


class CropReviewAdminTests(_RunMixin, TestCase):
    def setUp(self):
        super().setUp()
        self.client.force_login(User.objects.create_superuser("admin", "a@example.com", "pw"))
        self.run.status = TrainingRun.AWAITING_REVIEW
        self.run.save(update_fields=["status"])
        _write_crop_cache(self.output_dir)
        self.url = reverse("admin:training_trainingrun_crop_review") + f"?run={self.run.pk}"

    def test_review_page_lists_crops_and_filters_whole_frames(self):
        resp = self.client.get(self.url)
        self.assertContains(resp, "a.jpg", status_code=200)
        self.assertContains(resp, "Approve")
        resp = self.client.get(self.url + "&dataset=train/toy&filter=full_frame")
        self.assertContains(resp, "whole frame")
        self.assertEqual(resp.context["matched"], 1)

    def test_approve_queues_training(self):
        from training.services import scheduler

        self.client.post(self.url, {"decision": "approve"})
        self.run.refresh_from_db()
        self.assertEqual(self.run.status, TrainingRun.QUEUED)
        self.assertIsNotNone(self.run.crops_approved_at)
        self.assertIsNotNone(scheduler.active_job(self.run))

    def test_reject_deletes_crops_and_errors_the_run(self):
        self.client.post(self.url, {"decision": "reject"})
        self.run.refresh_from_db()
        self.assertEqual(self.run.status, TrainingRun.ERROR)
        self.assertFalse(crop_review.crops_ready(self.run))

    def test_image_view_serves_crops_but_not_paths_outside_the_cache(self):
        image_url = reverse("admin:training_trainingrun_crop_review_image")
        ok = self.client.get(image_url, {"run": self.run.pk, "dataset": "train/toy",
                                         "path": "images/a__p0.jpg"})
        self.assertEqual(ok.status_code, 200)
        for dataset, path in [("train/toy", "../../../../run.yaml"), ("../..", "run.yaml")]:
            bad = self.client.get(image_url, {"run": self.run.pk, "dataset": dataset,
                                              "path": path})
            self.assertEqual(bad.status_code, 404)


class CacheDirNameTests(_RunMixin, TestCase):
    def test_dir_name_from_crops_ready_picks_the_directory(self):
        dataset = _write_crop_cache(self.output_dir)
        hashed = dataset.with_name("toy__0123abcd")
        dataset.rename(hashed)
        ready = Path(self.output_dir) / crop_review.CACHE_DIRNAME / crop_review.READY_FILENAME
        ready.write_text(json.dumps({"pipeline": "people_detect_first", "datasets": [
            {"role": "train", "name": "toy", "dir_name": "toy__0123abcd", "dir": str(hashed)}]}))
        [entry] = crop_review.datasets(self.run)
        self.assertEqual((entry["key"], entry["name"]), ("train/toy__0123abcd", "toy"))
        self.assertEqual(entry["dir"], hashed.resolve())
        self.assertEqual(entry["summary"]["frames"], 2)

    def test_older_caches_without_dir_name_still_resolve(self):
        _write_crop_cache(self.output_dir)
        [entry] = crop_review.datasets(self.run)
        self.assertEqual(entry["key"], "train/toy")
