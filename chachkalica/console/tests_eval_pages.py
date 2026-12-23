import json
from pathlib import Path

from django.contrib.auth import get_user_model
from django.test import override_settings
from django.urls import include, path

from eval_pipelines import tests as ept
from eval_pipelines.tests import _MATCH_TABLE, PipelineEvalSetup
from fleetsite.urls import urlpatterns as site_urls
from training.models import EvalRun

# Until the lead includes console.eval_pages in console.urls, mount it here.
urlpatterns = [path("api/", include("console.eval_pages")), *site_urls]

_HARD = {
    "metric": "difficulty", "metric_description": "1 - F1 + 0.25 x loc", "iou_threshold": 0.5,
    "score_threshold": 0.3, "operating_nms_threshold": None, "max_display_predictions": 20,
    "images": [
        {"image_name": "img1.jpg", "image_path": "/nowhere/img1.jpg", "difficulty": 0.9, "f1": 0.1,
         "missed": 2, "false_positives": 1, "wrong_class": 0, "localization_penalty": 0.0,
         "predictions": [{"cx": 0.5, "cy": 0.5, "w": 0.1, "h": 0.1, "confidence": 0.8, "class_name": "helmet"}],
         "ground_truth": [{"cx": 0.5, "cy": 0.5, "w": 0.1, "h": 0.1, "class_name": "helmet"}]},
        {"image_name": "img2.jpg", "image_path": "/nowhere/img2.jpg", "difficulty": 0.4, "f1": 0.6,
         "missed": 0, "false_positives": 1, "wrong_class": 0, "localization_penalty": 0.1,
         "predictions": [], "ground_truth": []},
    ],
}


@override_settings(ROOT_URLCONF="console.tests_eval_pages")
class EvalPagesTests(PipelineEvalSetup):
    def setUp(self):
        super().setUp()
        self.user = get_user_model().objects.create_superuser("ev", "ev@example.com", "pw")
        self.client.force_login(self.user)

    def _eval(self, name, table=None, dataset=None, metrics=None, **fields):
        output_dir = self.source.parent / name
        output_dir.mkdir(parents=True, exist_ok=True)
        if table is not None:
            (output_dir / "eval_matches.json").write_text(json.dumps(table), encoding="utf-8")
        return EvalRun.objects.create(
            trained_model=self.tm, dataset=dataset or self.ds1, label_source=EvalRun.SOURCE,
            output_dir=str(output_dir),
            metrics=metrics if metrics is not None else {
                "map50": 0.5, "precision": 1.0, "recall": 0.5, "f1": 0.667, "num_images": 2},
            **fields)

    # ── preview ──
    def test_preview_shell_lists_the_dataset_images(self):
        r = self.client.get(f"/api/models/preview?model={self.tm.pk}&dataset={self.ds1.pk}&score=0.2")
        self.assertEqual(r.status_code, 200)
        data = r.json()
        self.assertEqual(data["images"], ["img1.jpg"])
        self.assertEqual(data["pipeline"], "raw")
        self.assertFalse(data["has_labels"])
        self.assertIn("score=0.2", data["query"])
        self.assertTrue(data["urls"]["data"].endswith("/trainedmodel/preview/data/"))

    def test_preview_with_source_labels_has_ground_truth(self):
        data = self.client.get(
            f"/api/models/preview?model={self.tm.pk}&dataset={self.ds1.pk}&label_source=source").json()
        self.assertTrue(data["has_labels"])

    def test_preview_needs_model_and_dataset(self):
        self.assertEqual(self.client.get(f"/api/models/preview?model={self.tm.pk}").status_code, 404)
        self.assertEqual(self.client.get("/api/models/preview?model=x&dataset=y").status_code, 404)

    # ── hard images ──
    def test_hard_images_for_an_eval(self):
        ev = self._eval("hard-ev")
        (Path(ev.output_dir) / "eval_hard_images.json").write_text(json.dumps(_HARD))
        data = self.client.get(f"/api/hard-images?kind=base&eval={ev.pk}").json()
        self.assertEqual(data["source"], "eval")
        self.assertEqual([i["name"] for i in data["images"]], ["img1.jpg", "img2.jpg"])
        self.assertEqual(data["images"][0]["missed"], 2)
        self.assertEqual(data["images"][0]["num_ground_truth"], 1)
        self.assertEqual(data["score_threshold"], 0.3)
        self.assertIn("thumb", data["urls"])
        self.assertEqual(data["query"], f"kind=base&eval={ev.pk}")

    def test_hard_images_for_a_model(self):
        rr = self.tm.source_run_result
        run_dir = self.source.parent / "rundir"
        run_dir.mkdir()
        (run_dir / "val_hard_images.json").write_text(json.dumps(_HARD))
        rr.run_dir = str(run_dir)
        rr.save()
        data = self.client.get(f"/api/hard-images?model={self.tm.pk}").json()
        self.assertEqual(data["source"], "model")
        self.assertEqual(len(data["images"]), 2)
        self.assertNotIn("thumb", data["urls"])

    def test_hard_images_for_a_training_run_lists_its_internal_runs(self):
        run = self.tm.source_run_result.run
        for name in ("00-a", "01-b"):
            (Path(run.output_dir) / name).mkdir(parents=True)
            (Path(run.output_dir) / name / "val_hard_images.json").write_text(json.dumps(_HARD))
        data = self.client.get(f"/api/hard-images?run={run.pk}&run_name=01-b").json()
        self.assertEqual(data["run_name"], "01-b")
        self.assertEqual([c["run_name"] for c in data["run_choices"]], ["00-a", "01-b"])

    def test_hard_images_missing_artifact_is_404(self):
        ev = self._eval("hard-none")
        self.assertEqual(self.client.get(f"/api/hard-images?kind=base&eval={ev.pk}").status_code, 404)
        self.assertEqual(self.client.get("/api/hard-images?kind=base&eval=nope").status_code, 404)

    # ── compare ──
    def test_compare_by_tokens(self):
        a = self._eval("cmp-a", metrics={"map50": 0.4})
        b = self._eval("cmp-b", metrics={"map50": 0.6})
        data = self.client.get(f"/api/evals/compare?evals=base:{a.pk},base:{b.pk}").json()
        self.assertEqual([c["orig_id"] for c in data["columns"]], [b.pk, a.pk])
        self.assertEqual(data["overall_rows"][0]["label"], "mAP@50")
        self.assertNotIn("metrics", data["columns"][0])

    def test_compare_through_the_list_action_skips_unscored_evals(self):
        a = self._eval("cmp-c")
        bare = self._eval("cmp-d", metrics={})
        data = self.client.get(f"/api/evals/compare?resource=eval_pipelines.baseeval&ids={a.pk},{bare.pk}").json()
        self.assertEqual(len(data["columns"]), 1)
        self.assertTrue(any("Skipped" in m["text"] for m in data["messages"]))

    def test_compare_with_nothing_scored_is_an_error(self):
        bare = self._eval("cmp-e", metrics={})
        r = self.client.get(f"/api/evals/compare?evals=base:{bare.pk}")
        self.assertEqual(r.status_code, 400)
        self.assertIn("No evaluated metrics", r.json()["error"])

    # ── head to head ──
    def test_head_to_head_pairs_the_boxes(self):
        a = self._eval("h2h-a", _MATCH_TABLE)
        b = self._eval("h2h-b", ept.HeadToHeadTests._B_TABLE)
        data = self.client.get(f"/api/evals/head-to-head?a=base:{a.pk}&b=base:{b.pk}").json()
        self.assertFalse(data["refused"])
        self.assertEqual(data["h2h"]["paired"]["boxes"]["only_b"], 1)
        self.assertEqual([r["image"] for r in data["h2h"]["paired"]["b_better"]], ["img2.jpg"])
        self.assertEqual(data["columns"][0]["orig_id"], a.pk)
        self.assertIn("image_url_a", data["h2h"])
        self.assertEqual(data["eval_tokens"], f"base:{a.pk},base:{b.pk}")

    def test_head_to_head_refuses_changed_labels(self):
        a = self._eval("h2h-c", _MATCH_TABLE, labels_fingerprint="x" * 40)
        b = self._eval("h2h-d", ept.HeadToHeadTests._B_TABLE, labels_fingerprint="y" * 40)
        data = self.client.get(f"/api/evals/head-to-head?a=base:{a.pk}&b=base:{b.pk}").json()
        self.assertTrue(data["refused"])
        self.assertTrue(any("ground truth changed" in p for p in data["problems"]))

    def test_head_to_head_unknown_eval_is_404(self):
        self.assertEqual(self.client.get("/api/evals/head-to-head?a=base:999&b=base:998").status_code, 404)
