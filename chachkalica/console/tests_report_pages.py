"""The report pages' JSON shells (console/report_pages.py).

The lead wires ``console.report_pages.urlpatterns`` into ``/api/``; until then
these tests mount it themselves on top of the project's own URLs, so the
classic admin routes the shells reverse still resolve.
"""

from unittest import mock

from django.contrib.auth import get_user_model
from django.test import TestCase, override_settings
from django.urls import include, path

from fleetsite import urls as project_urls

urlpatterns = [
    path("api/", include("console.report_pages")),
    *project_urls.urlpatterns,
]

CELL = {
    "batch": 1, "concurrency": 1, "latency_ms": {"p50": 4.2, "p90": 5.0, "p99": 6.1},
    "fps": 210.0, "stages": [{"id": "pre", "label": "preprocess", "ms": 1.0, "pct": 20.0}],
}


@override_settings(ROOT_URLCONF="console.tests_report_pages")
class ReportPagesTests(TestCase):
    def setUp(self):
        self.user = get_user_model().objects.create_superuser("ops", "ops@example.com", "pw")
        self.client.force_login(self.user)

    def post(self, url, body):
        return self.client.post(url, data=body, content_type="application/json")

    # ── benchmarks ──────────────────────────────────────────────────────────

    def _benchmark(self, **kw):
        from benchmarks.models import BundleBenchmark  # noqa: PLC0415

        defaults = {"bundle_path": "ppe/v1", "bundle_name": "ppe v1", "fmt": "engine",
                    "status": "ok", "results": {"cells": [CELL], "warnings": ["contended"]}}
        defaults.update(kw)
        return BundleBenchmark.objects.create(**defaults)

    def test_requires_staff(self):
        self.client.logout()
        self.assertEqual(self.client.get("/api/benchmarks/1/report").status_code, 401)

    def test_benchmark_report_carries_the_stored_result(self):
        b = self._benchmark()
        r = self.client.get(f"/api/benchmarks/{b.pk}/report").json()
        self.assertEqual(r["pk"], b.pk)
        self.assertEqual(r["result"]["cells"][0]["fps"], 210.0)
        self.assertEqual(r["nsys_url"], "")  # no report on disk
        self.assertTrue(r["classic"].endswith(f"/benchmarks/bundlebenchmark/report/?run={b.pk}"))

    def test_benchmark_report_without_result(self):
        b = self._benchmark(results=None, status="error", last_error="trainer down")
        r = self.client.get(f"/api/benchmarks/{b.pk}/report").json()
        self.assertIsNone(r["result"])
        self.assertEqual(r["last_error"], "trainer down")

    def test_unknown_benchmark_is_404(self):
        self.assertEqual(self.client.get("/api/benchmarks/999/report").status_code, 404)

    def test_compare_orders_runs_as_asked(self):
        a, b = self._benchmark(), self._benchmark(bundle_name="ppe v2")
        r = self.client.get(f"/api/benchmarks/compare?runs={b.pk},{a.pk}").json()
        self.assertEqual([run["id"] for run in r["runs"]], [b.pk, a.pk])
        self.assertEqual(r["runs"][0]["result"]["cells"][0]["batch"], 1)
        self.assertIn(f"runs={b.pk}%2C{a.pk}", r["classic"])

    def test_compare_needs_two_finished_runs(self):
        a = self._benchmark()
        unfinished = self._benchmark(results=None)
        r = self.client.get(f"/api/benchmarks/compare?runs={a.pk},{unfinished.pk}")
        self.assertEqual(r.status_code, 400)
        self.assertIn("two finished", r.json()["error"])

    # ── VLM dataset run ─────────────────────────────────────────────────────

    def _vlm_run(self, **kw):
        from vlm.models import VlmDatasetResult, VlmDatasetRun  # noqa: PLC0415

        defaults = {"dataset_name_snapshot": "helmets", "model_label_snapshot": "qwen",
                    "prompt_snapshot": "What PPE?", "grade": True, "status": "running",
                    "classes_snapshot": ["helmet", "vest"], "alias_map": {"helmet": ["hard hat"]},
                    "images_total": 2, "images_processed": 2,
                    "metrics": {"graded_images": 2, "exact_matches": 1, "exact_match_accuracy": 0.5,
                                "per_class": [], "confusion": {
                                    "columns": ["helmet", "vest"], "total": 2,
                                    "rows": [{"actual": "helmet", "total": 2, "counts": [1, 1]}]}}}
        defaults.update(kw)
        run = VlmDatasetRun.objects.create(**defaults)
        VlmDatasetResult.objects.create(run=run, seq=1, image_filename="a.jpg", text="a helmet",
                                        has_label=True, gt_classes=["helmet"],
                                        predicted_classes=["helmet"], matched=True)
        VlmDatasetResult.objects.create(run=run, seq=2, image_filename="b.jpg", text="a vest",
                                        has_label=True, gt_classes=["helmet"],
                                        predicted_classes=["vest"], matched=False)
        return run

    def test_vlm_run_report(self):
        run = self._vlm_run()
        r = self.client.get(f"/api/vlm/runs/{run.pk}").json()
        self.assertEqual([row["seq"] for row in r["rows"]], [1, 2])
        self.assertEqual(r["last_seq"], 2)
        self.assertFalse(r["is_terminal"])
        self.assertEqual(r["confusion"]["rows"][0]["cells"][0]["intensity"], 0.5)
        self.assertTrue(r["confusion"]["rows"][0]["cells"][0]["is_diagonal"])
        self.assertEqual(r["alias_rows"][0], {"name": "helmet", "aliases": "hard hat"})
        self.assertTrue(r["urls"]["progress"].endswith(f"report-progress/?run={run.pk}"))

    def test_vlm_run_mismatches_only(self):
        run = self._vlm_run()
        r = self.client.get(f"/api/vlm/runs/{run.pk}?only=mismatches").json()
        self.assertEqual([row["seq"] for row in r["rows"]], [2])
        self.assertTrue(r["only_mismatches"])
        self.assertFalse(r["live_append"])

    def test_vlm_run_stop(self):
        run = self._vlm_run()
        r = self.post(f"/api/vlm/runs/{run.pk}", {"action": "cancel"}).json()
        run.refresh_from_db()
        self.assertEqual(run.status, "cancel_requested")
        self.assertEqual(r["status"], "cancel_requested")
        self.assertTrue(any("Stopping" in m["text"] for m in r["messages"]))

    def test_vlm_run_regrade_goes_through_the_classic_handler(self):
        run = self._vlm_run(status="ok")
        with mock.patch("vlm.admin.dataset_runner.regrade",
                        return_value={"graded_images": 2, "exact_match_accuracy": 1.0}) as regrade:
            r = self.post(f"/api/vlm/runs/{run.pk}", {
                "action": "regrade", "aliases": {"helmet": "hard hat, hardhat", "vest": ""},
                "negation_aware": False,
            }).json()
        kwargs = regrade.call_args.kwargs
        self.assertEqual(kwargs["alias_map"], {"helmet": ["hard hat", "hardhat"], "vest": []})
        self.assertFalse(kwargs["negation"])
        self.assertTrue(any("100.0%" in m["text"] for m in r["messages"]))

    def test_vlm_run_unknown_action(self):
        run = self._vlm_run()
        self.assertEqual(self.post(f"/api/vlm/runs/{run.pk}", {"action": "nope"}).status_code, 400)

    # ── VLM correction review ───────────────────────────────────────────────

    def test_vlm_review_shell_and_stop(self):
        from vlm.models import VlmCorrectionRun  # noqa: PLC0415

        run = VlmCorrectionRun.objects.create(
            dataset_name_snapshot="helmets", annotator_snapshot="ann1", model_label_snapshot="qwen",
            classes_snapshot=["helmet"], tag_specs_snapshot=[{"name": "occluded", "widget": "radio",
                                                              "choices": ["yes", "no"]}],
            status="running")
        r = self.client.get(f"/api/vlm/reviews/{run.pk}").json()
        self.assertEqual(r["classes"], ["helmet"])
        self.assertEqual(r["tag_specs"][0]["name"], "occluded")
        self.assertEqual(r["page_size"], 200)
        self.assertTrue(r["urls"]["save"].endswith("/vlm/vlmcorrectionrun/review-save/"))
        r = self.post(f"/api/vlm/reviews/{run.pk}", {"action": "cancel"}).json()
        run.refresh_from_db()
        self.assertEqual(run.status, "cancel_requested")
        self.assertTrue(r["messages"])

    # ── GenAug build ────────────────────────────────────────────────────────

    def test_genaug_build_report_and_stop(self):
        from fleet.models import Dataset  # noqa: PLC0415
        from genaug.models import AugBuild  # noqa: PLC0415

        source = Dataset.objects.create(name="helmets-src")
        build = AugBuild.objects.create(source_dataset=source, source_labels_dir="/nowhere",
                                        output_name="helmets-aug-test-none", status="running",
                                        prompts_snapshot=[{"name": "rain"}], variants_planned=10,
                                        variants_attempted=4, variants_accepted=3,
                                        variants_rejected=1)
        r = self.client.get(f"/api/genaug/builds/{build.pk}").json()
        self.assertEqual(r["counters"]["acceptance_rate"], 75.0)
        self.assertEqual(r["records"], [])
        self.assertIn("Acceptance rate", r["summary"])
        self.assertEqual(r["prompt_count"], 1)
        self.assertTrue(r["urls"]["image"].endswith(f"/genaug/augbuild/report/image/?build={build.pk}"))
        r = self.post(f"/api/genaug/builds/{build.pk}", {"action": "cancel"}).json()
        build.refresh_from_db()
        self.assertEqual(build.status, "cancel_requested")
        self.assertTrue(any("Stopping" in m["text"] for m in r["messages"]))

    def test_unknown_build_is_404(self):
        self.assertEqual(self.client.get("/api/genaug/builds/999").status_code, 404)


class VlmMatrixTests(TestCase):
    """Evals → VLM evals: the models × datasets matrix above the list."""

    def setUp(self):
        from django.contrib.auth import get_user_model  # noqa: PLC0415

        self.user = get_user_model().objects.create_superuser("m", "m@x.y", "pw")
        self.client.force_login(self.user)

    def test_latest_graded_run_per_model_mode_and_dataset(self):
        from vlm.models import VlmDatasetRun  # noqa: PLC0415

        common = {"dataset_name_snapshot": "WPN", "model_label_snapshot": "Gemma", "status": "ok", "grade": True}
        VlmDatasetRun.objects.create(**common, metrics={"micro": {"f1": 0.8}})
        VlmDatasetRun.objects.create(**common, scored=True, metrics={
            "micro": {"f1": 0.78},
            "confidence": {"map": 0.95, "alert": {"auc": 0.9, "best": {"f1": 0.88, "threshold": 4e-6}}},
        })
        VlmDatasetRun.objects.create(**{**common, "grade": False})

        view = self.client.get("/api/r/vlm/vlmdatasetrun/summary").json()["view"]
        self.assertEqual(view["type"], "vlm_matrix")
        cells = {c["model"]: c for c in view["cells"]}
        self.assertEqual(set(cells), {"Gemma · text", "Gemma · yes/no scored"})
        scored = cells["Gemma · yes/no scored"]
        self.assertEqual(scored["values"]["map"], 0.95)
        self.assertEqual(scored["values"]["best_conf"], 4e-6)
        self.assertEqual(scored["to"], f"/vlm/runs/{scored['pk']}")
        self.assertIsNone(cells["Gemma · text"]["values"]["map"])
        self.assertEqual(cells["Gemma · text"]["values"]["f1"], 0.8)
