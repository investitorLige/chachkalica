"""Tests for chachak pipeline evals: request generation and metric ingest."""

import codecs
import json
import re
import tempfile
from pathlib import Path
from unittest import mock
from urllib.parse import parse_qsl, urlparse

import yaml
from django.contrib.admin.sites import AdminSite
from django.test import RequestFactory, TestCase

from fleet.models import Dataset, FleetSettings
from training.models import (
    EvalRun,
    Experiment,
    ExperimentDataset,
    RunResult,
    TrainedModel,
    TrainingRun,
    TrainingSettings,
)
from training.services import autoeval, config_gen, ingest, promote, runner

from eval_pipelines.admin import BaseEvalAdmin, CombinedEvalAdmin
from eval_pipelines.models import (
    BaseEval,
    BatchDetectEval,
    BatchPeopleEval,
    ChainEval,
    CombinedEval,
    PeopleDetectFirstEval,
    PipelineEvalRun,
)


#: A two-image match table for the tag-analytics page: img1 has a box the model
#: found, img2 has one it missed. Small on purpose — the scoring itself is
#: covered in ``training.tests_tag_analytics``; these tests are about the page.
_MATCH_TABLE = {
    "version": 1, "iou_thresholds": [0.5], "score_threshold": 0.25, "score_floor": 0.001,
    "operating_nms_threshold": None, "classes": {"0": "helmet"},
    "images": ["img1.jpg", "img2.jpg"],
    "gt": {"image": [0, 1], "class": [0, 0], "row": [0, 0]},
    "pred": {"image": [0], "class": [0], "score": [0.9], "iou": [0.9], "gt": [0]},
    "pred_operating": None,
}

_TAG_DOCUMENT = {
    "version": 1, "dataset": "ds1", "annotator": "ann1",
    "tags": [{"name": "weather", "scope": "frame", "widget": "radio",
              "choices": ["sun", "rain"], "max_rating": 5}],
    "images": {"img1.jpg": {"frame": {"weather": ["sun"]}},
               "img2.jpg": {"frame": {"weather": ["rain"]}}},
}


def _make_dataset_on_disk(source_root: Path, name: str, classes: list[str]) -> None:
    ds = source_root / name
    (ds / "images").mkdir(parents=True)
    (ds / "images" / "img1.jpg").write_bytes(b"")
    (ds / "labels").mkdir()
    (ds / "labels" / "img1.txt").write_text("0 0.5 0.5 0.1 0.1\n", encoding="utf-8")
    (ds / "classes.txt").write_text("\n".join(classes) + "\n", encoding="utf-8")


class PipelineEvalSetup(TestCase):
    """Shared fixture: an on-disk ``ds1`` dataset + a promoted model ``m1``."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        self.source = root / "source"
        self.source.mkdir()
        fs = FleetSettings.load()
        fs.source_dir = str(self.source)
        fs.target_dir = str(root / "target")
        fs.save()

        _make_dataset_on_disk(self.source, "ds1", ["helmet", "head", "vest"])
        self.ds1 = Dataset.objects.create(name="ds1")

        exp = Experiment.objects.create(name="exp1")
        run = TrainingRun.objects.create(experiment=exp, output_dir=str(root / "out"))
        rr = RunResult.objects.create(
            run=run, run_name="00-ds1-00-retinanet", model_arch="retinanet",
            train_dataset_name="ds1", best_epoch=5, best_loss=0.3,
            best_checkpoint=str(root / "out/run0/best.pt"),
            last_checkpoint=str(root / "out/run0/last.pt"),
            test_metrics={"map50": 0.8, "map50_95": 0.5},
        )
        self.tm = promote.promote_run_result(rr, name="m1")

    def tearDown(self):
        self._tmp.cleanup()

    def _make(self, **kwargs):
        return PipelineEvalRun.objects.create(
            trained_model=self.tm, dataset=self.ds1,
            label_source=PipelineEvalRun.SOURCE, **kwargs,
        )


class PipelineRequestTests(PipelineEvalSetup):
    def test_build_request_batch_detect(self):
        pe = self._make(pipeline=PipelineEvalRun.BATCH_DETECT)
        req = config_gen.build_pipeline_request(pe, "/out/pipeline-1")
        self.assertEqual(req["pipeline"], "batch_detect")
        self.assertEqual(req["model_checkpoint"], self.tm.checkpoint_path)
        self.assertTrue(req["images"].endswith("ds1/images"))
        self.assertTrue(req["labels"].endswith("ds1/labels"))
        self.assertEqual(req["classes"], ["helmet", "head", "vest"])
        self.assertEqual(req["output_dir"], "/out/pipeline-1")
        self.assertNotIn("detector", req)
        self.assertNotIn("tiling", req)

    def test_detector_pipeline_falls_back_to_default_checkpoint(self):
        pe = self._make(pipeline=PipelineEvalRun.PEOPLE_DETECT_FIRST)
        req = config_gen.build_pipeline_request(pe, "/out/pipeline-2")
        self.assertTrue(
            req["detector"]["checkpoint"].endswith("models/people/best_ckpt.engine")
        )

    def test_detector_and_tiling_emitted(self):
        pe = self._make(
            pipeline=PipelineEvalRun.BATCH_PEOPLE,
            detector_checkpoint="/models/person.pt",
            tile_width_pct=25, tile_height_pct=40, overlap=0.25,
        )
        req = config_gen.build_pipeline_request(pe, "/out/pipeline-3")
        # expand_ratio rides along with the detector block (default 0.10).
        self.assertEqual(
            req["detector"], {"checkpoint": "/models/person.pt", "expand_ratio": 0.10}
        )
        self.assertEqual(
            req["tiling"],
            {"tile_width_pct": 25, "tile_height_pct": 40, "overlap": 0.25},
        )

    def test_custom_expand_ratio_emitted(self):
        pe = self._make(
            pipeline=PipelineEvalRun.PEOPLE_DETECT_FIRST,
            detector_checkpoint="/models/person.pt",
            detector_expand_ratio=0.2,
        )
        req = config_gen.build_pipeline_request(pe, "/out/pipeline-5")
        self.assertEqual(req["detector"]["expand_ratio"], 0.2)

    def test_tile_size_px_overrides_the_percentages(self):
        pe = self._make(
            pipeline=PipelineEvalRun.BATCH_DETECT, tile_size_px=640, overlap=0.2)
        req = config_gen.build_pipeline_request(pe, "/out/pipeline-6")
        self.assertEqual(req["tiling"], {"tile_size_px": 640, "overlap": 0.2})

    def test_min_box_size_emitted_for_both_person_crop_pipelines(self):
        # Matches pipeline_block: batch_people crops the original frame (it only
        # *finds* people in tiles), so its crops are as small as
        # people_detect_first's and chachak applies the floor to both. An eval
        # that dropped it here measured different geometry than training used.
        for pipeline in (PipelineEvalRun.PEOPLE_DETECT_FIRST, PipelineEvalRun.BATCH_PEOPLE):
            with self.subTest(pipeline=pipeline):
                pe = self._make(
                    pipeline=pipeline,
                    detector_checkpoint="/models/person.pt", detector_min_box_size=96,
                )
                self.assertEqual(
                    config_gen.build_pipeline_request(pe, "/out/p")["detector"]["min_box_size"],
                    96,
                )

    def test_merge_nms_iou_emitted_only_when_set(self):
        # chachak parses it with an unconditional float(), so an explicit null
        # would crash rather than fall through to the default.
        blank = self._make(pipeline=PipelineEvalRun.BATCH_DETECT)
        self.assertNotIn(
            "merge_nms_iou", config_gen.build_pipeline_request(blank, "/out/p"))

        pe = self._make(pipeline=PipelineEvalRun.BATCH_DETECT, merge_nms_iou=0.55)
        self.assertEqual(
            config_gen.build_pipeline_request(pe, "/out/p")["merge_nms_iou"], 0.55)

    def test_chain_pipeline_carries_children(self):
        pe = self._make(
            pipeline=PipelineEvalRun.CHAIN,
            chain=[PipelineEvalRun.BATCH_DETECT],
        )
        req = config_gen.build_pipeline_request(pe, "/out/pipeline-4")
        self.assertEqual(req["chain"], ["batch_detect"])

    def test_write_request_persists_paths(self):
        pe = self._make(pipeline=PipelineEvalRun.BATCH_DETECT)
        request_path, text = config_gen.write_pipeline_request(pe)
        pe.refresh_from_db()
        self.assertEqual(pe.request_yaml_path, str(request_path))
        self.assertTrue(pe.output_dir)
        self.assertTrue(Path(request_path).exists())
        self.assertEqual(yaml.safe_load(text)["pipeline"], "batch_detect")

    def test_ingest_pipeline_eval(self):
        out = Path(self._tmp.name) / "pipeout"
        out.mkdir()
        pe = self._make(pipeline=PipelineEvalRun.BATCH_DETECT, output_dir=str(out))
        with open(out / "result.yaml", "w", encoding="utf-8") as fh:
            yaml.safe_dump({"metrics": {"map50": 0.66, "map50_95": 0.44}}, fh)

        self.assertTrue(ingest.pipeline_is_complete(out))
        ingest.ingest_pipeline_eval(pe)
        pe.refresh_from_db()
        self.assertEqual(pe.metric("map50_95"), 0.44)


class PromotePayloadTests(PipelineEvalSetup):
    """build_promote_payload picks the right predictions file + source paths."""

    def test_pipeline_payload(self):
        pe = self._make(pipeline=PipelineEvalRun.BATCH_DETECT, output_dir="/out/pipeline-9")
        payload = config_gen.build_promote_payload(pe, "pipeline", 0.3)
        self.assertTrue(payload["predictions_path"].endswith("pipeline-9/predictions.pt"))
        self.assertEqual(payload["checkpoint_path"], self.tm.checkpoint_path)
        self.assertTrue(payload["images_dir"].endswith("ds1/images"))
        self.assertTrue(payload["labels_dir"].endswith("ds1/labels"))
        self.assertTrue(payload["backup_dir"].endswith("ds1/backup_labels/pipeline-9"))
        self.assertEqual(payload["dataset_classes"], ["helmet", "head", "vest"])
        self.assertEqual(payload["score_threshold"], 0.3)

    def test_base_payload_uses_eval_predictions(self):
        er = EvalRun.objects.create(
            trained_model=self.tm, dataset=self.ds1,
            label_source=EvalRun.SOURCE, output_dir="/out/eval-3",
        )
        payload = config_gen.build_promote_payload(er, "base", 0.25)
        self.assertTrue(payload["predictions_path"].endswith("eval-3/eval_predictions.pt"))
        self.assertTrue(payload["backup_dir"].endswith("ds1/backup_labels/eval-3"))

    def test_requires_output_dir(self):
        pe = self._make(pipeline=PipelineEvalRun.BATCH_DETECT)  # no output_dir
        with self.assertRaises(ValueError):
            config_gen.build_promote_payload(pe, "pipeline", 0.25)


class CombinedEvalViewTests(PipelineEvalSetup):
    """The union view lists both base and pipeline evals in one changelist."""

    def test_view_unions_base_and_pipeline(self):
        pe = self._make(pipeline=PipelineEvalRun.BATCH_DETECT, status=PipelineEvalRun.OK,
                        metrics={"map50": 0.7})
        er = EvalRun.objects.create(
            trained_model=self.tm, dataset=self.ds1, status=EvalRun.OK,
            metrics={"map50": 0.5},
        )

        by_id = {row.id: row for row in CombinedEval.objects.all()}
        self.assertIn(f"pe-{pe.pk}", by_id)
        self.assertIn(f"be-{er.pk}", by_id)

        pipeline_row = by_id[f"pe-{pe.pk}"]
        self.assertEqual(pipeline_row.kind, CombinedEval.PIPELINE)
        self.assertEqual(pipeline_row.pipeline, "batch_detect")
        self.assertEqual(pipeline_row.orig_id, pe.pk)
        self.assertEqual(pipeline_row.metric("map50"), 0.7)
        self.assertEqual(pipeline_row.trained_model.name, "m1")

        base_row = by_id[f"be-{er.pk}"]
        self.assertEqual(base_row.kind, CombinedEval.BASE)
        self.assertEqual(base_row.pipeline, "base")
        self.assertEqual(base_row.metric("map50"), 0.5)

    def test_admin_promote_routes_to_real_pipeline_run(self):
        pe = self._make(pipeline=PipelineEvalRun.BATCH_DETECT, output_dir="/out/pipeline-7")
        admin = CombinedEvalAdmin(CombinedEval, AdminSite())
        qs = CombinedEval.objects.filter(id=f"pe-{pe.pk}")
        request = RequestFactory().post("/", {"apply": "1", "score_threshold": "0.4"})

        with mock.patch.object(runner, "promote_labels", return_value={
            "labels_written": 2, "boxes_written": 3, "backed_up": 0,
            "backup_dir": "", "dropped_unmapped": 0, "labels_dir": "/x/labels",
        }) as promote_call, mock.patch.object(admin, "message_user"):
            admin.promote_labels(request, qs)

        promote_call.assert_called_once()
        payload = promote_call.call_args.args[0]
        self.assertTrue(payload["predictions_path"].endswith("pipeline-7/predictions.pt"))
        self.assertEqual(payload["score_threshold"], 0.4)


class MatchTablePayloadTests(PipelineEvalSetup):
    """The backfill payload has to describe the evaluation that actually ran."""

    def _eval(self, **kwargs):
        return EvalRun.objects.create(
            trained_model=self.tm, dataset=self.ds1, label_source=EvalRun.SOURCE, **kwargs)

    def _with_predictions(self, eval_obj, filename="eval_predictions.pt"):
        directory = Path(eval_obj.output_dir)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / filename).write_bytes(b"")

    def test_thresholds_come_from_the_metrics_the_eval_recorded(self):
        er = self._eval(
            output_dir=str(self.source.parent / "eval-3"),
            score_threshold=0.4, map_score_threshold=0.002,
            metrics={"iou_thresholds": [0.5, 0.75], "operating_nms_threshold": 0.65},
        )
        self._with_predictions(er)

        payload = config_gen.build_match_table_payload(er, "base")

        # operating_nms_threshold is derived inside the trainer and never appears
        # on the eval request, so the metrics are the only record of it.
        self.assertEqual(payload["iou_thresholds"], [0.5, 0.75])
        self.assertEqual(payload["operating_nms_threshold"], 0.65)
        self.assertEqual(payload["score_threshold"], 0.4)
        self.assertEqual(payload["map_score_threshold"], 0.002)
        self.assertEqual(payload["classes"], ["helmet", "head", "vest"])
        self.assertEqual(payload["checkpoint_path"], self.tm.checkpoint_path)
        self.assertTrue(payload["predictions_path"].endswith("eval-3/eval_predictions.pt"))
        self.assertTrue(payload["labels_dir"].endswith("ds1/labels"))

    def test_a_pipeline_eval_points_at_its_own_predictions_file(self):
        pe = self._make(pipeline=PipelineEvalRun.BATCH_DETECT,
                        output_dir=str(self.source.parent / "pipeline-4"))
        self._with_predictions(pe, "predictions.pt")

        payload = config_gen.build_match_table_payload(pe, "pipeline")

        self.assertTrue(payload["predictions_path"].endswith("pipeline-4/predictions.pt"))

    def test_missing_predictions_says_so_instead_of_failing_in_the_trainer(self):
        er = self._eval(output_dir=str(self.source.parent / "eval-9"))

        with self.assertRaises(ValueError) as caught:
            config_gen.build_match_table_payload(er, "base")

        self.assertIn("eval_predictions.pt", str(caught.exception))

    def test_the_action_reports_what_the_trainer_built(self):
        er = self._eval(output_dir=str(self.source.parent / "eval-5"))
        self._with_predictions(er)
        admin = BaseEvalAdmin(BaseEval, AdminSite())
        queryset = BaseEval.objects.filter(pk=er.pk)
        request = RequestFactory().post("/")

        with mock.patch.object(runner, "build_match_table", return_value={
            "match_table_path": "/out/eval-5/eval_matches.json", "images": 4,
            "images_without_labels": 0, "ground_truth_boxes": 5, "predictions": 4,
        }) as call, mock.patch.object(admin, "message_user") as message:
            admin.build_tag_data(request, queryset)

        call.assert_called_once()
        self.assertIn("eval_matches.json", message.call_args.args[1])


class TagAnalyticsViewTests(PipelineEvalSetup):
    """The report page: what it says when the two artifacts are and aren't there."""

    def _eval_with_table(self, table=None, tags=None):
        output_dir = self.source.parent / "eval-7"
        output_dir.mkdir(parents=True, exist_ok=True)
        er = EvalRun.objects.create(
            trained_model=self.tm, dataset=self.ds1, label_source=EvalRun.SOURCE,
            output_dir=str(output_dir), metrics={"map50": 0.5},
        )
        if table is not None:
            (output_dir / "eval_matches.json").write_text(json.dumps(table), encoding="utf-8")
        if tags is not None:
            (self.source / "ds1" / "labels" / "annotation_tags.json").write_text(
                json.dumps(tags), encoding="utf-8")
        return er

    def _get(self, er, view="tag_analytics_view", **params):
        admin = CombinedEvalAdmin(CombinedEval, AdminSite())
        query = {"kind": CombinedEval.BASE, "eval": er.pk, **params}
        request = RequestFactory().get("/", query)
        request.user = mock.Mock(is_active=True, is_staff=True)
        return getattr(admin, view)(request)

    def test_an_eval_with_no_match_table_is_told_how_to_get_one(self):
        er = self._eval_with_table(tags={"version": 1, "tags": [], "images": {}})

        response = self._get(er)

        self.assertIn("Build tag analytics data", response.context_data["fatal"])

    def test_a_dataset_with_no_tag_answers_still_renders_what_it_can(self):
        # Missing annotator answers cost some tags, not the page: crowding comes
        # off the match table alone, so an untagged dataset is still sliceable.
        er = self._eval_with_table(table={
            **_MATCH_TABLE,
            "images": ["img1.jpg", "img2.jpg", "img3.jpg"],
            "gt": {"image": [0, 0, 1, 2], "class": [0, 0, 0, 0], "row": [0, 1, 0, 0]},
        })

        response = self._get(er)
        response.render()

        self.assertIsNone(response.context_data["fatal"])
        report = response.context_data["report"]
        self.assertIn("auto:crowding", [b["name"] for b in report["breakdowns"]])

    def test_a_measure_that_cannot_split_this_data_says_so_instead(self):
        # Every image in this fixture holds exactly one box, so crowding has a
        # single bucket -- which is not a slice, and is reported as such rather
        # than rendered as a full-width row that looks like a result.
        er = self._eval_with_table(table=_MATCH_TABLE)

        response = self._get(er)

        report = response.context_data["report"]
        entry = next(e for e in report["tags_without_data"]
                     if e["name"] == "auto:crowding")
        self.assertEqual(entry["status"], "collapsed")

    def test_a_missing_tag_sidecar_is_reported_as_a_source_not_a_dead_page(self):
        er = self._eval_with_table(table=_MATCH_TABLE)

        response = self._get(er)

        states = {s["key"]: s for s in response.context_data["sources"]}
        # A version 1 table reads fine but carries no box geometry, so it is a
        # partial source rather than a missing one.
        self.assertEqual(states["match_table"]["state"], "partial")
        self.assertEqual(states["annotator_tags"]["state"], "missing")
        self.assertIn("annotation_tags.json", states["annotator_tags"]["detail"])

    def test_both_artifacts_present_renders_the_report(self):
        er = self._eval_with_table(table=_MATCH_TABLE, tags=_TAG_DOCUMENT)

        response = self._get(er)
        response.render()

        self.assertIsNone(response.context_data["fatal"])
        report = response.context_data["report"]
        self.assertIn("weather", [b["name"] for b in report["breakdowns"]])
        self.assertContains(response, "Tag analytics")
        self.assertContains(response, "weather")

    def test_the_pages_data_url_is_usable_as_a_url(self):
        # The page hands its whole JS a single DATA_URL built from the same
        # ?kind=&eval= the view was addressed with. HTML-escaped, its "&" comes
        # out "&amp;", the eval parameter arrives named "amp;eval", the data
        # endpoint 404s, and every fetch on the page parses the 404 page as
        # JSON. Assert on the query the browser would actually send.
        er = self._eval_with_table(table=_MATCH_TABLE, tags=_TAG_DOCUMENT)

        response = self._get(er)
        response.render()

        rendered = response.content.decode()
        data_url = re.search(r'const DATA_URL = "(.*?)";', rendered).group(1)
        # The literal the browser evaluates, not the source of it: escapejs
        # writes "&" as the \u0026 escape, which is that same character.
        url = codecs.decode(data_url, "unicode_escape")
        self.assertEqual(
            dict(parse_qsl(urlparse(url).query)),
            {"kind": CombinedEval.BASE, "eval": str(er.pk)},
        )

    def test_the_data_endpoint_scores_an_arbitrary_intersection(self):
        er = self._eval_with_table(table=_MATCH_TABLE, tags=_TAG_DOCUMENT)

        response = self._get(er, view="tag_analytics_data", mode="slice",
                             clauses=json.dumps([["weather", "rain"]]))

        payload = json.loads(response.content)
        self.assertEqual(payload["kind"], "frame")
        self.assertEqual(payload["images"], 1)

    def test_a_filter_naming_something_that_does_not_exist_is_a_400(self):
        er = self._eval_with_table(table=_MATCH_TABLE, tags=_TAG_DOCUMENT)

        response = self._get(er, view="tag_analytics_data", mode="slice",
                             clauses=json.dumps([["weather", "hail"]]))

        self.assertEqual(response.status_code, 400)
        self.assertIn("hail", json.loads(response.content)["error"])

    def test_the_page_draws_measured_tags_as_curves_and_named_ones_as_bars(self):
        er = self._eval_with_table(table=TagCompareTests._VARIED, tags=_TAG_DOCUMENT)

        response = self._get(er)
        response.render()

        self.assertIn("auto:crowding", response.context_data["curve_names"])
        self.assertContains(response, 'data-curve="auto:crowding"')
        self.assertContains(response, 'data-bars="weather"')
        self.assertContains(response, "How tag analytics works")

    def test_an_unticked_tag_is_left_out_of_the_page_but_stays_in_the_catalogue(self):
        er = self._eval_with_table(table=TagCompareTests._VARIED, tags=_TAG_DOCUMENT)

        response = self._get(er, hide="auto:crowding")
        response.render()

        self.assertNotIn("auto:crowding", response.context_data["curve_names"])
        self.assertNotContains(response, 'data-curve="auto:crowding"')
        crowding = next(spec for spec in response.context_data["catalogue"]
                        if spec["name"] == "auto:crowding")
        self.assertFalse(crowding["shown"])
        self.assertContains(response, "Hidden tags")
        # Every fetch on the page carries the choice, so the sections agree.
        self.assertIn("hide=auto%3Acrowding", response.context_data["query"])

    def test_the_data_endpoint_will_not_score_a_hidden_tag(self):
        er = self._eval_with_table(table=TagCompareTests._VARIED, tags=_TAG_DOCUMENT)

        response = self._get(er, view="tag_analytics_data", mode="curve",
                             tag="auto:crowding", hide="auto:crowding")

        self.assertEqual(response.status_code, 400)

    def test_the_curve_endpoint_draws_a_measure_along_its_raw_value(self):
        er = self._eval_with_table(table=TagCompareTests._VARIED, tags=_TAG_DOCUMENT)

        response = self._get(er, view="tag_analytics_data", mode="curve", tag="auto:crowding")

        payload = json.loads(response.content)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(payload["mode"], "discrete")
        self.assertEqual([point["x"] for point in payload["points"]], [1.0, 2.0])

    def test_a_curve_of_a_tag_with_no_measure_is_a_400(self):
        er = self._eval_with_table(table=_MATCH_TABLE, tags=_TAG_DOCUMENT)

        response = self._get(er, view="tag_analytics_data", mode="curve", tag="weather")

        self.assertEqual(response.status_code, 400)

    def test_the_confidence_endpoint_sweeps_the_whole_eval(self):
        er = self._eval_with_table(table=_MATCH_TABLE, tags=_TAG_DOCUMENT)

        payload = json.loads(self._get(er, view="tag_analytics_data", mode="confidence").content)

        self.assertEqual(len(payload["thresholds"]), len(payload["overall"]["f1"]))
        self.assertEqual(payload["per_class"][0]["class_name"], "helmet")

    def test_the_value_curve_endpoint_sweeps_each_value(self):
        er = self._eval_with_table(table=_MATCH_TABLE, tags=_TAG_DOCUMENT)

        payload = json.loads(self._get(er, view="tag_analytics_data", mode="value_curves",
                                       tag="weather").content)

        self.assertEqual([series["value"] for series in payload["series"]], ["sun", "rain"])


class AutoEvalPipelineTests(TestCase):
    """When the experiment has a pipeline, the post-training test eval is a
    PipelineEvalRun (lands in the Eval Pipelines tab), not a plain EvalRun."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        (self.root / "source").mkdir()
        fs = FleetSettings.load()
        fs.source_dir = str(self.root / "source")
        fs.target_dir = str(self.root / "target")
        fs.save()

        self.ds = Dataset.objects.create(name="testds")
        self.exp = Experiment.objects.create(
            name="exp1", pipeline=PipelineEvalRun.BATCH_DETECT,
            tile_width_pct=50, overlap=0.2,
        )
        ExperimentDataset.objects.create(
            experiment=self.exp, dataset=self.ds, role=ExperimentDataset.TEST,
        )
        self.run = TrainingRun.objects.create(experiment=self.exp)
        RunResult.objects.create(
            run=self.run, run_name="00-x-00-retinanet", model_arch="retinanet",
            train_dataset_name="x",
            best_checkpoint=str(self.root / "best.pt"),
        )

    def tearDown(self):
        self._tmp.cleanup()

    def test_creates_pipeline_eval_run_with_copied_config(self):
        with mock.patch.object(autoeval, "_queue") as queue, \
                mock.patch.object(autoeval.config_gen, "write_pipeline_request"):
            queued = autoeval.schedule_test_evals(self.run)

        self.assertEqual(len(queued), 1)
        pe = PipelineEvalRun.objects.get(pk=queued[0])
        self.assertEqual(pe.pipeline, PipelineEvalRun.BATCH_DETECT)
        self.assertEqual(pe.tile_width_pct, 50)
        self.assertEqual(pe.overlap, 0.2)
        self.assertEqual(pe.dataset, self.ds)
        self.assertEqual(pe.status, PipelineEvalRun.QUEUED)
        from training.services import scheduler

        self.assertEqual(scheduler.active_job(pe).kind, "pipeline_eval")


class ProxyCleanupTests(TestCase):
    """Every list an operator actually deletes from is a *proxy* model — Base
    Eval proxies training.EvalRun, and each per-pipeline list (Batch detect,
    People detect first, Batch people, Chain) proxies PipelineEvalRun. Django's
    delete Collector groups instances by the exact class fetched, so a delete
    made through a proxy's own manager fires post_delete with that proxy as
    sender, never the concrete model underneath — a receiver registered only
    on the concrete model silently never cleans up. See eval_pipelines.signals.
    """

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.runs_root = self.root / "runs"
        self.runs_root.mkdir()
        ts = TrainingSettings.load()
        ts.runs_root = str(self.runs_root)
        ts.save()

        self.dataset = Dataset.objects.create(name="ds1")
        self.model = TrainedModel.objects.create(name="m1", arch="yolox", checkpoint_path="")

    def tearDown(self):
        self._tmp.cleanup()

    def _artifacts(self, name):
        out = self.runs_root / name
        out.mkdir()
        (out / "result.yaml").write_text("metrics: {}\n", encoding="utf-8")
        return out

    def test_deleting_via_base_eval_proxy_cleans_up(self):
        out = self._artifacts("base-eval-1")
        ev = BaseEval.objects.create(
            trained_model=self.model, dataset=self.dataset, output_dir=str(out),
        )
        BaseEval.objects.get(pk=ev.pk).delete()
        self.assertFalse(out.exists())

    def test_deleting_via_each_pipeline_proxy_cleans_up(self):
        proxies = [
            (BatchDetectEval, PipelineEvalRun.BATCH_DETECT),
            (PeopleDetectFirstEval, PipelineEvalRun.PEOPLE_DETECT_FIRST),
            (BatchPeopleEval, PipelineEvalRun.BATCH_PEOPLE),
            (ChainEval, PipelineEvalRun.CHAIN),
        ]
        for proxy_cls, pipeline in proxies:
            with self.subTest(proxy=proxy_cls.__name__):
                out = self._artifacts(f"pipeline-eval-{pipeline}")
                pe = PipelineEvalRun.objects.create(
                    trained_model=self.model, dataset=self.dataset, pipeline=pipeline,
                    output_dir=str(out),
                )
                proxy_cls.objects.get(pk=pe.pk).delete()
                self.assertFalse(out.exists())

    def test_bulk_delete_via_proxy_cleans_up(self):
        out = self._artifacts("pipeline-eval-bulk")
        PipelineEvalRun.objects.create(
            trained_model=self.model, dataset=self.dataset,
            pipeline=PipelineEvalRun.BATCH_DETECT, output_dir=str(out),
        )
        BatchDetectEval.objects.all().delete()
        self.assertFalse(out.exists())


class TagCompareTests(PipelineEvalSetup):
    """One tag's slices, side by side across several evals."""

    _VARIED = {
        **_MATCH_TABLE,
        "images": ["img1.jpg", "img2.jpg", "img3.jpg"],
        "gt": {"image": [0, 0, 1, 2], "class": [0, 0, 0, 0], "row": [0, 1, 0, 0]},
    }

    def _eval(self, name, table, score_threshold=0.25):
        output_dir = self.source.parent / name
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "eval_matches.json").write_text(
            json.dumps({**table, "score_threshold": score_threshold}), encoding="utf-8")
        return EvalRun.objects.create(
            trained_model=self.tm, dataset=self.ds1, label_source=EvalRun.SOURCE,
            output_dir=str(output_dir), metrics={"map50": 0.5},
        )

    def _get(self, evals, **params):
        admin = CombinedEvalAdmin(CombinedEval, AdminSite())
        tokens = ",".join(f"{CombinedEval.BASE}:{e.pk}" for e in evals)
        request = RequestFactory().get("/", {"evals": tokens, **params})
        request.user = mock.Mock(is_active=True, is_staff=True)
        return json.loads(admin.tag_compare_data(request).content)

    def test_it_lists_what_these_evals_can_be_compared_by(self):
        payload = self._get([self._eval("cmp-1", self._VARIED),
                             self._eval("cmp-2", self._VARIED)], mode="tags")

        self.assertIn("auto:crowding", [t["name"] for t in payload["tags"]])
        self.assertEqual(len(payload["columns"]), 2)

    def test_it_lists_the_measured_tags_it_can_draw_as_curves(self):
        payload = self._get([self._eval("cmp-c1", self._VARIED)], mode="tags")

        self.assertIn("auto:crowding", [t["name"] for t in payload["curve_tags"]])

    def test_it_sweeps_every_column_over_confidence(self):
        payload = self._get([self._eval("cmp-c2", self._VARIED),
                             self._eval("cmp-c3", self._VARIED, score_threshold=0.5)],
                            mode="confidence")

        self.assertEqual([s["score_threshold"] for s in payload["series"]], [0.25, 0.5])

    def test_it_draws_one_measure_per_column(self):
        payload = self._get([self._eval("cmp-c4", self._VARIED),
                             self._eval("cmp-c5", self._VARIED)],
                            mode="measure_curve", tag="auto:crowding", metric="recall")

        self.assertEqual(len(payload["series"]), 2)
        self.assertTrue(all(series["points"] for series in payload["series"]))

    def test_it_scores_one_tag_across_every_column(self):
        payload = self._get([self._eval("cmp-3", self._VARIED),
                             self._eval("cmp-4", self._VARIED)],
                            tag="auto:crowding", metric="map50")

        self.assertEqual(payload["tag"], "auto:crowding")
        self.assertTrue(payload["rows"])
        for row in payload["rows"]:
            self.assertEqual(len(row["cells"]), 2)

    def test_a_column_without_the_tag_is_marked_not_dropped(self):
        # The second eval's every image holds one box, so crowding collapses
        # there and cannot slice -- but the column must still be shown.
        payload = self._get([self._eval("cmp-5", self._VARIED),
                             self._eval("cmp-6", _MATCH_TABLE)],
                            tag="auto:crowding", metric="map50")

        self.assertEqual(len(payload["columns"]), 2)
        self.assertTrue(payload["columns"][1]["absent"])
        self.assertTrue(all(row["cells"][1]["absent"] for row in payload["rows"]))

    def test_columns_scored_at_different_confidences_are_flagged(self):
        payload = self._get([self._eval("cmp-7", self._VARIED, score_threshold=0.25),
                             self._eval("cmp-8", self._VARIED, score_threshold=0.5)],
                            tag="auto:crowding", metric="map50")

        self.assertTrue(any("operating confidence" in w for w in payload["warnings"]))

    def test_an_eval_with_no_match_table_is_noted_rather_than_fatal(self):
        good = self._eval("cmp-9", self._VARIED)
        bare = EvalRun.objects.create(
            trained_model=self.tm, dataset=self.ds1, label_source=EvalRun.SOURCE,
            output_dir=str(self.source.parent / "cmp-none"), metrics={"map50": 0.1})

        payload = self._get([good, bare], tag="auto:crowding", metric="map50")

        self.assertEqual(len(payload["columns"]), 1)
        self.assertTrue(any("Build tag analytics data" in note for note in payload["notes"]))

    def test_naming_no_usable_eval_is_an_error_not_an_empty_grid(self):
        bare = EvalRun.objects.create(
            trained_model=self.tm, dataset=self.ds1, label_source=EvalRun.SOURCE,
            output_dir=str(self.source.parent / "cmp-empty"), metrics={})

        payload = self._get([bare], tag="auto:crowding")

        self.assertIn("error", payload)


class TestSetsTests(PipelineEvalSetup):
    """Several test datasets in one request: grouped evals, compared on the page."""

    def setUp(self):
        super().setUp()
        _make_dataset_on_disk(self.source, "ds2", ["helmet", "head", "vest"])
        self.ds2 = Dataset.objects.create(name="ds2")

    def _eval(self, dataset, group, table=None, status=EvalRun.OK):
        output_dir = self.source.parent / f"eval-{dataset.name}"
        output_dir.mkdir(parents=True, exist_ok=True)
        if table is not None:
            (output_dir / "eval_matches.json").write_text(json.dumps(table), encoding="utf-8")
        return EvalRun.objects.create(
            trained_model=self.tm, dataset=dataset, label_source=EvalRun.SOURCE,
            output_dir=str(output_dir), status=status, test_group=group,
        )

    def _page(self, er):
        admin = CombinedEvalAdmin(CombinedEval, AdminSite())
        request = RequestFactory().get("/", {"kind": CombinedEval.BASE, "eval": er.pk})
        request.user = mock.Mock(is_active=True, is_staff=True)
        response = admin.tag_analytics_view(request)
        response.render()
        return response

    def test_a_grouped_eval_page_compares_every_set_and_pools_them(self):
        import uuid
        group = uuid.uuid4()
        first = self._eval(self.ds1, group, _MATCH_TABLE)
        self._eval(self.ds2, group, {**_MATCH_TABLE, "pred": {
            "image": [0, 1], "class": [0, 0], "score": [0.9, 0.8],
            "iou": [0.9, 0.9], "gt": [0, 1]}})

        response = self._page(first)

        sets = response.context_data["test_sets"]
        self.assertEqual([row["label"] for row in sets["rows"]], ["ds1", "ds2"])
        self.assertTrue(sets["rows"][0]["current"])
        self.assertAlmostEqual(sets["rows"][0]["metrics"]["recall"], 0.5)
        self.assertAlmostEqual(sets["rows"][1]["metrics"]["recall"], 1.0)
        self.assertAlmostEqual(sets["pooled"]["recall"], 0.75)
        self.assertIn(b"All sets pooled", response.content)

    def test_a_set_still_running_is_a_row_saying_so_not_a_missing_one(self):
        import uuid
        group = uuid.uuid4()
        first = self._eval(self.ds1, group, _MATCH_TABLE)
        self._eval(self.ds2, group, status=EvalRun.RUNNING)

        sets = self._page(first).context_data["test_sets"]

        self.assertEqual(sets["rows"][1]["problem"], "eval is running")
        self.assertIsNone(sets["pooled"])

    def test_a_lone_eval_has_no_test_sets_section(self):
        er = self._eval(self.ds1, None, _MATCH_TABLE)

        response = self._page(er)

        self.assertIsNone(response.context_data["test_sets"])
        self.assertNotIn(b"<h2>Test sets</h2>", response.content)

    def test_the_model_side_form_queues_one_grouped_eval_per_dataset(self):
        from training.admin import TrainedModelAdmin

        admin = TrainedModelAdmin(TrainedModel, AdminSite())
        request = RequestFactory().post("/", {
            "apply": "1", "dataset": [str(self.ds2.pk), str(self.ds1.pk)],
            "label_source": EvalRun.SOURCE,
        })
        with mock.patch("training.admin._queue") as queue, \
                mock.patch.object(config_gen, "write_eval_request"), \
                mock.patch.object(admin, "message_user") as message:
            admin.evaluate(request, TrainedModel.objects.filter(pk=self.tm.pk))

        rows = list(EvalRun.objects.order_by("dataset__name"))
        self.assertEqual([r.dataset.name for r in rows], ["ds1", "ds2"])
        self.assertIsNotNone(rows[0].test_group)
        self.assertEqual(rows[0].test_group, rows[1].test_group)
        from training.services import scheduler

        self.assertTrue(all(scheduler.active_job(r) for r in rows))  # one pool job each
        self.assertIn("compares the test sets", message.call_args.args[1])

    def test_one_dataset_that_cannot_be_evaluated_refuses_the_whole_request(self):
        from training.admin import TrainedModelAdmin

        admin = TrainedModelAdmin(TrainedModel, AdminSite())
        request = RequestFactory().post("/", {
            "apply": "1", "dataset": [str(self.ds1.pk), str(self.ds2.pk)],
            "label_source": EvalRun.SOURCE,
        })

        def _write(row):
            if row.dataset == self.ds2:
                raise ValueError("no labels")

        with mock.patch("training.admin._queue") as queue, \
                mock.patch.object(config_gen, "write_eval_request", side_effect=_write), \
                mock.patch.object(admin, "message_user"):
            admin.evaluate(request, TrainedModel.objects.filter(pk=self.tm.pk))

        self.assertFalse(EvalRun.objects.exists())
        queue.return_value.enqueue.assert_not_called()

    def test_a_single_dataset_eval_stays_ungrouped(self):
        from training.admin import TrainedModelAdmin

        admin = TrainedModelAdmin(TrainedModel, AdminSite())
        request = RequestFactory().post("/", {
            "apply": "1", "dataset": str(self.ds1.pk), "label_source": EvalRun.SOURCE})
        with mock.patch("training.admin._queue"), \
                mock.patch.object(config_gen, "write_eval_request"), \
                mock.patch.object(admin, "message_user"):
            admin.evaluate(request, TrainedModel.objects.filter(pk=self.tm.pk))

        self.assertIsNone(EvalRun.objects.get().test_group)

    def test_an_experiment_with_two_test_sets_evaluates_each_model_on_both(self):
        exp = Experiment.objects.create(name="exp2")
        for dataset in (self.ds1, self.ds2):
            ExperimentDataset.objects.create(
                experiment=exp, dataset=dataset, role=ExperimentDataset.TEST)
        run = TrainingRun.objects.create(experiment=exp)
        for index in range(2):
            RunResult.objects.create(
                run=run, run_name=f"0{index}-x-retinanet", model_arch="retinanet",
                train_dataset_name="x", best_checkpoint=f"/tmp/best{index}.pt")

        with mock.patch.object(autoeval, "_queue") as queue, \
                mock.patch.object(autoeval.config_gen, "write_eval_request"):
            queued = autoeval.schedule_test_evals(run)

        self.assertEqual(len(queued), 4)
        rows = EvalRun.objects.filter(pk__in=queued)
        # One group per model, each holding both sets.
        groups = {}
        for row in rows:
            groups.setdefault(row.test_group, set()).add(row.dataset.name)
        self.assertEqual(list(groups.values()), [{"ds1", "ds2"}, {"ds1", "ds2"}])
        from training.services import scheduler

        self.assertTrue(all(scheduler.active_job(r) for r in rows))

    def test_an_experiment_may_carry_several_test_sets(self):
        exp = Experiment.objects.create(name="exp3")
        ExperimentDataset.objects.create(experiment=exp, dataset=self.ds1,
                                         role=ExperimentDataset.TRAIN)
        for dataset in (self.ds1, self.ds2):
            ExperimentDataset.objects.create(
                experiment=exp, dataset=dataset, role=ExperimentDataset.TEST)
        exp.models.create(arch="retinanet")

        data = config_gen.build_experiment_dict(exp, "/tmp/out")

        # The trainer's in-run test pass takes one; the post-training evals take all.
        self.assertIn("ds1", json.dumps(data["datasets"]["test"]))


class HeadToHeadTests(PipelineEvalSetup):
    """"Compare two evals head to head": the action and the page it leads to."""

    _B_TABLE = {
        **_MATCH_TABLE,
        # B finds both boxes; A (``_MATCH_TABLE``) misses img2's.
        "pred": {"image": [0, 1], "class": [0, 0], "score": [0.9, 0.8], "iou": [0.9, 0.7],
                 "gt": [0, 1]},
    }

    def setUp(self):
        super().setUp()
        from django.contrib.auth import get_user_model
        self.user = get_user_model().objects.create_superuser("h2h", "h2h@example.com", "pw")
        self.client.force_login(self.user)

    def _eval(self, name, table, dataset=None, **fields):
        output_dir = self.source.parent / name
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "eval_matches.json").write_text(json.dumps(table), encoding="utf-8")
        return EvalRun.objects.create(
            trained_model=self.tm, dataset=dataset or self.ds1, label_source=EvalRun.SOURCE,
            output_dir=str(output_dir),
            metrics={"map50": 0.5, "precision": 1.0, "recall": 0.5, "f1": 0.667,
                     "num_images": 2},
            **fields)

    def _action(self, evals):
        from django.contrib.admin.helpers import ACTION_CHECKBOX_NAME
        from django.urls import reverse
        return self.client.post(reverse("admin:eval_pipelines_baseeval_changelist"), {
            "action": "compare_two_evals", ACTION_CHECKBOX_NAME: [e.pk for e in evals]})

    def test_the_action_sends_the_pair_to_the_page_older_first(self):
        a = self._eval("h2h-a", _MATCH_TABLE)
        b = self._eval("h2h-b", self._B_TABLE)
        response = self._action([b, a])
        self.assertEqual(response.status_code, 302)
        query = dict(parse_qsl(urlparse(response["Location"]).query))
        self.assertEqual(query, {"a": f"base:{a.pk}", "b": f"base:{b.pk}"})

    def test_the_action_refuses_evals_of_different_datasets(self):
        other = Dataset.objects.create(name="ds2")
        a = self._eval("h2h-c", _MATCH_TABLE)
        b = self._eval("h2h-d", self._B_TABLE, dataset=other)
        response = self._action([a, b])
        self.assertEqual(response.status_code, 302)
        self.assertNotIn("compare-two", response["Location"])

    def test_the_action_needs_exactly_two(self):
        a = self._eval("h2h-e", _MATCH_TABLE)
        response = self._action([a])
        self.assertNotIn("compare-two", response.get("Location", ""))

    def test_changed_labels_refuse_the_comparison(self):
        a = self._eval("h2h-f", _MATCH_TABLE, labels_fingerprint="x" * 40)
        b = self._eval("h2h-g", self._B_TABLE, labels_fingerprint="y" * 40)
        from django.urls import reverse
        response = self.client.get(
            reverse("admin:eval_pipelines_combinedeval_compare_two"),
            {"a": f"base:{a.pk}", "b": f"base:{b.pk}"})
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "ground truth changed")
        self.assertNotIn("h2h", response.context)

    def test_the_page_pairs_the_boxes(self):
        a = self._eval("h2h-h", _MATCH_TABLE)
        b = self._eval("h2h-i", self._B_TABLE)
        from django.urls import reverse
        response = self.client.get(reverse("admin:eval_pipelines_combinedeval_compare_two"),
                                   {"a": f"base:{a.pk}", "b": f"base:{b.pk}"})
        self.assertEqual(response.status_code, 200)
        paired = response.context["h2h"]["paired"]
        self.assertEqual(paired["boxes"]["only_b"], 1)
        self.assertEqual(paired["boxes"]["both"], 1)
        self.assertEqual([r["image"] for r in paired["b_better"]], ["img2.jpg"])
        self.assertContains(response, "What changed hands")
        self.assertContains(response, "Where B did better")
        # A stays on the left even though nothing ranks it first.
        self.assertEqual(response.context["columns"][0]["orig_id"], a.pk)

    def test_an_eval_without_a_match_table_keeps_the_overview(self):
        a = self._eval("h2h-j", _MATCH_TABLE)
        b = self._eval("h2h-k", self._B_TABLE)
        (Path(b.output_dir) / "eval_matches.json").unlink()
        from django.urls import reverse
        response = self.client.get(reverse("admin:eval_pipelines_combinedeval_compare_two"),
                                   {"a": f"base:{a.pk}", "b": f"base:{b.pk}"})
        self.assertEqual(response.status_code, 200)
        self.assertIsNone(response.context["h2h"]["paired"])
        self.assertContains(response, "Build tag analytics data")
        self.assertContains(response, "Overview")
