"""The DeepStream engine store: rows, files, reuse and the retention sweep."""

import json
import shutil
import tempfile
from datetime import timedelta
from pathlib import Path
from unittest import mock

from django.test import TestCase
from django.utils import timezone

from training.models import Engine, TrainingSettings
from training.services import engines


def _meta(name, **extra):
    return {"build_version": 1, "name": name, "arch": "rtdetr", "classes": {"0": "gun"},
            "input": {"size": 640}, "max_batch": 8, "precision": "fp16",
            "provenance": {"tensorrt_version": "10.16.0.72"}, "source": "/x/model.onnx",
            "built_s": 40.0, **extra}


class EngineStoreTests(TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        ts = TrainingSettings.load()
        ts.exports_root = str(self.tmp / "exports")
        ts.save()

    def _build(self, name, *, plan_bytes=1000):
        """What the ds-eval service leaves behind for one engine."""
        d = engines.repo_root() / name
        (d / "1").mkdir(parents=True)
        (d / "1" / "model.plan").write_bytes(b"x" * plan_bytes)
        (d / "ds_meta.json").write_text(json.dumps(_meta(name)))
        src = engines.sources_root() / name
        src.mkdir(parents=True)
        (src / "model.onnx").write_bytes(b"onnx")
        return d, src

    def _age(self, engine, days):
        Engine.objects.filter(pk=engine.pk).update(
            last_used_at=timezone.now() - timedelta(days=days))

    def test_the_store_lives_under_the_export_root(self):
        self.assertEqual(engines.repo_root(), self.tmp / "exports" / "triton" / "model_repository")
        self.assertEqual(engines.sources_root(), self.tmp / "exports" / "triton" / "sources")

    def test_record_creates_then_counts_uses(self):
        self._build("tm1_rtdetr_abc")
        engine = engines.record(_meta("tm1_rtdetr_abc"), used=True)
        self.assertEqual((engine.arch, engine.precision, engine.tensorrt_version),
                         ("rtdetr", "fp16", "10.16.0.72"))
        self.assertGreaterEqual(engine.size_bytes, 1000)
        self.assertEqual(engine.use_count, 1)
        self._age(engine, 10)
        engine = engines.record(_meta("tm1_rtdetr_abc"), used=True)
        self.assertEqual(engine.use_count, 2)
        self.assertLess(timezone.now() - engine.last_used_at, timedelta(minutes=1))
        self.assertEqual(Engine.objects.count(), 1)

    def test_sweep_deletes_only_engines_unused_for_the_retention_period(self):
        old_dir, old_src = self._build("tm1_rtdetr_old")
        new_dir, _ = self._build("tm1_rtdetr_new")
        old = engines.record(_meta("tm1_rtdetr_old"), used=True)
        engines.record(_meta("tm1_rtdetr_new"), used=True)
        self._age(old, engines.retention_days() + 1)
        result = engines.sweep()
        self.assertEqual(result["deleted"], ["tm1_rtdetr_old"])
        self.assertFalse(old_dir.exists())
        self.assertFalse(old_src.exists())
        self.assertTrue(new_dir.exists())
        self.assertEqual(list(Engine.objects.values_list("name", flat=True)), ["tm1_rtdetr_new"])

    def test_sweep_keeps_an_engine_an_active_eval_needs(self):
        d, _ = self._build("tm1_rtdetr_busy")
        engine = engines.record(_meta("tm1_rtdetr_busy"))
        self._age(engine, 30)
        with mock.patch.object(engines, "in_use", return_value={"tm1_rtdetr_busy"}):
            self.assertEqual(engines.sweep()["deleted"], [])
        self.assertTrue(d.exists())

    def test_discover_records_engines_on_disk_and_drops_rows_without_files(self):
        self._build("tm1_rtdetr_found")
        gone = Engine.objects.create(name="tm1_rtdetr_gone", path=str(self.tmp / "nowhere"),
                                     built_at=timezone.now(), last_used_at=timezone.now())
        (engines.repo_root() / ".building").mkdir()
        found = engines.discover()
        self.assertEqual(found, {"added": ["tm1_rtdetr_found"], "dropped": ["tm1_rtdetr_gone"]})
        self.assertFalse(Engine.objects.filter(pk=gone.pk).exists())

    def test_deleting_a_row_deletes_its_files_but_never_outside_the_store(self):
        d, src = self._build("tm1_rtdetr_x")
        engines.record(_meta("tm1_rtdetr_x")).delete()
        self.assertFalse(d.exists())
        self.assertFalse(src.exists())

        outside = self.tmp / "elsewhere"
        outside.mkdir()
        Engine.objects.create(name="tm1_rtdetr_y", path=str(outside),
                              built_at=timezone.now(), last_used_at=timezone.now()).delete()
        self.assertTrue(outside.exists())
