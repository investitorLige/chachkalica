import json
from unittest import mock
import shutil
import tempfile
from pathlib import Path

from django.test import TestCase

from fleet.models import Annotator, Dataset, FleetSettings
from training.models import EvalRun, TrainedModel
from training.services import label_fingerprint


class LabelFingerprintTests(TestCase):
    """An eval goes stale exactly when the ground truth it scored against changes."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        fs = FleetSettings.load()
        fs.source_dir = str(self.tmp / "source")
        fs.target_dir = str(self.tmp / "target")
        fs.save()
        root = self.tmp / "source" / "ds"
        (root / "images").mkdir(parents=True)
        (root / "labels").mkdir()
        (root / "classes.txt").write_text("gun\n")
        (root / "images" / "a.jpg").write_bytes(b"jpeg")
        self.labels = root / "labels"
        (self.labels / "a.txt").write_text("0 0.5 0.5 0.1 0.1\n")
        self.sidecar = {"version": 1, "dataset": "ds", "annotator": None,
                        "generated_at": "2026-10-01T00:00:00+00:00", "tags": [],
                        "images": {"a.jpg": {"frame": {"Scena": "shop"}, "boxes": []}}}
        (self.labels / "annotation_tags.json").write_text(json.dumps(self.sidecar))
        self.root = root
        self.dataset = Dataset.objects.create(name="ds")
        model = TrainedModel.objects.create(name="m")
        self.eval = EvalRun.objects.create(trained_model=model, dataset=self.dataset,
                                           status=EvalRun.OK)
        label_fingerprint._memo.clear()
        label_fingerprint._recent.clear()
        label_fingerprint.record(self.eval)

    def stale(self):
        label_fingerprint._recent.clear()  # skip the TTL: each check looks at disk
        return label_fingerprint.is_stale(self.eval)

    def test_fresh_until_something_changes(self):
        self.assertTrue(self.eval.labels_fingerprint)
        self.assertFalse(self.stale())

    def test_a_label_edit_makes_it_stale(self):
        (self.labels / "a.txt").write_text("0 0.4 0.5 0.1 0.1\n")
        self.assertTrue(self.stale())

    def test_a_tag_answer_makes_it_stale(self):
        self.sidecar["images"]["a.jpg"]["frame"]["Scena"] = "street"
        (self.labels / "annotation_tags.json").write_text(json.dumps(self.sidecar))
        self.assertTrue(self.stale())

    def test_a_resync_with_the_same_answers_does_not(self):
        (self.labels / "a.txt").write_text("0 0.5 0.5 0.1 0.1\n")
        self.sidecar["generated_at"] = "2026-10-30T00:00:00+00:00"
        self.sidecar["annotator"] = "someone"
        (self.labels / "annotation_tags.json").write_text(json.dumps(self.sidecar))
        self.assertFalse(self.stale())

    def test_an_added_image_or_a_class_change_makes_it_stale(self):
        (self.root / "images" / "b.jpg").write_bytes(b"jpeg")
        self.assertTrue(self.stale())
        (self.root / "images" / "b.jpg").unlink()
        self.assertFalse(self.stale())
        (self.root / "classes.txt").write_text("gun\nknife\n")
        self.assertTrue(self.stale())

    def test_only_its_own_label_source_counts(self):
        annotator = Annotator.objects.create(username="rev", kind=Annotator.REVIEW)
        review = self.tmp / "target" / "ds" / "rev"
        review.mkdir(parents=True)
        (review / "a.txt").write_text("0 0.5 0.5 0.1 0.1\n")
        self.eval.label_source, self.eval.annotator = EvalRun.ANNOTATOR, annotator
        self.eval.save()
        label_fingerprint.record(self.eval)
        (self.labels / "a.txt").write_text("changed source\n")
        self.assertFalse(self.stale())
        (review / "a.txt").write_text("changed review\n")
        self.assertTrue(self.stale())

    def test_unknown_while_checks_are_off(self):
        # The console's default: no walk of the dataset unless the list asks.
        (self.labels / "a.txt").write_text("0 0.4 0.5 0.1 0.1\n")
        label_fingerprint._recent.clear()
        with mock.patch.object(label_fingerprint, "fingerprint") as walk, label_fingerprint.checking(False):
            self.assertIsNone(label_fingerprint.is_stale(self.eval))
        walk.assert_not_called()
        self.assertTrue(self.stale())

    def test_checks_can_cover_only_some_datasets(self):
        (self.labels / "a.txt").write_text("0 0.4 0.5 0.1 0.1\n")
        label_fingerprint._recent.clear()
        with label_fingerprint.checking(frozenset({"other"})):
            self.assertIsNone(label_fingerprint.is_stale(self.eval))
        with label_fingerprint.checking(frozenset({"ds"})):
            self.assertTrue(label_fingerprint.is_stale(self.eval))

    def test_unknown_without_a_fingerprint(self):
        self.eval.labels_fingerprint = ""
        self.assertIsNone(label_fingerprint.is_stale(self.eval))
