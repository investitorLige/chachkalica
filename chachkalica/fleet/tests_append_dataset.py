"""``merge.append_to_dataset``: merge more datasets into one that already exists."""

import json
import tempfile
from pathlib import Path

from django.test import TestCase

from fleet.models import Dataset, FleetSettings, ImageSource
from fleet.reconcile import tag_values
from fleet.services import image_sources
from fleet.services import merge as merge_svc
from fleet.tests import _make_dataset


class AppendToDatasetTests(TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.src = Path(self.tmp.name)
        fs = FleetSettings.load()
        fs.source_dir = str(self.src)
        fs.save()
        a = _make_dataset(self.src, "alpha", "# tools: bbox\n", ["gun", "knife"],
                          ["a1.jpg", "a2.jpg"], {"a1.txt": "0 0.5 0.5 0.1 0.1\n"})
        b = _make_dataset(self.src, "beta", "# tools: bbox\n", ["gun", "knife"],
                          ["b1.jpg"], {"b1.txt": "1 0.5 0.5 0.1 0.1\n"})
        merge_svc.merge_datasets([a, b], "TEST", classes=["gun"])
        self.target = Dataset.objects.get(name="TEST")
        self.images = self.src / "TEST" / "images"
        self.labels = self.src / "TEST" / "labels"

    def tearDown(self):
        self.tmp.cleanup()

    def _names(self):
        return sorted(p.name for p in self.images.iterdir())

    def test_adds_images_and_remaps_labels_onto_target_classes(self):
        before = {p.name: p.stat().st_mtime_ns for p in self.images.iterdir()}
        # Source class order differs from the target's; "helmet" is not in it.
        c = _make_dataset(self.src, "gamma", "# tools: bbox\n", ["helmet", "gun"],
                          ["c1.jpg", "c2.jpg"],
                          {"c1.txt": "1 0.1 0.1 0.1 0.1\n0 0.2 0.2 0.1 0.1\n",
                           "c2.txt": "0 0.3 0.3 0.1 0.1\n"})

        result = merge_svc.append_to_dataset(self.target, [c])

        self.assertEqual(result["images"], 2)
        self.assertEqual(result["added"][0]["dropped_classes"], ["helmet"])
        self.assertEqual(self._names(), ["alpha__a1.jpg", "alpha__a2.jpg", "beta__b1.jpg",
                                         "gamma__c1.jpg", "gamma__c2.jpg"])
        # Existing images untouched, classes unchanged.
        for name, mtime in before.items():
            self.assertEqual((self.images / name).stat().st_mtime_ns, mtime)
        self.assertEqual((self.src / "TEST" / "classes.txt").read_text().split()[-1], "gun")
        # gun (source index 1) -> target index 0; the helmet box is dropped, and an
        # image left with no box gets no label file (a negative, as in a merge).
        self.assertEqual((self.labels / "gamma__c1.txt").read_text(), "0 0.1 0.1 0.1 0.1\n")
        self.assertFalse((self.labels / "gamma__c2.txt").exists())
        self.assertEqual(Dataset.objects.filter(name="TEST").count(), 1)

    def test_records_image_sources_for_new_images(self):
        c = _make_dataset(self.src, "gamma", "# tools: bbox\n", ["gun"], ["c1.jpg"],
                          {"c1.txt": "0 0.1 0.1 0.1 0.1\n"})
        merge_svc.append_to_dataset(self.target, [c])
        entries = image_sources.load("TEST")
        self.assertEqual(entries["gamma__c1.jpg"]["origin"], "gamma")
        self.assertEqual(entries["alpha__a1.jpg"]["origin"], "alpha")
        self.assertTrue(ImageSource.objects.filter(dataset_name="TEST", image="gamma__c1.jpg").exists())

    def test_refuses_a_source_already_appended(self):
        c = _make_dataset(self.src, "gamma", "# tools: bbox\n", ["gun"], ["c1.jpg"],
                          {"c1.txt": "0 0.1 0.1 0.1 0.1\n"})
        merge_svc.append_to_dataset(self.target, [c])
        with self.assertRaisesRegex(RuntimeError, "already in TEST"):
            merge_svc.append_to_dataset(self.target, [c])

    def test_refuses_unlabeled_source_into_labeled_target_without_writing(self):
        c = _make_dataset(self.src, "gamma", "# tools: bbox\n", ["gun"], ["c1.jpg"],
                          {"c1.txt": "0 0.1 0.1 0.1 0.1\n"})
        d = _make_dataset(self.src, "delta", "# tools: bbox\n", ["gun"], ["d1.jpg"])
        before = self._names()
        with self.assertRaisesRegex(RuntimeError, "no source labels"):
            merge_svc.append_to_dataset(self.target, [c, d])
        self.assertEqual(self._names(), before)

    def test_tag_answers_carry_into_target_sidecar(self):
        spec = {"name": "pose", "scope": "frame", "widget": "radio", "choices": ["a", "b"]}
        doc = tag_values.build_document(dataset="TEST", annotator=None, specs=[spec],
                                        images={"alpha__a1.jpg": {"frame": {"pose": ["a"]}}})
        tag_values.tags_path(self.labels).write_text(json.dumps(doc))
        c = _make_dataset(self.src, "gamma", "# tools: bbox\n", ["gun"], ["c1.jpg"],
                          {"c1.txt": "0 0.1 0.1 0.1 0.1\n"})
        cdoc = tag_values.build_document(dataset="gamma", annotator="annotator_a", specs=[spec],
                                         images={"c1.jpg": {"frame": {"pose": ["b"]}}})
        tag_values.tags_path(self.src / "gamma" / "labels").write_text(json.dumps(cdoc))

        merge_svc.append_to_dataset(self.target, [c])

        merged = json.loads(tag_values.tags_path(self.labels).read_text())
        self.assertEqual(merged["images"]["alpha__a1.jpg"]["frame"]["pose"], ["a"])
        self.assertEqual(merged["images"]["gamma__c1.jpg"]["frame"]["pose"], ["b"])
