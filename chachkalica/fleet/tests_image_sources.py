"""Image-source references: recorded by merge, never overwritten, restorable."""

import tempfile
from pathlib import Path

from django.test import TestCase

from fleet.models import Dataset, FleetSettings, ImageSource
from fleet.services import image_sources
from fleet.services import merge as merge_svc
from fleet.services import split as split_svc
from fleet.tests import _make_dataset


class ImageSourceSetup(TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.src = Path(self.tmp.name)
        fs = FleetSettings.load()
        fs.source_dir = str(self.src)
        fs.save()

    def tearDown(self):
        self.tmp.cleanup()

    def _dataset(self, name, images):
        return _make_dataset(self.src, name, "# tools: bbox\n", ["person"], images)


class MergeReferenceTests(ImageSourceSetup):
    def test_a_merge_records_where_every_image_came_from(self):
        a = self._dataset("A", ["a1.jpg", "a2.jpg"])
        b = self._dataset("B", ["b1.jpg"])

        merge_svc.merge_datasets([a, b], "AB")

        entries = image_sources.load("AB")
        self.assertEqual(entries["A__a1.jpg"], {"origin": "A", "chain": ["A"], "manual": False})
        self.assertEqual(entries["B__b1.jpg"]["origin"], "B")
        # The rows mirror the file.
        self.assertEqual(ImageSource.objects.filter(dataset_name="AB").count(), 3)
        self.assertEqual(
            ImageSource.objects.get(dataset_name="AB", image="A__a2.jpg").origin, "A")

    def test_a_re_merge_keeps_the_original_origin_and_extends_the_chain(self):
        a = self._dataset("A", ["a1.jpg"])
        b = self._dataset("B", ["b1.jpg"])
        c = self._dataset("C", ["c1.jpg"])
        merge_svc.merge_datasets([a, b], "AB")
        ab = Dataset.objects.get(name="AB")

        merge_svc.merge_datasets([ab, c], "ABC")

        entries = image_sources.load("ABC")
        self.assertEqual(entries["AB__A__a1.jpg"],
                         {"origin": "A", "chain": ["A", "AB"], "manual": False})
        self.assertEqual(entries["C__c1.jpg"], {"origin": "C", "chain": ["C"], "manual": False})

    def test_a_manual_origin_survives_a_merge(self):
        a = self._dataset("A", ["a1.jpg"])
        b = self._dataset("B", ["b1.jpg"])
        c = self._dataset("C", ["c1.jpg"])
        merge_svc.merge_datasets([a, b], "AB")
        image_sources.set_origin("AB", ["A__a1.jpg"], "camera-7")
        ab = Dataset.objects.get(name="AB")

        merge_svc.merge_datasets([ab, c], "ABC")

        self.assertEqual(image_sources.load("ABC")["AB__A__a1.jpg"],
                         {"origin": "camera-7", "chain": ["camera-7", "AB"], "manual": True})

    def test_a_split_carries_references_to_both_sides(self):
        a = self._dataset("A", ["a1.jpg", "a2.jpg"])
        b = self._dataset("B", ["b1.jpg", "b2.jpg"])
        merge_svc.merge_datasets([a, b], "AB")
        ab = Dataset.objects.get(name="AB")

        split_svc.split_by_percentage(ab, "left", "right", 50)

        both = {**image_sources.load("left"), **image_sources.load("right")}
        self.assertEqual({name: entry["origin"] for name, entry in both.items()},
                         {"A__a1.jpg": "A", "A__a2.jpg": "A", "B__b1.jpg": "B", "B__b2.jpg": "B"})
        # The split deleted AB; its rows go with it.
        self.assertFalse(ImageSource.objects.filter(dataset_name="AB").exists())


class RestoreTests(ImageSourceSetup):
    def test_rows_are_restored_from_the_file(self):
        a = self._dataset("A", ["a1.jpg"])
        b = self._dataset("B", ["b1.jpg"])
        merge_svc.merge_datasets([a, b], "AB")
        ImageSource.objects.all().delete()

        restored = image_sources.rebuild_rows("AB")

        self.assertEqual(restored, 2)
        self.assertEqual(ImageSource.objects.get(image="B__b1.jpg").origin, "B")

    def test_a_deleted_origin_dataset_can_get_its_row_back(self):
        a = self._dataset("A", ["a1.jpg"])
        b = self._dataset("B", ["b1.jpg"])
        merge_svc.merge_datasets([a, b], "AB")
        a.delete()

        self.assertEqual(image_sources.missing_origins(), ["A"])
        self.assertEqual(image_sources.restore_datasets(["A", "B"]), ["A"])
        self.assertTrue(Dataset.objects.filter(name="A").exists())
        self.assertEqual(image_sources.missing_origins(), [])


class BackfillTests(ImageSourceSetup):
    def test_known_prefixes_are_read_back_including_a_nested_merge(self):
        self._dataset("A", [])
        self._dataset("AB", [])
        self._dataset("old", ["A__a1.jpg", "AB__A__a2.jpg", "plain.jpg"])

        result = image_sources.backfill_from_filenames("old")

        entries = image_sources.load("old")
        self.assertEqual(entries["A__a1.jpg"]["chain"], ["A"])
        self.assertEqual(entries["AB__A__a2.jpg"], {"origin": "A", "chain": ["A", "AB"],
                                                    "manual": False})
        self.assertNotIn("plain.jpg", entries)
        self.assertEqual((result["filled"], result["unresolved"]), (2, 1))

    def test_an_unknown_prefix_is_left_alone_unless_accepted(self):
        self._dataset("old", ["gone__a1.jpg"])

        self.assertEqual(image_sources.backfill_from_filenames("old")["filled"], 0)
        image_sources.backfill_from_filenames("old", accept_unknown=True)

        self.assertEqual(image_sources.load("old")["gone__a1.jpg"]["origin"], "gone")

    def test_a_set_reference_is_never_overwritten(self):
        self._dataset("A", [])
        self._dataset("old", ["A__a1.jpg"])
        image_sources.set_origin("old", ["A__a1.jpg"], "B")

        result = image_sources.backfill_from_filenames("old", accept_unknown=True)

        self.assertEqual(result["already_set"], 1)
        self.assertEqual(image_sources.load("old")["A__a1.jpg"]["origin"], "B")
