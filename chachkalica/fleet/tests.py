import json
import tempfile
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import requests

from django.contrib.auth import get_user_model
from django.core.exceptions import ValidationError as DjangoValidationError
from django.test import TestCase
from django.urls import reverse

from fleet import jobs
from fleet.models import (
    AnnotationTag, Annotator, Dataset, FleetSettings, ImageFingerprint, Project, TagSet, project_title,
)
from fleet.reconcile import txt_format
from fleet.services import analytics as analytics_svc
from fleet.services import annotation_tags as annotation_tags_svc
from fleet.services import data_quality_solve
from fleet.services import datasets as datasets_svc
from fleet.services import lsapi
from fleet.services import merge as merge_svc
from fleet.services import overlap as overlap_svc
from fleet.services import shape_split
from fleet.services import split as split_svc

_PPE_NAMES = [
    "gloves", "goggles", "helmet", "no_gloves",
    "no_goggles", "no_helmet", "no_vest", "vest",
]


def _make_dataset(
    src: Path,
    name: str,
    classes_header: str,
    classes: list[str],
    images: list[str],
    labels: dict[str, str] | None = None,
) -> Dataset:
    ds_dir = src / name
    ds_dir.mkdir(parents=True)
    (ds_dir / "classes.txt").write_text(classes_header + "\n".join(classes) + "\n", encoding="utf-8")
    for img in images:
        (ds_dir / img).write_bytes(b"fake-jpeg")
    if labels:
        labels_dir = ds_dir / "labels"
        labels_dir.mkdir()
        for label_name, content in labels.items():
            (labels_dir / label_name).write_text(content, encoding="utf-8")
    return Dataset.objects.create(name=name, storage_type=Dataset.LOCAL)


class MergeDatasetsTests(TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.src = Path(self.tmp.name)
        fs = FleetSettings.load()
        fs.source_dir = str(self.src)  # absolute -> used verbatim by source_root()
        fs.save()

    def tearDown(self):
        self.tmp.cleanup()

    def test_merge_keeps_intersection_and_copies_prefixed_images(self):
        a = _make_dataset(
            self.src, "alpha", "# tools: bbox\n",
            ["person", "helmet", "vest"], ["a1.jpg", "a2.png"],
        )
        b = _make_dataset(
            self.src, "beta", "# tools: bbox, polygon\n",
            ["vest", "person", "dog"], ["b1.jpg"],
        )

        result = merge_svc.merge_datasets([a, b], "merged")

        # Intersection by name, ordered by the first dataset's order.
        self.assertEqual(result["kept"], ["person", "vest"])
        self.assertCountEqual(result["dropped"], ["helmet", "dog"])
        self.assertEqual(result["images"], 3)

        merged_dir = self.src / "merged"
        classes = (merged_dir / "classes.txt").read_text(encoding="utf-8")
        self.assertEqual(classes, "# tools: bbox\nperson\nvest\n")

        copied = sorted(p.name for p in (merged_dir / "images").iterdir() if p.suffix in {".jpg", ".png"})
        self.assertEqual(copied, ["alpha__a1.jpg", "alpha__a2.png", "beta__b1.jpg"])

        self.assertTrue(Dataset.objects.filter(name="merged").exists())
        # A merge copies its sources on purpose: it starts "kept as is".
        self.assertTrue(Dataset.objects.get(name="merged").dup_keep)

    def test_empty_intersection_raises_and_leaves_no_dir(self):
        a = _make_dataset(self.src, "alpha", "", ["cat"], ["a1.jpg"])
        b = _make_dataset(self.src, "beta", "", ["dog"], ["b1.jpg"])
        with self.assertRaises(RuntimeError):
            merge_svc.merge_datasets([a, b], "merged")
        self.assertFalse((self.src / "merged").exists())
        self.assertFalse(Dataset.objects.filter(name="merged").exists())

    def test_empty_tool_intersection_raises_and_leaves_no_dir(self):
        a = _make_dataset(self.src, "alpha", "# tools: bbox\n", ["cat"], ["a1.jpg"])
        b = _make_dataset(self.src, "beta", "# tools: polygon\n", ["cat"], ["b1.jpg"])
        with self.assertRaises(RuntimeError):
            merge_svc.merge_datasets([a, b], "merged")
        self.assertFalse((self.src / "merged").exists())
        self.assertFalse(Dataset.objects.filter(name="merged").exists())

    def test_tool_aliases_count_as_common_tools(self):
        a = _make_dataset(self.src, "alpha", "# tools: bbox\n", ["cat"], ["a1.jpg"])
        b = _make_dataset(self.src, "beta", "# tools: rectangle\n", ["cat"], ["b1.jpg"])

        merge_svc.merge_datasets([a, b], "merged")

        classes = (self.src / "merged" / "classes.txt").read_text(encoding="utf-8")
        self.assertEqual(classes, "# tools: bbox\ncat\n")

    def test_cloud_dataset_aborts(self):
        a = _make_dataset(self.src, "alpha", "", ["cat", "dog"], ["a1.jpg"])
        b = _make_dataset(self.src, "beta", "", ["cat", "dog"], ["b1.jpg"])
        b.storage_type = Dataset.CLOUD
        b.save()
        with self.assertRaises(RuntimeError):
            merge_svc.merge_datasets([a, b], "merged")

    def test_duplicate_name_aborts(self):
        a = _make_dataset(self.src, "alpha", "", ["cat", "dog"], ["a1.jpg"])
        b = _make_dataset(self.src, "beta", "", ["cat", "dog"], ["b1.jpg"])
        Dataset.objects.create(name="taken", storage_type=Dataset.LOCAL)
        with self.assertRaises(RuntimeError):
            merge_svc.merge_datasets([a, b], "taken")

    def test_merge_reads_images_from_images_subdir(self):
        # alpha uses the YOLO layout (images/ subdir); beta uses the flat layout.
        a = _make_dataset(self.src, "alpha", "", ["cat", "dog"], [])
        imgs = self.src / "alpha" / "images"
        imgs.mkdir()
        (imgs / "a1.jpg").write_bytes(b"fake-jpeg")
        (imgs / "a2.jpg").write_bytes(b"fake-jpeg")
        b = _make_dataset(self.src, "beta", "", ["cat", "dog"], ["b1.jpg"])

        result = merge_svc.merge_datasets([a, b], "merged")

        self.assertEqual(result["images"], 3)
        copied = sorted(p.name for p in (self.src / "merged" / "images").iterdir() if p.suffix == ".jpg")
        self.assertEqual(copied, ["alpha__a1.jpg", "alpha__a2.jpg", "beta__b1.jpg"])

    def test_merge_truncates_long_prefixed_names(self):
        # A long dataset name plus a long image name would otherwise overflow
        # the filesystem's 255-byte filename limit once "__"-prefixed.
        long_name = "a" * 200
        long_image = "b" * 60 + ".jpg"
        a = _make_dataset(self.src, long_name, "", ["cat", "dog"], [long_image])
        b = _make_dataset(self.src, "beta", "", ["cat", "dog"], ["b1.jpg"])

        result = merge_svc.merge_datasets([a, b], "merged")

        self.assertEqual(result["images"], 2)
        copied = sorted(p.name for p in (self.src / "merged" / "images").iterdir())
        long_copied = next(name for name in copied if name != "beta__b1.jpg")
        self.assertLessEqual(len(long_copied.encode("utf-8")), 255)
        self.assertTrue(long_copied.endswith("__" + long_image))
        self.assertNotEqual(long_copied, f"{long_name}__{long_image}")

    def test_merge_truncates_image_names_already_at_the_limit(self):
        # Re-merging a merged dataset: its images were already truncated to
        # ~250 bytes, so even the hash-only prefix overflows unless the image
        # stem itself is shortened. Two such names sharing a prefix stay apart.
        # 252 bytes: "<image>.txt" (the first label name tried) is then over the
        # limit, which must read as "try the next name", not raise.
        first = "c" * 247 + "1.jpg"
        second = "c" * 247 + "2.jpg"
        a = _make_dataset(
            self.src, "alpha", "", ["cat", "dog"], [first, second],
            labels={f"{Path(first).stem}.txt": "1 0.5 0.5 0.1 0.1\n"},
        )
        b = _make_dataset(self.src, "beta", "", ["cat", "dog"], ["b1.jpg"])

        result = merge_svc.merge_datasets([a, b], "merged")

        self.assertEqual(result["images"], 3)
        copied = [p.name for p in (self.src / "merged" / "images").iterdir() if p.suffix == ".jpg"]
        self.assertEqual(len(set(copied)), 3)
        for name in copied:
            self.assertLessEqual(len(name.encode("utf-8")), 255)
        labels = list((self.src / "merged" / "labels").glob("*.txt"))
        self.assertEqual(len(labels), 1)
        self.assertEqual(labels[0].read_text(encoding="utf-8").split()[0], "1")

    def test_merge_carries_and_remaps_labels(self):
        # alpha order: [person, helmet, vest]; beta order: [vest, person, dog].
        # Intersection kept order (from alpha): [person, vest] -> new idx person=0, vest=1.
        a = _make_dataset(
            self.src, "alpha", "# tools: bbox\n",
            ["person", "helmet", "vest"], ["a1.jpg"],
            labels={"a1.txt": "0 0.1 0.1 0.2 0.2\n1 0.3 0.3 0.2 0.2\n2 0.5 0.5 0.2 0.2\n"},
        )
        b = _make_dataset(
            self.src, "beta", "# tools: bbox\n",
            ["vest", "person", "dog"], ["b1.jpg"],
            labels={"b1.txt": "0 0.4 0.4 0.1 0.1\n1 0.6 0.6 0.1 0.1\n2 0.7 0.7 0.1 0.1\n"},
        )

        result = merge_svc.merge_datasets([a, b], "merged")

        self.assertEqual(result["kept"], ["person", "vest"])
        self.assertEqual(result["labels"], 2)

        labels_dir = self.src / "merged" / "labels"
        # alpha: person(0->0) kept, helmet(1) dropped, vest(2->1) kept.
        self.assertEqual(
            (labels_dir / "alpha__a1.txt").read_text(encoding="utf-8"),
            "0 0.1 0.1 0.2 0.2\n1 0.5 0.5 0.2 0.2\n",
        )
        # beta: vest(0->1) kept, person(1->0) kept, dog(2) dropped.
        self.assertEqual(
            (labels_dir / "beta__b1.txt").read_text(encoding="utf-8"),
            "1 0.4 0.4 0.1 0.1\n0 0.6 0.6 0.1 0.1\n",
        )
        self.assertTrue(Dataset.objects.get(name="merged").has_labels)

    def test_merge_keeps_picked_classes_some_sources_lack(self):
        # gun is only in alpha and gamma: kept for them, beta contributes no gun.
        a = _make_dataset(
            self.src, "alpha", "# tools: bbox\n", ["person", "gun"], ["a1.jpg"],
            labels={"a1.txt": "0 0.1 0.1 0.2 0.2\n1 0.3 0.3 0.2 0.2\n"},
        )
        b = _make_dataset(
            self.src, "beta", "# tools: bbox\n", ["person", "dog"], ["b1.jpg"],
            labels={"b1.txt": "1 0.4 0.4 0.1 0.1\n0 0.6 0.6 0.1 0.1\n"},
        )
        g = _make_dataset(
            self.src, "gamma", "# tools: bbox\n", ["knife", "gun"], ["g1.jpg"],
            labels={"g1.txt": "1 0.5 0.5 0.1 0.1\n0 0.2 0.2 0.1 0.1\n"},
        )
        self.assertEqual(
            merge_svc.class_coverage([a, b, g]),
            [{"name": "person", "datasets": ["alpha", "beta"]},
             {"name": "gun", "datasets": ["alpha", "gamma"]},
             {"name": "dog", "datasets": ["beta"]},
             {"name": "knife", "datasets": ["gamma"]}],
        )

        result = merge_svc.merge_datasets([a, b, g], "merged", classes=["gun", "person"])

        self.assertEqual(result["kept"], ["person", "gun"])
        self.assertEqual(result["dropped"], ["dog", "knife"])
        merged = self.src / "merged"
        self.assertEqual((merged / "classes.txt").read_text(encoding="utf-8"),
                         "# tools: bbox\nperson\ngun\n")
        labels = merged / "labels"
        self.assertEqual((labels / "alpha__a1.txt").read_text(encoding="utf-8"),
                         "0 0.1 0.1 0.2 0.2\n1 0.3 0.3 0.2 0.2\n")
        self.assertEqual((labels / "beta__b1.txt").read_text(encoding="utf-8"), "0 0.6 0.6 0.1 0.1\n")
        self.assertEqual((labels / "gamma__g1.txt").read_text(encoding="utf-8"), "1 0.5 0.5 0.1 0.1\n")

    def test_merge_refuses_unknown_or_empty_class_pick(self):
        a = _make_dataset(self.src, "alpha", "", ["cat"], ["a1.jpg"])
        b = _make_dataset(self.src, "beta", "", ["dog"], ["b1.jpg"])
        with self.assertRaisesRegex(RuntimeError, "horse"):
            merge_svc.merge_datasets([a, b], "merged", classes=["horse"])
        with self.assertRaisesRegex(RuntimeError, "at least one class"):
            merge_svc.merge_datasets([a, b], "merged", classes=[])
        self.assertFalse((self.src / "merged").exists())

    def test_merge_mixes_labeled_and_unlabeled(self):
        a = _make_dataset(
            self.src, "alpha", "", ["cat", "dog"], ["a1.jpg"],
            labels={"a1.txt": "0 0.1 0.1 0.2 0.2\n"},
        )
        b = _make_dataset(self.src, "beta", "", ["cat", "dog"], ["b1.jpg"])  # no labels/

        result = merge_svc.merge_datasets([a, b], "merged")

        self.assertEqual(result["images"], 2)
        self.assertEqual(result["labels"], 1)
        labels = sorted(p.name for p in (self.src / "merged" / "labels").iterdir())
        self.assertEqual(labels, ["alpha__a1.txt"])
        self.assertTrue(Dataset.objects.get(name="merged").has_labels)

    def test_image_with_only_dropped_classes_gets_no_label_file(self):
        # alpha's a1 is annotated solely with `helmet`, which is dropped.
        a = _make_dataset(
            self.src, "alpha", "", ["person", "helmet"], ["a1.jpg"],
            labels={"a1.txt": "1 0.3 0.3 0.2 0.2\n"},
        )
        b = _make_dataset(self.src, "beta", "", ["person", "dog"], ["b1.jpg"])

        result = merge_svc.merge_datasets([a, b], "merged")

        self.assertEqual(result["kept"], ["person"])
        self.assertEqual(result["labels"], 0)
        self.assertFalse((self.src / "merged" / "labels" / "alpha__a1.txt").exists())
        self.assertFalse(Dataset.objects.get(name="merged").has_labels)

    def test_merge_preserves_app_format_header(self):
        a = _make_dataset(
            self.src, "alpha", "", ["person", "helmet"], ["a1.jpg"],
            labels={"a1.txt": "640 480\n0 0.1 0.1 0.2 0.2\n1 0.3 0.3 0.2 0.2\n"},
        )
        b = _make_dataset(self.src, "beta", "", ["person", "dog"], ["b1.jpg"])

        merge_svc.merge_datasets([a, b], "merged")

        # helmet(1) dropped; person(0->0) kept; "640 480" header preserved.
        self.assertEqual(
            (self.src / "merged" / "labels" / "alpha__a1.txt").read_text(encoding="utf-8"),
            "640 480\n0 0.1 0.1 0.2 0.2\n",
        )


class MergeTagCarryOverTests(TestCase):
    """Merge folds each source's ``annotation_tags.json`` into the merged one."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.src = Path(self.tmp.name)
        fs = FleetSettings.load()
        fs.source_dir = str(self.src)
        fs.save()

    def tearDown(self):
        self.tmp.cleanup()

    def _spec(self, name, scope, classes):
        return {"name": name, "scope": scope, "widget": "radio",
                "choices": ["a", "b"], "max_rating": 5, "classes": classes}

    def _write_tags(self, dataset, specs, images):
        path = self.src / dataset.name / "labels" / "annotation_tags.json"
        path.write_text(json.dumps({"version": 1, "tags": specs, "images": images}),
                        encoding="utf-8")

    def _merged_tags(self):
        path = self.src / "merged" / "labels" / "annotation_tags.json"
        return json.loads(path.read_text(encoding="utf-8"))

    def test_box_rows_follow_dropped_lines_and_frame_answers_carry(self):
        # alpha: [gun, knife]; beta: [gun]. knife is dropped, so a1's second
        # line (row 1) disappears and its row 2 becomes row 1.
        a = _make_dataset(
            self.src, "alpha", "# tools: bbox\n", ["gun", "knife"], ["a1.jpg", "a2.jpg"],
            labels={"a1.txt": "0 0.1 0.1 0.1 0.1\n1 0.2 0.2 0.1 0.1\n0 0.3 0.3 0.1 0.1\n"},
        )
        b = _make_dataset(self.src, "beta", "# tools: bbox\n", ["gun"], ["b1.jpg"],
                          labels={"b1.txt": "0 0.5 0.5 0.1 0.1\n"})
        specs = [self._spec("scene", "frame", ["gun"]), self._spec("profile", "region", ["gun"]),
                 self._spec("blade", "region", ["knife"])]
        self._write_tags(a, specs, {
            "a1.jpg": {"frame": {"scene": ["a"]}, "boxes": [
                {"row": 0, "class_id": 0, "tags": {"profile": ["a"]}},
                {"row": 1, "class_id": 1, "tags": {"blade": ["b"]}},
                {"row": 2, "class_id": 0, "tags": {"profile": ["b"]}},
            ]},
            # Frame answer on an image that has no label file at all.
            "a2.jpg": {"frame": {"scene": ["b"]}},
        })
        self._write_tags(b, specs[:2], {
            "b1.jpg": {"boxes": [{"row": 0, "class_id": 0, "tags": {"profile": ["a"]}}]},
        })

        result = merge_svc.merge_datasets([a, b], "merged")

        self.assertEqual(result["tagged_images"], 3)
        doc = self._merged_tags()
        self.assertEqual([t["name"] for t in doc["tags"]], ["scene", "profile"])
        self.assertEqual(doc["images"]["alpha__a1.jpg"], {
            "frame": {"scene": ["a"]},
            "boxes": [{"row": 0, "class_id": 0, "tags": {"profile": ["a"]}},
                      {"row": 1, "class_id": 0, "tags": {"profile": ["b"]}}],
        })
        self.assertEqual(doc["images"]["alpha__a2.jpg"], {"frame": {"scene": ["b"]}})
        self.assertEqual(doc["images"]["beta__b1.jpg"]["boxes"][0]["tags"], {"profile": ["a"]})

    def test_no_tag_files_writes_no_sidecar(self):
        a = _make_dataset(self.src, "alpha", "", ["gun"], ["a1.jpg"],
                          labels={"a1.txt": "0 0.1 0.1 0.1 0.1\n"})
        b = _make_dataset(self.src, "beta", "", ["gun"], ["b1.jpg"])

        result = merge_svc.merge_datasets([a, b], "merged")

        self.assertEqual(result["tagged_images"], 0)
        self.assertFalse((self.src / "merged" / "labels" / "annotation_tags.json").exists())

    def test_assigns_tag_sets_that_fit_the_merged_classes(self):
        a = _make_dataset(self.src, "alpha", "# tools: bbox\n", ["gun", "knife"], ["a1.jpg"])
        b = _make_dataset(self.src, "beta", "# tools: bbox\n", ["gun"], ["b1.jpg"])
        weapons = TagSet.objects.create(name="weapons")
        AnnotationTag.objects.create(tag_set=weapons, scope=AnnotationTag.REGION, name="profile",
                                     widget=AnnotationTag.RADIO, choices=["x"], classes=["gun"])
        blades = TagSet.objects.create(name="blades")
        AnnotationTag.objects.create(tag_set=blades, scope=AnnotationTag.REGION, name="blade",
                                     widget=AnnotationTag.RADIO, choices=["x"], classes=["knife"])
        a.tag_sets.set([weapons, blades])
        b.tag_sets.set([weapons])

        result = merge_svc.merge_datasets([a, b], "merged")

        self.assertEqual(result["tag_sets"], ["weapons"])
        self.assertEqual(result["skipped_tag_sets"], ["blades"])
        merged = Dataset.objects.get(name="merged")
        self.assertEqual([t.name for t in merged.tag_sets.all()], ["weapons"])


class SplitByPercentageTests(TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.src = Path(self.tmp.name)
        fs = FleetSettings.load()
        fs.source_dir = str(self.src)  # absolute -> used verbatim by source_root()
        fs.save()

    def tearDown(self):
        self.tmp.cleanup()

    def test_split_partitions_images_in_sorted_order_and_deletes_source(self):
        ds = _make_dataset(
            self.src, "alpha", "# tools: bbox\n", ["person", "vest"],
            ["a1.jpg", "a2.jpg", "a3.jpg", "a4.jpg", "a5.jpg"],
        )

        result = split_svc.split_by_percentage(ds, "alpha-left", "alpha-right", 80)

        self.assertEqual(result["left_images"], 4)
        self.assertEqual(result["right_images"], 1)

        left_imgs = sorted(p.name for p in (self.src / "alpha-left" / "images").iterdir())
        right_imgs = sorted(p.name for p in (self.src / "alpha-right" / "images").iterdir())
        self.assertEqual(left_imgs, ["a1.jpg", "a2.jpg", "a3.jpg", "a4.jpg"])
        self.assertEqual(right_imgs, ["a5.jpg"])

        # classes.txt is copied verbatim (no remap needed — same class space).
        self.assertEqual(
            (self.src / "alpha-left" / "classes.txt").read_text(encoding="utf-8"),
            "# tools: bbox\nperson\nvest\n",
        )
        self.assertEqual(
            (self.src / "alpha-right" / "classes.txt").read_text(encoding="utf-8"),
            "# tools: bbox\nperson\nvest\n",
        )

        self.assertTrue(Dataset.objects.filter(name="alpha-left").exists())
        self.assertTrue(Dataset.objects.filter(name="alpha-right").exists())

        # The source dataset is gone — no duplicate copy left behind.
        self.assertFalse(self.src.joinpath("alpha").exists())
        self.assertFalse(Dataset.objects.filter(name="alpha").exists())

    def test_split_carries_each_images_own_label_file(self):
        ds = _make_dataset(
            self.src, "alpha", "", ["person"], ["a1.jpg", "a2.jpg"],
            labels={"a1.jpg.txt": "0 0.1 0.1 0.2 0.2\n", "a2.jpg.txt": "0 0.3 0.3 0.2 0.2\n"},
        )

        result = split_svc.split_by_percentage(ds, "alpha-left", "alpha-right", 50)

        self.assertEqual(result["left_labels"], 1)
        self.assertEqual(result["right_labels"], 1)
        self.assertTrue((self.src / "alpha-left" / "labels" / "a1.jpg.txt").exists())
        self.assertTrue((self.src / "alpha-right" / "labels" / "a2.jpg.txt").exists())
        self.assertTrue(Dataset.objects.get(name="alpha-left").has_labels)
        self.assertTrue(Dataset.objects.get(name="alpha-right").has_labels)

    def test_shuffle_still_partitions_by_requested_percentage(self):
        ds = _make_dataset(
            self.src, "alpha", "", ["person"],
            [f"a{i}.jpg" for i in range(10)],
        )

        result = split_svc.split_by_percentage(ds, "alpha-left", "alpha-right", 70, shuffle=True)

        self.assertEqual(result["left_images"], 7)
        self.assertEqual(result["right_images"], 3)

    def test_invalid_percentage_aborts_and_leaves_source_intact(self):
        ds = _make_dataset(self.src, "alpha", "", ["person"], ["a1.jpg"])
        with self.assertRaises(RuntimeError):
            split_svc.split_by_percentage(ds, "alpha-left", "alpha-right", 0)
        self.assertTrue(self.src.joinpath("alpha").exists())
        self.assertTrue(Dataset.objects.filter(name="alpha").exists())

    def test_duplicate_name_aborts(self):
        ds = _make_dataset(self.src, "alpha", "", ["person"], ["a1.jpg", "a2.jpg"])
        Dataset.objects.create(name="taken", storage_type=Dataset.LOCAL)
        with self.assertRaises(RuntimeError):
            split_svc.split_by_percentage(ds, "taken", "alpha-right", 50)
        self.assertFalse((self.src / "taken" / "images").exists())
        self.assertTrue(self.src.joinpath("alpha").exists())

    def test_same_name_on_both_sides_aborts(self):
        ds = _make_dataset(self.src, "alpha", "", ["person"], ["a1.jpg", "a2.jpg"])
        with self.assertRaises(RuntimeError):
            split_svc.split_by_percentage(ds, "same", "same", 50)

    def test_cloud_dataset_aborts(self):
        ds = _make_dataset(self.src, "alpha", "", ["person"], ["a1.jpg"])
        ds.storage_type = Dataset.CLOUD
        ds.save()
        with self.assertRaises(RuntimeError):
            split_svc.split_by_percentage(ds, "alpha-left", "alpha-right", 50)

    def test_empty_dataset_aborts(self):
        ds = _make_dataset(self.src, "alpha", "", ["person"], [])
        with self.assertRaises(RuntimeError):
            split_svc.split_by_percentage(ds, "alpha-left", "alpha-right", 50)


class DatasetAnalyticsTests(TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.src = Path(self.tmp.name)
        fs = FleetSettings.load()
        fs.source_dir = str(self.src)
        fs.save()

    def tearDown(self):
        self.tmp.cleanup()

    def test_counts_regions_images_and_distributions(self):
        # img1: two cats + one dog; img2: one cat; img3: image with no label file.
        ds = _make_dataset(
            self.src, "zoo", "", ["cat", "dog", "bird"],
            ["img1.jpg", "img2.jpg", "img3.jpg"],
            labels={
                "img1.txt": "0 0.1 0.1 0.2 0.2\n0 0.3 0.3 0.2 0.2\n1 0.5 0.5 0.2 0.2\n",
                "img2.txt": "0 0.4 0.4 0.1 0.1\n",
            },
        )

        report = analytics_svc.analyze_dataset(ds)
        s = report["summary"]

        self.assertEqual(s["image_count"], 3)
        self.assertEqual(s["labeled_images"], 2)
        self.assertEqual(s["unlabeled_images"], 1)
        self.assertEqual(s["labeled_pct"], 66.7)
        self.assertEqual(s["total_regions"], 4)  # 3 in img1 + 1 in img2
        self.assertEqual(s["class_count"], 3)
        self.assertEqual(s["unused_classes"], ["bird"])

        by_name = {r["name"]: r for r in report["rows"]}
        # cat: 3 of 4 regions; present in 2 of 3 class-image occurrences.
        self.assertEqual(by_name["cat"]["region_count"], 3)
        self.assertEqual(by_name["cat"]["region_pct"], 75.0)
        self.assertEqual(by_name["cat"]["image_count"], 2)  # both labeled images
        # dog: 1 region, present in 1 image. image_pct over presence total (2+1=3).
        self.assertEqual(by_name["dog"]["region_count"], 1)
        self.assertEqual(by_name["dog"]["image_count"], 1)
        self.assertEqual(by_name["dog"]["image_pct"], 33.3)

    def test_multiple_same_class_in_image_counts_once_per_image(self):
        ds = _make_dataset(
            self.src, "many", "", ["cat"], ["a.jpg"],
            labels={"a.txt": "0 0.1 0.1 0.1 0.1\n0 0.2 0.2 0.1 0.1\n0 0.3 0.3 0.1 0.1\n"},
        )
        report = analytics_svc.analyze_dataset(ds)
        cat = report["rows"][0]
        self.assertEqual(cat["region_count"], 3)
        self.assertEqual(cat["image_count"], 1)

    def test_bbox_and_polygon_split(self):
        ds = _make_dataset(
            self.src, "shapes", "", ["thing"], ["a.jpg"],
            # a box, then a triangle (genuine polygon).
            labels={"a.txt": "0 0.5 0.5 0.2 0.2\n0 0.1 0.1 0.5 0.2 0.3 0.6\n"},
        )
        s = analytics_svc.analyze_dataset(ds)["summary"]
        self.assertEqual(s["bbox_regions"], 1)
        self.assertEqual(s["polygon_regions"], 1)

    def test_gradient_closes_at_full_circle(self):
        ds = _make_dataset(
            self.src, "two", "", ["a", "b"], ["i.jpg"],
            labels={"i.txt": "0 0.1 0.1 0.1 0.1\n1 0.2 0.2 0.1 0.1\n"},
        )
        report = analytics_svc.analyze_dataset(ds)
        self.assertTrue(report["label_gradient"].endswith("100.000%"))

    def test_out_of_range_class_index_is_ignored(self):
        ds = _make_dataset(
            self.src, "oob", "", ["cat"], ["a.jpg"],
            labels={"a.txt": "0 0.1 0.1 0.1 0.1\n9 0.2 0.2 0.1 0.1\n"},
        )
        report = analytics_svc.analyze_dataset(ds)
        self.assertEqual(report["summary"]["total_regions"], 1)
        # The out-of-range region is flagged as a data-quality issue.
        self.assertEqual(report["quality"]["invalid_class_regions"], 1)

    def test_object_size_buckets(self):
        ds = _make_dataset(
            self.src, "sizes", "", ["thing"], ["a.jpg"],
            labels={"a.txt": (
                "0 0.5 0.5 0.05 0.05\n"   # area 0.0025 -> small (<1%)
                "0 0.5 0.5 0.2 0.2\n"     # area 0.04   -> medium (1-10%)
                "0 0.5 0.5 0.5 0.5\n"     # area 0.25   -> large (>=10%)
            )},
        )
        size = {s["label"]: s["count"] for s in analytics_svc.analyze_dataset(ds)["size_dist"]}
        self.assertEqual(size["Small (<1%)"], 1)
        self.assertEqual(size["Medium (1–10%)"], 1)
        self.assertEqual(size["Large (≥10%)"], 1)

    def test_image_dimension_distribution(self):
        ds = _make_dataset(
            self.src, "dimensions", "", ["thing"], ["a.jpg", "b.jpg", "c.jpg"],
            labels={"a.txt": "0 0.5 0.5 0.1 0.1\n"},
        )
        with mock.patch(
            "fleet.services.analytics._image_dimensions",
            side_effect=[(1920, 1080), (640, 480), (1920, 1080)],
        ):
            report = analytics_svc.analyze_dataset(ds)

        self.assertEqual(report["readable_images"], 3)
        self.assertEqual(report["unreadable_images"], 0)
        self.assertEqual(report["image_size_dist"], [
            {"label": "1920 × 1080", "count": 2, "pct": 66.7},
            {"label": "640 × 480", "count": 1, "pct": 33.3},
        ])

    def test_image_dimensions_reads_real_baseline_jpeg(self):
        # Regression test: a real JPEG's APP0/JFIF segment often runs past the
        # 32-byte header sniff read (e.g. padding, EXIF). _image_dimensions
        # must seek back to byte 2 before walking markers, or it resumes
        # mid-segment and never finds SOF0.
        app0_payload = b"JFIF\x00" + b"\x00" * 33  # segment ends at byte 44
        app0 = b"\xff\xe0" + (2 + len(app0_payload)).to_bytes(2, "big") + app0_payload
        sof0_payload = b"\x08" + (240).to_bytes(2, "big") + (320).to_bytes(2, "big") + b"\x01\x01\x11\x00"
        sof0 = b"\xff\xc0" + (2 + len(sof0_payload)).to_bytes(2, "big") + sof0_payload
        jpeg_bytes = b"\xff\xd8" + app0 + sof0 + b"\xff\xd9"

        path = self.src / "real.jpg"
        path.write_bytes(jpeg_bytes)

        self.assertEqual(analytics_svc._image_dimensions(path), (320, 240))

    def test_per_image_density_and_empties(self):
        # img1: 1 box; img2: 12 boxes (crowded); img3: empty label file; img4: no file.
        twelve = "0 0.5 0.5 0.1 0.1\n" * 12
        ds = _make_dataset(
            self.src, "density", "", ["thing"],
            ["img1.jpg", "img2.jpg", "img3.jpg", "img4.jpg"],
            labels={"img1.txt": "0 0.5 0.5 0.1 0.1\n", "img2.txt": twelve, "img3.txt": "\n"},
        )
        report = analytics_svc.analyze_dataset(ds)
        s = report["summary"]
        self.assertEqual(s["labeled_images"], 2)             # img1, img2
        self.assertEqual(s["max_regions_per_image"], 12)
        self.assertEqual(s["median_regions_per_labeled_image"], 6.5)  # median(1, 12)
        self.assertEqual(s["crowded_images"], 1)             # img2 (>=10)
        self.assertEqual(s["empty_images"], 2)               # img3 (empty file) + img4 (no file)
        self.assertEqual(report["quality"]["empty_label_files"], 1)  # img3 only

    def test_orphan_label_files_detected(self):
        ds = _make_dataset(
            self.src, "orphans", "", ["cat"], ["a.jpg"],
            labels={"a.txt": "0 0.1 0.1 0.1 0.1\n", "ghost.txt": "0 0.2 0.2 0.1 0.1\n"},
        )
        q = analytics_svc.analyze_dataset(ds)["quality"]
        self.assertEqual(q["orphan_label_files"], 1)
        self.assertEqual(q["orphan_examples"], ["ghost.txt"])

    def test_out_of_bounds_and_zero_area_boxes(self):
        ds = _make_dataset(
            self.src, "bad", "", ["cat"], ["a.jpg"],
            labels={"a.txt": (
                "0 0.95 0.5 0.2 0.2\n"   # extends past x=1 -> out of bounds
                "0 0.5 0.5 0 0.2\n"      # zero width -> zero area
                "0 0.5 0.5 0.1 0.1\n"    # fine
            )},
        )
        q = analytics_svc.analyze_dataset(ds)["quality"]
        self.assertEqual(q["out_of_bounds_boxes"], 1)
        self.assertEqual(q["zero_area_boxes"], 1)

    def test_per_class_average_box_size(self):
        ds = _make_dataset(
            self.src, "avg", "", ["big", "small"], ["a.jpg"],
            labels={"a.txt": (
                "0 0.5 0.5 0.4 0.5\n"    # big: area 0.20 -> 20%
                "1 0.5 0.5 0.1 0.1\n"    # small: area 0.01 -> 1%
            )},
        )
        by_name = {r["name"]: r for r in analytics_svc.analyze_dataset(ds)["rows"]}
        self.assertEqual(by_name["big"]["avg_size_pct"], 20.0)
        self.assertEqual(by_name["small"]["avg_size_pct"], 1.0)


class IntraDatasetDuplicatesTests(TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.src = Path(self.tmp.name)
        fs = FleetSettings.load()
        fs.source_dir = str(self.src)
        fs.save()

    def tearDown(self):
        self.tmp.cleanup()

    def _make_images_dataset(self, name: str, images: dict[str, bytes]) -> Dataset:
        ds_dir = self.src / name
        ds_dir.mkdir(parents=True)
        for filename, content in images.items():
            (ds_dir / filename).write_bytes(content)
        return Dataset.objects.create(name=name, storage_type=Dataset.LOCAL)

    def test_exact_duplicate_group_detected_and_others_left_alone(self):
        ds = self._make_images_dataset("exact_dupes", {
            "a.jpg": b"same-bytes",
            "b.jpg": b"same-bytes",
            "c.jpg": b"different-bytes",
        })

        report = overlap_svc.find_intra_duplicates(ds)

        self.assertEqual(report["duplicate_extra"], 1)
        self.assertEqual(len(report["groups"]), 1)
        self.assertEqual(
            [fp["path"].name for fp in report["groups"][0]], ["a.jpg", "b.jpg"],
        )
        self.assertEqual(report["pairs"], [(0, 1, 0)])  # byte-identical: 0 bits apart
        self.assertEqual(report["prunable"], [self.src / "exact_dupes" / "b.jpg"])

    def test_no_duplicates_reports_empty_groups(self):
        ds = self._make_images_dataset("unique", {
            "a.jpg": b"one", "b.jpg": b"two", "c.jpg": b"three",
        })

        report = overlap_svc.find_intra_duplicates(ds)

        self.assertEqual(report["groups"], [])
        self.assertEqual(report["pairs"], [])
        self.assertEqual(report["duplicate_extra"], 0)

    def test_prune_deletes_extra_copies_and_backs_up_first(self):
        ds = self._make_images_dataset("prune_me", {
            "a.jpg": b"same-bytes",
            "b.jpg": b"same-bytes",
            "keep.jpg": b"unique-bytes",
        })

        result = overlap_svc.prune_intra_duplicates(ds)

        ds_dir = self.src / "prune_me"
        self.assertEqual(result["deleted_images"], 1)
        self.assertTrue((ds_dir / "a.jpg").exists())   # alphabetically-first copy kept
        self.assertFalse((ds_dir / "b.jpg").exists())  # extra copy pruned
        self.assertTrue((ds_dir / "keep.jpg").exists())

        backup_dir = Path(result["backup_dir"])
        self.assertTrue((backup_dir / "prune_me" / "b.jpg").exists())

    def test_analyze_does_not_look_for_duplicates(self):
        # Duplicate detection is its own action (it hashes every image), so the
        # analytics report must neither report it nor pay for it.
        ds = _make_dataset(
            self.src, "analyzed_dupes", "", ["cat"], ["a.jpg", "b.jpg"],
            labels={"a.txt": "0 0.5 0.5 0.1 0.1\n"},
        )
        (self.src / "analyzed_dupes" / "b.jpg").write_bytes(
            (self.src / "analyzed_dupes" / "a.jpg").read_bytes())

        with mock.patch.object(overlap_svc, "find_intra_duplicates") as find:
            quality = analytics_svc.analyze_dataset(ds)["quality"]

        find.assert_not_called()
        self.assertNotIn("duplicate_extra_images", quality)
        self.assertEqual(quality["issue_total"], 0)

    def _login_admin(self):
        User = get_user_model()
        User.objects.create_superuser(username="admin", email="admin@example.com", password="pw")
        self.client.login(username="admin", password="pw")

    def test_admin_action_reports_duplicate_groups(self):
        ds = self._make_images_dataset("admin_dupes", {
            "a.jpg": b"same-bytes", "b.jpg": b"same-bytes", "c.jpg": b"unique",
        })
        self._login_admin()

        response = self.client.post(reverse("admin:fleet_dataset_changelist"), {
            "action": "check_duplicate_images",
            "index": "0",
            "_selected_action": [str(ds.pk)],
        })

        self.assertEqual(response.status_code, 200)
        report = response.context["reports"][0]
        self.assertEqual(report["duplicate_extra"], 1)
        self.assertEqual(len(report["groups"]), 1)
        self.assertEqual(report["pair_data"]["names"], ["a.jpg", "b.jpg", "c.jpg"])
        self.assertEqual(report["pair_data"]["levels"],
                         {0: {"pairs": 1, "groups": [[0, 0, 0, 1]], "sample": [(0, 1)]}})
        self.assertEqual(report["groups"][0]["keep"]["path"].name, "a.jpg")
        self.assertEqual([fp["path"].name for fp in report["groups"][0]["extras"]], ["b.jpg"])

    def test_admin_action_queues_prune_for_checked_datasets_only(self):
        left = self._make_images_dataset("dupes_left", {"a.jpg": b"same", "b.jpg": b"same"})
        right = self._make_images_dataset("dupes_right", {"a.jpg": b"same", "b.jpg": b"same"})
        self._login_admin()

        with mock.patch("fleet.admin._queue") as queue:
            response = self.client.post(reverse("admin:fleet_dataset_changelist"), {
                "action": "check_duplicate_images",
                "index": "0",
                "_selected_action": [str(left.pk), str(right.pk)],
                "apply": "1",
                "prune": [str(right.pk)],
            })

        self.assertEqual(response.status_code, 302)  # back to the changelist
        enqueued = queue.return_value.enqueue.call_args_list
        self.assertEqual(len(enqueued), 1)
        self.assertEqual(enqueued[0].args[1], right.id)
        self.assertEqual(enqueued[0].args[2], overlap_svc.DEFAULT_SIMILARITY)

    def test_admin_prune_uses_the_posted_threshold_clamped_to_the_slider(self):
        ds = self._make_images_dataset("dupes_threshold", {"a.jpg": b"same", "b.jpg": b"same"})
        self._login_admin()

        for posted, expected in (("99", 99.0), ("30", 98.0), ("junk", 98)):
            with mock.patch("fleet.admin._queue") as queue:
                self.client.post(reverse("admin:fleet_dataset_changelist"), {
                    "action": "check_duplicate_images",
                    "index": "0",
                    "_selected_action": [str(ds.pk)],
                    "apply": "1",
                    "prune": [str(ds.pk)],
                    f"similarity_{ds.pk}": posted,
                })
            self.assertEqual(queue.return_value.enqueue.call_args.args[2], expected, posted)

    def test_threshold_decides_which_hash_neighbours_group(self):
        # Three hashes in a chain: a-b differ by 6 bits (90.6%), b-c by 10
        # (84.4%). Only a looser threshold reaches across the second link,
        # which is past the band index and takes the brute-force search.
        ds = Dataset.objects.create(name="chain", storage_type=Dataset.LOCAL)
        base = 0x0F0F_F0F0_3C3C_C3C3
        prints = [
            {"path": Path("/x/a.jpg"), "md5": "1", "dhash": base},
            {"path": Path("/x/b.jpg"), "md5": "2", "dhash": base ^ 0b111111},
            {"path": Path("/x/c.jpg"), "md5": "3", "dhash": base ^ 0b111111 ^ (0b1111111111 << 20)},
        ]

        def names(similarity):
            report = overlap_svc.find_intra_duplicates(ds, prints, min_similarity=similarity)
            return [[fp["path"].name for fp in group] for group in report["groups"]]

        self.assertEqual(names(92), [])
        self.assertEqual(names(90), [["a.jpg", "b.jpg"]])
        self.assertEqual(names(84), [["a.jpg", "b.jpg", "c.jpg"]])
        report = overlap_svc.find_intra_duplicates(ds, prints, report_similarity=80)
        self.assertEqual(report["duplicate_extra"], 0)  # grouped at the default
        self.assertEqual(report["pairs"], [(0, 1, 6), (1, 2, 10)])  # a-c is 16 bits: past 80%

        levels = overlap_svc.duplicate_levels(report)["levels"]
        self.assertEqual(sorted(levels), list(range(11)))  # 0..10 bits, the loosest pair
        self.assertEqual(levels[5], {"pairs": 0, "groups": [], "sample": []})
        self.assertEqual(levels[6], {"pairs": 1, "groups": [[6, 6, 0, 1]], "sample": [(0, 1)]})
        self.assertEqual(levels[10], {"pairs": 2, "groups": [[6, 10, 0, 1, 2]], "sample": [(1, 2)]})

    def test_prune_is_a_noop_when_nothing_is_duplicated(self):
        ds = self._make_images_dataset("clean", {"a.jpg": b"one", "b.jpg": b"two"})

        result = overlap_svc.prune_intra_duplicates(ds)

        self.assertEqual(result["deleted_images"], 0)
        self.assertEqual(result["deleted_labels"], 0)
        self.assertEqual(result["backup_dir"], "")
        self.assertTrue((self.src / "clean" / "a.jpg").exists())
        self.assertTrue((self.src / "clean" / "b.jpg").exists())


class CrossDatasetOverlapsTests(TestCase):
    """The overlap report's grouping + the per-copy prune it feeds."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.src = Path(self.tmp.name)
        fs = FleetSettings.load()
        fs.source_dir = str(self.src)
        fs.save()

    def tearDown(self):
        self.tmp.cleanup()

    def _dataset(self, name: str) -> Dataset:
        (self.src / name).mkdir(parents=True)
        return Dataset.objects.create(name=name, storage_type=Dataset.LOCAL)

    @staticmethod
    def _photo(seed: int):
        """A textured image, so its dhash has real structure to compare.

        A flat or purely linear gradient hashes to a degenerate value that
        collides with any other such image, which would make a near-duplicate
        test pass for the wrong reason.
        """
        rng = np.random.default_rng(seed)
        noise = rng.integers(0, 255, size=(40, 40), dtype=np.uint8)
        big = cv2.resize(noise, (320, 320), interpolation=cv2.INTER_CUBIC)
        return cv2.GaussianBlur(big, (9, 9), 0)

    def _write(self, dataset: Dataset, filename: str, image, *, size=None, quality=95) -> Path:
        """Write ``image`` into a dataset, optionally resized/re-compressed."""
        if size is not None:
            image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        path = self.src / dataset.name / filename
        cv2.imwrite(str(path), image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        return path

    def _label(self, dataset: Dataset, stem: str, content: str = "0 0.5 0.5 0.2 0.2\n") -> Path:
        labels_dir = self.src / dataset.name / "labels"
        labels_dir.mkdir(exist_ok=True)
        path = labels_dir / f"{stem}.txt"
        path.write_text(content, encoding="utf-8")
        return path

    # ------------------------------------------------------------- grouping
    def test_byte_identical_copies_become_one_group(self):
        left, right = self._dataset("left"), self._dataset("right")
        shared = self._photo(1)
        self._write(left, "a.jpg", shared)
        (self.src / "right" / "b.jpg").write_bytes((self.src / "left" / "a.jpg").read_bytes())
        self._write(left, "only_left.jpg", self._photo(2))
        self._write(right, "only_right.jpg", self._photo(3))

        grouped = overlap_svc.group_overlaps([left, right])

        self.assertEqual(grouped["group_count"], 1)
        self.assertEqual(grouped["exact_group_count"], 1)
        group = grouped["groups"][0]
        self.assertEqual(group["kind"], "exact")
        self.assertEqual([item["name"] for item in group["items"]], ["a.jpg", "b.jpg"])
        self.assertEqual([item["dataset"].name for item in group["items"]], ["left", "right"])
        # One survivor per group, so one copy would be deleted.
        self.assertEqual(grouped["extra_count"], 1)
        self.assertEqual(
            [(row["dataset"].name, row["image_count"], row["overlapping"])
             for row in grouped["per_dataset"]],
            [("left", 2, 1), ("right", 2, 1)],
        )

    def test_tokens_identify_a_copy_by_dataset_and_filename(self):
        left, right = self._dataset("left"), self._dataset("right")
        self._write(left, "a.jpg", self._photo(4))
        (self.src / "right" / "a.jpg").write_bytes((self.src / "left" / "a.jpg").read_bytes())

        group = overlap_svc.group_overlaps([left, right])["groups"][0]

        self.assertEqual([item["token"] for item in group["items"]],
                         [f"{left.pk}:a.jpg", f"{right.pk}:a.jpg"])

    def test_different_objects_on_white_are_not_near_duplicates(self):
        # A black stick and a red one on a white studio background: the flat
        # white makes their dhashes identical, but they are different objects.
        # A re-encoded, resized copy of the black one still matches.
        left, right = self._dataset("left"), self._dataset("right")
        def stick(colour):
            image = np.full((320, 320, 3), 255, np.uint8)
            cv2.line(image, (160, 20), (160, 300), colour, 20)
            return cv2.GaussianBlur(image, (9, 9), 0)  # soft edges, like a photo

        black, red = stick((20, 20, 20)), stick((30, 30, 200))
        self._write(left, "black.jpg", black)
        self._write(right, "red.jpg", red)
        self._write(right, "black_small.jpg", black, size=(200, 200), quality=70)
        self.assertEqual(overlap_svc._dhash(self.src / "left" / "black.jpg"),
                         overlap_svc._dhash(self.src / "right" / "red.jpg"))

        grouped = overlap_svc.group_overlaps([left, right])

        self.assertEqual([[item["name"] for item in group["items"]] for group in grouped["groups"]],
                         [["black.jpg", "black_small.jpg"]])

        # Rows hashed before the product-shot columns existed get them filled
        # in the first time a match needs them, and keep them.
        ImageFingerprint.objects.update(product_shot=None, content_thumb=None)
        grouped = overlap_svc.group_overlaps([left, right])
        self.assertEqual(grouped["group_count"], 1)
        self.assertEqual(ImageFingerprint.objects.filter(product_shot=True).count(), 3)
        self.assertEqual(ImageFingerprint.objects.filter(content_thumb__isnull=True).count(), 0)

    def test_re_encoded_copy_groups_as_near_not_exact(self):
        left, right = self._dataset("left"), self._dataset("right")
        photo = self._photo(5)
        self._write(left, "original.jpg", photo)
        self._write(right, "resized.jpg", photo, size=(160, 160), quality=60)

        grouped = overlap_svc.group_overlaps([left, right])

        self.assertEqual(grouped["group_count"], 1)
        self.assertEqual(grouped["near_group_count"], 1)
        self.assertEqual(grouped["groups"][0]["kind"], "near")
        self.assertEqual([item["name"] for item in grouped["groups"][0]["items"]],
                         ["original.jpg", "resized.jpg"])

    def test_duplicates_inside_one_dataset_are_not_an_overlap(self):
        left, right = self._dataset("left"), self._dataset("right")
        self._write(left, "a.jpg", self._photo(6))
        (self.src / "left" / "a_copy.jpg").write_bytes((self.src / "left" / "a.jpg").read_bytes())
        self._write(right, "unrelated.jpg", self._photo(7))

        grouped = overlap_svc.group_overlaps([left, right])

        # That pair is check_duplicate_images' business, not this action's.
        self.assertEqual(grouped["groups"], [])

    def test_an_intra_copy_joins_the_group_when_it_also_matches_across(self):
        left, right = self._dataset("left"), self._dataset("right")
        shared = self._photo(8)
        self._write(left, "a.jpg", shared)
        (self.src / "left" / "a_copy.jpg").write_bytes((self.src / "left" / "a.jpg").read_bytes())
        (self.src / "right" / "b.jpg").write_bytes((self.src / "left" / "a.jpg").read_bytes())

        grouped = overlap_svc.group_overlaps([left, right])

        self.assertEqual(grouped["group_count"], 1)
        self.assertEqual([item["name"] for item in grouped["groups"][0]["items"]],
                         ["a.jpg", "a_copy.jpg", "b.jpg"])

    def test_one_picture_matching_several_copies_is_a_single_group(self):
        # The reason the prune UI groups instead of listing pairs: this is three
        # pair rows but one decision.
        left, right = self._dataset("left"), self._dataset("right")
        photo = self._photo(9)
        self._write(left, "a.jpg", photo)
        self._write(right, "b1.jpg", photo, size=(200, 200), quality=70)
        self._write(right, "b2.jpg", photo, size=(240, 240), quality=55)

        pairs = overlap_svc.find_overlaps([left, right])
        grouped = overlap_svc.group_overlaps([left, right])

        self.assertEqual(len(pairs[0]["matches"]), 2)
        self.assertEqual(grouped["group_count"], 1)
        self.assertEqual(len(grouped["groups"][0]["items"]), 3)

    def test_grouping_spans_three_datasets(self):
        one, two, three = self._dataset("one"), self._dataset("two"), self._dataset("three")
        shared = self._photo(10)
        self._write(one, "x.jpg", shared)
        for dataset in (two, three):
            (self.src / dataset.name / "x.jpg").write_bytes((self.src / "one" / "x.jpg").read_bytes())

        grouped = overlap_svc.group_overlaps([one, three, two])  # admin order: by name

        self.assertEqual(grouped["group_count"], 1)
        self.assertEqual([item["dataset"].name for item in grouped["groups"][0]["items"]],
                         ["one", "three", "two"])

    def test_shared_fingerprints_are_hashed_once_for_both_views(self):
        left, right = self._dataset("left"), self._dataset("right")
        self._write(left, "a.jpg", self._photo(11))
        self._write(right, "b.jpg", self._photo(12))

        prints = {left.pk: overlap_svc.fingerprint_dataset(left),
                  right.pk: overlap_svc.fingerprint_dataset(right)}
        with mock.patch.object(overlap_svc, "fingerprint_dataset") as fingerprint:
            overlap_svc.find_overlaps([left, right], prints)
            overlap_svc.group_overlaps([left, right], prints)

        fingerprint.assert_not_called()

    # ---------------------------------------------------------------- prune
    def test_prune_paths_deletes_named_copies_with_labels_and_backup(self):
        left, right = self._dataset("left"), self._dataset("right")
        self._write(left, "keep.jpg", self._photo(13))
        self._write(right, "drop.jpg", self._photo(14))
        self._label(right, "drop")

        result = overlap_svc.prune_paths([(right, ["drop.jpg"])])

        self.assertEqual(result["deleted_images"], 1)
        self.assertEqual(result["deleted_labels"], 1)
        self.assertEqual(result["skipped"], 0)
        self.assertFalse((self.src / "right" / "drop.jpg").exists())
        self.assertFalse((self.src / "right" / "labels" / "drop.txt").exists())
        self.assertTrue((self.src / "left" / "keep.jpg").exists())
        backup = Path(result["backup_dir"])
        self.assertTrue((backup / "right" / "drop.jpg").exists())
        self.assertTrue((backup / "right" / "labels" / "drop.txt").exists())

    def test_prune_paths_skips_names_it_cannot_resolve(self):
        left = self._dataset("left")
        self._write(left, "a.jpg", self._photo(15))
        outside = self.src / "secret.jpg"
        outside.write_bytes(b"not part of any dataset")

        result = overlap_svc.prune_paths([(left, [
            "missing.jpg",          # never existed
            "../secret.jpg",        # traversal
            "/etc/passwd",          # absolute
            "labels",               # not an image file
        ])])

        self.assertEqual(result["deleted_images"], 0)
        self.assertEqual(result["skipped"], 4)
        self.assertEqual(result["backup_dir"], "")
        self.assertTrue(outside.exists())
        self.assertTrue((self.src / "left" / "a.jpg").exists())

    def test_prune_paths_deletes_a_repeated_name_once(self):
        left = self._dataset("left")
        self._write(left, "a.jpg", self._photo(16))

        result = overlap_svc.prune_paths([(left, ["a.jpg", "a.jpg"])])

        self.assertEqual(result["deleted_images"], 1)
        self.assertEqual(result["skipped"], 0)

    # ---------------------------------------------------------------- admin
    def _login_admin(self):
        User = get_user_model()
        User.objects.create_superuser(username="admin", email="admin@example.com", password="pw")
        self.client.login(username="admin", password="pw")

    def _overlapping_pair(self, seed=20):
        left, right = self._dataset("left"), self._dataset("right")
        self._write(left, "a.jpg", self._photo(seed))
        (self.src / "right" / "b.jpg").write_bytes((self.src / "left" / "a.jpg").read_bytes())
        return left, right

    def _check(self, datasets, **extra):
        return self.client.post(reverse("admin:fleet_dataset_changelist"), {
            "action": "check_overlapping_images",
            "index": "0",
            "_selected_action": [str(d.pk) for d in datasets],
            **extra,
        })

    @staticmethod
    def _selection(*groups):
        """The single field the resolve form's script posts back."""
        return json.dumps({"groups": [
            {"kind": kind, "tokens": tokens, "delete": deleting}
            for kind, tokens, deleting in groups
        ]})

    def test_action_reports_pairs_and_groups(self):
        left, right = self._overlapping_pair()
        self._login_admin()

        response = self._check([left, right])

        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(response.context["reports"]), 1)
        grouped = response.context["grouped"]
        self.assertEqual(grouped["group_count"], 1)
        resolve = response.context["resolve_groups"]
        self.assertEqual(resolve[0]["number"], 1)
        self.assertEqual([item["token"] for item in resolve[0]["items"]],
                         [f"{left.pk}:a.jpg", f"{right.pk}:b.jpg"])
        self.assertEqual(response.context["hidden_group_count"], 0)

    def test_report_page_renders_every_template_tag(self):
        # Django strips a {# #} comment only when it is on one line; a multi-line
        # one renders verbatim into the page, which is how two of them shipped
        # into this template's first draft.
        left, right = self._overlapping_pair()
        self._login_admin()

        html = self._check([left, right]).content.decode()

        self.assertNotIn("{#", html)
        self.assertNotIn("{%", html)

    def test_action_offers_groups_for_three_datasets(self):
        # Used to hide the prune form entirely past two selections.
        left, right = self._overlapping_pair()
        third = self._dataset("third")
        (self.src / "third" / "c.jpg").write_bytes((self.src / "left" / "a.jpg").read_bytes())
        self._login_admin()

        response = self._check([left, right, third])

        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(response.context["reports"]), 3)  # every pair
        self.assertEqual(response.context["grouped"]["group_count"], 1)
        self.assertEqual(len(response.context["resolve_groups"][0]["items"]), 3)

    def test_apply_enqueues_only_the_copies_marked_delete(self):
        left, right = self._overlapping_pair()
        self._login_admin()
        selection = self._selection(
            ("exact", [f"{left.pk}:a.jpg", f"{right.pk}:b.jpg"], [f"{right.pk}:b.jpg"]))

        with mock.patch("fleet.admin._queue") as queue:
            response = self._check([left, right], **{"apply": "1", "selection": selection})

        self.assertEqual(response.status_code, 302)
        enqueued = queue.return_value.enqueue.call_args_list
        self.assertEqual(len(enqueued), 1)
        self.assertEqual(enqueued[0].args[1], {right.pk: ["b.jpg"]})

    def test_apply_refuses_a_group_with_no_copy_kept(self):
        left, right = self._overlapping_pair()
        self._login_admin()
        tokens = [f"{left.pk}:a.jpg", f"{right.pk}:b.jpg"]
        selection = self._selection(("exact", tokens, tokens))

        with mock.patch("fleet.admin._queue") as queue:
            self._check([left, right], **{"apply": "1", "selection": selection})

        queue.return_value.enqueue.assert_not_called()
        self.assertTrue((self.src / "left" / "a.jpg").exists())
        self.assertTrue((self.src / "right" / "b.jpg").exists())

    def test_apply_with_nothing_marked_enqueues_nothing(self):
        left, right = self._overlapping_pair()
        self._login_admin()
        selection = self._selection(
            ("exact", [f"{left.pk}:a.jpg", f"{right.pk}:b.jpg"], []))

        with mock.patch("fleet.admin._queue") as queue:
            self._check([left, right], **{"apply": "1", "selection": selection})

        queue.return_value.enqueue.assert_not_called()

    def test_apply_ignores_a_token_that_is_not_in_its_own_group(self):
        # The delete list is intersected with the group's own tokens, so a
        # tampered field can't smuggle in a copy that was never on screen.
        left, right = self._overlapping_pair()
        self._login_admin()
        selection = self._selection(
            ("exact", [f"{left.pk}:a.jpg", f"{right.pk}:b.jpg"],
             [f"{right.pk}:b.jpg", f"{left.pk}:elsewhere.jpg"]))

        with mock.patch("fleet.admin._queue") as queue:
            self._check([left, right], **{"apply": "1", "selection": selection})

        self.assertEqual(queue.return_value.enqueue.call_args_list[0].args[1],
                         {right.pk: ["b.jpg"]})

    def test_apply_with_a_malformed_selection_prunes_nothing(self):
        left, right = self._overlapping_pair()
        self._login_admin()

        with mock.patch("fleet.admin._queue") as queue:
            self._check([left, right], **{"apply": "1", "selection": "not json"})

        queue.return_value.enqueue.assert_not_called()

    def test_action_refuses_two_rows_sharing_one_folder(self):
        # Dataset.name isn't unique across admin sections; two such rows are the
        # same files, so pruning "one of them" would gut the other.
        left = self._dataset("shared")
        twin = Dataset.objects.create(name="shared", storage_type=Dataset.LOCAL)
        self._write(left, "a.jpg", self._photo(21))
        self._login_admin()

        response = self._check([left, twin])

        self.assertEqual(response.status_code, 302)
        self.assertTrue((self.src / "shared" / "a.jpg").exists())

    def test_action_reports_a_missing_dataset_folder_instead_of_erroring(self):
        left, right = self._overlapping_pair()
        (self.src / "right" / "b.jpg").unlink()
        (self.src / "right").rmdir()
        self._login_admin()

        response = self._check([left, right])

        self.assertEqual(response.status_code, 302)  # message + back to changelist

    def test_prune_job_deletes_the_selected_copies(self):
        left, right = self._overlapping_pair()

        result = jobs.prune_overlap_selection({right.pk: ["b.jpg"]})

        self.assertEqual(result["deleted_images"], 1)
        self.assertFalse((self.src / "right" / "b.jpg").exists())
        self.assertTrue((self.src / "left" / "a.jpg").exists())

    def test_prune_job_ignores_a_dataset_deleted_since_the_report(self):
        left, right = self._overlapping_pair()
        stale_pk = right.pk
        right.delete()

        result = jobs.prune_overlap_selection({stale_pk: ["b.jpg"]})

        self.assertEqual(result["deleted_images"], 0)
        self.assertTrue((self.src / "right" / "b.jpg").exists())

    # ------------------------------------------------------ preview + images
    def test_overlap_image_serves_the_file_and_a_thumbnail(self):
        left, _ = self._overlapping_pair()
        self._login_admin()
        url = reverse("admin:fleet_dataset_overlap_image")

        full = self.client.get(url, {"dataset": left.pk, "name": "a.jpg"})
        thumb = self.client.get(url, {"dataset": left.pk, "name": "a.jpg", "w": "64"})

        self.assertEqual(full.status_code, 200)
        self.assertEqual(thumb.status_code, 200)
        self.assertEqual(thumb["Content-Type"], "image/jpeg")
        decoded = cv2.imdecode(np.frombuffer(thumb.content, np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(decoded.shape[1], 64)

    def test_overlap_image_rejects_a_name_outside_the_dataset(self):
        left, _ = self._overlapping_pair()
        (self.src / "secret.jpg").write_bytes(b"not part of any dataset")
        self._login_admin()
        url = reverse("admin:fleet_dataset_overlap_image")

        for name in ("../secret.jpg", "/etc/passwd", "nope.jpg", ""):
            self.assertEqual(
                self.client.get(url, {"dataset": left.pk, "name": name}).status_code, 404,
                msg=name)

    def test_preview_renders_the_groups_it_is_posted(self):
        left, right = self._overlapping_pair()
        self._login_admin()
        selection = self._selection(
            ("exact", [f"{left.pk}:a.jpg", f"{right.pk}:b.jpg"], [f"{right.pk}:b.jpg"]))

        response = self.client.post(reverse("admin:fleet_dataset_overlap_preview"),
                                    {"selection": selection})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.context["group_count"], 1)
        self.assertEqual(
            response.context["groups_payload"][0]["copies"],
            [{"dataset": left.pk, "dataset_name": "left", "name": "a.jpg"},
             {"dataset": right.pk, "dataset_name": "right", "name": "b.jpg"}],
        )

    def test_preview_is_not_reachable_by_get(self):
        self._login_admin()

        response = self.client.get(reverse("admin:fleet_dataset_overlap_preview"))

        self.assertEqual(response.status_code, 404)


class DataQualitySolveTests(TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.src = Path(self.tmp.name)
        fs = FleetSettings.load()
        fs.source_dir = str(self.src)
        fs.save()

    def tearDown(self):
        self.tmp.cleanup()

    def _backup_files(self, dataset_name: str) -> list[Path]:
        backup_root = self.src / dataset_name / "labels" / ".quality_fix_backups"
        return sorted(path for path in backup_root.rglob("*.txt")) if backup_root.exists() else []

    def test_clips_out_of_bounds_boxes_and_backs_up_file(self):
        ds = _make_dataset(
            self.src, "clip", "", ["cat"], ["a.jpg"],
            labels={"a.txt": "0 0.95 0.5 0.2 0.2\n0 0.5 0.5 0.1 0.1\n"},
        )

        result = data_quality_solve.solve_dataset_quality(
            ds, data_quality_solve.ISSUE_OUT_OF_BOUNDS_BOXES, data_quality_solve.ACTION_CLIP
        )

        self.assertEqual(result["changed_files"], 1)
        self.assertEqual(result["clipped_regions"], 1)
        self.assertEqual(result["backed_up_files"], 1)
        self.assertEqual(
            (self.src / "clip" / "labels" / "a.txt").read_text(encoding="utf-8"),
            "0 0.925 0.5 0.15 0.2\n0 0.5 0.5 0.1 0.1\n",
        )
        self.assertEqual(analytics_svc.analyze_dataset(ds)["quality"]["out_of_bounds_boxes"], 0)
        self.assertEqual(len(self._backup_files("clip")), 1)

    def test_can_remove_out_of_bounds_boxes_instead_of_clipping(self):
        ds = _make_dataset(
            self.src, "remove_oob", "", ["cat"], ["a.jpg"],
            labels={"a.txt": "0 0.95 0.5 0.2 0.2\n0 0.5 0.5 0.1 0.1\n"},
        )

        result = data_quality_solve.solve_dataset_quality(
            ds, data_quality_solve.ISSUE_OUT_OF_BOUNDS_BOXES, data_quality_solve.ACTION_REMOVE
        )

        self.assertEqual(result["removed_regions"], 1)
        self.assertEqual(
            (self.src / "remove_oob" / "labels" / "a.txt").read_text(encoding="utf-8"),
            "0 0.5 0.5 0.1 0.1\n",
        )

    def test_removes_invalid_class_regions_and_preserves_header(self):
        ds = _make_dataset(
            self.src, "invalid", "", ["cat"], ["a.jpg"],
            labels={"a.txt": "640 480\n0 0.1 0.1 0.1 0.1\n9 0.2 0.2 0.1 0.1\n"},
        )

        result = data_quality_solve.solve_dataset_quality(ds, data_quality_solve.ISSUE_INVALID_CLASS_REGIONS)

        self.assertEqual(result["removed_regions"], 1)
        self.assertEqual(
            (self.src / "invalid" / "labels" / "a.txt").read_text(encoding="utf-8"),
            "640 480\n0 0.1 0.1 0.1 0.1\n",
        )
        self.assertEqual(analytics_svc.analyze_dataset(ds)["quality"]["invalid_class_regions"], 0)

    def test_removes_zero_area_boxes_and_leaves_empty_label_file(self):
        ds = _make_dataset(
            self.src, "zero", "", ["cat"], ["a.jpg"],
            labels={"a.txt": "640 480\n0 0.5 0.5 0 0.2\n"},
        )

        result = data_quality_solve.solve_dataset_quality(ds, data_quality_solve.ISSUE_ZERO_AREA_BOXES)

        self.assertEqual(result["removed_regions"], 1)
        self.assertEqual((self.src / "zero" / "labels" / "a.txt").read_text(encoding="utf-8"), "")
        self.assertEqual(analytics_svc.analyze_dataset(ds)["quality"]["zero_area_boxes"], 0)

    def test_deletes_orphan_label_files_after_backup(self):
        ds = _make_dataset(
            self.src, "orphans_fix", "", ["cat"], ["a.jpg"],
            labels={"a.txt": "0 0.1 0.1 0.1 0.1\n", "ghost.txt": "0 0.2 0.2 0.1 0.1\n"},
        )

        result = data_quality_solve.solve_dataset_quality(ds, data_quality_solve.ISSUE_ORPHAN_LABEL_FILES)

        self.assertEqual(result["deleted_files"], 1)
        self.assertFalse((self.src / "orphans_fix" / "labels" / "ghost.txt").exists())
        backups = self._backup_files("orphans_fix")
        self.assertEqual(len(backups), 1)
        self.assertEqual(backups[0].name, "ghost.txt")
        self.assertEqual(analytics_svc.analyze_dataset(ds)["quality"]["orphan_label_files"], 0)

    def test_admin_quality_fix_endpoint_applies_solver(self):
        ds = _make_dataset(
            self.src, "admin_fix", "", ["cat"], ["a.jpg"],
            labels={"a.txt": "0 0.95 0.5 0.2 0.2\n"},
        )
        User = get_user_model()
        User.objects.create_superuser(username="admin", email="admin@example.com", password="pw")
        self.client.login(username="admin", password="pw")

        response = self.client.post(reverse("admin:fleet_dataset_quality_fix"), {
            "dataset_id": str(ds.pk),
            "issue": data_quality_solve.ISSUE_OUT_OF_BOUNDS_BOXES,
            "action": data_quality_solve.ACTION_CLIP,
        })

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["clipped_regions"], 1)
        self.assertEqual(analytics_svc.analyze_dataset(ds)["quality"]["out_of_bounds_boxes"], 0)


class ImageSourceDirTests(TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_prefers_images_subdir_when_populated(self):
        ds = self.root / "ds"
        (ds / "images").mkdir(parents=True)
        (ds / "images" / "f.jpg").write_bytes(b"x")
        self.assertEqual(lsapi.image_source_dir(ds), ds / "images")

    def test_falls_back_to_flat_without_images_subdir(self):
        ds = self.root / "ds"
        ds.mkdir()
        (ds / "f.jpg").write_bytes(b"x")
        self.assertEqual(lsapi.image_source_dir(ds), ds)

    def test_falls_back_when_images_subdir_has_no_images(self):
        ds = self.root / "ds"
        (ds / "images").mkdir(parents=True)
        (ds / "images" / "notes.txt").write_text("nope")
        self.assertEqual(lsapi.image_source_dir(ds), ds)


class YoloPolygonBoxTests(TestCase):
    def test_axis_aligned_four_point_polygon_imports_as_rectangle(self):
        # Real shape from test_dataset_0: class 5, four corners of a box.
        line = ("5 0.2747093023255814 0.39112050739957716 0.2949260042283298 "
                "0.39112050739957716 0.2949260042283298 0.4355179704016914 "
                "0.2747093023255814 0.4355179704016914")
        results = txt_format.results_for_label_text(line, _PPE_NAMES)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["type"], "rectanglelabels")
        v = results[0]["value"]
        self.assertEqual(v["rectanglelabels"], ["no_helmet"])
        self.assertAlmostEqual(v["x"], 0.2747093023255814 * 100, places=4)
        self.assertAlmostEqual(v["width"], (0.2949260042283298 - 0.2747093023255814) * 100, places=4)

    def test_plain_yolo_box_still_imports_as_rectangle(self):
        results = txt_format.results_for_label_text("7 0.5 0.5 0.2 0.4", _PPE_NAMES)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["type"], "rectanglelabels")
        self.assertEqual(results[0]["value"]["rectanglelabels"], ["vest"])

    def test_genuine_polygon_still_imports_as_polygon(self):
        # A triangle (3 points) is not a box — must stay a polygon.
        results = txt_format.results_for_label_text("2 0.1 0.1 0.5 0.2 0.3 0.6", _PPE_NAMES)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["type"], "polygonlabels")
        self.assertEqual(results[0]["value"]["polygonlabels"], ["helmet"])

    def test_non_axis_aligned_quad_stays_polygon(self):
        # Four points but a rotated/skewed quad (3 distinct xs) is a real polygon.
        results = txt_format.results_for_label_text(
            "2 0.10 0.10 0.50 0.12 0.55 0.50 0.08 0.48", _PPE_NAMES
        )
        self.assertEqual(results[0]["type"], "polygonlabels")


class DatasetTeardownTests(TestCase):
    def test_deleting_dataset_deletes_ls_projects_for_all_annotators(self):
        dataset = Dataset.objects.create(name="ds", storage_type=Dataset.LOCAL)
        ann1 = Annotator.objects.create(username="ann1")
        ann2 = Annotator.objects.create(username="ann2")
        Project.objects.create(annotator=ann1, dataset=dataset, ls_project_id=11)
        Project.objects.create(annotator=ann2, dataset=dataset, ls_project_id=22)

        with mock.patch.object(lsapi, "container_running", return_value=True), \
                mock.patch.object(lsapi, "delete_project") as del_proj:
            dataset.delete()

        deleted_ids = sorted(c.kwargs["project_id"] for c in del_proj.call_args_list)
        self.assertEqual(deleted_ids, [11, 22])
        self.assertFalse(Project.objects.filter(dataset_id=dataset.id).exists())

    def test_teardown_skips_when_container_down_and_does_not_block_delete(self):
        dataset = Dataset.objects.create(name="ds", storage_type=Dataset.LOCAL)
        ann = Annotator.objects.create(username="ann1")
        Project.objects.create(annotator=ann, dataset=dataset, ls_project_id=11)

        with mock.patch.object(lsapi, "container_running", return_value=False), \
                mock.patch.object(lsapi, "delete_project") as del_proj:
            dataset.delete()

        del_proj.assert_not_called()
        self.assertFalse(Dataset.objects.filter(id=dataset.id).exists())

    def test_deleting_a_project_row_deletes_its_ls_project(self):
        dataset = Dataset.objects.create(name="ds", storage_type=Dataset.LOCAL)
        ann = Annotator.objects.create(username="ann1")
        project = Project.objects.create(annotator=ann, dataset=dataset, ls_project_id=11)

        with mock.patch.object(lsapi, "container_running", return_value=True), \
                mock.patch.object(lsapi, "delete_project") as del_proj:
            project.delete()

        del_proj.assert_called_once()
        self.assertEqual(del_proj.call_args.kwargs["project_id"], 11)
        self.assertTrue(Dataset.objects.filter(id=dataset.id).exists())

    def test_bulk_deleting_project_rows_deletes_each_ls_project(self):
        dataset = Dataset.objects.create(name="ds", storage_type=Dataset.LOCAL)
        ann1 = Annotator.objects.create(username="ann1")
        ann2 = Annotator.objects.create(username="ann2")
        Project.objects.create(annotator=ann1, dataset=dataset, ls_project_id=11)
        Project.objects.create(annotator=ann2, dataset=dataset, ls_project_id=22)

        with mock.patch.object(lsapi, "container_running", return_value=True), \
                mock.patch.object(lsapi, "delete_project") as del_proj:
            Project.objects.all().delete()

        self.assertEqual(sorted(c.kwargs["project_id"] for c in del_proj.call_args_list), [11, 22])

    def test_ls_error_does_not_block_project_delete(self):
        dataset = Dataset.objects.create(name="ds", storage_type=Dataset.LOCAL)
        ann = Annotator.objects.create(username="ann1")
        project = Project.objects.create(annotator=ann, dataset=dataset, ls_project_id=11)

        with mock.patch.object(lsapi, "container_running", return_value=True), \
                mock.patch.object(lsapi, "delete_project",
                                  side_effect=requests.ConnectionError("down")):
            project.delete()

        self.assertFalse(Project.objects.filter(pk=project.pk).exists())


class PromoteAnnotatorLabelsTests(TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.src = self.root / "source"
        self.tgt = self.root / "target"
        self.src.mkdir()
        self.tgt.mkdir()
        fs = FleetSettings.load()
        fs.source_dir = str(self.src)
        fs.target_dir = str(self.tgt)
        fs.save()

    def tearDown(self):
        self.tmp.cleanup()

    def _annotator_dir(self, dataset_name, username):
        d = self.tgt / dataset_name / username
        d.mkdir(parents=True)
        return d

    def test_moves_txt_files_into_source_labels_and_sets_flag(self):
        dataset = _make_dataset(
            self.src, "ds", "# tools: bbox\n", ["person"], ["a.jpg", "b.jpg"],
        )
        ann = Annotator.objects.create(username="ann1")
        ann_dir = self._annotator_dir("ds", "ann1")
        (ann_dir / "a.jpg.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
        (ann_dir / "b.jpg.txt").write_text("0 0.1 0.1 0.1 0.1\n", encoding="utf-8")

        result = datasets_svc.promote_annotator_labels(dataset, ann)

        labels_dir = self.src / "ds" / "labels"
        self.assertEqual(result["moved"], 2)
        self.assertTrue((labels_dir / "a.txt").exists())
        self.assertTrue((labels_dir / "b.txt").exists())
        # Moved, not copied — the annotator folder is emptied of txts.
        self.assertEqual(list(ann_dir.glob("*.txt")), [])
        dataset.refresh_from_db()
        self.assertTrue(dataset.has_labels)

    def test_overwrites_existing_source_label_of_same_name(self):
        dataset = _make_dataset(
            self.src, "ds", "# tools: bbox\n", ["person"], ["a.jpg"],
            labels={"a.txt": "OLD\n"},
        )
        ann = Annotator.objects.create(username="ann1")
        ann_dir = self._annotator_dir("ds", "ann1")
        (ann_dir / "a.jpg.txt").write_text("NEW\n", encoding="utf-8")

        datasets_svc.promote_annotator_labels(dataset, ann)

        self.assertEqual(
            (self.src / "ds" / "labels" / "a.txt").read_text(encoding="utf-8"), "NEW\n"
        )

    def test_legacy_extension_preserving_export_overwrites_stem_source_label(self):
        dataset = _make_dataset(
            self.src, "ds", "# tools: bbox\n", ["person"], ["a.jpg"],
            labels={"a.txt": "OLD\n"},
        )
        ann = Annotator.objects.create(username="ann1")
        ann_dir = self._annotator_dir("ds", "ann1")
        (ann_dir / "a.jpg.txt").write_text("NEW\n", encoding="utf-8")

        datasets_svc.promote_annotator_labels(dataset, ann)

        labels_dir = self.src / "ds" / "labels"
        self.assertEqual((labels_dir / "a.txt").read_text(encoding="utf-8"), "NEW\n")
        self.assertFalse((labels_dir / "a.jpg.txt").exists())

    def test_dotted_image_names_keep_their_own_label_files(self):
        dataset = _make_dataset(
            self.src, "ds", "# tools: bbox\n", ["person"], ["St. A_1.png", "St. A_2.png"])
        ann = Annotator.objects.create(username="ann1")
        ann_dir = self._annotator_dir("ds", "ann1")
        (ann_dir / "St. A_1.txt").write_text("ONE\n", encoding="utf-8")
        (ann_dir / "St. A_2.txt").write_text("TWO\n", encoding="utf-8")

        datasets_svc.promote_annotator_labels(dataset, ann)

        labels_dir = self.src / "ds" / "labels"
        self.assertEqual((labels_dir / "St. A_1.txt").read_text(encoding="utf-8"), "ONE\n")
        self.assertEqual((labels_dir / "St. A_2.txt").read_text(encoding="utf-8"), "TWO\n")
        self.assertFalse((labels_dir / "St.txt").exists())

    def test_missing_annotator_output_raises(self):
        dataset = _make_dataset(self.src, "ds", "# tools: bbox\n", ["person"], ["a.jpg"])
        ann = Annotator.objects.create(username="ann1")
        with self.assertRaises(FileNotFoundError):
            datasets_svc.promote_annotator_labels(dataset, ann)

    def test_empty_annotator_folder_raises(self):
        dataset = _make_dataset(self.src, "ds", "# tools: bbox\n", ["person"], ["a.jpg"])
        ann = Annotator.objects.create(username="ann1")
        self._annotator_dir("ds", "ann1")  # exists but no .txt files
        with self.assertRaises(FileNotFoundError):
            datasets_svc.promote_annotator_labels(dataset, ann)

    def _login_admin(self):
        get_user_model().objects.create_superuser(
            username="admin", email="admin@example.com", password="pw")
        self.client.login(username="admin", password="pw")

    def test_project_action_lists_every_annotator_on_the_dataset(self):
        dataset = _make_dataset(self.src, "ds", "# tools: bbox\n", ["person"], ["a.jpg"])
        alice = Annotator.objects.create(username="alice")
        bob = Annotator.objects.create(username="bob")
        project = Project.objects.create(dataset=dataset, annotator=alice)
        Project.objects.create(dataset=dataset, annotator=bob)
        bob_dir = self._annotator_dir("ds", "bob")
        (bob_dir / "a.jpg.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
        (bob_dir / "annotation_tags.json").write_text(
            json.dumps({"tags": [], "images": {"a.jpg": {"frame": {"x": ["y"]}}}}), encoding="utf-8")
        self._login_admin()

        response = self.client.post(reverse("admin:fleet_project_changelist"), {
            "action": "promote_to_source", "_selected_action": [project.pk],
        })

        self.assertEqual(response.status_code, 200)
        rows = {r["project"].annotator.username: r for r in response.context["groups"][0]["rows"]}
        self.assertEqual((rows["alice"]["labels"], rows["alice"]["tagged"]), (0, None))
        self.assertEqual((rows["bob"]["labels"], rows["bob"]["tagged"]), (1, 1))

    def test_project_action_promotes_the_chosen_annotator(self):
        dataset = _make_dataset(self.src, "ds", "# tools: bbox\n", ["person"], ["a.jpg"])
        bob = Annotator.objects.create(username="bob")
        project = Project.objects.create(dataset=dataset, annotator=bob)
        bob_dir = self._annotator_dir("ds", "bob")
        (bob_dir / "a.jpg.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
        (bob_dir / "annotation_tags.json").write_text("{}", encoding="utf-8")
        self._login_admin()

        self.client.post(reverse("admin:fleet_project_changelist"), {
            "action": "promote_to_source", "_selected_action": [project.pk],
            "apply": "1", f"annotator_{dataset.pk}": bob.pk,
        })

        labels_dir = self.src / "ds" / "labels"
        self.assertTrue((labels_dir / "a.txt").exists())
        self.assertTrue((labels_dir / "annotation_tags.json").exists())


# A genuine (non-axis-aligned) pentagon: 5 points, tight bbox (0.5, 0.6, 0.6, 0.6).
_PENTAGON = "0.3 0.3 0.7 0.3 0.8 0.6 0.5 0.9 0.2 0.6"


class ShapeSplitTests(TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.src = Path(self.tmp.name)
        fs = FleetSettings.load()
        fs.source_dir = str(self.src)
        fs.save()

    def tearDown(self):
        self.tmp.cleanup()

    def test_consistent_polygon_bbox_reports_no_mismatch(self):
        # App-format (header'd) labels store bbox and polygon as separate tokens,
        # so this is the only format where they could actually disagree.
        dataset = _make_dataset(
            self.src, "ds", "# tools: bbox, polygon\n", ["person"], ["a.jpg"],
            labels={"a.jpg.txt": f"100 100\n0 0.1 0.1 0.2 0.2\n0 0.5 0.6 0.6 0.6 {_PENTAGON}\n"},
        )
        report = shape_split.check_shape_consistency(dataset)
        self.assertEqual(report["total_regions"], 2)
        self.assertEqual(report["bbox_regions"], 1)
        self.assertEqual(report["polygon_regions"], 1)
        self.assertEqual(report["mismatched_bbox_regions"], 0)

    def test_mismatched_bbox_is_detected(self):
        dataset = _make_dataset(
            self.src, "ds", "# tools: bbox, polygon\n", ["person"], ["a.jpg"],
            labels={"a.jpg.txt": f"100 100\n0 0.9 0.9 0.1 0.1 {_PENTAGON}\n"},
        )
        report = shape_split.check_shape_consistency(dataset)
        self.assertEqual(report["polygon_regions"], 1)
        self.assertEqual(report["mismatched_bbox_regions"], 1)

    def test_split_writes_boxes_and_polygons_datasets(self):
        dataset = _make_dataset(
            self.src, "ds", "# tools: bbox, polygon\n", ["person", "car"], ["a.jpg", "b.jpg"],
            labels={
                # a.jpg: one plain box (car) + one polygon (person) with a bogus stored bbox.
                "a.jpg.txt": f"100 100\n1 0.2 0.2 0.1 0.1\n0 0.9 0.9 0.1 0.1 {_PENTAGON}\n",
                # b.jpg: box only, no polygon at all.
                "b.jpg.txt": "100 100\n1 0.5 0.5 0.2 0.2\n",
            },
        )

        result = shape_split.split_by_shape(dataset, "ds-boxes", "ds-polygons")

        self.assertFalse(result["skipped"])
        self.assertEqual(result["images"], 2)
        self.assertEqual(result["box_labels"], 2)
        self.assertEqual(result["polygon_labels"], 1)
        self.assertEqual(result["mismatched_bbox_regions"], 1)

        boxes_dir = self.src / "ds-boxes"
        polygons_dir = self.src / "ds-polygons"

        self.assertTrue(Dataset.objects.get(name="ds-boxes").has_labels)
        self.assertTrue(Dataset.objects.get(name="ds-polygons").has_labels)

        self.assertEqual(
            (boxes_dir / "classes.txt").read_text(encoding="utf-8"),
            "# tools: bbox\nperson\ncar\n",
        )
        self.assertEqual(
            (polygons_dir / "classes.txt").read_text(encoding="utf-8"),
            "# tools: polygon\nperson\ncar\n",
        )

        # Both images are copied into both outputs.
        self.assertEqual(
            sorted(p.name for p in (boxes_dir / "images").iterdir()), ["a.jpg", "b.jpg"],
        )
        self.assertEqual(
            sorted(p.name for p in (polygons_dir / "images").iterdir()), ["a.jpg", "b.jpg"],
        )

        # Boxes output: every region, box-only, bbox recomputed from the polygon's extent.
        self.assertEqual(
            (boxes_dir / "labels" / "a.jpg.txt").read_text(encoding="utf-8"),
            "100 100\n1 0.2 0.2 0.1 0.1\n0 0.5 0.6 0.6 0.6\n",
        )
        self.assertEqual(
            (boxes_dir / "labels" / "b.jpg.txt").read_text(encoding="utf-8"),
            "100 100\n1 0.5 0.5 0.2 0.2\n",
        )

        # Polygons output: only the polygon region, with the corrected bbox + its points.
        self.assertFalse((polygons_dir / "labels" / "b.jpg.txt").exists())
        self.assertEqual(
            (polygons_dir / "labels" / "a.jpg.txt").read_text(encoding="utf-8"),
            f"100 100\n0 0.5 0.6 0.6 0.6 {_PENTAGON}\n",
        )

    def test_no_polygons_is_skipped(self):
        dataset = _make_dataset(
            self.src, "boxonly", "# tools: bbox\n", ["person"], ["a.jpg"],
            labels={"a.jpg.txt": "0 0.5 0.5 0.2 0.2\n"},
        )
        result = shape_split.split_by_shape(dataset, "boxonly-boxes", "boxonly-polygons")
        self.assertTrue(result["skipped"])
        self.assertFalse((self.src / "boxonly-boxes").exists())
        self.assertFalse((self.src / "boxonly-polygons").exists())
        self.assertFalse(Dataset.objects.filter(name="boxonly-boxes").exists())

    def test_cloud_dataset_aborts(self):
        dataset = _make_dataset(
            self.src, "ds", "# tools: bbox, polygon\n", ["person"], ["a.jpg"],
            labels={"a.jpg.txt": f"100 100\n0 0.5 0.6 0.6 0.6 {_PENTAGON}\n"},
        )
        dataset.storage_type = Dataset.CLOUD
        dataset.save()
        with self.assertRaises(RuntimeError):
            shape_split.split_by_shape(dataset, "ds-boxes", "ds-polygons")

    def test_duplicate_name_aborts_and_leaves_no_dir(self):
        dataset = _make_dataset(
            self.src, "ds", "# tools: bbox, polygon\n", ["person"], ["a.jpg"],
            labels={"a.jpg.txt": f"100 100\n0 0.5 0.6 0.6 0.6 {_PENTAGON}\n"},
        )
        Dataset.objects.create(name="ds-boxes", storage_type=Dataset.LOCAL)
        with self.assertRaises(RuntimeError):
            shape_split.split_by_shape(dataset, "ds-boxes", "ds-polygons")
        self.assertFalse((self.src / "ds-polygons").exists())


class LabelShapesTests(TestCase):
    """``label_shapes`` backs both label overlays — the preview canvas and the
    VLM dataset report's burned-in boxes — so its output shape is a contract."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.labels_dir = Path(self.tmp.name) / "labels"
        self.labels_dir.mkdir()

    def test_a_box_keeps_its_normalized_geometry_and_gets_its_name(self):
        (self.labels_dir / "img.txt").write_text("2 0.5 0.4 0.2 0.1\n", encoding="utf-8")
        shapes = datasets_svc.label_shapes(self.labels_dir, "img.jpg", _PPE_NAMES)
        self.assertEqual(len(shapes), 1)
        self.assertEqual(shapes[0]["kind"], "box")
        self.assertEqual(shapes[0]["class_name"], "helmet")
        self.assertEqual(shapes[0]["bbox"],
                         {"cx": 0.5, "cy": 0.4, "w": 0.2, "h": 0.1})

    def test_a_polygon_survives_as_a_polygon(self):
        (self.labels_dir / "img.txt").write_text(
            "0 0.1 0.1 0.5 0.2 0.4 0.6\n", encoding="utf-8")
        shape = datasets_svc.label_shapes(self.labels_dir, "img.jpg", _PPE_NAMES)[0]
        self.assertEqual(shape["kind"], "polygon")
        self.assertEqual(len(shape["polygon"]), 6)

    def test_an_unknown_class_id_is_shown_not_dropped(self):
        """The point is to display the annotation, warts included."""
        (self.labels_dir / "img.txt").write_text("99 0.5 0.5 0.1 0.1\n", encoding="utf-8")
        shape = datasets_svc.label_shapes(self.labels_dir, "img.jpg", _PPE_NAMES)[0]
        self.assertEqual(shape["class_name"], "99")

    def test_no_label_file_means_no_shapes(self):
        self.assertEqual(
            datasets_svc.label_shapes(self.labels_dir, "img.jpg", _PPE_NAMES), [],
        )

    def test_the_app_s_own_image_dot_txt_naming_is_found_too(self):
        (self.labels_dir / "img.jpg.txt").write_text(
            "7 0.5 0.5 0.1 0.1\n", encoding="utf-8")
        shape = datasets_svc.label_shapes(self.labels_dir, "img.jpg", _PPE_NAMES)[0]
        self.assertEqual(shape["class_name"], "vest")


class AnnotationTagConfigTests(TestCase):
    """The XML a set of tags compiles to — the contract annotators actually see."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.src = Path(self.tmp.name)
        (self.src / "ds").mkdir()
        self.classes = self.src / "ds" / "classes.txt"
        self.classes.write_text("# tools: bbox\nperson\nhelmet\n", encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def test_no_tags_leaves_the_config_exactly_as_before(self):
        self.assertEqual(lsapi.build_label_config(self.classes),
                         lsapi.build_label_config(self.classes, []))

    def test_each_widget_maps_to_its_choices_attributes(self):
        widgets = {
            "checkbox": 'choice="multiple"',
            "radio": 'choice="single"',
            "dropdown": 'choice="single" layout="select"',
            "multiselect": 'choice="multiple" layout="select"',
        }
        for widget, attrs in widgets.items():
            xml = lsapi.tag_control_xml({
                "scope": lsapi.TAG_FRAME, "name": "t", "widget": widget, "choices": ["a"],
            })
            self.assertIn(f'<Choices name="t" toName="image" {attrs}>', xml, widget)
            self.assertIn('<Choice value="a"/>', xml)

    def test_region_scope_is_the_only_thing_that_adds_per_region(self):
        frame = lsapi.tag_control_xml(
            {"scope": lsapi.TAG_FRAME, "name": "t", "widget": "radio", "choices": ["a"]})
        region = lsapi.tag_control_xml(
            {"scope": lsapi.TAG_REGION, "name": "t", "widget": "radio", "choices": ["a"]})
        self.assertNotIn("perRegion", frame)
        self.assertIn('perRegion="true"', region)

    def test_rating_and_text_need_no_choices(self):
        rating = lsapi.tag_control_xml({
            "scope": lsapi.TAG_REGION, "name": "distance", "widget": "rating", "max_rating": 3,
        })
        self.assertEqual(
            rating.strip(),
            '<Rating name="distance" toName="image" perRegion="true" maxRating="3"/>',
        )
        text = lsapi.tag_control_xml(
            {"scope": lsapi.TAG_FRAME, "name": "note", "widget": "text"})
        self.assertIn("<TextArea", text)
        self.assertNotIn("<Choice ", text)

    def test_a_choices_widget_with_no_options_is_an_error(self):
        with self.assertRaises(RuntimeError):
            lsapi.tag_control_xml(
                {"scope": lsapi.TAG_FRAME, "name": "t", "widget": "dropdown", "choices": []})

    def test_required_is_passed_through(self):
        xml = lsapi.tag_control_xml({
            "scope": lsapi.TAG_FRAME, "name": "t", "widget": "radio",
            "choices": ["a"], "required": True,
        })
        self.assertIn('required="true"', xml)

    def test_option_values_are_xml_escaped(self):
        xml = lsapi.tag_control_xml({
            "scope": lsapi.TAG_FRAME, "name": "t", "widget": "radio", "choices": ['a & "b"'],
        })
        self.assertIn("&amp;", xml)
        self.assertNotIn('value="a & "b""', xml)

    def test_every_tag_is_captioned_with_its_name(self):
        xml = lsapi.tags_xml([
            {"scope": lsapi.TAG_FRAME, "name": "weather", "widget": "dropdown", "choices": ["sun"]},
            {"scope": lsapi.TAG_REGION, "name": "occlusion", "widget": "radio", "choices": ["none"]},
        ])
        self.assertIn('<Header value="Frame tags" size="4"/>', xml)
        self.assertIn('<Header value="Box tags" size="4"/>', xml)
        self.assertIn('<Header value="weather" size="5"/>', xml)
        self.assertIn('<Header value="occlusion" size="5"/>', xml)

    def test_box_tag_captions_are_hidden_until_a_region_is_selected(self):
        # A perRegion control hides itself with no region selected but a Header
        # has no such logic, so the whole box block rides on the View's
        # visibility instead of leaving captions stranded on the canvas.
        xml = lsapi.tags_xml([
            {"scope": lsapi.TAG_REGION, "name": "occlusion", "widget": "radio", "choices": ["none"]},
        ])
        self.assertIn('visibleWhen="region-selected"', xml)

    def test_region_controls_sit_outside_the_frame_view(self):
        xml = lsapi.tags_xml([
            {"scope": lsapi.TAG_FRAME, "name": "weather", "widget": "radio", "choices": ["sun"]},
            {"scope": lsapi.TAG_REGION, "name": "occlusion", "widget": "radio", "choices": ["none"]},
        ])
        self.assertLess(xml.index("</View>"), xml.index('name="occlusion"'))
        self.assertNotIn('visibleWhen', xml.split("</View>")[0])

    def test_tags_join_the_drawing_controls_in_one_valid_document(self):
        from xml.etree import ElementTree

        config = lsapi.build_label_config(self.classes, [
            {"scope": lsapi.TAG_FRAME, "name": "weather", "widget": "dropdown",
             "choices": ["sun", "rain"]},
            {"scope": lsapi.TAG_REGION, "name": "occlusion", "widget": "radio",
             "choices": ["none", "high"], "required": True},
            {"scope": lsapi.TAG_REGION, "name": "distance", "widget": "rating", "max_rating": 3},
        ])
        root = ElementTree.fromstring(config)  # parses at all == LS will accept the shape
        names = [el.get("name") for el in root.iter() if el.get("name")]
        self.assertEqual(names, ["image", "bbox", "weather", "occlusion", "distance"])
        # The box tool is untouched by tagging.
        bbox = root.find(".//RectangleLabels")
        self.assertEqual([label.get("value") for label in bbox], ["person", "helmet"])

    def test_a_box_tag_is_shown_only_on_its_classes(self):
        xml = lsapi.tag_control_xml({
            "scope": lsapi.TAG_REGION, "name": "colour", "widget": "radio",
            "choices": ["red"], "classes": ["helmet", "no helmet"], "required": True,
        })
        # Comma-joined with no spaces: LS splits on bare commas and matches whole
        # label values, and the same attribute exempts other regions from required.
        self.assertIn('perRegion="true" whenLabelValue="helmet,no helmet"', xml)

    def test_a_frame_tag_ignores_its_classes(self):
        # Nothing to key a frame-wide control on; the tie is a setup check only.
        xml = lsapi.tag_control_xml({
            "scope": lsapi.TAG_FRAME, "name": "light", "widget": "radio",
            "choices": ["day"], "classes": ["helmet"],
        })
        self.assertNotIn("whenLabelValue", xml)

    def test_each_box_tag_caption_comes_and_goes_with_its_control(self):
        from xml.etree import ElementTree

        config = lsapi.build_label_config(self.classes, [
            {"scope": lsapi.TAG_REGION, "name": "colour", "widget": "radio",
             "choices": ["red"], "classes": ["helmet"]},
            {"scope": lsapi.TAG_REGION, "name": "pose", "widget": "rating",
             "classes": ["person", "helmet"]},
        ])
        root = ElementTree.fromstring(config)
        section = next(v for v in root.iter("View")
                       if v.find("Header") is not None
                       and v.find("Header").get("value") == "Box tags")
        # The section shows for any class some box tag covers...
        self.assertEqual(section.get("whenLabelValue"), "helmet,person")
        # ...and each header + control pair only for its own.
        wrappers = section.findall("View")
        self.assertEqual([w.get("whenLabelValue") for w in wrappers], ["helmet", "person,helmet"])
        self.assertEqual([w.find("Header").get("value") for w in wrappers], ["colour", "pose"])
        self.assertEqual(wrappers[1].find("Rating").get("whenLabelValue"), "person,helmet")

    def test_reserved_names_cover_every_drawing_control(self):
        self.assertEqual(
            lsapi.RESERVED_CONTROL_NAMES,
            frozenset({"image", "bbox", "segmentation", "sam_point"}),
        )


def _tag_set_for(dataset):
    """The dataset's (first) tag set, creating and assigning one on first use."""
    tag_set = dataset.tag_sets.first()
    if tag_set is None:
        tag_set = TagSet.objects.create(name=dataset.name)
        dataset.tag_sets.add(tag_set)
    return tag_set


def _dataset_on(name, *tag_sets):
    """A local dataset row assigned the given tag sets."""
    dataset = Dataset.objects.create(name=name, storage_type=Dataset.LOCAL)
    dataset.tag_sets.set(tag_sets)
    return dataset


class AnnotationTagModelTests(TestCase):
    def setUp(self):
        self.tag_set = TagSet.objects.create(name="ppe")

    def _tag(self, **kwargs):
        defaults = {
            "tag_set": self.tag_set, "scope": AnnotationTag.FRAME,
            "name": "weather", "widget": AnnotationTag.RADIO, "choices": ["sun"],
            "classes": ["helmet"],
        }
        return AnnotationTag(**{**defaults, **kwargs})

    def test_a_name_colliding_with_a_drawing_control_is_rejected(self):
        with self.assertRaises(DjangoValidationError) as ctx:
            self._tag(name="bbox").clean()
        self.assertIn("name", ctx.exception.message_dict)

    def test_names_must_be_control_identifiers(self):
        for bad in ["", "2fast", "has space", "dot.ted"]:
            with self.assertRaises(DjangoValidationError, msg=bad):
                self._tag(name=bad).clean()
        self._tag(name="occlusion_level-2").clean()  # does not raise

    def test_choice_widgets_require_options_and_others_do_not(self):
        with self.assertRaises(DjangoValidationError):
            self._tag(widget=AnnotationTag.DROPDOWN, choices=[]).clean()
        self._tag(widget=AnnotationTag.RATING, choices=[], max_rating=3).clean()
        self._tag(widget=AnnotationTag.TEXT, choices=[]).clean()

    def test_every_tag_is_tied_to_a_class(self):
        with self.assertRaises(DjangoValidationError) as ctx:
            self._tag(classes=[]).clean()
        self.assertIn("classes", ctx.exception.message_dict)
        with self.assertRaises(DjangoValidationError):
            self._tag(classes=[" ", ""]).clean()

    def test_a_class_name_with_a_comma_is_rejected(self):
        # whenLabelValue is a comma-joined list, so "a,b" would read as two classes.
        with self.assertRaises(DjangoValidationError):
            self._tag(classes=["hard,hat"]).clean()

    def test_blank_and_duplicate_options_are_dropped_in_order(self):
        tag = self._tag(choices=["none", " low ", "", "none", "high"])
        self.assertEqual(tag.cleaned_choices(), ["none", "low", "high"])

    def test_to_spec_is_what_the_renderer_takes(self):
        tag = self._tag(name="occlusion", scope=AnnotationTag.REGION, choices=["none", "high"])
        self.assertIn('perRegion="true"', lsapi.tag_control_xml(tag.to_spec()))

    def test_tags_die_with_their_tag_set(self):
        self._tag().save()
        self.tag_set.delete()
        self.assertFalse(AnnotationTag.objects.exists())

    def test_a_tag_set_in_use_cannot_be_deleted(self):
        # A dataset losing its set silently would change the interface of every
        # project set up from then on.
        from django.db.models import ProtectedError

        _dataset_on("ds", self.tag_set)
        with self.assertRaises(ProtectedError):
            self.tag_set.delete()

    def test_a_dataset_without_a_set_asks_nothing(self):
        dataset = Dataset.objects.create(name="ds", storage_type=Dataset.LOCAL)
        self.assertEqual(datasets_svc.dataset_tag_specs(dataset), [])

    def test_datasets_sharing_a_set_ask_the_same_tags(self):
        self._tag().save()
        a = _dataset_on("a", self.tag_set)
        b = _dataset_on("b", self.tag_set)
        self.assertEqual(datasets_svc.dataset_tag_specs(a), datasets_svc.dataset_tag_specs(b))
        self.assertEqual([s["name"] for s in datasets_svc.dataset_tag_specs(a)], ["weather"])


class AnnotationTagFormTests(TestCase):
    """Reading the editor's POST back — indices, ordering, and all-or-nothing saves."""

    def setUp(self):
        self.tag_set = TagSet.objects.create(name="ppe")

    @staticmethod
    def _post(*rows) -> dict:
        post = {}
        for index, row in rows:
            for field, value in row.items():
                post[f"tag-{index}-{field}"] = value
        return post

    def test_rows_are_read_by_index_not_by_position(self):
        # Row 1 has no `required` key at all — an unchecked checkbox posts
        # nothing, which is exactly why the field names carry an index.
        rows = annotation_tags_svc.posted_rows(self._post(
            (0, {"scope": "frame", "name": "a", "widget": "radio", "choices": "x,y"}),
            (1, {"scope": "region", "name": "b", "widget": "radio", "choices": "p"}),
            (2, {"scope": "frame", "name": "c", "widget": "radio", "choices": "q", "required": "1"}),
        ))
        self.assertEqual([r["name"] for r in rows], ["a", "b", "c"])
        self.assertEqual([r["required"] for r in rows], [False, False, True])
        self.assertEqual(rows[0]["choices"], ["x", "y"])

    def test_a_widget_that_takes_no_options_stores_none(self):
        # The editor's Options box is hidden, not removed, for stars and free
        # text — and a hidden input still posts whatever it held before.
        rows = annotation_tags_svc.posted_rows(self._post(
            (0, {"scope": "region", "name": "severity", "widget": "rating",
                 "choices": "low,high", "max_rating": "5"}),
            (1, {"scope": "frame", "name": "notes", "widget": "text", "choices": "stale"}),
        ))
        self.assertEqual([r["choices"] for r in rows], [[], []])

    def test_order_counts_within_a_section_so_a_deleted_row_leaves_no_gap(self):
        rows = annotation_tags_svc.posted_rows(self._post(
            (0, {"scope": "frame", "name": "a", "widget": "radio", "choices": "x", "classes": "c"}),
            (5, {"scope": "region", "name": "b", "widget": "radio", "choices": "x", "classes": "c"}),
            (9, {"scope": "frame", "name": "c", "widget": "radio", "choices": "x", "classes": "c"}),
            (11, {"scope": "region", "name": "d", "widget": "radio", "choices": "x", "classes": "c"}),
        ))
        self.assertEqual([(r["name"], r["order"]) for r in rows],
                         [("a", 0), ("b", 0), ("c", 1), ("d", 1)])

    def test_a_row_left_blank_is_ignored_not_rejected(self):
        rows = annotation_tags_svc.posted_rows(self._post(
            (0, {"scope": "frame", "name": "a", "widget": "radio", "choices": "x", "classes": "c"}),
            (1, {"scope": "frame", "name": "  ", "widget": "radio", "choices": ""}),
        ))
        self.assertEqual([r["name"] for r in rows], ["a"])

    def test_classes_are_read_like_options(self):
        rows = annotation_tags_svc.posted_rows(self._post(
            (0, {"scope": "region", "name": "a", "widget": "radio", "choices": "x",
                 "classes": "helmet, vest\nhelmet"}),
        ))
        self.assertEqual(rows[0]["classes"], ["helmet", "vest"])

    def test_a_row_without_classes_saves_nothing(self):
        with self.assertRaises(DjangoValidationError):
            annotation_tags_svc.save_tags(self.tag_set, annotation_tags_svc.posted_rows(self._post(
                (0, {"scope": "frame", "name": "a", "widget": "radio", "choices": "x"}),
            )))
        self.assertFalse(self.tag_set.tags.exists())

    def test_options_split_on_commas_and_newlines_alike(self):
        self.assertEqual(
            annotation_tags_svc.split_choices("none, low\nmoderate\r\nhigh,,none"),
            ["none", "low", "moderate", "high"],
        )

    def test_save_replaces_the_whole_set(self):
        annotation_tags_svc.save_tags(self.tag_set, annotation_tags_svc.posted_rows(self._post(
            (0, {"scope": "frame", "name": "a", "widget": "radio", "choices": "x", "classes": "c"}),
            (1, {"scope": "frame", "name": "b", "widget": "radio", "choices": "x", "classes": "c"}),
        )))
        annotation_tags_svc.save_tags(self.tag_set, annotation_tags_svc.posted_rows(self._post(
            (0, {"scope": "frame", "name": "b", "widget": "radio", "choices": "x", "classes": "c"}),
        )))
        self.assertEqual([t.name for t in self.tag_set.tags.all()], ["b"])

    def test_one_bad_row_saves_nothing(self):
        annotation_tags_svc.save_tags(self.tag_set, annotation_tags_svc.posted_rows(self._post(
            (0, {"scope": "frame", "name": "keep", "widget": "radio", "choices": "x", "classes": "c"}),
        )))
        with self.assertRaises(DjangoValidationError):
            annotation_tags_svc.save_tags(self.tag_set, annotation_tags_svc.posted_rows(self._post(
                (0, {"scope": "frame", "name": "fine", "widget": "radio", "choices": "x", "classes": "c"}),
                (1, {"scope": "frame", "name": "bbox", "widget": "radio", "choices": "x", "classes": "c"}),
            )))
        # The pre-existing tag survived: nothing was deleted or written.
        self.assertEqual([t.name for t in self.tag_set.tags.all()], ["keep"])

    def test_two_rows_with_one_name_are_rejected(self):
        with self.assertRaises(DjangoValidationError):
            annotation_tags_svc.save_tags(self.tag_set, annotation_tags_svc.posted_rows(self._post(
                (0, {"scope": "frame", "name": "dup", "widget": "radio", "choices": "x", "classes": "c"}),
                (1, {"scope": "region", "name": "dup", "widget": "radio", "choices": "x", "classes": "c"}),
            )))
        self.assertFalse(self.tag_set.tags.exists())


class TagSetAdminTests(TestCase):
    """The tag sets' own admin page — where tags are built now."""

    def setUp(self):
        self.tag_set = TagSet.objects.create(name="ppe")
        User = get_user_model()
        User.objects.create_superuser(username="admin", email="a@example.com", password="pw")
        self.client.login(username="admin", password="pw")

    def _change_url(self):
        return reverse("admin:fleet_tagset_change", args=[self.tag_set.pk])

    def test_the_editor_renders_saved_tags_split_into_two_sections(self):
        AnnotationTag.objects.create(
            tag_set=self.tag_set, scope=AnnotationTag.FRAME, name="weather",
            widget=AnnotationTag.DROPDOWN, choices=["sun", "rain"])
        AnnotationTag.objects.create(
            tag_set=self.tag_set, scope=AnnotationTag.REGION, name="occlusion",
            widget=AnnotationTag.RADIO, choices=["none"])

        response = self.client.get(self._change_url())

        self.assertEqual(response.status_code, 200)
        self.assertEqual([r["name"] for r in response.context["frame_rows"]], ["weather"])
        self.assertEqual([r["name"] for r in response.context["region_rows"]], ["occlusion"])
        # Every row's field index is unique across both tables — they post as one list.
        indexes = [r["index"] for r in
                   response.context["frame_rows"] + response.context["region_rows"]]
        self.assertEqual(sorted(indexes), [0, 1])
        self.assertIn('perRegion="true"', response.context["tags_preview"])

    def test_adding_a_set_saves_its_tags(self):
        response = self.client.post(reverse("admin:fleet_tagset_add"), {
            "name": "warehouse", "description": "",
            "tag-0-scope": "region", "tag-0-name": "occlusion",
            "tag-0-widget": "dropdown", "tag-0-choices": "none, high",
            "tag-0-classes": "helmet, vest",
        })

        self.assertEqual(response.status_code, 302)
        tag = TagSet.objects.get(name="warehouse").tags.get()
        self.assertEqual((tag.name, tag.scope, tag.choices, tag.classes),
                         ("occlusion", "region", ["none", "high"], ["helmet", "vest"]))

    def test_saving_does_not_touch_projects_by_default(self):
        dataset = _dataset_on("ds", self.tag_set)
        Project.objects.create(annotator=Annotator.objects.create(username="ann"),
                               dataset=dataset, ls_project_id=7)

        with mock.patch("fleet.admin._queue") as queue:
            self.client.post(self._change_url(), {
                "name": "ppe", "description": "",
                "tag-0-scope": "frame", "tag-0-name": "weather",
                "tag-0-widget": "radio", "tag-0-choices": "sun",
                "tag-0-classes": "helmet",
            })

        self.assertEqual([t.name for t in self.tag_set.tags.all()], ["weather"])
        queue.return_value.enqueue.assert_not_called()

    def test_push_queues_one_job_per_dataset_using_the_set(self):
        annotator = Annotator.objects.create(username="ann")
        used = [_dataset_on(n, self.tag_set)
                for n in ("a", "b")]
        for dataset in used:
            Project.objects.create(annotator=annotator, dataset=dataset, ls_project_id=dataset.pk)
        other = Dataset.objects.create(name="other", storage_type=Dataset.LOCAL)
        Project.objects.create(annotator=annotator, dataset=other, ls_project_id=99)

        with mock.patch("fleet.admin._queue") as queue:
            self.client.post(self._change_url(), {
                "name": "ppe", "description": "", "push_existing": "1",
                "tag-0-scope": "frame", "tag-0-name": "weather",
                "tag-0-widget": "radio", "tag-0-choices": "sun",
                "tag-0-classes": "helmet",
            })

        enqueued = sorted(c.args[1] for c in queue.return_value.enqueue.call_args_list)
        self.assertEqual(enqueued, sorted(d.id for d in used))
        self.assertEqual(
            set(Project.objects.filter(dataset__in=used).values_list("last_status", flat=True)),
            {"queued"})
        self.assertNotEqual(Project.objects.get(dataset=other).last_status, "queued")

    def test_a_rejected_row_saves_nothing_and_redraws_what_was_typed(self):
        AnnotationTag.objects.create(
            tag_set=self.tag_set, scope=AnnotationTag.FRAME, name="keep",
            widget=AnnotationTag.RADIO, choices=["x"])

        response = self.client.post(self._change_url(), {
            "name": "renamed", "description": "",
            "tag-0-scope": "frame", "tag-0-name": "bbox",
            "tag-0-widget": "radio", "tag-0-choices": "sun",
            "tag-0-classes": "helmet",
        })

        self.assertEqual(response.status_code, 200)
        self.tag_set.refresh_from_db()
        self.assertEqual(self.tag_set.name, "ppe")  # the rename did not go through either
        self.assertEqual([t.name for t in self.tag_set.tags.all()], ["keep"])
        self.assertEqual([r["name"] for r in response.context["frame_rows"]], ["bbox"])
        self.assertIn("bbox", str(response.context["adminform"].form.non_field_errors()))

    def test_the_changelist_lists_each_sets_tags_and_datasets(self):
        AnnotationTag.objects.create(
            tag_set=self.tag_set, scope=AnnotationTag.REGION, name="occlusion",
            widget=AnnotationTag.RADIO, choices=["none"])
        _dataset_on("ds", self.tag_set)

        response = self.client.get(reverse("admin:fleet_tagset_changelist"))

        self.assertContains(response, "occlusion")
        self.assertContains(response, "ds")


class ApplyTagsToProjectsTests(TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.src = Path(self.tmp.name)
        fs = FleetSettings.load()
        fs.source_dir = str(self.src)
        fs.save()
        (self.src / "ds").mkdir()
        (self.src / "ds" / "classes.txt").write_text("# tools: bbox\nperson\n", encoding="utf-8")
        self.dataset = Dataset.objects.create(name="ds", storage_type=Dataset.LOCAL)
        AnnotationTag.objects.create(
            tag_set=_tag_set_for(self.dataset), scope=AnnotationTag.REGION, name="occlusion",
            widget=AnnotationTag.RADIO, choices=["none", "high"], classes=["person"])

    def tearDown(self):
        self.tmp.cleanup()

    def test_every_running_project_gets_the_new_config(self):
        for username, project_id in [("ann1", 11), ("ann2", 22)]:
            Project.objects.create(
                annotator=Annotator.objects.create(username=username),
                dataset=self.dataset, ls_project_id=project_id)

        with mock.patch.object(lsapi, "container_running", return_value=True), \
                mock.patch.object(lsapi, "update_project_label_config") as patch_config:
            results = datasets_svc.apply_tags_to_projects(self.dataset)

        self.assertEqual([r["status"] for r in results], ["updated", "updated"])
        self.assertEqual(sorted(c.kwargs["project_id"] for c in patch_config.call_args_list), [11, 22])
        sent = patch_config.call_args_list[0].kwargs["label_config"]
        self.assertIn(
            '<Choices name="occlusion" toName="image" perRegion="true" whenLabelValue="person"',
            sent)

    def test_a_set_that_no_longer_fits_pushes_nothing_and_says_so(self):
        # Editing the set to need a class this dataset can't draw must not
        # reach its projects — and they must not sit on "queued" forever.
        AnnotationTag.objects.filter(name="occlusion").update(classes=["helmet"])
        Project.objects.create(
            annotator=Annotator.objects.create(username="ann"),
            dataset=self.dataset, ls_project_id=11, last_status="queued")

        with mock.patch.object(lsapi, "update_project_label_config") as patch_config, \
                self.assertRaises(RuntimeError):
            jobs.apply_dataset_tags(self.dataset.id)

        patch_config.assert_not_called()
        project = Project.objects.get()
        self.assertEqual(project.last_status, "error")
        self.assertIn("helmet", project.last_error)

    def test_one_annotator_being_down_does_not_stop_the_others(self):
        up = Annotator.objects.create(username="up")
        down = Annotator.objects.create(username="down")
        Project.objects.create(annotator=up, dataset=self.dataset, ls_project_id=11)
        Project.objects.create(annotator=down, dataset=self.dataset, ls_project_id=22)

        with mock.patch.object(
            lsapi, "container_running",
            side_effect=lambda name: name == up.container_name,
        ), mock.patch.object(lsapi, "update_project_label_config") as patch_config:
            results = datasets_svc.apply_tags_to_projects(self.dataset)

        by_user = {r["username"]: r["status"] for r in results}
        self.assertEqual(by_user["up"], "updated")
        self.assertIn("skipped", by_user["down"])
        self.assertEqual(len(patch_config.call_args_list), 1)

    def test_a_rejected_config_is_recorded_on_that_project_only(self):
        import requests as requests_lib

        Project.objects.create(
            annotator=Annotator.objects.create(username="ann"),
            dataset=self.dataset, ls_project_id=11)

        with mock.patch.object(lsapi, "container_running", return_value=True), \
                mock.patch.object(lsapi, "update_project_label_config",
                                  side_effect=requests_lib.HTTPError("400 bad config")):
            results = jobs.apply_dataset_tags(self.dataset.id)

        self.assertIn("failed", results["projects"][0]["status"])
        project = Project.objects.get()
        self.assertEqual(project.last_status, "error")
        self.assertIn("400 bad config", project.last_error)


class SetupDatasetTagsTests(TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        src = Path(self.tmp.name)
        fs = FleetSettings.load()
        fs.source_dir = str(src)
        fs.save()
        (src / "ds").mkdir()
        (src / "ds" / "classes.txt").write_text("person\nhelmet\n", encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def _setup(self, dataset):
        annotator = Annotator.objects.create(username="ann")
        with mock.patch.object(lsapi, "container_running", return_value=True), \
                mock.patch.object(datasets_svc, "detect_labels", return_value=False), \
                mock.patch.object(datasets_svc, "register_webhook", return_value=("exists", 1)), \
                mock.patch.object(lsapi, "create_dataset_project", return_value={
                    "project_id": 1, "num_tasks": 0, "num_predictions": 0, "skipped": False,
                }) as create:
            datasets_svc.setup_dataset(dataset, [annotator])
        return create

    def test_setups_against_one_label_studio_take_turns(self):
        # LS runs on SQLite: concurrent POST /api/projects left empty duplicates.
        # (Exercises the lock directly — worker threads can't share this
        # test's open transaction.)
        import threading
        import time

        annotator = Annotator(username="ann")
        other = Annotator(username="other")
        active, peaks = {}, {}
        guard = threading.Lock()

        def hold(who):
            with datasets_svc.ls_write_lock(who):
                with guard:
                    active[who.username] = active.get(who.username, 0) + 1
                    peaks[who.username] = max(peaks.get(who.username, 0), active[who.username])
                time.sleep(0.2)
                with guard:
                    active[who.username] -= 1

        threads = [threading.Thread(target=hold, args=(a,))
                   for a in (annotator, annotator, annotator, other)]
        started = time.monotonic()
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)

        self.assertEqual(peaks, {"ann": 1, "other": 1})
        # Three turns on one instance; the other annotator didn't queue behind them.
        self.assertGreaterEqual(time.monotonic() - started, 0.6)

    def test_a_tag_tied_to_a_missing_class_refuses_to_set_up(self):
        dataset = Dataset.objects.create(name="ds", storage_type=Dataset.LOCAL)
        AnnotationTag.objects.create(
            tag_set=_tag_set_for(dataset), scope=AnnotationTag.REGION, name="colour",
            widget=AnnotationTag.RADIO, choices=["red"], classes=["helmet", "vest"])

        with self.assertRaisesMessage(RuntimeError, "vest"):
            self._setup(dataset)
        self.assertFalse(Project.objects.exists())

    def test_tags_from_every_set_are_carried(self):
        dataset = Dataset.objects.create(name="ds", storage_type=Dataset.LOCAL)
        weapons, ppe = TagSet.objects.create(name="weapons"), TagSet.objects.create(name="ppe")
        dataset.tag_sets.set([weapons, ppe])
        AnnotationTag.objects.create(
            tag_set=weapons, scope=AnnotationTag.REGION, name="profile",
            widget=AnnotationTag.RADIO, choices=["front"], classes=["person"])
        AnnotationTag.objects.create(
            tag_set=ppe, scope=AnnotationTag.REGION, name="colour",
            widget=AnnotationTag.RADIO, choices=["red"], classes=["helmet"])

        create = self._setup(dataset)

        self.assertEqual(sorted(t["name"] for t in create.call_args.kwargs["tags"]),
                         ["colour", "profile"])

    def test_project_creation_carries_the_datasets_tags(self):
        dataset = Dataset.objects.create(name="ds", storage_type=Dataset.LOCAL)
        AnnotationTag.objects.create(
            tag_set=_tag_set_for(dataset), scope=AnnotationTag.FRAME, name="weather",
            widget=AnnotationTag.DROPDOWN, choices=["sun"], classes=["person"])
        annotator = Annotator.objects.create(username="ann")

        with mock.patch.object(lsapi, "require_path"), \
                mock.patch.object(lsapi, "container_running", return_value=True), \
                mock.patch.object(datasets_svc, "detect_labels", return_value=False), \
                mock.patch.object(datasets_svc, "register_webhook", return_value=("exists", 1)), \
                mock.patch.object(lsapi, "create_dataset_project", return_value={
                    "project_id": 1, "num_tasks": 0, "num_predictions": 0, "skipped": False,
                }) as create:
            datasets_svc.setup_dataset(dataset, [annotator])

        self.assertEqual(create.call_args.kwargs["tags"], [{
            "scope": "frame", "name": "weather", "widget": "dropdown",
            "choices": ["sun"], "max_rating": 5, "required": False,
            "classes": ["person"],
        }])


class SetupWithTagSetPickerTests(TestCase):
    """The tag-set picker carried by the two project-setup actions.

    Setup is where the tags matter: a project's labeling interface is fixed
    when the project is created, so these actions confirm first, and the
    confirmation is where the dataset's tag sets are chosen — and checked
    against its classes.txt before anything is queued.
    """

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.src = Path(self.tmp.name)
        fs = FleetSettings.load()
        fs.source_dir = str(self.src)
        fs.save()
        for name in ("ds", "other"):
            (self.src / name).mkdir()
            (self.src / name / "classes.txt").write_text(
                "gun\nhelmet\nvest\n", encoding="utf-8")

        self.dataset = Dataset.objects.create(name="ds", storage_type=Dataset.LOCAL)
        self.annotator = Annotator.objects.create(username="ann")
        self.ppe = TagSet.objects.create(name="ppe")
        AnnotationTag.objects.create(
            tag_set=self.ppe, scope=AnnotationTag.REGION, name="occlusion",
            widget=AnnotationTag.RADIO, choices=["none", "high"], classes=["helmet", "vest"])
        self.weapons = TagSet.objects.create(name="weapons")
        AnnotationTag.objects.create(
            tag_set=self.weapons, scope=AnnotationTag.REGION, name="profile",
            widget=AnnotationTag.RADIO, choices=["front", "side"], classes=["gun"])
        User = get_user_model()
        User.objects.create_superuser(username="admin", email="a@example.com", password="pw")
        self.client.login(username="admin", password="pw")

    def tearDown(self):
        self.tmp.cleanup()

    def _post(self, action, datasets=None, extra=None):
        payload = {
            "action": action,
            "index": "0",
            "_selected_action": [str(d.pk) for d in (datasets or [self.dataset])],
        }
        payload.update(extra or {})
        return self.client.post(reverse("admin:fleet_dataset_changelist"), payload)

    def _apply(self, *tag_sets, action="setup_for_all_active", datasets=None, **extra):
        return self._post(action, datasets=datasets, extra={
            "apply": "1", "tag_set_mode": "assign",
            "tag_sets": [str(t.pk) for t in tag_sets], **extra,
        })

    def _sets(self, dataset):
        return sorted(t.name for t in dataset.tag_sets.all())

    # --- set up for all active annotators -------------------------------

    def test_setup_confirms_with_the_picker_instead_of_queueing_straight_off(self):
        self.dataset.tag_sets.set([self.ppe, self.weapons])

        with mock.patch("fleet.admin._queue") as queue:
            response = self._post("setup_for_all_active")

        self.assertEqual(response.status_code, 200)
        queue.return_value.enqueue.assert_not_called()
        self.assertEqual([t.name for t in response.context["tag_sets"]], ["ppe", "weapons"])
        # Preselects what the dataset already has, and shows its classes.
        self.assertEqual(sorted(response.context["chosen_tag_sets"]),
                         sorted([str(self.ppe.pk), str(self.weapons.pk)]))
        self.assertEqual(response.context["dataset_rows"][0]["classes"], ["gun", "helmet", "vest"])

    def test_a_dataset_without_a_set_preselects_no_tags(self):
        response = self._post("setup_for_all_active")
        self.assertEqual(response.context["chosen_tag_sets"], [])
        self.assertFalse(response.context["offer_keep"])

    def test_applying_assigns_several_sets_and_queues_one_job_per_annotator(self):
        second = Annotator.objects.create(username="ann2")

        with mock.patch("fleet.admin._queue") as queue:
            self._apply(self.ppe, self.weapons)

        self.assertEqual(self._sets(self.dataset), ["ppe", "weapons"])
        queued = [c.args for c in queue.return_value.enqueue.call_args_list]
        self.assertEqual(sorted(queued, key=lambda a: a[2]), [
            (jobs.setup_project, self.dataset.id, self.annotator.id),
            (jobs.setup_project, self.dataset.id, second.id),
        ])

    def test_a_tag_tied_to_a_class_missing_from_classes_txt_sets_nothing_up(self):
        (self.src / "ds" / "classes.txt").write_text("gun\n", encoding="utf-8")

        with mock.patch("fleet.admin._queue") as queue:
            response = self._apply(self.ppe, self.weapons)

        self.assertEqual(response.status_code, 200)
        queue.return_value.enqueue.assert_not_called()
        self.assertEqual(self._sets(self.dataset), [])  # not assigned either
        problems = response.context["dataset_rows"][0]["problems"]
        self.assertEqual(len(problems), 1)
        self.assertIn("helmet, vest", problems[0])
        # The redraw keeps the ticks, so fixing classes.txt costs one click.
        self.assertEqual(sorted(response.context["chosen_tag_sets"]),
                         sorted([str(self.ppe.pk), str(self.weapons.pk)]))

    def test_two_sets_with_a_tag_of_the_same_name_are_refused(self):
        AnnotationTag.objects.create(
            tag_set=self.weapons, scope=AnnotationTag.FRAME, name="occlusion",
            widget=AnnotationTag.RADIO, choices=["x"], classes=["gun"])

        with mock.patch("fleet.admin._queue") as queue:
            response = self._apply(self.ppe, self.weapons)

        queue.return_value.enqueue.assert_not_called()
        self.assertIn("occlusion", response.context["dataset_rows"][0]["problems"][0])

    def test_keep_mode_still_checks_the_datasets_own_sets(self):
        # classes.txt can change after a set was assigned (e.g. re-extracted).
        self.dataset.tag_sets.set([self.ppe])
        other = _dataset_on("other", self.weapons)
        (self.src / "ds" / "classes.txt").write_text("gun\n", encoding="utf-8")

        with mock.patch("fleet.admin._queue") as queue:
            self._post("setup_for_all_active", datasets=[self.dataset, other],
                       extra={"apply": "1", "tag_set_mode": "keep"})

        queue.return_value.enqueue.assert_not_called()

    def test_choosing_no_sets_clears_them(self):
        self.dataset.tag_sets.set([self.ppe])

        with mock.patch("fleet.admin._queue") as queue:
            self._apply()

        self.assertEqual(self._sets(self.dataset), [])
        self.assertEqual(len(queue.return_value.enqueue.call_args_list), 1)
        self.assertTrue(TagSet.objects.filter(pk=self.ppe.pk).exists())  # the set itself stays

    def test_an_unknown_set_sets_nothing_up(self):
        with mock.patch("fleet.admin._queue") as queue:
            response = self._post("setup_for_all_active", extra={
                "apply": "1", "tag_set_mode": "assign", "tag_sets": ["999999"]})

        self.assertEqual(response.status_code, 200)
        queue.return_value.enqueue.assert_not_called()
        self.assertEqual(self._sets(self.dataset), [])

    def test_setup_can_also_push_onto_projects_that_already_exist(self):
        Project.objects.create(
            annotator=self.annotator, dataset=self.dataset, ls_project_id=7)

        with mock.patch("fleet.admin._queue") as queue:
            self._apply(self.ppe, push_existing="1")

        queued = [c.args[0] for c in queue.return_value.enqueue.call_args_list]
        self.assertIn(jobs.apply_dataset_tags, queued)
        self.assertIn(jobs.setup_project, queued)

    def test_several_datasets_on_different_sets_default_to_keeping_them(self):
        self.dataset.tag_sets.set([self.ppe])
        other = _dataset_on("other", self.weapons)

        response = self._post("setup_for_all_active", datasets=[self.dataset, other])
        self.assertTrue(response.context["offer_keep"])
        self.assertEqual(response.context["tag_set_mode"], "keep")

        with mock.patch("fleet.admin._queue") as queue:
            self._post("setup_for_all_active", datasets=[self.dataset, other],
                       extra={"apply": "1", "tag_set_mode": "keep",
                              "tag_sets": [str(self.weapons.pk)]})

        self.assertEqual(len(queue.return_value.enqueue.call_args_list), 2)
        self.assertEqual((self._sets(self.dataset), self._sets(other)), (["ppe"], ["weapons"]))

    def test_several_datasets_can_all_be_given_the_same_sets(self):
        other = Dataset.objects.create(name="other", storage_type=Dataset.LOCAL)

        with mock.patch("fleet.admin._queue"):
            self._apply(self.ppe, self.weapons, datasets=[self.dataset, other])

        self.assertEqual((self._sets(self.dataset), self._sets(other)),
                         (["ppe", "weapons"], ["ppe", "weapons"]))

    def test_no_active_annotators_stops_before_the_picker(self):
        self.annotator.status = Annotator.RETIRED
        self.annotator.save()
        response = self._post("setup_for_all_active")
        self.assertEqual(response.status_code, 302)

    # --- set up + sync for one annotator --------------------------------

    def test_setup_sync_assigns_the_sets_then_queues_for_the_chosen_annotator(self):
        with mock.patch("fleet.admin._queue") as queue:
            self._apply(self.ppe, action="setup_sync_one_annotator",
                        annotator=str(self.annotator.pk))

        self.assertEqual(self._sets(self.dataset), ["ppe"])
        self.assertEqual(
            [c.args for c in queue.return_value.enqueue.call_args_list],
            [(jobs.setup_and_sync_project, self.dataset.id, self.annotator.id)],
        )

    def test_setup_sync_with_a_failed_check_queues_nothing_and_keeps_the_annotator(self):
        (self.src / "ds" / "classes.txt").write_text("gun\n", encoding="utf-8")

        with mock.patch("fleet.admin._queue") as queue:
            response = self._apply(self.ppe, action="setup_sync_one_annotator",
                                   annotator=str(self.annotator.pk))

        queue.return_value.enqueue.assert_not_called()
        # The redraw remembers the annotator, so the error costs only the fix.
        self.assertEqual(response.context["chosen_annotator"], str(self.annotator.pk))

    def test_setup_sync_still_refuses_without_an_annotator(self):
        with mock.patch("fleet.admin._queue") as queue:
            response = self._apply(self.ppe, action="setup_sync_one_annotator")

        self.assertEqual(response.status_code, 302)
        queue.return_value.enqueue.assert_not_called()
        self.assertEqual(self._sets(self.dataset), [])

    # --- the dataset's own form ----------------------------------------

    def test_the_dataset_form_offers_the_tag_sets(self):
        response = self.client.get(
            reverse("admin:fleet_dataset_change", args=[self.dataset.pk]))
        self.assertEqual(response.status_code, 200)
        field = response.context["adminform"].form.fields["tag_sets"]
        self.assertEqual(list(field.queryset), [self.ppe, self.weapons])

    def test_the_dataset_form_checks_the_sets_against_classes_txt(self):
        (self.src / "ds" / "classes.txt").write_text("gun\n", encoding="utf-8")
        url = reverse("admin:fleet_dataset_change", args=[self.dataset.pk])

        response = self.client.post(url, {
            "name": "ds", "storage_type": Dataset.LOCAL, "storage_root": "",
            "tag_sets": [str(self.ppe.pk), str(self.weapons.pk)],
        })

        self.assertEqual(response.status_code, 200)
        self.assertIn("helmet", str(response.context["adminform"].form.errors["tag_sets"]))
        self.assertEqual(self._sets(self.dataset), [])

        response = self.client.post(url, {
            "name": "ds", "storage_type": Dataset.LOCAL, "storage_root": "",
            "tag_sets": [str(self.weapons.pk)],
        })
        self.assertEqual(response.status_code, 302)
        self.assertEqual(self._sets(self.dataset), ["weapons"])


class TagProblemsTests(TestCase):
    """``datasets.tag_problems`` — the check every setup path runs first."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        src = Path(self.tmp.name)
        fs = FleetSettings.load()
        fs.source_dir = str(src)
        fs.save()
        (src / "ds").mkdir()
        (src / "ds" / "classes.txt").write_text("# tools: bbox\ngun\nhelmet\n", encoding="utf-8")
        self.dataset = Dataset.objects.create(name="ds", storage_type=Dataset.LOCAL)
        self.ppe = TagSet.objects.create(name="ppe")

    def tearDown(self):
        self.tmp.cleanup()

    def _tag(self, tag_set, name, classes):
        return AnnotationTag.objects.create(
            tag_set=tag_set, scope=AnnotationTag.REGION, name=name,
            widget=AnnotationTag.RADIO, choices=["x"], classes=classes)

    def test_no_sets_is_fine_even_without_classes_txt(self):
        missing = Dataset.objects.create(name="nowhere", storage_type=Dataset.LOCAL)
        self.assertEqual(datasets_svc.tag_problems(missing), [])

    def test_classes_all_present_is_fine(self):
        self._tag(self.ppe, "colour", ["helmet"])
        self.assertEqual(datasets_svc.tag_problems(self.dataset, [self.ppe]), [])

    def test_each_missing_class_is_named(self):
        self._tag(self.ppe, "colour", ["helmet", "vest", "no_vest"])
        [problem] = datasets_svc.tag_problems(self.dataset, [self.ppe])
        self.assertIn("ppe → colour", problem)
        self.assertIn("vest, no_vest", problem)

    def test_a_tag_with_no_classes_is_flagged(self):
        # Tags saved before classes existed come out of the migration empty.
        self._tag(self.ppe, "colour", [])
        [problem] = datasets_svc.tag_problems(self.dataset, [self.ppe])
        self.assertIn("not tied to any class", problem)

    def test_defaults_to_the_datasets_own_sets(self):
        self._tag(self.ppe, "colour", ["vest"])
        self.assertEqual(datasets_svc.tag_problems(self.dataset), [])
        self.dataset.tag_sets.add(self.ppe)
        self.assertEqual(len(datasets_svc.tag_problems(self.dataset)), 1)

    def test_an_unreadable_classes_txt_is_a_problem_once_sets_are_asked_for(self):
        self._tag(self.ppe, "colour", ["helmet"])
        missing = Dataset.objects.create(name="nowhere", storage_type=Dataset.LOCAL)
        [problem] = datasets_svc.tag_problems(missing, [self.ppe])
        self.assertIn("classes.txt", problem)


class ProjectTitleTests(TestCase):
    def test_short_title_is_unchanged(self):
        self.assertEqual(project_title("people", "annotator_a"), "people — annotator_a")

    def test_long_title_fits_label_studio_limit(self):
        # 51 chars untrimmed: LS answered setup with a 400 on the title length.
        title = project_title("weapons_web_scenes_outdoor_fisheye_gun_test", "annotator_a")
        self.assertLessEqual(len(title), 50)
        self.assertTrue(title.endswith(" — annotator_a"))

    def test_long_names_sharing_a_prefix_stay_distinct(self):
        a = project_title("weapons_web_scenes_outdoor_fisheye_gun_test_a", "annotator_a")
        b = project_title("weapons_web_scenes_outdoor_fisheye_gun_test_b", "annotator_a")
        self.assertNotEqual(a, b)

    def test_long_username_still_fits(self):
        title = project_title("weapons_web_scenes", "a_very_long_annotator_username_" * 2)
        self.assertLessEqual(len(title), 50)
        self.assertTrue(title.startswith("weapons_web_scenes"))

    def test_long_usernames_sharing_a_prefix_stay_distinct(self):
        a = project_title("people", "x" * 60 + "a")
        b = project_title("people", "x" * 60 + "b")
        self.assertNotEqual(a, b)
        self.assertLessEqual(len(a), 50)
