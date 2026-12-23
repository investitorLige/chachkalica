"""The local-quality pass: measured off a match table, joined back by row and position."""

import json
import tempfile
from pathlib import Path

import cv2
import numpy as np
from django.test import TestCase

from fleet.models import Dataset, FleetSettings
from training.services import local_quality, tag_analytics
from training.services import tag_images
from training.tests_box_geometry import _load, _table


class LocalQualityPassTests(TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        self.source = root / "source"
        self.images = self.source / "ds1" / "images"
        self.images.mkdir(parents=True)
        self.labels = root / "labels"
        self.labels.mkdir()
        fs = FleetSettings.load()
        fs.source_dir = str(self.source)
        fs.target_dir = str(root / "target")
        fs.save()
        Dataset.objects.create(name="ds1")
        tag_images._lookups.clear()

        frame = np.full((200, 200, 3), 30, dtype=np.uint8)
        frame[40:80, 40:80] = 220                  # a bright object
        frame[120:160, 120:160] = 34               # a dark one on dark
        cv2.imwrite(str(self.images / "img0.jpg"), frame)
        self.table = _load(_table([[40, 40, 80, 80], [120, 120, 160, 160], [10, 10, 13, 13]],
                                  [0, 0, 0], [(200, 200)]))

    def tearDown(self):
        self._tmp.cleanup()
        tag_images._lookups.clear()

    def test_the_pass_measures_every_positioned_box_and_the_join_reads_it_back(self):
        summary = local_quality.measure_table(self.table, "ds1", self.labels)
        document = local_quality.load(self.labels)

        joined = local_quality.join(self.table, document)
        contrast, valid = joined["columns"]["luminance difference"]

        self.assertEqual(summary["boxes"], 3)
        self.assertEqual(list(valid), [True, True, False])
        self.assertGreater(contrast[0], contrast[1] + 100)
        # The 3x3 box is too small to measure: an observation, not a gap.
        self.assertEqual(list(joined["too_small"]), [False, False, True])

    def test_a_box_moved_since_the_pass_is_dropped_rather_than_misattributed(self):
        local_quality.measure_table(self.table, "ds1", self.labels)
        document = local_quality.load(self.labels)
        moved = _load(_table([[40, 40, 80, 80], [0, 0, 40, 40], [10, 10, 13, 13]],
                             [0, 0, 0], [(200, 200)]))

        joined = local_quality.join(moved, document)

        self.assertEqual(joined["drifted"], 1)
        self.assertFalse(joined["columns"]["luminance difference"][1][1])

    def test_the_measures_become_box_tags(self):
        local_quality.measure_table(self.table, "ds1", self.labels)

        index = tag_analytics.build_tag_index(
            self.table, {}, local_quality=local_quality.load(self.labels))
        by_name = {definition.name: definition for definition in index.tags}

        tag = by_name[local_quality.tag_name("local contrast")]
        self.assertIsNotNone(tag.raw)
        self.assertEqual(tag.group, "box visibility")
        self.assertIn((tag.name, local_quality.TOO_SMALL), index.gt_masks)

    def test_without_a_pass_each_measure_says_how_to_get_it(self):
        index = tag_analytics.build_tag_index(self.table, {})
        tag = {d.name: d for d in index.tags}[local_quality.tag_name("local contrast")]

        self.assertEqual(tag.status, "unavailable")
        self.assertIn("Measure local quality", tag.status_detail)
