"""Source labels replaced by a promote are kept, listed and restorable."""

import json
import tempfile
from pathlib import Path

from django.contrib.auth import get_user_model
from django.test import TestCase
from django.urls import reverse

from fleet.models import Annotator, Dataset, FleetSettings
from fleet.reconcile import tag_values
from fleet.services import datasets as datasets_svc
from fleet.services import label_backups


class LabelBackupTests(TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.src = root / "source"
        self.tgt = root / "target"
        self.labels = self.src / "ds" / "labels"
        self.labels.mkdir(parents=True)
        (self.src / "ds" / "classes.txt").write_text("# tools: bbox\nperson\n", encoding="utf-8")
        self.tgt.mkdir()
        fs = FleetSettings.load()
        fs.source_dir = str(self.src)
        fs.target_dir = str(self.tgt)
        fs.save()
        self.dataset = Dataset.objects.create(name="ds", storage_type=Dataset.LOCAL)

    def tearDown(self):
        self.tmp.cleanup()

    def _original_labels(self):
        (self.labels / "a.txt").write_text("0 0.1 0.1 0.1 0.1\n", encoding="utf-8")
        (self.labels / "only_old.txt").write_text("0 0.2 0.2 0.1 0.1\n", encoding="utf-8")
        (self.labels / "split").mkdir()
        (self.labels / "split" / "b.txt").write_text("0 0.3 0.3 0.1 0.1\n", encoding="utf-8")
        tag_values.tags_path(self.labels).write_text(json.dumps({"version": 1, "images": {}}),
                                                     encoding="utf-8")
        # Another tool's backups inside labels/ are not labels.
        (self.labels / ".quality_fix_backups").mkdir()
        (self.labels / ".quality_fix_backups" / "x.txt").write_text("", encoding="utf-8")

    def _promote_annotator(self):
        annotator = Annotator.objects.create(username="ann1", token="t")
        directory = self.tgt / "ds" / "ann1"
        directory.mkdir(parents=True)
        (directory / "a.txt").write_text("0 0.9 0.9 0.1 0.1\n", encoding="utf-8")
        return datasets_svc.promote_annotator_labels(self.dataset, annotator)

    def test_promote_snapshots_the_labels_it_replaces(self):
        self._original_labels()

        result = self._promote_annotator()

        [backup] = label_backups.list_backups(self.dataset)
        self.assertEqual(result["backup"], backup["id"])
        self.assertEqual(backup["reason"], "before promoting ann1")
        self.assertEqual(backup["label_files"], 3)
        self.assertTrue(backup["has_tags"])
        self.assertEqual((backup["path"] / "a.txt").read_text(), "0 0.1 0.1 0.1 0.1\n")
        self.assertTrue((backup["path"] / "split" / "b.txt").exists())
        self.assertFalse((backup["path"] / ".quality_fix_backups").exists())

    def test_promote_into_an_unlabeled_dataset_takes_no_backup(self):
        result = self._promote_annotator()

        self.assertEqual(result["backup"], "")
        self.assertEqual(label_backups.list_backups(self.dataset), [])

    def test_restore_brings_back_the_exact_earlier_labels_and_keeps_the_current(self):
        self._original_labels()
        backup_id = self._promote_annotator()["backup"]

        result = label_backups.restore(self.dataset, backup_id)

        self.assertEqual((self.labels / "a.txt").read_text(), "0 0.1 0.1 0.1 0.1\n")
        self.assertTrue((self.labels / "only_old.txt").exists())
        self.assertTrue((self.labels / "split" / "b.txt").exists())
        self.assertTrue(tag_values.tags_path(self.labels).exists())
        self.assertTrue((self.labels / ".quality_fix_backups" / "x.txt").exists())
        # The promoted labels it replaced are now a backup of their own.
        saved = next(b for b in label_backups.list_backups(self.dataset)
                     if b["id"] == result["saved_current"])
        self.assertEqual((saved["path"] / "a.txt").read_text(), "0 0.9 0.9 0.1 0.1\n")
        self.assertFalse(tag_values.tags_path(saved["path"]).exists())

    def test_restore_drops_labels_the_backup_does_not_have(self):
        (self.labels / "a.txt").write_text("0 0.1 0.1 0.1 0.1\n", encoding="utf-8")
        backup = label_backups.snapshot(self.dataset, "manual")
        (self.labels / "added_later.txt").write_text("", encoding="utf-8")

        label_backups.restore(self.dataset, backup["id"])

        self.assertFalse((self.labels / "added_later.txt").exists())

    def test_legacy_trainer_backup_folders_are_listed_and_restorable(self):
        legacy = self.src / "ds" / label_backups.BACKUPS_SUBDIR / "eval-3"
        legacy.mkdir(parents=True)
        (legacy / "a.txt").write_text("0 0.4 0.4 0.1 0.1\n", encoding="utf-8")

        [backup] = label_backups.list_backups(self.dataset)
        self.assertEqual(backup["id"], "eval-3")
        label_backups.restore(self.dataset, "eval-3")

        self.assertEqual((self.labels / "a.txt").read_text(), "0 0.4 0.4 0.1 0.1\n")

    def test_unknown_backup_id_cannot_reach_outside_the_backups_folder(self):
        with self.assertRaises(FileNotFoundError):
            label_backups.restore(self.dataset, "../labels")

    def test_admin_page_lists_and_restores(self):
        self._original_labels()
        backup_id = self._promote_annotator()["backup"]
        user = get_user_model().objects.create_superuser("admin", "a@example.com", "pw")
        self.client.force_login(user)
        url = reverse("admin:fleet_dataset_label_backups", args=[self.dataset.pk])

        page = self.client.get(url)
        self.assertContains(page, backup_id)
        self.assertContains(page, "Restore as source labels")

        self.client.post(url, {"backup": backup_id})
        self.assertEqual((self.labels / "a.txt").read_text(), "0 0.1 0.1 0.1 0.1\n")
