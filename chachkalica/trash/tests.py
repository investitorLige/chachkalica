import json
import shutil
import tempfile
from datetime import timedelta
from pathlib import Path
from unittest import mock

from django.contrib import admin
from django.contrib.auth import get_user_model
from django.test import TestCase, override_settings
from django.utils import timezone

from fleet.models import Annotator, Dataset, FleetSettings
from trash import registry, services
from trash.models import TrashItem


class TrashTestBase(TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.data = self.tmp / "data"
        (self.data / "source").mkdir(parents=True)
        (self.data / "target").mkdir(parents=True)
        fs = FleetSettings.load()
        fs.source_dir, fs.target_dir = str(self.data / "source"), str(self.data / "target")
        fs.save()
        override = override_settings(TRASH_DATA_ROOT=str(self.data), TRASH_DIR=str(self.data / ".trash"))
        override.enable()
        self.addCleanup(override.disable)
        sched = mock.patch("trash.services.schedule_purge")
        self.scheduled = sched.start()
        self.addCleanup(sched.stop)
        self.user = get_user_model().objects.create_superuser("root", "r@example.com", "pw")
        self.client.force_login(self.user)

    def make_dataset(self, name="cars", files=3):
        src = self.data / "source" / name
        (src / "images").mkdir(parents=True)
        for i in range(files):
            (src / "images" / f"{i}.jpg").write_bytes(b"x" * 100)
        (self.data / "target" / name / "alice").mkdir(parents=True)
        return Dataset.objects.create(name=name), src

    def post_action(self, action, ids, fields):
        return self.client.post("/api/r/fleet/dataset/action",
                                data={"action": action, "ids": ids, "fields": fields},
                                content_type="application/json").json()


class TrashFlowTests(TrashTestBase):
    def test_action_is_offered_only_where_rows_own_files(self):
        from admin_sections.sites import section_site

        rf = self.client.get("/api/r/fleet/dataset/").wsgi_request
        for site in (admin.site, section_site):
            self.assertIn(registry.ACTION_NAME, site._registry[Dataset].get_actions(rf))
            self.assertNotIn(registry.ACTION_NAME, site._registry[Annotator].get_actions(rf))

    def test_delete_with_files_moves_both_folders_and_deletes_the_row(self):
        ds, src = self.make_dataset()
        with self.captureOnCommitCallbacks(execute=True):
            out = self.post_action("delete_with_files", [ds.pk], [["apply", "1"]])
        self.assertTrue(out["ok"], out)
        self.assertFalse(Dataset.objects.filter(pk=ds.pk).exists())
        self.assertFalse(src.exists())
        self.assertFalse((self.data / "target" / "cars").exists())
        items = list(TrashItem.objects.order_by("original_path"))
        self.assertEqual([Path(i.original_path).parent.name for i in items], ["source", "target"])
        self.assertTrue(all(Path(i.trash_path).exists() for i in items))
        self.assertEqual(items[0].size_bytes, 300)
        self.assertEqual((items[0].purge_after - items[0].trashed_at).days, 7)
        self.scheduled.assert_called_once()

    def test_restore_puts_files_back(self):
        ds, src = self.make_dataset()
        self.post_action("delete_with_files", [ds.pk], [["apply", "1"]])
        for item in TrashItem.objects.all():
            self.assertIsNone(services.restore(item))
        self.assertEqual(len(list((src / "images").iterdir())), 3)
        self.assertEqual(set(TrashItem.objects.values_list("state", flat=True)), {TrashItem.RESTORED})

    def test_purge_expired_only_removes_overdue_items(self):
        ds, _ = self.make_dataset()
        self.post_action("delete_with_files", [ds.pk], [["apply", "1"]])
        self.assertEqual(services.purge_expired()["purged"], 0)
        out = services.purge_expired(now=timezone.now() + timedelta(days=8))
        self.assertEqual(out, {"purged": 2, "failed": 0})
        for item in TrashItem.objects.all():
            self.assertEqual(item.state, TrashItem.PURGED)
            self.assertFalse(Path(item.trash_path).exists())

    def test_folder_shared_with_a_surviving_row_is_left_in_place(self):
        ds, src = self.make_dataset()
        other = Dataset.objects.create(name="cars")
        plan = self.client.post("/api/r/fleet/dataset/delete-plan", data={"ids": [ds.pk]},
                                content_type="application/json").json()
        self.assertEqual(plan["trash"]["items"], [])
        self.assertIn(f"#{other.pk}", plan["trash"]["skipped"][0]["reason"])
        self.post_action("delete_with_files", [ds.pk], [["apply", "1"]])
        self.assertTrue(src.exists())
        # Deleting both rows together does take the folder.
        both = Dataset.objects.create(name="cars")
        self.post_action("delete_with_files", [other.pk, both.pk], [["apply", "1"]])
        self.assertFalse(src.exists())

    def test_plain_delete_keeps_dataset_files(self):
        ds, src = self.make_dataset()
        out = self.post_action("delete_selected", [ds.pk], [["post", "yes"]])
        self.assertTrue(out["ok"], out)
        self.assertFalse(Dataset.objects.filter(pk=ds.pk).exists())
        self.assertTrue(src.exists())
        self.assertFalse(TrashItem.objects.exists())

    def test_failed_move_deletes_nothing(self):
        ds, src = self.make_dataset()
        real = services._move
        calls = []

        def flaky(a, b):
            calls.append(a)
            if len(calls) == 2:
                raise OSError("disk says no")
            real(a, b)

        with mock.patch("trash.services._move", side_effect=flaky):
            out = self.post_action("delete_with_files", [ds.pk], [["apply", "1"]])
        self.assertEqual(out["messages"][0]["level"], "error")
        self.assertTrue(Dataset.objects.filter(pk=ds.pk).exists())
        self.assertTrue(src.exists())
        self.assertFalse(TrashItem.objects.exists())


class RefusalTests(TrashTestBase):
    def test_roots_and_outside_paths_are_refused(self):
        self.assertIsNotNone(services.refusal(self.data))
        self.assertIsNotNone(services.refusal(self.data / "source"))
        self.assertIsNotNone(services.refusal(self.tmp / "elsewhere"))
        self.assertIsNotNone(services.refusal(self.data / ".trash" / "x"))
        self.assertIsNotNone(services.refusal(self.data / "source" / ".." / ".."))
        self.assertIsNone(services.refusal(self.data / "source" / "cars"))

    def test_symlinked_dataset_moves_the_link_not_its_target(self):
        real = self.data / "elsewhere"
        real.mkdir()
        (real / "a.jpg").write_bytes(b"x")
        (self.data / "source" / "linked").symlink_to(real)
        ds = Dataset.objects.create(name="linked")
        self.post_action("delete_with_files", [ds.pk], [["apply", "1"]])
        self.assertTrue((real / "a.jpg").exists())
        self.assertFalse((self.data / "source" / "linked").is_symlink())


class DeletePlanTests(TrashTestBase):
    def test_plan_describes_rows_and_files(self):
        ds, src = self.make_dataset()
        r = self.client.post("/api/r/fleet/dataset/delete-plan", data={"ids": [ds.pk]},
                             content_type="application/json")
        self.assertEqual(r.status_code, 200)
        plan = r.json()
        self.assertEqual(plan["count"], 1)
        self.assertEqual(plan["protected_count"], 0)
        self.assertTrue(plan["can_delete"])
        self.assertFalse(plan["plain_delete_removes_files"])
        self.assertEqual({i["path"] for i in plan["trash"]["items"]},
                         {str(src), str(self.data / "target" / "cars")})
        self.assertEqual(plan["trash"]["retention_days"], 7)

    def test_plan_lists_blocking_rows_with_links(self):
        from training.models import EvalRun

        if not _can_create_eval():
            self.skipTest("EvalRun needs more fields than this test fills in")
        ds, _ = self.make_dataset()
        ev = EvalRun.objects.create(dataset=ds)
        plan = self.client.post("/api/r/fleet/dataset/delete-plan", data={"ids": [ds.pk]},
                                content_type="application/json").json()
        self.assertEqual(plan["protected_count"], 1)
        self.assertTrue(plan["protected"][0]["href"].endswith(f"/{ev.pk}/change/"))
        out = self.post_action("delete_with_files", [ds.pk], [["apply", "1"]])
        self.assertEqual(out["messages"][0]["level"], "error")
        self.assertTrue(Dataset.objects.filter(pk=ds.pk).exists())


def _can_create_eval():
    from training.models import EvalRun

    required = [f for f in EvalRun._meta.concrete_fields
                if not (f.null or f.blank or f.has_default() or f.primary_key or f.name == "dataset"
                        or getattr(f, "auto_now", False) or getattr(f, "auto_now_add", False))]
    return not required


class PurgeCommandTests(TrashTestBase):
    def test_command_runs(self):
        from io import StringIO

        from django.core.management import call_command

        out = StringIO()
        call_command("purge_trash", stdout=out)
        self.assertIn("purged 0", out.getvalue())

    def test_payload_is_json(self):
        ds, _ = self.make_dataset()
        r = self.client.post("/api/r/fleet/dataset/delete-plan", data=json.dumps({"ids": [ds.pk]}),
                             content_type="application/json")
        self.assertEqual(r["Content-Type"], "application/json")
