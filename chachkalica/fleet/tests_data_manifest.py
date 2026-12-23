"""The chachkalica.json files and the per-project layout plan."""

import json
import tempfile
from io import StringIO
from pathlib import Path

from django.contrib.contenttypes.models import ContentType
from django.core.management import call_command
from django.test import TestCase, override_settings

from admin_sections.models import AdminSection, SectionAssignment
from fleet.models import Dataset, FleetSettings
from fleet.services import data_layout, data_manifest
from training.services import compute
from videos.models import Video, VideoTestSet


class DataManifestTests(TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        override = override_settings(TRASH_DATA_ROOT=str(self.root), FLEET_AUTO_DUPLICATE_CHECK=False,
                                     VIDEOS_AUTO_PLAYBACK_COPY=False)
        override.enable()
        self.addCleanup(override.disable)
        fs = FleetSettings.load()
        fs.source_dir, fs.target_dir = str(self.root / "source"), str(self.root / "target")
        fs.videos_dir = str(self.root / "videos")
        fs.save()
        self.gun = AdminSection.objects.create(slug="t_gun", name="Gun")
        self.car = AdminSection.objects.create(slug="t_car", name="Car")

    def tag(self, obj, *sections):
        ct = ContentType.objects.get_for_model(obj)
        SectionAssignment.objects.filter(content_type=ct, object_id=str(obj.pk)).delete()
        for section in sections:
            SectionAssignment.objects.create(content_type=ct, object_id=str(obj.pk), section=section)

    def dataset(self, name, *sections):
        (self.root / "source" / name / "images").mkdir(parents=True)
        ds = Dataset.objects.create(name=name)
        self.tag(ds, *sections)
        return ds

    def video(self, filename, *sections):
        path = self.root / "videos" / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")
        video = Video.objects.create(name=filename, filename=filename)
        self.tag(video, *sections)
        return video

    def bodies(self):
        return data_manifest.manifests(data_manifest.build_index())

    def test_dataset_lists_row_and_project(self):
        ds = self.dataset("a", self.gun)
        body = self.bodies()["source/a"]
        self.assertEqual(body["kind"], "dataset")
        self.assertEqual(body["rows"], [
            {"model": "fleet.dataset", "id": ds.pk, "name": "a", "projects": ["t_gun"]}])

    def test_path_only_use_is_found(self):
        from benchmarks.models import BundleBenchmark
        self.dataset("a", self.gun)
        bench = BundleBenchmark.objects.create(images_path=str(self.root / "source/a/images"))
        users = self.bodies()["source/a"]["used_by"]
        self.assertIn((bench.pk, ["images_path"]), [(u["id"], u["via"]) for u in users])

    def test_clips_share_one_file_and_list_their_test_sets(self):
        clip = self.video("meva/one.mp4", self.gun)
        self.video("meva/two.mp4", self.gun)
        test_set = VideoTestSet.objects.create(name="s")
        test_set.videos.add(clip)
        files = self.bodies()["videos/meva"]["files"]
        self.assertEqual(set(files), {"one.mp4", "two.mp4"})
        self.assertEqual(files["one.mp4"]["used_by"], {"videos.videotestset": [test_set.pk]})
        self.assertEqual(files["two.mp4"]["used_by"], {})

    def test_unchanged_manifest_is_not_rewritten(self):
        self.dataset("a", self.gun)
        call_command("write_data_manifests", stdout=StringIO())
        path = self.root / "source/a/chachkalica.json"
        before = path.stat().st_mtime_ns, path.read_text()
        self.assertEqual(json.loads(before[1])["name"], "a")
        out = StringIO()
        call_command("write_data_manifests", stdout=out)
        self.assertIn("0 written", out.getvalue())
        self.assertEqual((path.stat().st_mtime_ns, path.read_text()), before)

    def test_dry_run_writes_nothing(self):
        self.dataset("a", self.gun)
        call_command("write_data_manifests", dry_run=True, stdout=StringIO())
        self.assertEqual(list(self.root.rglob("chachkalica.json")), [])

    def test_orphans(self):
        self.dataset("a", self.gun)
        (self.root / "source/nobody").mkdir()
        self.assertEqual(data_manifest.orphans(data_manifest.build_index()), ["source/nobody"])

    def test_paths_outside_the_data_root_are_ignored(self):
        self.assertIsNone(data_manifest.relative("/etc/passwd"))
        self.assertIsNone(data_manifest.relative(str(self.root) + "-other/x"))
        self.assertIsNone(data_manifest.relative(str(self.root)))
        self.assertEqual(data_manifest.relative(str(self.root / "a/b")), "a/b")

    def test_manifest_is_not_sent_to_nodes(self):
        self.dataset("a", self.gun)
        (self.root / "source/a/classes.txt").write_text("gun\n")
        call_command("write_data_manifests", stdout=StringIO())
        sent = compute.walk(str(self.root / "source/a"), compute.STAGE_EXCLUDE)["files"]
        self.assertEqual([Path(p).name for p in sent], ["classes.txt"])

    def test_plan_places_items_by_project(self):
        self.dataset("one", self.gun)
        self.dataset("both", self.gun, self.car)
        self.dataset("none")
        self.video("meva/c.mp4", self.car)
        moves, problems = data_layout.plan(data_manifest.build_index())
        self.assertEqual({m.src: m.dst for m in moves}, {
            "source/one": "projects/t_gun/datasets/one",
            "source/both": "shared/datasets/both",
            "source/none": "unsorted/datasets/none",
            "videos/meva/c.mp4": "projects/t_car/videos/meva/c.mp4",
        })
        self.assertEqual(problems, [])
