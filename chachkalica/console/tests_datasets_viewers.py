"""The console's dataset viewers: duplicate review, overlap resolve, consensus, label backups."""

import json
import tempfile
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
from django.contrib.auth import get_user_model
from django.test import TestCase, override_settings
from django.urls import include, path

from fleet.models import Dataset, FleetSettings
from fleetsite import urls as site_urls

# The lead mounts these under /api/; until then the tests mount them themselves.
urlpatterns = [path("api/", include("console.datasets_viewers")), *site_urls.urlpatterns]


def _photo(seed: int):
    rng = np.random.default_rng(seed)
    noise = rng.integers(0, 255, size=(40, 40), dtype=np.uint8)
    return cv2.GaussianBlur(cv2.resize(noise, (320, 320), interpolation=cv2.INTER_CUBIC), (9, 9), 0)


@override_settings(ROOT_URLCONF=__name__)
class DatasetViewersTests(TestCase):
    def setUp(self):
        self.user = get_user_model().objects.create_superuser("ops", "ops@example.com", "pw")
        self.client.force_login(self.user)
        self.tmp = tempfile.TemporaryDirectory()
        self.src = Path(self.tmp.name) / "source"
        self.target = Path(self.tmp.name) / "target"
        fs = FleetSettings.load()
        fs.source_dir = str(self.src)
        fs.target_dir = str(self.target)
        fs.save()

    def tearDown(self):
        self.tmp.cleanup()

    def _dataset(self, name: str, **kw) -> Dataset:
        (self.src / name).mkdir(parents=True)
        return Dataset.objects.create(name=name, storage_type=Dataset.LOCAL, **kw)

    def _write(self, dataset: Dataset, filename: str, image) -> Path:
        out = self.src / dataset.name / filename
        cv2.imwrite(str(out), image)
        return out

    def _post(self, url, body):
        return self.client.post(url, data=json.dumps(body), content_type="application/json")

    # ── merge ───────────────────────────────────────────────────────────────
    def _classes(self, dataset: Dataset, *names: str) -> None:
        (self.src / dataset.name / "classes.txt").write_text("# tools: bbox\n" + "\n".join(names) + "\n")

    def test_merge_lists_every_class_with_its_datasets(self):
        a, b, c = self._dataset("alpha"), self._dataset("beta"), self._dataset("gamma")
        self._classes(a, "person", "gun")
        self._classes(b, "person")
        self._classes(c, "gun", "person")
        self._write(a, "a1.jpg", _photo(1))
        res = self.client.get(f"/api/datasets/merge?ids={a.pk},{b.pk},{c.pk}")
        self.assertEqual(res.status_code, 200, res.content)
        data = res.json()
        self.assertEqual([d["name"] for d in data["datasets"]], ["alpha", "beta", "gamma"])
        self.assertEqual(data["datasets"][0]["images"], 1)
        self.assertEqual(data["classes"], [
            {"name": "person", "datasets": ["alpha", "beta", "gamma"], "common": True},
            {"name": "gun", "datasets": ["alpha", "gamma"], "common": False},
        ])
        self.assertEqual(data["tools"], ["bbox"])

    def test_merge_post_queues_the_job_with_the_picked_classes(self):
        a, b = self._dataset("alpha"), self._dataset("beta")
        self._classes(a, "person", "gun")
        self._classes(b, "person")
        with mock.patch("fleet.admin._queue") as queue:
            res = self._post("/api/datasets/merge", {"ids": [a.pk, b.pk], "new_name": "both", "classes": ["gun", "person"]})
        self.assertEqual(res.status_code, 200, res.content)
        self.assertTrue(res.json()["ok"], res.json())
        args = queue.return_value.enqueue.call_args.args
        self.assertEqual(args[2:], ("both", ["gun", "person"]))

        with mock.patch("fleet.admin._queue") as queue:
            res = self._post("/api/datasets/merge", {"ids": [a.pk, b.pk], "new_name": "none", "classes": []})
        self.assertFalse(res.json()["ok"])
        self.assertIn("at least one class", res.json()["messages"][0]["text"])
        queue.return_value.enqueue.assert_not_called()

    # ── duplicates ──────────────────────────────────────────────────────────
    def test_duplicates_review_returns_every_level(self):
        ds = self._dataset("dups")
        a = self._write(ds, "a.jpg", _photo(1))
        (self.src / "dups" / "b.jpg").write_bytes(a.read_bytes())
        self._write(ds, "c.jpg", _photo(2))
        res = self.client.get(f"/api/datasets/duplicates-review?ids={ds.pk}")
        self.assertEqual(res.status_code, 200, res.content)
        data = res.json()
        report = data["reports"][0]
        self.assertEqual(report["dataset"]["name"], "dups")
        self.assertEqual(report["image_count"], 3)
        self.assertEqual(report["duplicate_extra"], 1)
        self.assertTrue(report["has_pairs"])
        self.assertEqual(report["pair_data"]["names"], ["a.jpg", "b.jpg", "c.jpg"])
        self.assertEqual(report["pair_data"]["levels"]["0"]["groups"][0][2:], [0, 1])
        self.assertIn("dataset-overlaps/image/", data["urls"]["image"])
        self.assertEqual(data["min_similarity"], data["default_similarity"])

    def test_duplicates_prune_goes_through_the_classic_action(self):
        ds = self._dataset("dups")
        kept = self._dataset("kept", dup_keep=True)
        with mock.patch("fleet.admin._queue") as queue:
            res = self._post("/api/datasets/duplicates-review",
                             {"ids": [ds.pk, kept.pk], "prune": [ds.pk, kept.pk], "similarity": {str(ds.pk): 99}})
        self.assertEqual(res.status_code, 200, res.content)
        self.assertEqual(queue.return_value.enqueue.call_count, 1)  # the kept one is skipped
        args = queue.return_value.enqueue.call_args.args
        self.assertEqual(args[1:], (ds.pk, 99.0))
        self.assertIn("Prune queued", res.json()["messages"][0]["text"])

    def test_cloud_dataset_reports_the_message(self):
        ds = Dataset.objects.create(name="cloudy", storage_type=Dataset.CLOUD)
        data = self.client.get(f"/api/datasets/duplicates-review?ids={ds.pk}").json()
        self.assertEqual(data["reports"], [])
        self.assertTrue(data["messages"])

    # ── overlaps ────────────────────────────────────────────────────────────
    def test_overlaps_review_groups_shared_copies(self):
        left, right = self._dataset("left"), self._dataset("right")
        shared = self._write(left, "x.jpg", _photo(3))
        (self.src / "right" / "y.jpg").write_bytes(shared.read_bytes())
        self._write(right, "z.jpg", _photo(4))
        res = self.client.get(f"/api/datasets/overlaps-review?ids={left.pk},{right.pk}&origin={left.pk}")
        self.assertEqual(res.status_code, 200, res.content)
        data = res.json()
        self.assertEqual(data["origin"], str(left.pk))
        self.assertEqual(data["group_count"], 1)
        self.assertEqual(data["groups"][0]["kind"], "exact")
        self.assertEqual([i["token"] for i in data["groups"][0]["items"]], [f"{left.pk}:x.jpg", f"{right.pk}:y.jpg"])
        self.assertEqual(data["pairs"][0]["matches"], [["x.jpg", "y.jpg", "exact"]])
        self.assertEqual({p["pk"]: p["overlapping"] for p in data["per_dataset"]}, {left.pk: 1, right.pk: 1})

    def test_overlaps_needs_two_datasets(self):
        ds = self._dataset("solo")
        data = self.client.get(f"/api/datasets/overlaps-review?ids={ds.pk}").json()
        self.assertEqual(data["datasets"], [])
        self.assertIn("at least two", data["messages"][0]["text"])

    def test_overlap_prune_keeps_a_survivor(self):
        left, right = self._dataset("left"), self._dataset("right")
        tokens = [f"{left.pk}:x.jpg", f"{right.pk}:y.jpg"]
        with mock.patch("fleet.admin._queue") as queue:
            res = self._post("/api/datasets/overlaps-review", {
                "ids": [left.pk, right.pk],
                "selection": {"groups": [{"kind": "exact", "tokens": tokens, "delete": tokens}]},
            })
            self.assertFalse(queue.return_value.enqueue.called)
            self.assertIn("Nothing was pruned", res.json()["messages"][0]["text"])
            res = self._post("/api/datasets/overlaps-review", {
                "ids": [left.pk, right.pk],
                "selection": {"groups": [{"kind": "exact", "tokens": tokens, "delete": tokens[1:]}]},
            })
        self.assertEqual(queue.return_value.enqueue.call_args.args[1], {right.pk: ["y.jpg"]})
        self.assertIn("Prune queued for 1 image", res.json()["messages"][0]["text"])

    # ── consensus ───────────────────────────────────────────────────────────
    def test_consensus_without_a_run(self):
        ds = self._dataset("cons")
        data = self.client.get(f"/api/datasets/{ds.pk}/consensus").json()
        self.assertIsNone(data["report"])
        self.assertEqual(data["label_files"], 0)
        self.assertTrue(data["urls"]["classic"].endswith(f"fleet/dataset/{ds.pk}/consensus/"))

    def test_consensus_report_and_promote(self):
        from fleet.services import consensus as consensus_svc  # noqa: PLC0415

        ds = self._dataset("cons")
        out = consensus_svc.consensus_dir(ds)
        out.mkdir(parents=True)
        (out / "a.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
        rows = [{"image": "a.jpg", "index": 0, "contested": True, "voters": 2, "agreement": 0.5, "kept": 1,
                 "dropped": 1, "ties": 0, "class_conflicts": 0, "group_boxes": 0, "tag_conflicts": 0},
                {"image": "b.jpg", "index": 1, "contested": False, "voters": 2, "agreement": 1.0, "kept": 1,
                 "dropped": 0, "ties": 0, "class_conflicts": 0, "group_boxes": 0, "tag_conflicts": 0}]
        consensus_svc.report_path(ds).write_text(json.dumps({
            "status": "done", "participants": ["source labels", "ann"], "iou_threshold": 0.5,
            "generated_at": "2026-01-01T00:00:00+00:00", "totals": {"images": 2, "contested": 1},
            "pairs": [{"a": "source labels", "b": "ann", "both": 2, "agree": 1, "a_only": 1, "b_only": 0, "f1": 0.67}],
            "images": rows,
        }), encoding="utf-8")
        data = self.client.get(f"/api/datasets/{ds.pk}/consensus").json()
        self.assertNotIn("images", data["report"])
        self.assertEqual(data["contested_total"], 1)
        self.assertEqual(data["contested"][0]["image"], "a.jpg")
        self.assertEqual(data["label_files"], 1)
        res = self._post(f"/api/datasets/{ds.pk}/consensus/promote", {})
        self.assertEqual(res.status_code, 200, res.content)
        self.assertIn("promoted 1 consensus", res.json()["messages"][0]["text"])
        self.assertTrue((self.src / "cons" / "labels" / "a.txt").exists())

    # ── label backups ───────────────────────────────────────────────────────
    def test_label_backups_list_and_restore(self):
        from fleet.services import label_backups as label_backups_svc  # noqa: PLC0415

        ds = self._dataset("bk")
        labels = self.src / "bk" / "labels"
        labels.mkdir()
        (labels / "a.txt").write_text("0 0.1 0.1 0.1 0.1\n", encoding="utf-8")
        snap = label_backups_svc.snapshot(ds, "test")
        (labels / "a.txt").write_text("1 0.1 0.1 0.1 0.1\n", encoding="utf-8")
        data = self.client.get(f"/api/datasets/{ds.pk}/label-backups").json()
        self.assertEqual([b["id"] for b in data["backups"]], [snap["id"]])
        self.assertEqual(data["backups"][0]["label_files"], 1)
        res = self._post(f"/api/datasets/{ds.pk}/label-backups", {"backup": snap["id"]})
        self.assertEqual(res.status_code, 200, res.content)
        self.assertIn("restored 1 label file", res.json()["messages"][0]["text"])
        self.assertEqual((labels / "a.txt").read_text(encoding="utf-8"), "0 0.1 0.1 0.1 0.1\n")
        self.assertEqual(len(res.json()["backups"]), 2)
        bad = self._post(f"/api/datasets/{ds.pk}/label-backups", {"backup": "nope"}).json()
        self.assertEqual(bad["messages"][0]["level"], "error")

    def test_unknown_dataset_is_404(self):
        self.assertEqual(self.client.get("/api/datasets/999999/consensus").status_code, 404)
        self.assertEqual(self.client.get("/api/datasets/999999/label-backups").status_code, 404)
        self.assertEqual(self.client.get("/api/datasets/duplicates-review?ids=999999").status_code, 404)
