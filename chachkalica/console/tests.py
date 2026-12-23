from django.contrib import admin
from django.contrib.auth import get_user_model
from django.test import TestCase

from admin_sections.models import AdminSection
from console import registry
from fleet.models import Dataset


class ConsoleApiTests(TestCase):
    def setUp(self):
        self.user = get_user_model().objects.create_superuser("ops", "ops@example.com", "pw")
        self.client.force_login(self.user)

    def test_requires_staff(self):
        self.client.logout()
        r = self.client.get("/api/me")
        self.assertEqual(r.status_code, 401)
        self.assertIn("login", r.json())

    def test_me_lists_sections(self):
        AdminSection.objects.create(slug="ppe", name="PPE")
        r = self.client.get("/api/me").json()
        self.assertEqual(r["username"], "ops")
        self.assertEqual(r["sections"], [{"slug": "ppe", "name": "PPE"}])

    def test_nav_reaches_every_registered_model(self):
        keys = {res["key"] for a in self.client.get("/api/nav").json()["areas"] for res in a["resources"]}
        for model in admin.site._registry:
            key = registry.key_for(model)
            if key not in registry.HIDDEN:
                self.assertIn(key, keys)

    def test_list_and_detail_go_through_the_model_admin(self):
        ds = Dataset.objects.create(name="helmets")
        r = self.client.get("/api/r/fleet/dataset/?q=helm").json()
        self.assertEqual(r["count"], 1)
        self.assertEqual(r["rows"][0]["pk"], ds.pk)
        self.assertTrue(any(a["name"] == "delete_selected" for a in r["actions"]))
        d = self.client.get(f"/api/r/fleet/dataset/{ds.pk}/").json()
        self.assertEqual(d["label"], str(ds))
        self.assertTrue(d["classic"].endswith(f"/fleet/dataset/{ds.pk}/change/"))

    def test_actions_arrive_grouped_with_danger_last(self):
        from console.action_groups import ORDER

        ds = Dataset.objects.create(name="helmets")
        for url in ("/api/r/fleet/dataset/", f"/api/r/fleet/dataset/{ds.pk}/"):
            acts = self.client.get(url).json()["actions"]
            by_name = {a["name"]: a["group"] for a in acts}
            self.assertEqual(by_name["merge_selected"], "Data")
            self.assertEqual(by_name["run_model_inference"], "Inference & evaluation")
            self.assertEqual(by_name["delete_selected"], "Danger")
            ranks = [ORDER.index(a["group"]) for a in acts]
            self.assertEqual(ranks, sorted(ranks))

    def test_every_registered_action_has_a_named_group(self):
        from django.test import RequestFactory
        from console.action_groups import group_for

        req = RequestFactory().get("/")
        req.user = self.user
        stray = [
            (model._meta.label, name)
            for model, ma in admin.site._registry.items()
            for name in (ma.get_actions(req) or {})
            if group_for(ma, name) == "Other"
        ]
        self.assertEqual(stray, [], "add these to console/action_groups.py DEFAULT_GROUPS")

    def test_section_header_scopes_rows(self):
        AdminSection.objects.create(slug="ppe", name="PPE")
        Dataset.objects.create(name="untagged")
        r = self.client.get("/api/r/fleet/dataset/", HTTP_X_SECTION="ppe").json()
        self.assertEqual(r["count"], 0)
        self.assertTrue(r["classic"].startswith("/admin/s/ppe/"))

    def test_create_section(self):
        r = self.client.post("/api/sections", data={"name": "Cold Weapon"}, content_type="application/json")
        self.assertEqual(r.status_code, 201)
        self.assertEqual(r.json(), {"slug": "cold-weapon", "name": "Cold Weapon"})
        # A new project starts empty.
        Dataset.objects.create(name="untagged")
        rows = self.client.get("/api/r/fleet/dataset/", HTTP_X_SECTION="cold-weapon").json()
        self.assertEqual(rows["count"], 0)
        dup = self.client.post("/api/sections", data={"name": "cold weapon"}, content_type="application/json")
        self.assertEqual(dup.status_code, 400)
        blank = self.client.post("/api/sections", data={"name": "  "}, content_type="application/json")
        self.assertEqual(blank.status_code, 400)

    def test_unknown_section_is_404(self):
        self.assertEqual(self.client.get("/api/me", HTTP_X_SECTION="nope").status_code, 404)

    def test_intermediate_action_returns_its_form(self):
        ds = Dataset.objects.create(name="to-delete")
        r = self.client.post(
            "/api/r/fleet/dataset/action",
            data={"action": "delete_selected", "ids": [ds.pk]},
            content_type="application/json",
        ).json()
        # delete_selected renders a confirmation page: it comes back as a form
        # to confirm, and nothing is deleted until that form is submitted.
        self.assertIn("form", r)
        self.assertIn(["post", "yes"], r["form"]["hidden"])
        self.assertTrue(Dataset.objects.filter(pk=ds.pk).exists())

    def test_duplicates_badge_links_and_recheck_header(self):
        ds = Dataset.objects.create(name="dupes", dup_status=Dataset.DUP_FOUND,
                                    dup_summary={"intra_extra": 3, "overlaps": []})
        r = self.client.get("/api/r/fleet/dataset/").json()
        col = next(c for c in r["columns"] if c["name"] == "dup_status_display")
        self.assertEqual(col["header_action"]["action"], "recheck_duplicates")
        self.assertTrue(col["header_action"]["all_when_none"])
        cell = next(row for row in r["rows"] if row["pk"] == ds.pk)["cells"]["dup_status_display"]
        self.assertTrue(cell["href"].endswith(f"/fleet/dataset/{ds.pk}/duplicates/"))

    def test_recheck_with_nothing_ticked_runs_on_every_dataset(self):
        from unittest import mock  # noqa: PLC0415
        a = Dataset.objects.create(name="a1")
        b = Dataset.objects.create(name="b1")
        with mock.patch("fleet.jobs.enqueue_duplicate_check") as enqueue:
            r = self.client.post("/api/r/fleet/dataset/action",
                                 data={"action": "recheck_duplicates", "ids": [], "all": True},
                                 content_type="application/json")
        self.assertEqual(r.status_code, 200)
        self.assertEqual({c.args[0] for c in enqueue.call_args_list}, {a.pk, b.pk})
        # Any other action still needs a selection.
        r = self.client.post("/api/r/fleet/dataset/action",
                             data={"action": "delete_selected", "ids": [], "all": True},
                             content_type="application/json")
        self.assertEqual(r.status_code, 400)

    def test_duplicates_page_shell_and_keep_toggle(self):
        peer = Dataset.objects.create(name="peer")
        ds = Dataset.objects.create(name="dupes2", dup_status=Dataset.DUP_FOUND, storage_type=Dataset.LOCAL,
                                    dup_summary={"intra_extra": 2, "image_count": 10,
                                                 "overlaps": [{"name": "peer", "images": 4, "exact": 3, "near": 1}]})
        r = self.client.get(f"/api/datasets/{ds.pk}/duplicates").json()
        self.assertEqual(r["intra_extra"], 2)
        self.assertEqual(r["overlaps"][0]["pk"], peer.pk)
        self.assertTrue(r["classic"].endswith(f"fleet/dataset/{ds.pk}/duplicates/"))
        r = self.client.post(f"/api/datasets/{ds.pk}/duplicates", data={"action": "keep"},
                             content_type="application/json").json()
        self.assertTrue(r["dataset"]["keep"])
        self.assertEqual(r["dataset"]["status"], Dataset.DUP_KEPT)
        self.assertTrue(r["messages"])
        bad = self.client.post(f"/api/datasets/{ds.pk}/duplicates", data={"action": "nope"},
                               content_type="application/json")
        self.assertEqual(bad.status_code, 400)

    def test_unknown_action_rejected(self):
        r = self.client.post("/api/r/fleet/dataset/action", data={"action": "nope", "ids": [1]}, content_type="application/json")
        self.assertEqual(r.status_code, 400)

    def test_overview_shape(self):
        r = self.client.get("/api/overview").json()
        self.assertEqual(set(r) >= {"live", "failed", "finished", "counts"}, True)

    def test_app_shell_requires_staff(self):
        self.client.logout()
        r = self.client.get("/app/training/")
        self.assertEqual(r.status_code, 302)
        self.assertIn("/admin/login/", r["Location"])


class ErrorSummaryTests(TestCase):
    def test_picks_the_error_line_not_the_log(self):
        from console.overview import error_summary

        log = "[train] Predicted batch 256: images=4\n[train] Predicted batch 257\nValueError: no class in common"
        self.assertEqual(error_summary(log), "ValueError: no class in common")
        self.assertEqual(error_summary("launch failed: 409 Client Error: Conflict"), "launch failed: 409 Client Error: Conflict")
        self.assertEqual(error_summary(""), "")
        self.assertEqual(error_summary("just the last line\nlast"), "last")


class ConsoleFolderTests(TestCase):
    def setUp(self):
        self.user = get_user_model().objects.create_superuser("ops", "ops@example.com", "pw")
        self.client.force_login(self.user)
        self.a = Dataset.objects.create(name="a")
        self.b = Dataset.objects.create(name="b")

    def post(self, path, body, **extra):
        return self.client.post(path, data=body, content_type="application/json", **extra)

    def test_folders_behave_like_the_classic_changelist(self):
        folder = self.post("/api/r/fleet/dataset/folders", {"op": "create", "name": "Train"}).json()["folder"]
        self.post("/api/r/fleet/dataset/move", {"ids": [self.a.pk], "folder": folder["id"]})
        root = self.client.get("/api/r/fleet/dataset/").json()
        self.assertEqual([r["pk"] for r in root["rows"]], [self.b.pk])  # top level = unfiled only
        self.assertEqual(root["folders"]["items"], [{"id": folder["id"], "name": "Train", "count": 1}])
        inside = self.client.get(f"/api/r/fleet/dataset/?folder={folder['id']}").json()
        self.assertEqual([r["pk"] for r in inside["rows"]], [self.a.pk])
        self.assertEqual(self.client.get("/api/r/fleet/dataset/?folder=all").json()["count"], 2)
        # Search at the top level covers every folder, as in the admin.
        self.assertEqual(self.client.get("/api/r/fleet/dataset/?q=a").json()["count"], 1)
        self.assertNotIn("move_to_folder", [a["name"] for a in root["actions"]])

    def test_action_picker_sees_every_folder(self):
        f = self.post("/api/r/fleet/dataset/folders", {"op": "create", "name": "Train"}).json()["folder"]
        sub = self.post("/api/r/fleet/dataset/folders", {"op": "create", "name": "Hard", "parent": f["id"]}).json()["folder"]
        self.post("/api/r/fleet/dataset/move", {"ids": [self.a.pk], "folder": sub["id"]})
        pick = self.client.get("/api/r/fleet/dataset/pick").json()
        self.assertEqual(pick["total"], 2)
        self.assertFalse(pick["truncated"])
        folders = {r["pk"]: r["folder"] for r in pick["rows"]}
        self.assertEqual(folders, {self.a.pk: "Train / Hard", self.b.pk: None})
        self.assertEqual(pick["folders"], ["Train", "Train / Hard"])
        self.assertEqual([r["pk"] for r in self.client.get("/api/r/fleet/dataset/pick?q=b").json()["rows"]], [self.b.pk])

    def test_move_back_rename_delete(self):
        f = self.post("/api/r/fleet/dataset/move", {"ids": [self.a.pk, self.b.pk], "new_folder": "Val"}).json()["folder"]
        self.post("/api/r/fleet/dataset/move", {"ids": [self.a.pk], "folder": "root"})
        self.assertEqual(self.client.get(f"/api/r/fleet/dataset/?folder={f['id']}").json()["count"], 1)
        r = self.post("/api/r/fleet/dataset/folders", {"op": "rename", "folder": f["id"], "name": "Validation"}).json()
        self.assertEqual(r["folder"]["name"], "Validation")
        self.post("/api/r/fleet/dataset/folders", {"op": "delete", "folder": f["id"]})
        self.assertEqual(self.client.get("/api/r/fleet/dataset/").json()["count"], 2)  # rows back at top level
        self.assertTrue(Dataset.objects.filter(pk=self.b.pk).exists())

    def test_folders_are_per_front(self):
        AdminSection.objects.create(slug="ppe", name="PPE")
        self.post("/api/r/fleet/dataset/folders", {"op": "create", "name": "Main only"})
        r = self.client.get("/api/r/fleet/dataset/", HTTP_X_SECTION="ppe").json()
        self.assertEqual(r["folders"]["items"], [])

    def test_rename_collision_rejected(self):
        self.post("/api/r/fleet/dataset/folders", {"op": "create", "name": "X"})
        y = self.post("/api/r/fleet/dataset/folders", {"op": "create", "name": "Y"}).json()["folder"]
        r = self.post("/api/r/fleet/dataset/folders", {"op": "rename", "folder": y["id"], "name": "X"})
        self.assertEqual(r.status_code, 400)


class ConsoleSummaryTests(TestCase):
    def setUp(self):
        self.user = get_user_model().objects.create_superuser("ops", "ops@example.com", "pw")
        self.client.force_login(self.user)

    def test_status_gate_counts_and_pick(self):
        Dataset.objects.create(name="a", dup_status="clean")
        Dataset.objects.create(name="b", dup_status="duplicates")
        Dataset.objects.create(name="c", dup_status="duplicates")
        s = self.client.get("/api/r/fleet/dataset/summary").json()
        counts = {c["status"]: c["count"] for c in s["status"]["counts"]}
        self.assertEqual(counts, {"clean": 1, "duplicates": 2})
        self.assertEqual(s["view"]["type"], "dataset_sizes")
        picked = self.client.get("/api/r/fleet/dataset/?_status=duplicates").json()
        self.assertEqual(sorted(r["label"] for r in picked["rows"]), ["b", "c"])
        self.assertEqual(picked["query"]["status"], "duplicates")

    def test_since_window_narrows_gate_and_table(self):
        import datetime

        from django.utils import timezone

        Dataset.objects.create(name="new", dup_status="clean")
        old = Dataset.objects.create(name="old", dup_status="duplicates")
        Dataset.objects.filter(pk=old.pk).update(created_at=timezone.now() - datetime.timedelta(days=5))
        s = self.client.get("/api/r/fleet/dataset/summary?_since=today").json()
        self.assertEqual(s["window"]["count"], 1)
        self.assertEqual([d["label"] for d in s["view"]["datasets"]], ["new"])
        # The gate counts only the window; the per-day bars keep every row (the window is drawn on them).
        self.assertEqual({c["status"]: c["count"] for c in s["status"]["counts"]}, {"clean": 1})
        self.assertEqual(sum(sum(d["counts"].values()) for d in s["activity"]["series"]), 2)
        self.assertEqual(s["activity"]["window_start"], timezone.localdate().isoformat())
        week = self.client.get("/api/r/fleet/dataset/summary?_since=7d").json()
        self.assertEqual(week["window"]["count"], 2)
        self.assertIsNone(self.client.get("/api/r/fleet/dataset/summary?_since=bogus").json()["window"])
        # The table follows the window, and the status pick inside it.
        today = self.client.get("/api/r/fleet/dataset/?folder=all&_since=today").json()
        self.assertEqual([r["label"] for r in today["rows"]], ["new"])
        self.assertEqual(self.client.get("/api/r/fleet/dataset/?folder=all&_since=today&_status=duplicates").json()["rows"], [])
        self.assertEqual(len(self.client.get("/api/r/fleet/dataset/?folder=all&_since=7d").json()["rows"]), 2)

    def test_summary_shape_for_every_nav_resource(self):
        for area in self.client.get("/api/nav").json()["areas"]:
            for res in area["resources"]:
                if "." not in res["key"]:  # a page of the console's own, with no model
                    continue
                app, model = res["key"].split(".")
                r = self.client.get(f"/api/r/{app}/{model}/summary")
                self.assertEqual(r.status_code, 200, res["key"])
                self.assertIn("total", r.json())


class VlmMetricsTests(TestCase):
    """The VLM matrix's curve points: swept for scored runs, the one answer point for text runs."""

    def test_text_run_fills_the_points_its_answer_meets(self):
        from console.summary import vlm_metrics  # noqa: PLC0415

        v = vlm_metrics({"alert": {"tp": 1182, "fp": 30, "fn": 400, "tn": 1372}})
        self.assertTrue(v["answer_point"])
        self.assertEqual((v["r_at_p95"], v["r_at_p90"]), (0.7472, 0.7472))
        self.assertIsNone(v["r_at_p100"])  # 30 false alarms
        self.assertIsNone(v["p_at_r90"])  # recall 75%
        self.assertIsNone(v["r_at_p95_conf"])

    def test_text_run_without_positives_has_no_points(self):
        from console.summary import vlm_metrics  # noqa: PLC0415

        v = vlm_metrics({"alert": {"tp": 0, "fp": 1, "fn": 0, "tn": 599}})
        self.assertFalse(v["answer_point"])
        self.assertIsNone(v["r_at_p95"])

    def test_scored_run_keeps_its_sweep(self):
        from console.summary import vlm_metrics  # noqa: PLC0415

        v = vlm_metrics({"alert": {"tp": 5, "fp": 0, "fn": 5},
                         "confidence": {"alert": {"points": {"r_at_p95": 0.8, "r_at_p95_conf": 0.3}}}})
        self.assertFalse(v["answer_point"])
        self.assertEqual((v["r_at_p95"], v["r_at_p95_conf"]), (0.8, 0.3))
        self.assertIsNone(v["r_at_p100"])


class MergedPartsTests(TestCase):
    """The eval matrix's drill-down map: merged dataset -> what it was merged from."""

    def test_parts_recurse_through_merges(self):
        from console.summary import merged_parts  # noqa: PLC0415
        from fleet.models import ImageSource  # noqa: PLC0415

        rows = [
            ("ABC", "a.jpg", ["A", "AB"]), ("ABC", "b.jpg", ["B", "AB"]), ("ABC", "c.jpg", ["C"]),
            ("AB", "a.jpg", ["A"]), ("AB", "b.jpg", ["B"]),
            ("split", "x.jpg", ["split"]),  # its own name only: not merged
        ]
        ImageSource.objects.bulk_create(
            ImageSource(dataset_name=d, image=i, origin=c[0], chain=c) for d, i, c in rows)
        self.assertEqual(merged_parts(["ABC", "split", "plain"]), {"ABC": ["AB", "C"], "AB": ["A", "B"]})


class ConsoleActionFormTests(TestCase):
    """An action with an intermediate page comes back as a parsed form, and
    submitting that form runs the action exactly as the template's form would."""

    def setUp(self):
        self.user = get_user_model().objects.create_superuser("ops", "ops@example.com", "pw")
        self.client.force_login(self.user)

    def post(self, body):
        return self.client.post("/api/r/fleet/dataset/action", data=body, content_type="application/json").json()

    def test_form_round_trip(self):
        from admin_sections.models import SectionAssignment

        section = AdminSection.objects.create(slug="ppe", name="PPE")
        ds = Dataset.objects.create(name="helmets")
        first = self.post({"action": "add_to_section", "ids": [ds.pk]})
        form = first["form"]
        fields = {f["name"]: f for s in form["sections"] for f in s["fields"]}
        self.assertEqual(fields["section"]["type"], "select")
        self.assertIn(str(section.pk), [o["value"] for o in fields["section"]["options"]])
        self.assertIn(["apply", "1"], form["hidden"])
        self.assertFalse(SectionAssignment.objects.exists())  # showing the form did nothing

        done = self.post({"action": "add_to_section", "ids": [ds.pk],
                          "fields": [*form["hidden"], ["section", str(section.pk)]]})
        self.assertNotIn("form", done)
        self.assertTrue(done["messages"])
        self.assertTrue(SectionAssignment.objects.filter(section=section, object_id=str(ds.pk)).exists())

    def test_parser_reads_conditions_and_help(self):
        from console.forms_parse import parse_action_page

        html = """<div id="content"><h1>Evaluate m</h1><p>Intro text.</p><form method="post">
          <input type="hidden" name="action" value="evaluate"><input type="hidden" name="apply" value="1">
          <div class="form-row"><label for="pipeline">Pipeline:</label>
            <select name="pipeline" id="pipeline"><option value="">—</option><option value="chain" selected>chain</option></select>
            <p class="help">Pick one.</p></div>
          <div class="form-row" data-pipelines="chain batch_detect"><label for="chain">Chain:</label>
            <input type="text" name="chain" id="chain" value="a, b"></div>
          <input type="submit" value="Queue evaluation"></form></div>"""
        f = parse_action_page(html)
        self.assertEqual(f["title"], "Evaluate m")
        self.assertEqual(f["intro"], ["Intro text."])
        by = {x["name"]: x for s in f["sections"] for x in s["fields"]}
        self.assertEqual(by["pipeline"]["help"], "Pick one.")
        self.assertEqual(by["chain"]["conditions"], {"pipelines": ["chain", "batch_detect"]})
        self.assertEqual(f["submits"][0]["label"], "Queue evaluation")


class TagAnalyticsContextTests(TestCase):
    def test_unknown_eval_is_404_json(self):
        get_user_model().objects.create_superuser("ops", "ops@example.com", "pw")
        self.client.login(username="ops", password="pw")
        r = self.client.get("/api/tag-analytics?kind=base&eval=999999")
        self.assertEqual(r.status_code, 404)
        self.assertIn("error", r.json())


class DriversSliceTests(TestCase):
    def test_masks_for_range_quantile_level_and_missing(self):
        import numpy as np

        from console.drivers import _mask, describe, parse_where
        from training.services.tag_drivers import Feature

        size = Feature(key="auto:box size", label="box size", kind="numeric", x_format="px",
                       raw=np.array([10.0, 20.0, 30.0, 40.0, 0.0]), valid=np.array([True, True, True, True, False]))
        self.assertEqual(_mask(size, {"lo": 15, "hi": 35}).tolist(), [False, True, True, False, False])
        self.assertEqual(_mask(size, {"lo": 30, "hi": 40, "closed": True}).tolist(), [False, False, True, True, False])
        self.assertEqual(_mask(size, {"q_lo": 0.75}).tolist(), [False, False, False, True, False])
        self.assertEqual(_mask(size, {"missing": True}).tolist(), [False, False, False, False, True])
        self.assertEqual(describe(size, {"q_lo": 0.75}), "box size in its top 25%")
        tip = Feature(key="Tip", label="Tip", kind="categorical", levels=["Handgun", "Rifle"], codes=np.array([0, 1, 1]))
        self.assertEqual(_mask(tip, {"level": "Rifle"}).tolist(), [False, True, True])
        with self.assertRaises(ValueError):
            parse_where("{not json")


class DatasetPagesTests(TestCase):
    """The label previewer's shell and the analytics report, as JSON."""

    def setUp(self):
        import tempfile  # noqa: PLC0415
        from pathlib import Path  # noqa: PLC0415

        from fleet.models import FleetSettings  # noqa: PLC0415

        self.user = get_user_model().objects.create_superuser("ops", "ops@example.com", "pw")
        self.client.force_login(self.user)
        self.tmp = tempfile.TemporaryDirectory()
        self.src = Path(self.tmp.name) / "source"
        fs = FleetSettings.load()
        fs.source_dir = str(self.src)
        fs.target_dir = str(Path(self.tmp.name) / "target")
        fs.save()
        root = self.src / "ds"
        (root / "images").mkdir(parents=True)
        (root / "labels").mkdir()
        (root / "classes.txt").write_text("# tools: bbox\ngun\nknife\n", encoding="utf-8")
        for name in ("a.jpg", "b.jpg", "c.jpg"):
            (root / "images" / name).write_bytes(b"\xff\xd8\xff")
        (root / "labels" / "a.txt").write_text("0 0.5 0.5 0.2 0.2\n1 0.2 0.2 0.1 0.1\n", encoding="utf-8")
        (root / "labels" / "b.jpg.txt").write_text("", encoding="utf-8")
        self.dataset = Dataset.objects.create(name="ds", storage_type=Dataset.LOCAL)

    def tearDown(self):
        self.tmp.cleanup()

    def test_labels_shell_counts_each_image(self):
        res = self.client.get(f"/api/datasets/{self.dataset.pk}/labels")
        self.assertEqual(res.status_code, 200, res.content)
        data = res.json()
        self.assertEqual(data["label_source"], "source")
        self.assertTrue(data["has_labels"])
        self.assertEqual(data["images"], ["a.jpg", "b.jpg", "c.jpg"])
        self.assertEqual(data["counts"], [2, 0, -1])
        self.assertEqual(data["classes"], ["gun", "knife"])
        self.assertIn("dataset-preview/data/", data["urls"]["data"])

    def test_labels_shell_reports_a_missing_source(self):
        res = self.client.get(f"/api/datasets/{self.dataset.pk}/labels?label_source=explicit&explicit_labels_path=/nope")
        data = res.json()
        self.assertFalse(data["has_labels"])
        self.assertEqual(data["counts"], [-1, -1, -1])
        self.assertTrue(data["problem"])

    def test_unknown_dataset_is_404(self):
        self.assertEqual(self.client.get("/api/datasets/999999/labels").status_code, 404)

    def test_analytics_report(self):
        res = self.client.get(f"/api/datasets/analytics?ids={self.dataset.pk}")
        self.assertEqual(res.status_code, 200, res.content)
        data = res.json()
        report = data["reports"][0]
        self.assertEqual(report["dataset"]["name"], "ds")
        self.assertEqual(report["summary"]["total_regions"], 2)
        self.assertEqual(report["summary"]["image_count"], 3)
        self.assertIn("quality", report)
        self.assertNotIn("label_gradient", report)
        self.assertIn("dataset-quality/fix/", data["fix_url"])


class VideoEvalAnalyticsContextTests(TestCase):
    """The alerts page's shell: run facts and the classic endpoints it reads."""

    def setUp(self):
        self.user = get_user_model().objects.create_superuser("ops", "ops@example.com", "pw")
        self.client.force_login(self.user)

    def test_unknown_run_is_404_json(self):
        r = self.client.get("/api/videos/evals/999999/analytics")
        self.assertEqual(r.status_code, 404)
        self.assertIn("error", r.json())

    def test_context_points_at_the_classic_endpoints(self):
        from videos.models import VideoEvalRun  # noqa: PLC0415

        run = VideoEvalRun.objects.create(
            test_set_name_snapshot="set", model_source=VideoEvalRun.EXPORTED,
            artifact_path="/tmp/x.pt", score_threshold=0.4, prediction_floor=0.05, frame_stride=3)
        body = self.client.get(f"/api/videos/evals/{run.pk}/analytics").json()
        self.assertEqual(body["pk"], run.pk)
        self.assertEqual(body["score_threshold"], 0.4)
        self.assertFalse(body["has_results"])
        self.assertEqual(body["gt_choices"], [])
        self.assertEqual(body["urls"]["data"], f"/admin/videos/videoevalrun/{run.pk}/analytics/data/")
        self.assertEqual(body["urls"]["segments"], "/admin/videos/video/0/segments/")
        self.assertEqual(body["urls"]["best"], f"/admin/videos/videoevalrun/{run.pk}/analytics/best/")


class ParseActionPageTests(TestCase):
    def test_picks_the_form_with_fields_over_a_back_button_form(self):
        from console.forms_parse import parse_action_page
        html = """<div id="content">
          <form method="post"><input type="hidden" name="action" value="evaluate">
            <input type="submit" value="&larr; Change model type"></form>
          <form method="post"><input type="hidden" name="action" value="evaluate">
            <input type="hidden" name="apply" value="1">
            <div class="form-row"><label for="m">Model:</label>
              <select name="trained_model" id="m"><option value="1">yolo</option></select></div>
            <input type="submit" value="Queue evaluation"></form></div>"""
        form = parse_action_page(html)
        self.assertEqual([f["name"] for s in form["sections"] for f in s["fields"]], ["trained_model"])
        self.assertIn(["apply", "1"], form["hidden"])
        self.assertEqual(form["submits"][0]["label"], "Queue evaluation")
