from django.contrib.auth import get_user_model
from django.contrib.contenttypes.models import ContentType
from django.test import TestCase

from admin_folders.models import AdminFolder, FolderItem
from admin_sections.models import AdminSection, SectionAssignment
from fleet.models import Annotator, Dataset, TagSet

User = get_user_model()

ANNOTATORS = "/admin/fleet/annotator/"


class FolderTests(TestCase):
    def setUp(self):
        User.objects.create_superuser("admin", "admin@example.com", "pw")
        self.client.login(username="admin", password="pw")
        self.a1 = Annotator.objects.create(username="a1")
        self.a2 = Annotator.objects.create(username="a2")
        self.a3 = Annotator.objects.create(username="a3")
        self.ct = ContentType.objects.get_for_model(Annotator)

    def _folder(self, name, section=None, model=Annotator, parent=None):
        return AdminFolder.objects.create(
            content_type=ContentType.objects.get_for_model(model), section=section, name=name, parent=parent,
        )

    def _file(self, folder, *objs):
        for obj in objs:
            FolderItem.objects.create(folder=folder, object_id=str(obj.pk))

    def _rows(self, url):
        resp = self.client.get(url)
        self.assertEqual(resp.status_code, 200)
        return set(resp.context["cl"].result_list)

    def _move(self, pks, url=ANNOTATORS, **extra):
        return self.client.post(url, {
            "action": "move_to_folder",
            "_selected_action": [str(pk) for pk in pks],
            "apply": "1",
            **extra,
        })

    def test_root_shows_only_unfiled_rows_and_a_folder_shows_its_own(self):
        f = self._folder("Old")
        self._file(f, self.a1, self.a2)

        self.assertEqual(self._rows(ANNOTATORS), {self.a3})
        self.assertEqual(self._rows(f"{ANNOTATORS}?folder={f.pk}"), {self.a1, self.a2})
        self.assertEqual(self._rows(f"{ANNOTATORS}?folder=all"), {self.a1, self.a2, self.a3})

    def test_searching_from_the_root_searches_every_folder(self):
        f = self._folder("Old")
        self._file(f, self.a1)
        self.assertEqual(self._rows(f"{ANNOTATORS}?q=a1"), {self.a1})

    def test_folder_param_survives_sorting_and_filters(self):
        f = self._folder("Old")
        self._file(f, self.a1)
        resp = self.client.get(f"{ANNOTATORS}?folder={f.pk}&o=1&status__exact=active")
        # Not bounced to ?e=1 as an unknown lookup.
        self.assertEqual(resp.status_code, 200)
        cl = resp.context["cl"]
        self.assertEqual(set(cl.result_list), {self.a1})
        self.assertIn(f"folder={f.pk}", cl.get_query_string({"o": "2"}))

    def test_unknown_folder_id_falls_back_to_the_root(self):
        other = self._folder("Datasets folder", model=Dataset)
        self._file(self._folder("Old"), self.a1)
        self.assertEqual(self._rows(f"{ANNOTATORS}?folder={other.pk}"), {self.a2, self.a3})
        self.assertEqual(self._rows(f"{ANNOTATORS}?folder=nope"), {self.a2, self.a3})

    def test_move_action_files_rows_and_moves_them_between_folders(self):
        f1, f2 = self._folder("One"), self._folder("Two")
        self.assertEqual(self._move([self.a1.pk, self.a2.pk], folder=str(f1.pk)).status_code, 302)
        self.assertEqual(self._rows(f"{ANNOTATORS}?folder={f1.pk}"), {self.a1, self.a2})

        self._move([self.a1.pk], url=f"{ANNOTATORS}?folder={f1.pk}", folder=str(f2.pk))
        self.assertEqual(self._rows(f"{ANNOTATORS}?folder={f1.pk}"), {self.a2})
        self.assertEqual(self._rows(f"{ANNOTATORS}?folder={f2.pk}"), {self.a1})

        self._move([self.a1.pk], url=f"{ANNOTATORS}?folder={f2.pk}", folder="root")
        self.assertEqual(self._rows(ANNOTATORS), {self.a1, self.a3})
        self.assertEqual(FolderItem.objects.filter(object_id=str(self.a1.pk)).count(), 0)

    def test_action_posted_to_the_root_reaches_rows_filed_in_a_folder(self):
        # The React console posts actions to the bare changelist URL; the
        # posted pks pick the rows, wherever they're filed.
        f1, f2 = self._folder("One"), self._folder("Two")
        self._file(f1, self.a1, self.a2)
        self._move([self.a1.pk, self.a2.pk], folder=str(f2.pk))
        self.assertEqual(self._rows(f"{ANNOTATORS}?folder={f2.pk}"), {self.a1, self.a2})

    def test_move_action_can_create_the_destination(self):
        self._move([self.a3.pk], new_folder="Fresh")
        folder = AdminFolder.objects.get(name="Fresh", content_type=self.ct, section=None)
        self.assertEqual(self._rows(f"{ANNOTATORS}?folder={folder.pk}"), {self.a3})

    def test_move_action_first_pass_renders_the_picker(self):
        self._folder("One")
        resp = self.client.post(ANNOTATORS, {"action": "move_to_folder", "_selected_action": [str(self.a1.pk)]})
        self.assertEqual(resp.status_code, 200)
        self.assertContains(resp, "One")

    def test_create_rename_delete_from_the_folder_bar(self):
        resp = self.client.post(ANNOTATORS, {"_folder_op": "create", "name": "Archive"})
        folder = AdminFolder.objects.get(name="Archive")
        self.assertRedirects(resp, f"{ANNOTATORS}?folder={folder.pk}", fetch_redirect_response=False)

        self.client.post(f"{ANNOTATORS}?folder={folder.pk}", {"_folder_op": "rename", "folder": folder.pk, "name": "Old"})
        folder.refresh_from_db()
        self.assertEqual(folder.name, "Old")

        self._file(folder, self.a1)
        resp = self.client.post(f"{ANNOTATORS}?folder={folder.pk}", {"_folder_op": "delete", "folder": folder.pk})
        self.assertRedirects(resp, ANNOTATORS, fetch_redirect_response=False)
        self.assertFalse(AdminFolder.objects.exists())
        self.assertTrue(Annotator.objects.filter(pk=self.a1.pk).exists())
        self.assertEqual(self._rows(ANNOTATORS), {self.a1, self.a2, self.a3})

    def test_rename_onto_an_existing_name_is_refused(self):
        self._folder("A")
        b = self._folder("B")
        self.client.post(ANNOTATORS, {"_folder_op": "rename", "folder": b.pk, "name": "A"})
        b.refresh_from_db()
        self.assertEqual(b.name, "B")

    def test_folder_counts_skip_deleted_rows(self):
        f = self._folder("Old")
        self._file(f, self.a1, self.a2)
        self.a2.delete()
        nav = self.client.get(ANNOTATORS).context["cl"].folder_nav
        self.assertEqual([e["count"] for e in nav["folders"]], [1])

    def test_each_section_front_has_its_own_folders(self):
        section = AdminSection.objects.create(slug="proj-x", name="Project X")
        for obj in (self.a1, self.a2):
            SectionAssignment.objects.create(content_type=self.ct, object_id=str(obj.pk), section=section)
        main_folder = self._folder("Main only")
        self._file(main_folder, self.a1)

        section_url = "/admin/s/proj-x/fleet/annotator/"
        nav = self.client.get(section_url).context["cl"].folder_nav
        self.assertEqual(nav["folders"], [])
        # Filed on main, still at the root on the section front.
        self.assertEqual(self._rows(section_url), {self.a1, self.a2})

        resp = self.client.post(section_url, {"_folder_op": "create", "name": "Main only"})
        section_folder = AdminFolder.objects.get(section=section)
        self.assertEqual(resp["Location"], f"{section_url}?folder={section_folder.pk}")
        self._move([self.a2.pk], url=section_url, folder=str(section_folder.pk))
        self.assertEqual(self._rows(section_url), {self.a1})
        # Main's own filing is untouched.
        self.assertEqual(self._rows(ANNOTATORS), {self.a2, self.a3})

    def test_adding_from_inside_a_folder_files_the_new_row_there(self):
        f = self._folder("Shared", model=TagSet)
        resp = self.client.post(
            f"/admin/fleet/tagset/add/?_changelist_filters=folder%3D{f.pk}",
            {"name": "PPE questions", "description": ""},
        )
        self.assertEqual(resp.status_code, 302)
        tag_set = TagSet.objects.get(name="PPE questions")
        self.assertEqual(self._rows(f"/admin/fleet/tagset/?folder={f.pk}"), {tag_set})
        self.assertEqual(self._rows("/admin/fleet/tagset/"), set())

    def test_popups_are_not_folder_scoped(self):
        self._file(self._folder("Old"), self.a1)
        resp = self.client.get(f"{ANNOTATORS}?_popup=1")
        self.assertEqual(set(resp.context["cl"].result_list), {self.a1, self.a2, self.a3})
        self.assertNotContains(resp, "folder-bar")

    def test_every_registered_changelist_still_renders(self):
        from django.contrib import admin

        for model, model_admin in admin.site._registry.items():
            if model in (AdminSection, SectionAssignment):
                continue
            url = f"/admin/{model._meta.app_label}/{model._meta.model_name}/"
            with self.subTest(url=url):
                resp = self.client.get(url)
                self.assertIn(resp.status_code, (200, 302), url)


class NestedFolderTests(FolderTests):
    """Nesting on top of everything ``FolderTests`` already covers (its tests
    re-run here unchanged, which checks flat folders still behave)."""

    def _nav(self, url):
        return self.client.get(url).context["cl"].folder_nav

    def test_a_folder_shows_its_own_rows_and_its_subfolders(self):
        top = self._folder("Top")
        sub = self._folder("Sub", parent=top)
        self._file(top, self.a1)
        self._file(sub, self.a2)

        self.assertEqual(self._rows(ANNOTATORS), {self.a3})
        self.assertEqual(self._rows(f"{ANNOTATORS}?folder={top.pk}"), {self.a1})
        self.assertEqual(self._rows(f"{ANNOTATORS}?folder={sub.pk}"), {self.a2})

        root_nav = self._nav(ANNOTATORS)
        self.assertEqual([e["folder"] for e in root_nav["folders"]], [top])
        self.assertEqual([e["count"] for e in root_nav["folders"]], [2])  # includes the subfolder

        nav = self._nav(f"{ANNOTATORS}?folder={sub.pk}")
        self.assertEqual([p["folder"] for p in nav["path"]], [top, sub])
        self.assertEqual(nav["parent"], top)
        self.assertEqual([(t["folder"], t["depth"]) for t in nav["tree"]], [(top, 0), (sub, 1)])

    def test_searching_inside_a_folder_covers_its_subfolders(self):
        top = self._folder("Top")
        sub = self._folder("Sub", parent=top)
        self._file(sub, self.a2)
        self.assertEqual(self._rows(f"{ANNOTATORS}?folder={top.pk}&q=a2"), {self.a2})

    def test_create_from_inside_a_folder_makes_a_subfolder(self):
        top = self._folder("Top")
        self.client.post(f"{ANNOTATORS}?folder={top.pk}", {"_folder_op": "create", "name": "Sub"})
        sub = AdminFolder.objects.get(name="Sub")
        self.assertEqual(sub.parent, top)
        # The same name is fine under another parent.
        self.client.post(ANNOTATORS, {"_folder_op": "create", "name": "Sub"})
        self.assertEqual(AdminFolder.objects.filter(name="Sub").count(), 2)

    def test_move_action_new_folder_lands_inside_the_open_folder(self):
        top = self._folder("Top")
        self._file(top, self.a1)  # an action only sees the rows the open folder shows
        self._move([self.a1.pk], url=f"{ANNOTATORS}?folder={top.pk}", new_folder="Fresh")
        fresh = AdminFolder.objects.get(name="Fresh")
        self.assertEqual(fresh.parent, top)
        self.assertEqual(self._rows(f"{ANNOTATORS}?folder={fresh.pk}"), {self.a1})

    def test_move_folder_and_refuse_cycles(self):
        a, b = self._folder("A"), self._folder("B")
        b_child = self._folder("Child", parent=b)
        self.client.post(ANNOTATORS, {"_folder_op": "move", "folder": b.pk, "parent": a.pk})
        b.refresh_from_db()
        self.assertEqual(b.parent, a)

        # Into its own descendant: refused.
        self.client.post(ANNOTATORS, {"_folder_op": "move", "folder": a.pk, "parent": b_child.pk})
        a.refresh_from_db()
        self.assertIsNone(a.parent)

        self.client.post(ANNOTATORS, {"_folder_op": "move", "folder": b.pk, "parent": "root"})
        b.refresh_from_db()
        self.assertIsNone(b.parent)

    def test_move_folder_refuses_a_name_clash(self):
        a = self._folder("A")
        self._folder("Same", parent=a)
        loose = self._folder("Same")
        self.client.post(ANNOTATORS, {"_folder_op": "move", "folder": loose.pk, "parent": a.pk})
        loose.refresh_from_db()
        self.assertIsNone(loose.parent)

    def test_delete_moves_rows_and_subfolders_up_one_level(self):
        top = self._folder("Top")
        mid = self._folder("Mid", parent=top)
        self._folder("Leaf", parent=mid)
        self._folder("Leaf", parent=top)  # clashes once Mid's Leaf moves up
        self._file(mid, self.a1)

        resp = self.client.post(f"{ANNOTATORS}?folder={mid.pk}", {"_folder_op": "delete", "folder": mid.pk})
        self.assertRedirects(resp, f"{ANNOTATORS}?folder={top.pk}", fetch_redirect_response=False)
        self.assertFalse(AdminFolder.objects.filter(pk=mid.pk).exists())
        self.assertEqual(sorted(top.children.values_list("name", flat=True)), ["Leaf", "Leaf (2)"])
        self.assertEqual(self._rows(f"{ANNOTATORS}?folder={top.pk}"), {self.a1})

    def test_delete_a_folder_whose_child_has_the_same_name(self):
        outer = self._folder("Same")
        inner = self._folder("Same", parent=outer)
        self.client.post(ANNOTATORS, {"_folder_op": "delete", "folder": outer.pk})
        inner.refresh_from_db()
        self.assertIsNone(inner.parent)
        self.assertEqual(inner.name, "Same")

    def test_console_folder_payload_and_ops(self):
        top = self._folder("Top")
        sub = self._folder("Sub", parent=top)
        self._file(sub, self.a1)
        data = self.client.get(f"/api/r/fleet/annotator/?folder={sub.pk}").json()["folders"]
        self.assertEqual([p["name"] for p in data["path"]], ["Top", "Sub"])
        self.assertEqual([(t["label"], t["depth"]) for t in data["tree"]], [("Top", 0), ("Top / Sub", 1)])

        api = "/api/r/fleet/annotator/folders"
        resp = self.client.post(api, {"op": "create", "name": "Deep", "parent": sub.pk}, content_type="application/json")
        self.assertEqual(resp.status_code, 200)
        deep = AdminFolder.objects.get(name="Deep")
        self.assertEqual(deep.parent, sub)

        resp = self.client.post(api, {"op": "move", "folder": top.pk, "parent": deep.pk}, content_type="application/json")
        self.assertEqual(resp.status_code, 400)
        resp = self.client.post(api, {"op": "move", "folder": deep.pk, "parent": "root"}, content_type="application/json")
        self.assertEqual(resp.status_code, 200)
        deep.refresh_from_db()
        self.assertIsNone(deep.parent)

        resp = self.client.post(api, {"op": "delete", "folder": sub.pk}, content_type="application/json")
        self.assertEqual(resp.json()["parent"], top.pk)
        self.assertEqual(FolderItem.objects.get(object_id=str(self.a1.pk)).folder, top)


class PathsByObjectTests(FolderTests):
    def test_full_path_with_the_main_front_winning_over_a_section(self):
        from admin_folders import services
        section = AdminSection.objects.create(name="Proj", slug="proj")
        top = self._folder("Train")
        sub = self._folder("CCTV", parent=top)
        elsewhere = self._folder("Elsewhere", section=section)
        self._file(sub, self.a1)
        self._file(elsewhere, self.a1, self.a2)

        paths = services.paths_by_object(Annotator)

        self.assertEqual(paths[str(self.a1.pk)], "Train / CCTV")
        self.assertEqual(paths[str(self.a2.pk)], "Elsewhere")
        self.assertNotIn(str(self.a3.pk), paths)
