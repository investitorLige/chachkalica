import tempfile
from pathlib import Path

import django_rq
from django.contrib.auth import get_user_model
from django.contrib.contenttypes.models import ContentType
from django.test import RequestFactory, TestCase
from django.urls import reverse

from admin_sections import context
from admin_sections.middleware import SectionAdminMiddleware
from admin_sections.models import AdminSection, SectionAssignment
from admin_sections.rq import META_KEY, SectionJob, SectionQueue
from fleet.models import Annotator, Dataset, FleetSettings, Project

User = get_user_model()


class SectionScopingTests(TestCase):
    """Exercises the mixin apps.py injects into every registered ModelAdmin:
    unassigned rows only ever show on the main /admin/, an AdminSection's own
    front only shows what's been added to it, and a row can belong to several
    sections (plus main) at once — this is membership, not a move."""

    def setUp(self):
        User.objects.create_superuser("admin", "admin@example.com", "pw")
        self.client.login(username="admin", password="pw")
        self.section = AdminSection.objects.create(slug="proj-x", name="Project X")
        self.other_section = AdminSection.objects.create(slug="proj-y", name="Project Y")
        self.a1 = Annotator.objects.create(username="a1")
        self.a2 = Annotator.objects.create(username="a2")

    def test_new_section_front_starts_blank(self):
        main = self.client.get("/admin/fleet/annotator/")
        section = self.client.get("/admin/s/proj-x/fleet/annotator/")

        self.assertEqual(main.status_code, 200)
        self.assertEqual(section.status_code, 200)
        self.assertEqual(main.context["cl"].result_count, 2)
        self.assertEqual(section.context["cl"].result_count, 0)

    def _add(self, pk, section, from_path="/admin/fleet/annotator/"):
        return self.client.post(
            from_path,
            {
                "action": "add_to_section",
                "_selected_action": [str(pk)],
                "apply": "1",
                "section": str(section.pk),
            },
        )

    def test_add_puts_the_row_on_the_section_front_without_removing_it_from_main(self):
        resp = self._add(self.a1.pk, self.section)
        self.assertEqual(resp.status_code, 302)
        self.assertTrue(
            SectionAssignment.objects.filter(object_id=str(self.a1.pk), section=self.section).exists()
        )

        section_page = self.client.get("/admin/s/proj-x/fleet/annotator/")
        self.assertEqual(section_page.context["cl"].result_count, 1)
        self.assertEqual(section_page.context["cl"].result_list[0], self.a1)

        main_page = self.client.get("/admin/fleet/annotator/")
        self.assertEqual(main_page.context["cl"].result_count, 2)

    def test_a_row_can_be_added_to_a_second_section_while_staying_in_the_first(self):
        self._add(self.a1.pk, self.section)
        self._add(self.a1.pk, self.other_section, from_path="/admin/s/proj-x/fleet/annotator/")

        self.assertEqual(
            set(SectionAssignment.objects.filter(object_id=str(self.a1.pk)).values_list("section__slug", flat=True)),
            {"proj-x", "proj-y"},
        )
        self.assertEqual(self.client.get("/admin/s/proj-x/fleet/annotator/").context["cl"].result_count, 1)
        self.assertEqual(self.client.get("/admin/s/proj-y/fleet/annotator/").context["cl"].result_count, 1)
        self.assertEqual(self.client.get("/admin/fleet/annotator/").context["cl"].result_count, 2)

    def test_adding_the_same_row_to_the_same_section_twice_is_a_no_op(self):
        self._add(self.a1.pk, self.section)
        self._add(self.a1.pk, self.section)  # should not raise (unique constraint) or duplicate
        self.assertEqual(
            SectionAssignment.objects.filter(object_id=str(self.a1.pk), section=self.section).count(), 1
        )

    def test_remove_from_this_section_only_detaches_the_current_one(self):
        self._add(self.a1.pk, self.section)
        self._add(self.a1.pk, self.other_section, from_path="/admin/s/proj-x/fleet/annotator/")

        self.client.post(
            "/admin/s/proj-x/fleet/annotator/",
            {"action": "remove_from_this_section", "_selected_action": [str(self.a1.pk)]},
        )

        self.assertFalse(
            SectionAssignment.objects.filter(object_id=str(self.a1.pk), section=self.section).exists()
        )
        self.assertTrue(
            SectionAssignment.objects.filter(object_id=str(self.a1.pk), section=self.other_section).exists()
        )
        self.assertEqual(self.client.get("/admin/fleet/annotator/").context["cl"].result_count, 2)

    def test_remove_from_this_section_action_is_not_offered_on_main_admin(self):
        resp = self.client.get("/admin/fleet/annotator/")
        cl_admin = resp.context["cl"].model_admin
        self.assertNotIn("remove_from_this_section", cl_admin.get_actions(resp.wsgi_request))
        self.assertIn("add_to_section", cl_admin.get_actions(resp.wsgi_request))

    def test_intermediate_page_renders_without_apply(self):
        resp = self.client.post(
            "/admin/fleet/annotator/",
            {"action": "add_to_section", "_selected_action": [str(self.a1.pk)]},
        )
        self.assertEqual(resp.status_code, 200)
        self.assertContains(resp, "Add to admin section")
        self.assertContains(resp, self.section.name)

    def test_anonymous_is_redirected_to_login_on_a_section_front(self):
        # Redirects to the *section's own* login, not the main admin's — each
        # front is a separate AdminSite instance with its own login view.
        self.client.logout()
        resp = self.client.get("/admin/s/proj-x/fleet/annotator/")
        self.assertEqual(resp.status_code, 302)
        self.assertIn("/admin/s/proj-x/login/", resp.url)

    def test_creating_a_section_redirects_straight_to_its_new_front(self):
        resp = self.client.post(
            "/admin/admin_sections/adminsection/add/",
            {"slug": "proj-z", "name": "Project Z"},
        )
        self.assertRedirects(resp, "/admin/s/proj-z/", fetch_redirect_response=False)

    def test_django_rq_dashboard_renders_under_a_section(self):
        # django-rq's Dashboard proxy model gets mirrored onto every section
        # like any other registered model, but its own dashboard view builds
        # its page context via admin.site.each_context(request) — hardcoded to
        # the *main* site, regardless of which site actually served the page.
        # That enumerates every app in the main site's registry (admin_sections
        # included) and needs each one to also resolve under the section's own
        # urlconf, or it 500s reversing the app-list link for it.
        resp = self.client.get("/admin/s/proj-x/django_rq/dashboard/")
        self.assertEqual(resp.status_code, 200)

    def test_visiting_a_section_does_not_leak_its_script_prefix_afterwards(self):
        # set_script_prefix is a thread-local, not per-request state — it must
        # be reset on every request (including non-section ones), not just set
        # when a section matches, or it sticks around for whatever's next.
        self.client.get("/admin/s/proj-x/fleet/annotator/")
        self.assertEqual(reverse("admin:index"), "/admin/")

    def test_adding_a_row_from_within_a_section_auto_tags_it_there(self):
        # Otherwise it would vanish from that same changelist right after
        # you created it — get_queryset only shows already-tagged rows.
        resp = self.client.post(
            "/admin/s/proj-x/fleet/annotator/add/",
            {"username": "new1", "status": "active", "_save": "Save"},
        )
        self.assertEqual(resp.status_code, 302)
        new_annotator = Annotator.objects.get(username="new1")
        self.assertTrue(
            SectionAssignment.objects.filter(
                object_id=str(new_annotator.pk), section=self.section
            ).exists()
        )
        self.assertEqual(
            self.client.get("/admin/s/proj-x/fleet/annotator/").context["cl"].result_count, 1
        )


def create_annotator_job(username):
    Annotator.objects.create(username=username)


class FlowStaysInItsSectionTests(TestCase):
    """Rows created *anywhere* during a section's flow — not just the admin's
    own add form — land on that section: admin actions calling
    ``objects.create`` directly, RQ jobs they enqueue, and background code
    creating children of section rows."""

    def setUp(self):
        User.objects.create_superuser("admin", "admin@example.com", "pw")
        self.client.login(username="admin", password="pw")
        self.section = AdminSection.objects.create(slug="proj-x", name="Project X")

    def sections_of(self, obj):
        return set(
            SectionAssignment.objects.filter(object_id=str(obj.pk), content_type__model=obj._meta.model_name)
            .values_list("section__slug", flat=True)
        )

    def test_row_created_outside_the_add_form_in_a_section_is_tagged(self):
        with context.active("proj-x"):
            a = Annotator.objects.create(username="in-action")
        self.assertEqual(self.sections_of(a), {"proj-x"})

    def test_row_created_from_main_admin_is_not_tagged_even_with_a_tagged_parent(self):
        dataset = Dataset.objects.create(name="ds")
        annotator = Annotator.objects.create(username="a")
        SectionAssignment.objects.create(content_type=ContentType.objects.get_for_model(Dataset),
                                         object_id=str(dataset.pk), section=self.section)
        with context.active(context.MAIN):
            project = Project.objects.create(dataset=dataset, annotator=annotator)
        self.assertEqual(self.sections_of(project), set())

    def test_row_created_with_no_context_inherits_its_parents_sections(self):
        dataset = Dataset.objects.create(name="ds")
        annotator = Annotator.objects.create(username="a")
        SectionAssignment.objects.create(content_type=ContentType.objects.get_for_model(Dataset),
                                         object_id=str(dataset.pk), section=self.section)
        project = Project.objects.create(dataset=dataset, annotator=annotator)
        self.assertEqual(self.sections_of(project), {"proj-x"})

    def test_no_context_row_does_not_inherit_through_a_shared_annotator(self):
        other = AdminSection.objects.create(slug="proj-y", name="Project Y")
        dataset = Dataset.objects.create(name="ds")
        annotator = Annotator.objects.create(username="a")
        ct = ContentType.objects.get_for_model(Annotator)
        for s in (self.section, other):
            SectionAssignment.objects.create(content_type=ct, object_id=str(annotator.pk), section=s)
        project = Project.objects.create(dataset=dataset, annotator=annotator)
        self.assertEqual(self.sections_of(project), set())

    def test_new_console_project_gets_the_shared_infra(self):
        annotator = Annotator.objects.create(username="a")
        dataset = Dataset.objects.create(name="ds")
        for obj in (annotator, dataset):
            SectionAssignment.objects.create(content_type=ContentType.objects.get_for_model(obj),
                                             object_id=str(obj.pk), section=self.section)
        r = self.client.post("/api/sections", data='{"name": "Fresh"}', content_type="application/json")
        self.assertEqual(r.status_code, 201, r.content)
        fresh = AdminSection.objects.get(slug="fresh")
        self.assertEqual(self.sections_of(annotator), {"proj-x", "fresh"})
        self.assertEqual(self.sections_of(dataset), {"proj-x"})

    def test_middleware_sets_the_context_for_the_length_of_the_request(self):
        seen = []
        middleware = SectionAdminMiddleware(lambda request: seen.append(context.current()))
        for path in ("/admin/s/proj-x/training/experiment/", "/admin/training/experiment/", "/hook"):
            middleware(RequestFactory().get(path))
        self.assertEqual(seen, ["proj-x", context.MAIN, context.UNSET])
        self.assertEqual(context.current(), context.UNSET)  # reset afterwards

    def test_enqueued_job_carries_and_restores_the_section(self):
        queue = django_rq.get_queue("default", is_async=False)
        self.assertIsInstance(queue, SectionQueue)
        with context.active("proj-x"):
            job = queue.create_job(create_annotator_job, args=("from-job",))
        self.assertIsInstance(job, SectionJob)
        self.assertEqual(job.meta[META_KEY], "proj-x")

        job.perform()  # outside any context, as a worker would
        self.assertEqual(self.sections_of(Annotator.objects.get(username="from-job")), {"proj-x"})


class DuplicateDatasetAcrossSectionsTests(TestCase):
    """A Dataset's ``name`` isn't unique at the DB level any more — two rows
    may point at the same on-disk directory, as long as they never end up
    visible on the same admin front together (main admin included)."""

    def setUp(self):
        User.objects.create_superuser("admin", "admin@example.com", "pw")
        self.client.login(username="admin", password="pw")
        self.proj_x = AdminSection.objects.create(slug="proj-x", name="Project X")
        self.proj_y = AdminSection.objects.create(slug="proj-y", name="Project Y")

        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        src = Path(self.tmp.name)
        (src / "shared_ds").mkdir()

        fs = FleetSettings.load()
        fs.source_dir = str(src)
        fs.save()

    def _add(self, name, path="/admin/fleet/dataset/add/"):
        return self.client.post(
            path, {"name": name, "storage_type": Dataset.LOCAL, "storage_root": "", "_save": "Save"}
        )

    def test_adding_from_a_section_scopes_the_taken_check_to_that_section(self):
        resp = self._add("shared_ds", "/admin/s/proj-x/fleet/dataset/add/")
        self.assertEqual(resp.status_code, 302)
        ds = Dataset.objects.get(name="shared_ds")
        self.assertTrue(
            SectionAssignment.objects.filter(object_id=str(ds.pk), section=self.proj_x).exists()
        )

    def test_the_same_directory_gets_an_independent_row_per_section(self):
        self._add("shared_ds", "/admin/s/proj-x/fleet/dataset/add/")
        resp = self._add("shared_ds", "/admin/s/proj-y/fleet/dataset/add/")
        self.assertEqual(resp.status_code, 302)

        self.assertEqual(Dataset.objects.filter(name="shared_ds").count(), 2)
        self.assertEqual(
            self.client.get("/admin/s/proj-x/fleet/dataset/").context["cl"].result_count, 1
        )
        self.assertEqual(
            self.client.get("/admin/s/proj-y/fleet/dataset/").context["cl"].result_count, 1
        )
        # Main is the unfiltered overview — it correctly shows both.
        self.assertEqual(
            self.client.get("/admin/fleet/dataset/").context["cl"].result_count, 2
        )

    def test_cannot_add_the_same_directory_twice_within_the_same_section(self):
        self._add("shared_ds", "/admin/s/proj-x/fleet/dataset/add/")
        resp = self._add("shared_ds", "/admin/s/proj-x/fleet/dataset/add/")
        self.assertEqual(resp.status_code, 200)  # form re-rendered with an error, not saved
        self.assertEqual(Dataset.objects.filter(name="shared_ds").count(), 1)

    def test_adding_from_main_still_excludes_names_used_anywhere(self):
        self._add("shared_ds", "/admin/s/proj-x/fleet/dataset/add/")
        resp = self._add("shared_ds", "/admin/fleet/dataset/add/")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(Dataset.objects.filter(name="shared_ds").count(), 1)


class CombinedEvalScopingTests(TestCase):
    """"All pipeline evals" is a database view: its rows show where the real eval is tagged."""

    def setUp(self):
        from eval_pipelines.models import CombinedEval, PipelineEvalRun
        from training.models import EvalRun

        self.CombinedEval = CombinedEval
        self.section = AdminSection.objects.create(slug="proj-x", name="Project X")
        AdminSection.objects.create(slug="proj-y", name="Project Y")
        dataset = Dataset.objects.create(name="ds")
        with context.active("proj-x"):
            self.pe = PipelineEvalRun.objects.create(dataset=dataset)
            self.be = EvalRun.objects.create(dataset=dataset)
        with context.active(context.MAIN):
            self.untagged = EvalRun.objects.create(dataset=dataset)

    def seen(self, slug):
        from django.test import RequestFactory
        from admin_sections.scoping import scope_queryset

        request = RequestFactory().get("/")
        request.admin_section_slug = slug
        return set(scope_queryset(self.CombinedEval.objects.all(), self.CombinedEval, request)
                   .values_list("pk", flat=True))

    def test_rows_follow_the_real_evals_project(self):
        self.assertEqual(self.seen("proj-x"), {f"pe-{self.pe.pk}", f"be-{self.be.pk}"})
        self.assertEqual(self.seen("proj-y"), set())
        self.assertEqual(len(self.seen(None)), 3)

    def test_tagging_a_combined_row_tags_the_real_eval(self):
        from admin_sections.scoping import tag_targets

        [(ct, pk)] = tag_targets(self.CombinedEval, [f"be-{self.untagged.pk}"])
        self.assertEqual((ct.model, pk), ("evalrun", str(self.untagged.pk)))
