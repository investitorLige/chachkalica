from django.apps import AppConfig


class AdminSectionsConfig(AppConfig):
    default_auto_field = "django.db.models.BigAutoField"
    name = "admin_sections"
    verbose_name = "Admin Sections"

    def ready(self):
        # Every other app's admin.py has already run its admin.site.register()
        # calls by the time ANY app's ready() fires — django.contrib.admin's own
        # ready() (earlier in INSTALLED_APPS) is what calls autodiscover(), and
        # that imports every app's admin.py synchronously, this app's included.
        # So the registry below is already complete regardless of where
        # "admin_sections" sits among the custom apps in INSTALLED_APPS.
        from django.contrib import admin
        from django.contrib.contenttypes.models import ContentType
        from django.db.models.signals import post_save

        from admin_sections import context as section_context
        from admin_sections.actions import (
            ADD_ACTION_NAME,
            REMOVE_ACTION_NAME,
            add_to_section,
            remove_from_this_section,
        )
        from admin_sections.models import AdminSection, SectionAssignment
        from admin_sections.scoping import scope_queryset
        from admin_sections.sites import section_site

        # A section can't sensibly contain itself — these two are mirrored
        # below unscoped (no filtering, no add/remove actions), never with
        # SectionScopedAdmin mixed in.
        unscoped = {AdminSection, SectionAssignment}

        # Rows tagged into every project; a new row never inherits sections
        # through a link to one of them (see admin_sections/shared.py).
        from admin_sections.shared import shared_models
        shared = shared_models()

        class SectionScopedAdmin:
            """Mixed into every registered ModelAdmin's class below: filters
            each changelist down to the current admin section (if any) and
            adds the universal add/remove-from-section actions. Tagging new
            rows into the section they were created from is not done here but
            by ``tag_new_row`` below, so it also covers rows created outside
            the add form (actions, custom views, RQ jobs)."""

            def get_queryset(self, request):
                return scope_queryset(super().get_queryset(request), self.model, request)

            def get_actions(self, request):
                actions = super().get_actions(request)
                actions[ADD_ACTION_NAME] = (
                    add_to_section, ADD_ACTION_NAME, add_to_section.short_description,
                )
                # Only offered while viewing a section — "remove from *this*
                # section" is meaningless on the (always-unfiltered) main admin.
                if getattr(request, "admin_section_slug", None):
                    actions[REMOVE_ACTION_NAME] = (
                        remove_from_this_section, REMOVE_ACTION_NAME, remove_from_this_section.short_description,
                    )
                return actions

        # One dynamic subclass per distinct ModelAdmin class, not per model —
        # several apps register the same ModelAdmin class against more than one
        # model (e.g. eval_pipelines' PipelineEvalRunAdmin), and they can share it.
        scoped_cache = {}

        def scoped_class_for(base_cls):
            if base_cls not in scoped_cache:
                scoped_cache[base_cls] = type(
                    base_cls.__name__, (SectionScopedAdmin, base_cls), {}
                )
            return scoped_cache[base_cls]

        for model, model_admin in list(admin.site._registry.items()):
            if model in unscoped:
                # Mirrored as-is (no filtering, no actions) so this app_label
                # still resolves under section_urlconf too — third-party code
                # that calls the global admin.site directly regardless of which
                # site actually served the page (django-rq's dashboard does
                # exactly this in its own each_context() call) needs every app
                # in admin.site's registry to also exist here, or its own
                # reverse() calls 500 while a section is active.
                section_site.register(model, model_admin.__class__)
                continue
            scoped_cls = scoped_class_for(model_admin.__class__)
            model_admin.__class__ = scoped_cls
            # Mirror the (now scoped) registration onto the section front, so a
            # brand-new section starts with every model available but zero rows
            # — genuinely blank until something is transferred in.
            section_site.register(model, scoped_cls)

        # Concrete models, since that's what both post_save's sender (for a
        # plain Model.objects.create) and ContentType.get_for_model resolve a
        # proxy like FineTuningRun to.
        scoped_models = {
            m._meta.concrete_model for m in admin.site._registry if m not in unscoped
        }

        def parent_section_ids(obj, depth=3):
            """Sections of every scoped row ``obj`` points at through a
            forward FK / one-to-one — the fallback for rows created with no
            active section (see admin_sections/context.py). Walks on through
            parents that aren't admin-registered themselves (TrainedModel →
            TrainingRunResult → TrainingRun), a few hops at most."""
            ids = set()
            for field in obj._meta.concrete_fields:
                if not (field.many_to_one or field.one_to_one):
                    continue
                related = field.related_model._meta.concrete_model
                value = getattr(obj, field.attname)
                if value is None or related in unscoped or related in shared:
                    continue
                if related in scoped_models:
                    ids.update(SectionAssignment.objects.filter(
                        content_type=ContentType.objects.get_for_model(related),
                        object_id=str(value),
                    ).values_list("section_id", flat=True))
                elif depth > 1:
                    parent = getattr(obj, field.name, None)
                    if parent is not None:
                        ids |= parent_section_ids(parent, depth - 1)
            return ids

        def tag_new_row(sender, instance, created, raw=False, **kwargs):
            if not created or raw or sender._meta.concrete_model not in scoped_models:
                return
            active = section_context.current()
            if active == section_context.MAIN:
                return
            if active is section_context.UNSET:
                section_ids = parent_section_ids(instance)
            else:
                section_ids = set(
                    AdminSection.objects.filter(slug=active).values_list("pk", flat=True)
                )
            ct = ContentType.objects.get_for_model(sender)
            for section_id in section_ids:
                SectionAssignment.objects.get_or_create(
                    content_type=ct, object_id=str(instance.pk), section_id=section_id
                )

        post_save.connect(tag_new_row, dispatch_uid="admin_sections.tag_new_row")
