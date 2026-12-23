from django.apps import AppConfig


class AdminFoldersConfig(AppConfig):
    default_auto_field = "django.db.models.BigAutoField"
    name = "admin_folders"
    verbose_name = "Admin Folders"

    def ready(self):
        # Must come after admin_sections in INSTALLED_APPS: its ready() is what
        # mirrors every registration onto section_site, and both registries
        # are wrapped below so folders work on every section front too.
        from django.contrib import admin

        from admin_folders.mixin import FolderAdmin
        from admin_sections.models import AdminSection, SectionAssignment
        from admin_sections.sites import section_site

        skipped = {AdminSection, SectionAssignment}

        # One subclass per distinct ModelAdmin class, shared by both sites —
        # same reasoning as admin_sections' scoped_cache.
        folder_cache = {}

        for site in (admin.site, section_site):
            for model, model_admin in site._registry.items():
                if model in skipped:
                    continue
                base_cls = model_admin.__class__
                if base_cls not in folder_cache:
                    folder_cache[base_cls] = type(base_cls.__name__, (FolderAdmin, base_cls), {})
                model_admin.__class__ = folder_cache[base_cls]
