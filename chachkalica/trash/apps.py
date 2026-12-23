from django.apps import AppConfig


class TrashConfig(AppConfig):
    default_auto_field = "django.db.models.BigAutoField"
    name = "trash"
    verbose_name = "Trash"

    def ready(self):
        # After admin_sections and admin_folders in INSTALLED_APPS: both swap each
        # registered ModelAdmin's class for a subclass, and this wraps the result.
        from trash.registry import install_actions

        install_actions()

        import sys

        if "rqworker" in sys.argv and "default" in sys.argv:
            from trash.services import ensure_purge_scheduled

            ensure_purge_scheduled()
