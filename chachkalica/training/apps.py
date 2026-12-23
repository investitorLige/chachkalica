from django.apps import AppConfig


class TrainingConfig(AppConfig):
    default_auto_field = "django.db.models.BigAutoField"
    name = "training"
    verbose_name = "Training & Eval"

    def ready(self):
        # Register post_delete handlers that clean up on-disk run artifacts.
        from training import signals  # noqa: F401

        import sys

        if "rqworker" in sys.argv and "default" in sys.argv:
            # Every default-queue worker start: keep the daily engine sweep going.
            from training.services import engines

            engines.ensure_sweeping()
