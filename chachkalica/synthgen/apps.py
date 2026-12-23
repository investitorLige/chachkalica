from django.apps import AppConfig


class SynthgenConfig(AppConfig):
    default_auto_field = "django.db.models.BigAutoField"
    name = "synthgen"
    verbose_name = "Synthetic images"

    def ready(self):
        from django.db.models.signals import post_delete

        from synthgen import models

        def drop_cache(sender, instance, **kwargs):
            import shutil

            from synthgen.services.images import run_cache_dir

            shutil.rmtree(run_cache_dir(instance.pk), ignore_errors=True)

        post_delete.connect(drop_cache, sender=models.SynthRun, dispatch_uid="synthgen.drop_cache")
