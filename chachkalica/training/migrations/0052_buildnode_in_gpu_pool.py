from django.db import migrations, models


class Migration(migrations.Migration):

    dependencies = [
        ("training", "0051_exportrun_triton"),
    ]

    operations = [
        migrations.AddField(
            model_name="buildnode",
            name="in_gpu_pool",
            field=models.BooleanField(
                default=True, verbose_name="in GPU pool",
                help_text="Let the GPU pool schedule trainings and evals here. Turn off for a "
                          "machine whose GPU belongs to someone else's work, such as the image-"
                          "generation box: it can still build engines, serve synthetic runs and "
                          "take jobs pinned to it by hand.",
            ),
        ),
    ]
