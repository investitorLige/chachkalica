from django.db import migrations, models


class Migration(migrations.Migration):

    dependencies = [
        ('eval_pipelines', '0017_merge_20260928_1118'),
    ]

    operations = [
        migrations.AddField(
            model_name='pipelineevalrun',
            name='labels_fingerprint',
            field=models.CharField(blank=True, editable=False, max_length=40),
        ),
    ]
