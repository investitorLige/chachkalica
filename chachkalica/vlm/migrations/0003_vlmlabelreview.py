import django.db.models.deletion
from django.db import migrations, models


class Migration(migrations.Migration):

    dependencies = [
        ('fleet', '0006_fleetsettings_vlm_videos_dir'),
        ('vlm', '0002_vlmdatasetrun_vlmdatasetresult'),
    ]

    operations = [
        migrations.CreateModel(
            name='VlmLabelReview',
            fields=[
                ('id', models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name='ID')),
                ('labels_dir', models.CharField(help_text='The label set reviewed, as an absolute path.', max_length=1024)),
                ('image', models.CharField(help_text='The frame\'s basename, as the match table names it.', max_length=512)),
                ('model_label_snapshot', models.CharField(blank=True, max_length=255)),
                ('verify_status', models.CharField(blank=True, choices=[('queued', 'queued'), ('running', 'running'), ('ok', 'ok'), ('error', 'error')], max_length=16)),
                ('wrongness', models.FloatField(blank=True, help_text='How wrong the VLM judged the labels, 0 (right) to 1 (entirely wrong).', null=True)),
                ('verdict', models.TextField(blank=True, help_text="The VLM's one-line reason.")),
                ('issues', models.JSONField(blank=True, default=dict, help_text='Counts the VLM gave: missing, wrong, loose.')),
                ('verify_text', models.TextField(blank=True, help_text='Raw VLM output — unfiltered.')),
                ('verify_error', models.TextField(blank=True)),
                ('verified_labels_hash', models.CharField(blank=True, max_length=40)),
                ('verified_at', models.DateTimeField(blank=True, null=True)),
                ('reannotate_status', models.CharField(blank=True, choices=[('queued', 'queued'), ('running', 'running'), ('ok', 'ok'), ('error', 'error')], max_length=16)),
                ('reannotate_text', models.TextField(blank=True, help_text='Raw VLM output — unfiltered.')),
                ('reannotate_error', models.TextField(blank=True)),
                ('original_labels', models.TextField(blank=True, help_text='The label file before the first re-annotation; empty string for an empty file, null where there was no file at all.', null=True)),
                ('had_label_file', models.BooleanField(default=False)),
                ('new_labels', models.TextField(blank=True)),
                ('reannotated_at', models.DateTimeField(blank=True, null=True)),
                ('created_at', models.DateTimeField(auto_now_add=True)),
                ('updated_at', models.DateTimeField(auto_now=True)),
                ('dataset', models.ForeignKey(on_delete=django.db.models.deletion.CASCADE, related_name='vlm_label_reviews', to='fleet.dataset')),
                ('vlm_model', models.ForeignKey(blank=True, null=True, on_delete=django.db.models.deletion.SET_NULL, related_name='label_reviews', to='vlm.vlmmodel')),
            ],
            options={
                'verbose_name': 'label review',
                'verbose_name_plural': 'label reviews',
                'ordering': ['-updated_at'],
                'constraints': [models.UniqueConstraint(fields=('labels_dir', 'image'), name='vlm_label_review_unique')],
            },
        ),
    ]
