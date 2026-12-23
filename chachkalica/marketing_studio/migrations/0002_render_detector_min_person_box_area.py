from django.db import migrations, models


class Migration(migrations.Migration):

    dependencies = [
        ('marketing_studio', '0001_initial'),
    ]

    operations = [
        migrations.AddField(
            model_name='render',
            name='detector_min_person_box_area',
            field=models.FloatField(blank=True, null=True, verbose_name='Minimum person box area (px²)'),
        ),
    ]
