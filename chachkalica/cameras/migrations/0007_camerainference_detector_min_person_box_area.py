from django.db import migrations, models


class Migration(migrations.Migration):

    dependencies = [
        ('cameras', '0006_alter_camerainference_detector_min_box_size'),
    ]

    operations = [
        migrations.AddField(
            model_name='camerainference',
            name='detector_min_person_box_area',
            field=models.FloatField(blank=True, help_text="Drop detected people whose box area (width × height, in square pixels) is under this, measured on the detector's own box — before the expand ratio pads it and before the minimum crop size grows it. Blank or 0 = keep every detected person. Normally carried over from the model's bundle rather than typed here; match what the model was trained with. Used by people_detect_first / batch_people.", null=True, verbose_name='Minimum person box area (px²)'),
        ),
    ]
