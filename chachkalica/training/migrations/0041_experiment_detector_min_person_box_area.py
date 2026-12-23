import django.core.validators
from django.db import migrations, models


class Migration(migrations.Migration):

    dependencies = [
        ('training', '0040_evalrun_class_map'),
    ]

    operations = [
        migrations.AddField(
            model_name='experiment',
            name='detector_drop_small_person_boxes',
            field=models.BooleanField(default=False, help_text="Discard detected people whose box is smaller than the minimum area beside this. Off = every detected person is cropped and kept, however small.", verbose_name='Drop the ones below'),
        ),
        migrations.AddField(
            model_name='experiment',
            name='detector_min_person_box_area',
            field=models.FloatField(default=0.0, help_text="Area floor in square pixels, measured on the person box the detector actually returned — before the expand ratio pads it and before the minimum crop size grows it, so neither can push a box back over the line. Width × height, not side length: a person seen edge-on is narrow but tall and still worth cropping, while a box small on both axes carries no usable detail. 64×64 = 4096 is a reasonable starting point for CCTV. Applied identically at train, val, test and serving, so the model is never trained on people it will not be shown. Only takes effect when 'Drop the ones below' is ticked; only used by people_detect_first / batch_people.", validators=[django.core.validators.MinValueValidator(0.0)], verbose_name='Minimum person box area (px²)'),
        ),
    ]
