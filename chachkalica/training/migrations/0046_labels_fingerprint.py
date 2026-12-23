from django.db import migrations, models


class Migration(migrations.Migration):

    dependencies = [
        ('training', '0045_rtdetr_gun_recipe'),
    ]

    operations = [
        migrations.AddField(
            model_name='evalrun',
            name='labels_fingerprint',
            field=models.CharField(blank=True, editable=False, max_length=40),
        ),
    ]
