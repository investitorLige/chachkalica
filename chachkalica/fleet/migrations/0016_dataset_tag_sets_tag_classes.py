"""Let a dataset carry several tag sets, and tie every tag to classes.

``Dataset.tag_set`` (one FK) becomes ``Dataset.tag_sets`` (many-to-many through
``DatasetTagSet``, which keeps the old ``PROTECT``): each dataset's current set
becomes its only link. Tags gain a ``classes`` list; existing tags start with
none, which the tag editor and the setup check both flag until it's filled in.
"""

import django.db.models.deletion
from django.db import migrations, models


def fk_to_links(apps, schema_editor):
    Dataset = apps.get_model("fleet", "Dataset")
    DatasetTagSet = apps.get_model("fleet", "DatasetTagSet")
    DatasetTagSet.objects.bulk_create([
        DatasetTagSet(dataset_id=d.pk, tag_set_id=d.tag_set_id)
        for d in Dataset.objects.exclude(tag_set=None)
    ])


def links_to_fk(apps, schema_editor):
    """Keep the first set of each dataset — a single FK can't hold more."""
    Dataset = apps.get_model("fleet", "Dataset")
    DatasetTagSet = apps.get_model("fleet", "DatasetTagSet")
    for link in DatasetTagSet.objects.order_by("-pk"):
        Dataset.objects.filter(pk=link.dataset_id).update(tag_set_id=link.tag_set_id)


class Migration(migrations.Migration):

    dependencies = [
        ("fleet", "0015_tagset"),
    ]

    operations = [
        # Free the "datasets" reverse name for the many-to-many.
        migrations.AlterField(
            model_name="dataset",
            name="tag_set",
            field=models.ForeignKey(
                blank=True, null=True, on_delete=django.db.models.deletion.PROTECT,
                related_name="+", to="fleet.tagset",
            ),
        ),
        migrations.CreateModel(
            name="DatasetTagSet",
            fields=[
                ("id", models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name="ID")),
                ("dataset", models.ForeignKey(on_delete=django.db.models.deletion.CASCADE, to="fleet.dataset")),
                ("tag_set", models.ForeignKey(on_delete=django.db.models.deletion.PROTECT, to="fleet.tagset")),
            ],
            options={
                "constraints": [
                    models.UniqueConstraint(fields=("dataset", "tag_set"), name="fleet_datasettagset_unique"),
                ],
            },
        ),
        migrations.AddField(
            model_name="dataset",
            name="tag_sets",
            field=models.ManyToManyField(
                blank=True, related_name="datasets", through="fleet.DatasetTagSet", to="fleet.tagset",
                help_text="The annotation tags compiled into this dataset's Label Studio "
                          "projects — every tag of every chosen set. Blank = boxes and "
                          "polygons only.",
            ),
        ),
        migrations.RunPython(fk_to_links, links_to_fk),
        migrations.RemoveField(model_name="dataset", name="tag_set"),
        migrations.AddField(
            model_name="annotationtag",
            name="classes",
            field=models.JSONField(
                blank=True, default=list,
                help_text="The classes this tag is about. A box-wide tag is asked only on "
                          "regions of these classes; every one must be in the dataset's "
                          "classes.txt for it to be set up.",
            ),
        ),
    ]
