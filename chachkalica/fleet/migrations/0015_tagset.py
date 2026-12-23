"""Move annotation tags off ``Dataset`` and onto a reusable ``TagSet``.

Every dataset that already carries tags gets a tag set of its own (named after
the dataset) holding exactly those tags, and is assigned to it — so nothing
changes for projects already set up. The new set is also put on every admin
section its dataset is on, or it would be invisible to that section's setup
picker.
"""

import django.db.models.deletion
from django.db import migrations, models


def tags_to_sets(apps, schema_editor):
    Dataset = apps.get_model("fleet", "Dataset")
    AnnotationTag = apps.get_model("fleet", "AnnotationTag")
    TagSet = apps.get_model("fleet", "TagSet")
    ContentType = apps.get_model("contenttypes", "ContentType")
    SectionAssignment = apps.get_model("admin_sections", "SectionAssignment")

    dataset_ct = ContentType.objects.filter(app_label="fleet", model="dataset").first()
    tagset_ct, _ = ContentType.objects.get_or_create(app_label="fleet", model="tagset")

    for dataset in Dataset.objects.all():
        tags = AnnotationTag.objects.filter(dataset=dataset)
        if not tags.exists():
            continue
        tag_set = TagSet.objects.create(name=dataset.name)
        tags.update(tag_set=tag_set)
        dataset.tag_set = tag_set
        dataset.save(update_fields=["tag_set"])
        if dataset_ct is None:
            continue
        for assignment in SectionAssignment.objects.filter(
            content_type=dataset_ct, object_id=str(dataset.pk)
        ):
            SectionAssignment.objects.get_or_create(
                content_type=tagset_ct, object_id=str(tag_set.pk),
                section_id=assignment.section_id,
            )


def sets_to_tags(apps, schema_editor):
    """Give every dataset its own copy of its set's tags; drop unused sets' tags."""
    Dataset = apps.get_model("fleet", "Dataset")
    AnnotationTag = apps.get_model("fleet", "AnnotationTag")
    TagSet = apps.get_model("fleet", "TagSet")

    for tag_set in TagSet.objects.all():
        tags = list(AnnotationTag.objects.filter(tag_set=tag_set))
        datasets = list(Dataset.objects.filter(tag_set=tag_set))
        if not datasets:
            AnnotationTag.objects.filter(pk__in=[t.pk for t in tags]).delete()
            continue
        AnnotationTag.objects.filter(pk__in=[t.pk for t in tags]).update(dataset=datasets[0])
        for dataset in datasets[1:]:
            for tag in tags:
                tag.pk = None
                tag.dataset = dataset
                tag.save()


class Migration(migrations.Migration):

    dependencies = [
        ("admin_sections", "0002_remove_sectionassignment_one_section_per_object_and_more"),
        ("contenttypes", "0002_remove_content_type_name"),
        ("fleet", "0014_datasetinferencerun_detector_min_person_box_area"),
    ]

    operations = [
        migrations.CreateModel(
            name="TagSet",
            fields=[
                ("id", models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name="ID")),
                ("name", models.CharField(max_length=255)),
                ("description", models.TextField(blank=True)),
                ("created_at", models.DateTimeField(auto_now_add=True)),
                ("updated_at", models.DateTimeField(auto_now=True)),
            ],
            options={
                "verbose_name": "tag set",
                "verbose_name_plural": "tag sets",
                "ordering": ["name", "pk"],
            },
        ),
        migrations.AddField(
            model_name="dataset",
            name="tag_set",
            field=models.ForeignKey(
                blank=True, null=True, on_delete=django.db.models.deletion.PROTECT,
                related_name="datasets", to="fleet.tagset",
                help_text="The annotation tags compiled into this dataset's Label Studio "
                          "projects. Blank = boxes and polygons only.",
            ),
        ),
        migrations.AddField(
            model_name="annotationtag",
            name="tag_set",
            field=models.ForeignKey(
                null=True, on_delete=django.db.models.deletion.CASCADE,
                related_name="tags", to="fleet.tagset",
            ),
        ),
        migrations.RemoveConstraint(
            model_name="annotationtag",
            name="fleet_annotationtag_dataset_name_unique",
        ),
        # Nullable before it goes, so the reverse can re-add it and fill it in.
        migrations.AlterField(
            model_name="annotationtag",
            name="dataset",
            field=models.ForeignKey(
                null=True, on_delete=django.db.models.deletion.CASCADE,
                related_name="tags", to="fleet.dataset",
            ),
        ),
        migrations.RunPython(tags_to_sets, sets_to_tags),
        migrations.RemoveField(model_name="annotationtag", name="dataset"),
        migrations.AlterField(
            model_name="annotationtag",
            name="tag_set",
            field=models.ForeignKey(
                on_delete=django.db.models.deletion.CASCADE,
                related_name="tags", to="fleet.tagset",
            ),
        ),
        migrations.AlterModelOptions(
            name="annotationtag",
            options={
                "ordering": ["tag_set", "scope", "order", "pk"],
                "verbose_name": "annotation tag",
                "verbose_name_plural": "annotation tags",
            },
        ),
        migrations.AddConstraint(
            model_name="annotationtag",
            constraint=models.UniqueConstraint(
                fields=("tag_set", "name"), name="fleet_annotationtag_tag_set_name_unique",
            ),
        ),
    ]
