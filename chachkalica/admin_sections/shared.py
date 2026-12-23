"""Shared infra: rows every project needs (who can log in, who labels, where
training runs), tagged into all projects instead of belonging to one.

Two consequences, both handled here so callers agree on the list:

* A brand-new project gets these rows tagged in up front (``tag_shared_into``),
  so it isn't unusable until someone tags them by hand.
* A row created with no active project must NOT inherit sections through a
  link to one of these (``apps.tag_new_row``). Every shared row sits in every
  project, so inheriting from it spreads e.g. a new Label Studio project into
  all of them just because its annotator is shared. That's how the car labelling
  projects ended up in Gun and Cold Weapon on 2026-12-10.
"""

from django.apps import apps
from django.contrib.contenttypes.models import ContentType

SHARED_INFRA = (
    "auth.User",
    "fleet.Annotator",
    "fleet.FleetSettings",
    "training.TrainingSettings",
    "training.BuildNode",
    "vlm.VlmModel",
)


def shared_models():
    models = set()
    for label in SHARED_INFRA:
        try:
            models.add(apps.get_model(label)._meta.concrete_model)
        except LookupError:
            pass
    return models


def tag_shared_into(section):
    """Tag into ``section`` every shared-infra row already tagged into any
    other project (the union, so a row isn't dragged in just for existing,
    e.g. a stale user account that no project uses)."""
    from admin_sections.models import SectionAssignment

    cts = [ContentType.objects.get_for_model(m) for m in shared_models()]
    existing = (
        SectionAssignment.objects.filter(content_type__in=cts)
        .exclude(section=section)
        .values_list("content_type_id", "object_id")
        .distinct()
    )
    SectionAssignment.objects.bulk_create(
        [SectionAssignment(content_type_id=ct, object_id=oid, section=section) for ct, oid in existing],
        ignore_conflicts=True,
    )
