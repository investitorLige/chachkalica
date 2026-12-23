"""The "what does the current admin front show" logic, factored out of
``SectionScopedAdmin.get_queryset`` (apps.py) so other code can scope itself
the same way — e.g. a model's own add-form deciding what already exists
*on this front* rather than globally (see ``fleet.admin.DatasetAdminForm``).
"""

from django.contrib.contenttypes.models import ContentType

from admin_sections.models import SectionAssignment


def tag_targets(model, pks) -> list[tuple[ContentType, str]]:
    """The ``(content type, object id)`` a project tag on each of ``pks`` lives on.

    Normally the row itself. A model backed by a database view (``CombinedEval``)
    has no rows that are ever saved, so nothing would tag them: it says which
    real row stands behind each pk with a ``section_target(pk)`` classmethod.
    """
    target = getattr(model, "section_target", None)
    if target is None:
        ct = ContentType.objects.get_for_model(model)
        return [(ct, str(pk)) for pk in pks]
    return [(ContentType.objects.get_for_model(real), str(real_pk))
            for real, real_pk in map(target, pks)]


def scope_queryset(queryset, model, request):
    """Restrict ``queryset`` (over ``model``) to what ``request``'s admin
    front would show: unfiltered on main admin (or when ``request`` carries
    no section at all), or only rows tagged to the current section.
    """
    slug = getattr(request, "admin_section_slug", None)
    if not slug:
        return queryset
    sources = getattr(model, "section_sources", None)
    if sources is not None:  # a view: visible where the real rows are tagged
        pks = []
        for real, prefix in sources():
            ids = SectionAssignment.objects.filter(
                content_type=ContentType.objects.get_for_model(real), section__slug=slug,
            ).values_list("object_id", flat=True)
            pks.extend(f"{prefix}{pk}" for pk in ids)
        return queryset.filter(pk__in=pks)
    ct = ContentType.objects.get_for_model(model)
    ids = SectionAssignment.objects.filter(
        content_type=ct, section__slug=slug
    ).values_list("object_id", flat=True)
    return queryset.filter(pk__in=list(ids))
