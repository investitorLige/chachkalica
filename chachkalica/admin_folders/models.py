"""Display-only folders for any admin changelist.

Purely an organizational layer on the admin front: nothing outside this app
reads it, and like ``admin_sections`` it needs no migration on the organized
model's own table — membership is keyed by ContentType + object id.

Folders nest (``parent``; null means top level) and belong to one admin
*front* — the main ``/admin/`` (``section`` null) or one ``AdminSection`` — so
each project's front gets its own folder tree for the same model. A folder's
parent is always on the same front and model (callers resolve it through
``services.get_folder``). A row sits in at most one folder per front
(enforced by ``services.move_to_folder``); no ``FolderItem`` for that front
just means it's at the root.
"""

from django.contrib.contenttypes.models import ContentType
from django.db import models

from admin_sections.models import AdminSection


class AdminFolder(models.Model):
    content_type = models.ForeignKey(ContentType, on_delete=models.CASCADE)
    section = models.ForeignKey(
        AdminSection, null=True, blank=True, on_delete=models.CASCADE, related_name="folders",
        help_text="The admin front this folder lives on; empty means the main /admin/.",
    )
    parent = models.ForeignKey(
        "self", null=True, blank=True, on_delete=models.CASCADE, related_name="children",
        help_text="The folder this one sits in; empty means the top level.",
    )
    name = models.CharField(max_length=100)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["name"]
        constraints = [
            models.UniqueConstraint(
                fields=["content_type", "section", "parent", "name"],
                nulls_distinct=False,
                name="one_folder_name_per_parent_per_front",
            ),
        ]

    def __str__(self):
        return self.name


class FolderItem(models.Model):
    """One "this row is filed in that folder" row. ``object_id`` is a plain
    CharField for the same reason as ``SectionAssignment.object_id``: it works
    whatever the target's pk type."""

    folder = models.ForeignKey(AdminFolder, on_delete=models.CASCADE, related_name="items")
    object_id = models.CharField(max_length=64)

    class Meta:
        constraints = [
            models.UniqueConstraint(fields=["folder", "object_id"], name="one_item_per_object_per_folder"),
        ]

    def __str__(self):
        return f"{self.folder.content_type} #{self.object_id} in {self.folder}"
