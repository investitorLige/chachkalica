"""Files moved aside by "Delete with files", kept until ``purge_after``.

A row records one path that was moved out of ``data/`` into the trash folder.
The database rows the files belonged to are already gone; this table is what
remains of them, so the files can be put back (``restore``) or removed early.
"""

from django.db import models
from django.utils import timezone


class TrashItem(models.Model):
    TRASHED = "trashed"
    RESTORED = "restored"
    PURGED = "purged"
    FAILED = "failed"
    STATE_CHOICES = [
        (TRASHED, "in trash"),
        (RESTORED, "restored"),
        (PURGED, "purged"),
        (FAILED, "purge failed"),
    ]

    batch = models.CharField(max_length=32, db_index=True,
                             help_text="Every path moved by one delete shares a batch.")
    owner = models.CharField(max_length=512,
                             help_text="The row the files belonged to, e.g. “Dataset #45 · cars”.")
    owner_model = models.CharField(max_length=128, blank=True)
    original_path = models.CharField(max_length=2048)
    trash_path = models.CharField(max_length=2048)
    is_dir = models.BooleanField(default=False)
    size_bytes = models.BigIntegerField(null=True, blank=True)
    trashed_by = models.CharField(max_length=150, blank=True)
    trashed_at = models.DateTimeField(default=timezone.now)
    purge_after = models.DateTimeField(db_index=True)
    state = models.CharField(max_length=16, choices=STATE_CHOICES, default=TRASHED, db_index=True)
    finished_at = models.DateTimeField(null=True, blank=True)
    error = models.TextField(blank=True)

    class Meta:
        ordering = ["-trashed_at", "pk"]
        verbose_name = "trashed file"
        verbose_name_plural = "trash"

    def __str__(self) -> str:
        return f"{self.original_path} ({self.get_state_display()})"
