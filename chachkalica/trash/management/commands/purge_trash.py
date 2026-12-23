from django.core.management.base import BaseCommand

from trash import services


class Command(BaseCommand):
    help = "Remove trashed files whose keep-until date has passed."

    def handle(self, *args, **options):
        out = services.purge_expired()
        self.stdout.write(f"purged {out['purged']}, failed {out['failed']}")
