"""Write a ``chachkalica.json`` beside every dataset, run, eval and clip folder."""

import json

from django.core.management.base import BaseCommand

from fleet.services import data_manifest


class Command(BaseCommand):
    help = __doc__

    def add_arguments(self, parser):
        parser.add_argument("--dry-run", action="store_true", help="Count, write nothing.")
        parser.add_argument("--only", metavar="PATH",
                            help="One folder, relative to data/ (e.g. source/EXAMPLE_TEST_v2). "
                                 "With --dry-run its JSON is printed.")
        parser.add_argument("--orphans", action="store_true",
                            help="List folders no row owns, and write nothing.")

    def handle(self, *args, dry_run, only, orphans, **options):
        index = data_manifest.build_index()
        if orphans:
            for rel in data_manifest.orphans(index):
                self.stdout.write(rel)
            return
        found = data_manifest.manifests(index)
        if only:
            only = only.strip("/")
            if only not in found:
                self.stderr.write(f"No row owns {only}, or it does not exist.")
                return
            found = {only: found[only]}
            if dry_run:
                self.stdout.write(json.dumps(found[only], indent=2, ensure_ascii=False, default=str))
                return
        if dry_run:
            self.stdout.write(f"{len(found)} manifests would be checked; nothing written.")
            return
        written = sum(data_manifest.write(rel, body) for rel, body in found.items())
        self.stdout.write(f"{written} written, {len(found) - written} already up to date.")
