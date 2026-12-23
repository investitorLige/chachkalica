"""Show how the data would be split into one folder per project (moves nothing)."""

from collections import Counter

from django.core.management.base import BaseCommand

from fleet.services import data_layout, data_manifest


class Command(BaseCommand):
    help = __doc__

    def add_arguments(self, parser):
        # Required and the only mode so far, so a bare call can never come to mean "move".
        parser.add_argument("--dry-run", action="store_true", required=True)
        parser.add_argument("--full", action="store_true", help="Print every move.")

    def handle(self, *args, full, **options):
        index = data_manifest.build_index()
        moves, problems = data_layout.plan(index)
        for (place, kind), count in sorted(Counter((m.place, m.kind) for m in moves).items()):
            self.stdout.write(f"{place:28} {kind:14} {count}")
        if full:
            for move in moves:
                self.stdout.write(f"{move.src} -> {move.dst}")
        loose = [m for m in moves if m.place in ("unsorted", "shared")]
        for move in loose:
            self.stdout.write(f"{move.place}: {move.src}")
        self.stdout.write(f"\n{len(problems)} problem(s)")
        for problem in problems:
            self.stdout.write(f"  {problem}")
        owned_by_nobody = data_manifest.orphans(index)
        self.stdout.write(f"\n{len(owned_by_nobody)} folder(s) or file(s) no row owns")
        for rel in owned_by_nobody:
            self.stdout.write(f"  {rel}")
