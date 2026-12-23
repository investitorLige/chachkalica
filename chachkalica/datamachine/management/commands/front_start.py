"""What web runs before gunicorn: bring the database up to date, if that is safe.

Several fronts share one database. The newest code migrates it; a front whose code
is older than the database stops here with a message instead of running against
tables it does not know. A database that does not answer is no reason to stop: the
web process is what shows the page that can fix it.
"""

from django.conf import settings
from django.core.management import call_command
from django.core.management.base import BaseCommand, CommandError
from django.db import OperationalError, connection
from django.db.migrations.loader import MigrationLoader

from datamachine.management.commands.data_machine import setup_code

LOCK = 728301


class Command(BaseCommand):
    help = __doc__

    def handle(self, *args, **options):
        try:
            connection.ensure_connection()
        except OperationalError as exc:
            if not settings.DATA_MACHINE_ATTACHED:
                raise
            self.stderr.write(f"The data machine's database does not answer: {exc}")
            self._print_code()
            return
        unknown = unknown_migrations()
        if unknown:
            raise CommandError("The database was updated by a newer Chachkalica than this one "
                               f"({', '.join(unknown[:3])}). Update this front, then start it again.")
        with connection.cursor() as cursor:
            cursor.execute("select pg_advisory_lock(%s)", [LOCK])
        try:
            call_command("migrate", interactive=False)
        finally:
            with connection.cursor() as cursor:
                cursor.execute("select pg_advisory_unlock(%s)", [LOCK])
        self._print_code()

    def _print_code(self):
        self.stdout.write(f"Setup code for /app/setup on this front: {setup_code()}")


def unknown_migrations() -> list[str]:
    """Applied to the database, but not in this code. Only apps this code has:
    rows of a removed app are harmless."""
    loader = MigrationLoader(connection, ignore_no_migrations=True)
    known = set(loader.disk_migrations) | {
        key for m in loader.disk_migrations.values() for key in
        ((m.app_label, name) for _, name in m.replaces)}
    return sorted(f"{app}.{name}" for app, name in loader.applied_migrations
                  if app in loader.migrated_apps and (app, name) not in known)
