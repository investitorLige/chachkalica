"""The data machine from the command line. The settings page starts these too."""

import json
import secrets

from django.core.management.base import BaseCommand, CommandError

from datamachine import docker as dk
from datamachine import organize, ssh, switch, transfer, watch
from datamachine import state as front_state


class Command(BaseCommand):
    help = __doc__

    def add_arguments(self, parser):
        sub = parser.add_subparsers(dest="what", required=True)
        sub.add_parser("status", help="What this front is attached to.")
        copy = sub.add_parser("copy", help="Copy data/ to the data machine (safe to repeat).")
        copy.add_argument("--limit-mb", type=int, default=0, help="Megabytes per second at most.")
        move = sub.add_parser("switch", help="Switch over, or back. Stops and restarts the app.")
        move.add_argument("mode", choices=switch.MODES)
        move.add_argument("--front-id", default="")
        move.add_argument("--force", action="store_true",
                          help="Detach although the data machine is gone for good. Loses changes not uploaded yet.")
        sort = sub.add_parser("organize", help="Sort the files there into project folders.")
        sort.add_argument("--dry-run", action="store_true")
        sort.add_argument("--undo", action="store_true", help="Put everything back at its old name.")
        sort.add_argument("--archive", nargs="*", default=[], metavar="PATH",
                          help="Also set aside these folders, which no row owns, in archive/unused.")
        sub.add_parser("watch", help="Restart containers left on a mount that was replaced.")
        sub.add_parser("setup-code", help="The code that opens the setup page without signing in.")

    def handle(self, *args, what, **options):
        try:
            if what == "copy":
                transfer.run(limit_mb=options["limit_mb"])
            elif what == "switch":
                if not switch.HOST_APP.is_dir():  # it restarts this very container
                    force = ["--force"] if options["force"] else []
                    dk.start_helper(switch.CONTAINER, "data_machine", "switch", options["mode"],
                                    "--front-id", options["front_id"], *force)
                    self.stdout.write(f"Started. Follow it with: docker logs -f {switch.CONTAINER}")
                    return
                switch.run(options["mode"], options["front_id"], force=options["force"])
            elif what == "organize":
                if options["dry_run"]:
                    job, problems = organize.build_job(options["archive"])
                    out = {"moves": len(job["moves"]), "archive": job["archive"], "problems": problems}
                else:
                    out = organize.run(archive=options["archive"], undo=options["undo"])
                self.stdout.write(json.dumps(out, indent=2))
            elif what == "watch":
                watch.run()
            elif what == "setup-code":
                self.stdout.write(setup_code())
            else:
                state = front_state.load()
                where = f"{ssh.destination(state)}:{state['root_path']}" if state["host"] else "not set"
                self.stdout.write(f"{'attached to' if state['attached'] else 'not attached;'} {where}")
        except ssh.DataMachineError as exc:
            raise CommandError(str(exc)) from exc


def setup_code() -> str:
    """Made once per front and readable only on the machine itself."""
    file = front_state.front_dir() / "setup-code"
    if not file.exists():
        front_state.write_json(file, {"code": secrets.token_hex(4)})
    return front_state.read_json(file)["code"]
