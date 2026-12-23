"""Keeps every container on the current mount while this front is attached.

A container started while the data folder was mounted holds that mount. If rclone
had to start again (it crashed, or the machine booted in another order), that
container is left on a dead one and has to be restarted. This runs as a small
container next to the mount helper. It also repeats the sorting into project folders.

It reads the other containers' mounts from ``/proc``, hence ``--pid host``.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

from datamachine import docker as dk
from datamachine import mount, organize, queues
from datamachine import state as front_state

logger = logging.getLogger(__name__)

CONTAINER = "chachkalica-data-watch"
EVERY = 15


def start() -> None:
    dk.docker("rm", "-f", CONTAINER, check=False)
    dk.start_helper(CONTAINER, "data_machine", "watch", options=("--pid", "host", "--restart", "unless-stopped"))


def stop() -> None:
    dk.docker("rm", "-f", CONTAINER, check=False)


def stale(state: dict) -> list[str]:
    """Containers whose data folder is not the mount that is there now."""
    outer = mount.outer_data_dir()
    if not mount.is_current(state, outer):
        return []  # nothing better to offer them yet
    now = mount.mount_entry(outer)
    out = []
    for c in [*dk.siblings(), *dk.label_studios()]:
        for m in c["Mounts"]:
            if m["Destination"] in ("/app/data", "/label-studio/data/local") \
                    and mount.mount_entry(Path(m["Destination"]), str(c["State"]["Pid"])) != now:
                out.append(dk.name_of(c))
    return out


def run() -> None:
    from django.db import close_old_connections

    before: list[str] = []
    organized_at = time.monotonic()
    while True:
        try:
            close_old_connections()
            found = stale(front_state.load())
            # Twice in a row: a container that is just starting is not stale.
            for name in [n for n in found if n in before]:
                logger.warning("restarting %s: it was left on an old mount", name)
                dk.docker("restart", name, check=False, timeout=180)
            before = found
            if time.monotonic() - organized_at > organize.EVERY:
                organized_at = time.monotonic()
                # One front does it for all.
                if organize.active() and queues.home_front() is None and mount.is_current(
                        front_state.load(), mount.outer_data_dir()):
                    organize.run()
        except Exception:  # noqa: BLE001 - keep watching
            logger.exception("data watch")
        time.sleep(EVERY)
