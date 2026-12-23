"""The data machine's root folder, mounted as this front's ``data/`` with a disk cache.

One privileged helper container runs ``rclone mount`` on the host's ``data/``
folder, through a bind shared with the host (``rshared``). Every other container
binds ``data/`` as ``rslave``, so the mount appears in all of them at once, also
when the helper comes back after a reboot.

**Cache.** rclone keeps what was read in ``<front>/cache``: files unused for 7 days
are removed, and it always leaves 15% of the disk free. Writes land in the cache
first and are uploaded a few seconds later; unfinished uploads survive a restart.

A container started while the mount is up is bound to that very mount, and would not
see a later one. :mod:`datamachine.watch` restarts such containers when the helper
had to start again.

**Never the wrong data.** ``data/`` under the mount is empty (local data is moved
aside to ``data.local`` first), so a missing mount shows as missing, not as old.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import socket
import time
from http.client import HTTPConnection
from pathlib import Path

from django.conf import settings

from datamachine import ssh
from datamachine import state as front_state
from datamachine.docker import docker
from datamachine.ssh import DataMachineError

HELPER = "chachkalica-data-mount"
IMAGE = "rclone/rclone:1.71"
CACHE_MAX_AGE = "168h"
CACHE_MIN_FREE = 0.15


def data_dir() -> Path:
    return Path(settings.BASE_DIR) / "data"


def outer_data_dir() -> Path:
    """``data/`` seen through the folder around it, in containers that have that
    (docker.start_helper): always what is mounted there now."""
    outer = Path("/host-app/data")
    return outer if outer.parent.is_dir() else data_dir()


def source_of(state: dict) -> str:
    return f"{ssh.destination(state)}:{state['root_path']}"


def mount_entry(target: Path, pid: str = "self") -> tuple[str, str] | None:
    """``(device, source)`` of our mount on ``target``, or None. Reads the kernel's
    list and never the folder itself: touching a dead network mount can hang."""
    found = None
    try:
        lines = Path(f"/proc/{pid}/mountinfo").read_text().splitlines()
    except OSError:
        return None
    for line in lines:
        left, _, right = line.partition(" - ")
        kind, source = right.split()[:2]
        fields = left.split()
        if fields[4] == str(target):  # the last one is on top
            found = (fields[2], source) if kind == "fuse.rclone" else None
    return found


def mounted_source(target: Path | None = None) -> str | None:
    entry = mount_entry(target or data_dir())
    return entry[1] if entry else None


def is_current(state: dict, target: Path | None = None) -> bool:
    return mounted_source(target) == source_of(state) and helper_answers()


def helper_answers() -> bool:
    """A mount whose rclone died is still in the kernel's list."""
    conn = _UnixConnection("rclone")
    try:
        conn.connect()
        return True
    except OSError:
        return False
    finally:
        conn.close()


def helper_command(state: dict) -> list[str]:
    _, kind, key = state["host_key"].split()[:3]
    label = state["host"] if state["port"] == 22 else f"[{state['host']}]:{state['port']}"
    free = int(shutil.disk_usage(front_state.front_dir()).total * CACHE_MIN_FREE)
    rclone = [
        "rclone", "mount", f":sftp:{state['root_path']}", "/host/data",
        "--config", "/dev/null", "--devname", source_of(state),
        "--sftp-host", state["host"], "--sftp-port", str(state["port"]),
        "--sftp-user", state["username"], "--sftp-key-file", "/front/ssh/id_ed25519",
        "--sftp-known-hosts-file", "/tmp/known_hosts", "--sftp-host-key-algorithms", kind,
        "--sftp-idle-timeout", "0", "--allow-other", "--allow-non-empty",
        "--cache-dir", "/front/cache", "--vfs-cache-mode", "full",
        "--vfs-cache-max-age", CACHE_MAX_AGE, "--vfs-cache-min-free-space", str(free),
        # How soon a front notices what another front changed.
        "--dir-cache-time", "60s",
        "--rc", "--rc-no-auth", "--rc-addr", "unix:///front/rclone.sock",
    ]
    script = (
        # A helper that was killed leaves a dead mount behind.
        "umount -l /host/data 2>/dev/null; rm -f /front/rclone.sock; "
        'printf "%s\\n" "$KNOWN_HOSTS" > /tmp/known_hosts; exec ' + shlex.join(rclone))
    host_app = os.path.dirname(settings.FLEET_HOST_DATA_DIR)
    return [
        "run", "-d", "--name", HELPER, "--restart", "unless-stopped", "--privileged",
        "--network", "host", "--stop-timeout", "60", "-e", f"KNOWN_HOSTS={label} {kind} {key}",
        "--mount", f"type=bind,source={host_app},target=/host,bind-propagation=rshared",
        "--mount", f"type=bind,source={settings.FRONT_HOST_DIR},target=/front",
        "--entrypoint", "sh", IMAGE, "-c", script,
    ]


def mount(state: dict, *, wait: float = 60) -> None:
    if not (settings.FRONT_HOST_DIR and settings.FLEET_HOST_DATA_DIR):
        raise DataMachineError("FRONT_HOST_DIR and FLEET_HOST_DATA_DIR are not set, so docker cannot be told "
                               "where to mount. Start the app with the root docker-compose.yml.")
    docker("rm", "-f", HELPER, check=False)
    docker(*helper_command(state), timeout=600)  # may download rclone
    deadline = time.monotonic() + wait
    while time.monotonic() < deadline:
        if is_current(state, outer_data_dir()):
            return
        time.sleep(0.5)
    said = docker("logs", "--tail", "3", HELPER, check=False).strip()
    docker("rm", "-f", HELPER, check=False)
    raise DataMachineError(f"The mount did not come up: {said or 'the helper said nothing.'}")


class _UnixConnection(HTTPConnection):
    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(3)
        self.sock.connect(str(front_state.front_dir() / "rclone.sock"))


def stats() -> dict | None:
    """Cache size and uploads still to finish, from rclone itself."""
    conn = _UnixConnection("rclone")
    try:
        conn.request("POST", "/vfs/stats")
        body = json.loads(conn.getresponse().read())
        cache = body["diskCache"]
        return {"files": cache["files"], "bytes": cache["bytesUsed"],
                "uploads": cache["uploadsInProgress"] + cache["uploadsQueued"],
                "failed": cache["erroredFiles"], "full": cache["outOfSpace"]}
    except (OSError, ValueError, KeyError):
        return None
    finally:
        conn.close()


def wait_for_uploads(*, timeout: float = 1800) -> None:
    """Return once everything written here has reached the data machine."""
    deadline = time.monotonic() + timeout
    while True:
        now = stats()
        if now is None:
            raise DataMachineError("The mount does not answer, so it is not known whether every change was "
                                   "uploaded. Bring the data machine back first.")
        if not now["uploads"]:
            return
        if time.monotonic() > deadline:
            raise DataMachineError(f"{now['uploads']} file(s) are still being uploaded.")
        time.sleep(2)


def unmount(*, wait: float = 30) -> None:
    docker("stop", HELPER, check=False, timeout=90)
    docker("rm", "-f", HELPER, check=False)
    deadline = time.monotonic() + wait
    while mounted_source(outer_data_dir()) is not None:
        if time.monotonic() > deadline:
            raise DataMachineError("The data folder is still in use, so it could not be unmounted.")
        time.sleep(0.5)
