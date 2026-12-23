"""Copying this front's ``data/`` to the data machine with rsync over SSH.

The first copy runs while everything keeps working and can be stopped and started
again: it only sends what is missing. The switch (:mod:`datamachine.switch`) runs
it once more with everything stopped, so the two ends are the same at that moment.

Over SSH and not through the mount: only rsync on both ends can keep hardlinks
(about a third of ``source/`` is hardlinked).
"""

from __future__ import annotations

import re
import subprocess
import tempfile
import time
from pathlib import Path

from datamachine import ssh
from datamachine import state as front_state
from datamachine.mount import data_dir
from datamachine.server import OWN_FOLDERS
from datamachine.ssh import DataMachineError

CONTAINER = "chachkalica-data-copy"
MODELS = "models/pretrained"
#: "  1,234,567  12%  110.00MB/s    0:01:02 (xfr#5, to-chk=10/100)"
PROGRESS = re.compile(r"([\d,]+)\s+(\d+)%\s+(\S+/s)\s+(\S+)(?:.*?to-chk=(\d+)/(\d+))?")


def status_file() -> Path:
    return front_state.front_dir() / "copy.json"


def status() -> dict:
    return front_state.read_json(status_file())


def command(state: dict, known_hosts: Path, source: str, target: str, *, delete: bool = False,
            dry_run: bool = False, limit_mb: int = 0) -> list[str]:
    import shlex

    cmd = ["rsync", "-aH", "--no-owner", "--no-group", "--no-inc-recursive", "--partial-dir=.rsync-partial",
           "-e", shlex.join(ssh.command(state, known_hosts))]
    # An excluded name is also safe from --delete on the other side.
    for name in (*OWN_FOLDERS, MODELS.split("/")[0] if not source.startswith("/app/models") else "", "lost+found"):
        if name:
            cmd.append(f"--exclude=/{name}")
    if delete:
        cmd.append("--delete-delay")
    if limit_mb:
        cmd.append(f"--bwlimit={int(limit_mb)}M")
    cmd += ["--dry-run", "--itemize-changes"] if dry_run else ["--info=progress2", "--outbuf=L"]
    return [*cmd, f"{source.rstrip('/')}/", f"{ssh.destination(state)}:{state['root_path']}{target}/"]


def parse_progress(text: str) -> dict | None:
    found = PROGRESS.search(text)
    if not found:
        return None
    sent, percent, speed, left, todo, total = found.groups()
    out = {"bytes": int(sent.replace(",", "")), "percent": int(percent), "speed": speed, "left": left}
    if total:
        out.update(files_left=int(todo), files=int(total))
    return out


def _rsync(cmd: list[str], on_progress) -> None:
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
    buffer, last = "", 0.0
    # progress2 rewrites one line with carriage returns.
    while chunk := proc.stdout.read(256):
        buffer = (buffer + chunk)[-600:]
        if time.monotonic() - last > 2:
            parts = re.split(r"[\r\n]", buffer)
            progress = next((p for p in map(parse_progress, reversed(parts[:-1])) if p), None)
            if progress:
                on_progress(progress)
                last = time.monotonic()
    errors = proc.stderr.read()
    if proc.wait() == 24:  # files vanished while copying: normal with everything running
        return
    if proc.returncode:
        raise DataMachineError(f"rsync stopped ({proc.returncode}): "
                               + (errors.strip().splitlines() or ["no message"])[-1])


def copy(state: dict, *, delete: bool = False, limit_mb: int = 0, on_progress=lambda p: None) -> None:
    if not state["host_key"]:
        raise DataMachineError("Test the connection first.")
    taken = [name for name in (*OWN_FOLDERS, "models") if (data_dir() / name).exists()]
    if taken:  # excluded below, so they would be left behind without a word
        raise DataMachineError(f"Rename data/{taken[0]} first: the data machine uses that name itself.")
    ssh.remote(state, f"mkdir -p {state['root_path']}/{MODELS}")
    with tempfile.TemporaryDirectory() as tmp:
        known = Path(tmp) / "known_hosts"
        ssh.write_known_hosts(state, known)
        _rsync(command(state, known, str(data_dir()), "", delete=delete, limit_mb=limit_mb), on_progress)
        # The base weights, so that a new front and its node jobs have them too.
        _rsync(command(state, known, "/app/models", f"/{MODELS}", limit_mb=limit_mb), lambda p: None)


def differences(state: dict) -> list[str]:
    """What still differs between here and there (size or time), a few examples."""
    with tempfile.TemporaryDirectory() as tmp:
        known = Path(tmp) / "known_hosts"
        ssh.write_known_hosts(state, known)
        out = ssh.run(command(state, known, str(data_dir()), "", delete=True, dry_run=True), timeout=6 * 3600)
    # A line starting with "." only says an attribute such as a folder's time differs.
    return [line for line in out.splitlines() if line and not line.startswith(".")]


def run(limit_mb: int = 0) -> None:
    """The background copy: the body of ``manage.py data_machine copy``."""
    started = time.time()

    def report(progress=None, **extra):
        front_state.write_json(status_file(), {
            **status(), **(progress or {}), "updated_at": time.time(), **extra})

    front_state.write_json(status_file(), {"state": "running", "started_at": started, "updated_at": started})
    try:
        copy(front_state.load(), limit_mb=limit_mb, on_progress=report)
    except Exception as exc:  # noqa: BLE001 - shown on the settings page
        report(state="error", error=str(exc))
        raise
    report(state="done", percent=100, finished_at=time.time(), left="0:00:00")
