"""SSH to the data machine: this front's key, validation, and running commands."""

from __future__ import annotations

import re
import shlex
import subprocess
import tempfile
from pathlib import Path

from django.conf import settings
from django.utils import timezone

from datamachine import state as front_state

#: Saved host keys carry this name, so a new IP does not look like a new machine.
HOST_ALIAS = "chachkalica-data-machine"
CONNECT_TIMEOUT = 8

# Nothing that ssh, rclone, rsync or a shell could take for an option or a command.
HOST_RE = re.compile(r"[A-Za-z0-9]([A-Za-z0-9.\-]*[A-Za-z0-9])?")
USER_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_.\-]*")
PATH_RE = re.compile(r"/[A-Za-z0-9_.\-/]+")
FRONT_RE = re.compile(r"[a-z0-9]([a-z0-9\-]{0,30}[a-z0-9])?")


#: Always a folder of our own: the disk may hold other people's files next to it, and
#: the switch removes what does not belong from the folder it copies to.
FOLDER = "chachkalica"


class DataMachineError(Exception):
    """Something to show the operator as it is."""


def clean_config(body: dict) -> dict:
    """The four connection settings, validated. Raises with the first problem."""
    host = str(body.get("host") or "").strip()
    username = str(body.get("username") or "").strip()
    root = str(body.get("root_path") or "").strip()
    root = root.rstrip("/") or root
    if root != "/" and root.rsplit("/", 1)[-1] != FOLDER:
        root = f"{root}/{FOLDER}"
    if not HOST_RE.fullmatch(host):
        raise DataMachineError("Address: enter an IP or host name only, without ssh:// or a user.")
    try:
        port = int(body.get("port") or 22)
    except (TypeError, ValueError):
        port = 0
    if not 1 <= port <= 65535:
        raise DataMachineError("SSH port: enter a number from 1 to 65535.")
    if not USER_RE.fullmatch(username):
        raise DataMachineError("SSH user: not a valid user name.")
    if not PATH_RE.fullmatch(root) or ".." in root.split("/") or "//" in root:
        raise DataMachineError("Data folder: enter a full path below /, using letters, digits, dots, "
                               "dashes and underscores.")
    return {"host": host, "port": port, "username": username, "root_path": root}


def key_path() -> Path:
    return front_state.front_dir() / "ssh" / "id_ed25519"


def public_key() -> str:
    """This front's public key, made on first use. The private half never leaves it."""
    key = key_path()
    if not key.exists():
        key.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C",
             f"chachkalica-front-{settings.FRONT_ID}", "-f", str(key)])
    return key.with_name(key.name + ".pub").read_text().strip()


def run(cmd: list[str], *, timeout: float = 30, stdin: str | None = None) -> str:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                              input=stdin if stdin is not None else "")
    except FileNotFoundError as exc:
        raise DataMachineError(f"{cmd[0]} is not installed in this image; rebuild it.") from exc
    except subprocess.TimeoutExpired as exc:
        raise DataMachineError(f"{cmd[0]} gave no answer in {timeout:.0f} s.") from exc
    if proc.returncode:
        raise DataMachineError(proc.stderr.strip() or proc.stdout.strip()
                               or f"{cmd[0]} failed ({proc.returncode})")
    return proc.stdout


def write_known_hosts(state: dict, file: Path) -> None:
    file.write_text(state["host_key"] + "\n" if state["host_key"] else "")


def command(state: dict, known_hosts: Path) -> list[str]:
    """The ssh command without its destination (rsync takes it as ``-e``)."""
    out = ["ssh", "-T", "-p", str(state["port"])]
    for option in (
        "BatchMode=yes", "IdentitiesOnly=yes", f"IdentityFile={key_path()}",
        f"ConnectTimeout={CONNECT_TIMEOUT}", "ServerAliveInterval=15", "ServerAliveCountMax=4",
        f"UserKnownHostsFile={known_hosts}", "GlobalKnownHostsFile=/dev/null",
        f"HostKeyAlias={HOST_ALIAS}", "HashKnownHosts=no",
        # The first connection saves the machine's key; every later one must match it.
        f"StrictHostKeyChecking={'yes' if state['host_key'] else 'accept-new'}",
    ):
        out += ["-o", option]
    return out


def destination(state: dict) -> str:
    return f"{state['username']}@{state['host']}"


def _explain(error: str, state: dict) -> str:
    user, host = state["username"], state["host"]
    if "Permission denied (" in error:
        return (f"{host} refused this front's key for user {user}. Add the key shown on this page to "
                f"~{user}/.ssh/authorized_keys there.")
    if "HOST IDENTIFICATION HAS CHANGED" in error or "Host key verification failed" in error:
        return (f"{host} is not the machine saved here before: its host key changed. If it was "
                f"reinstalled on purpose, forget the saved key and test again.")
    return error.splitlines()[-1] if error else "No answer."


def remote(state: dict, script: str, *, stdin: str | None = None, timeout: float = 30) -> str:
    """Run a shell ``script`` there. Saves the machine's host key the first time."""
    public_key()
    with tempfile.TemporaryDirectory() as tmp:
        known = Path(tmp) / "known_hosts"
        write_known_hosts(state, known)
        try:
            out = run([*command(state, known), destination(state), script], timeout=timeout, stdin=stdin)
        except DataMachineError as exc:
            raise DataMachineError(_explain(str(exc), state)) from exc
        if not state["host_key"]:
            state["host_key"] = known.read_text().strip()
            front_state.update(host_key=state["host_key"])
    return out


def test(state: dict) -> dict:
    """Log in, look at the root folder and what is set up there; save the outcome."""
    from datamachine import server

    report: dict = {}
    try:
        if not state["host"]:
            raise DataMachineError("Enter the data machine's address first.")
        root = shlex.quote(state["root_path"])
        out = remote(state, (
            f"echo system=$(uname -sr); command -v rsync >/dev/null && echo rsync=yes; "
            f"docker compose version >/dev/null 2>&1 && docker ps >/dev/null 2>&1 && echo docker=yes; "
            # Only the last folder: a missing parent is a typo or a disk that is not mounted.
            f"if [ ! -d {root} ] && mkdir {root} 2>/dev/null; then echo created=yes; fi; "
            f"[ -d {shlex.quote(state['root_path'].rsplit('/', 1)[0] or '/')} ] && echo parent=yes; "
            f"if [ -d {root} ]; then echo folder=yes; [ -w {root} ] && echo writable=yes; "
            f"df -PB1 {root} | awk 'NR==2 {{print \"size=\" $2; print \"free=\" $4}}'; "
            f"[ -e {root}/{server.MARKER} ] && echo prepared=yes; fi; true"))
        report = dict(line.split("=", 1) for line in out.splitlines() if "=" in line)
        if report.get("folder") != "yes":
            path, user = state["root_path"], state["username"]
            if report.get("parent") != "yes":
                raise DataMachineError(f"Connected, but {path.rsplit('/', 1)[0]} does not exist there.")
            raise DataMachineError(f"Connected, but user {user} may not create {path}. Run this there once, then "
                                   f"test again: sudo install -d -o {user} -g {user} {path}")
        if report.get("writable") != "yes":
            raise DataMachineError(f"Connected, but user {state['username']} cannot write to "
                                   f"{state['root_path']}.")
        if report.get("prepared") == "yes":
            report["status"] = server.read_marker(state).get("status", "")
        status, error = "ok", ""
    except DataMachineError as exc:
        status, error = "error", str(exc)
    state.update(status=status, error=error, report=report,
                 checked_at=timezone.now().isoformat(timespec="seconds"))
    return front_state.update(**{k: state[k] for k in ("status", "error", "report", "checked_at", "host_key")})
