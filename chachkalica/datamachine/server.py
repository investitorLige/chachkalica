"""Setting up the data machine itself: folders, Postgres, Redis, connection details.

Everything lives in the root folder, so another front that can log in over SSH
finds all it needs there:

    <root>/chachkalica-root.json      marks the folder; "empty" until data moved in

and what is secret in the SSH user's home folder, because the data disk may be shared
over the network with machines that have no business with it:

    ~/.chachkalica-server/            compose file, passwords, connection.json (0700)
    ~/.chachkalica-server/dumps/      database dumps

Postgres and Redis keep their files in docker volumes on the machine's own disk.
"""

from __future__ import annotations

import json
import secrets
import shlex
import socket
from pathlib import Path

from django.utils import timezone

from datamachine import ssh
from datamachine.ssh import DataMachineError

MARKER = "chachkalica-root.json"
#: Relative to the home folder, which is where every ssh command starts.
PRIVATE = ".chachkalica-server"
EMPTY, READY = "empty", "ready"
COMPOSE = Path(__file__).resolve().parent / "files" / "docker-compose.yml"
#: Folders at the root that belong to the machine, not to the data being copied in.
OWN_FOLDERS = ("backups", "incoming", "archive", "projects", "shared", "unsorted", "index.json",
               "layout.json", "layout.lock", MARKER)


def _root(state: dict) -> str:
    return shlex.quote(state["root_path"])


def _path(state: dict, name: str) -> str:
    return name if name.startswith(PRIVATE) else f"{_root(state)}/{shlex.quote(name)}"


def write_remote(state: dict, name: str, text: str) -> None:
    """Write a small file, readable by the SSH user only. ``name`` is below the root,
    or in PRIVATE. The text goes through stdin: an argument would show in the
    machine's process list."""
    target = _path(state, name)
    ssh.remote(state, f"umask 077 && cat > {target}.tmp && mv {target}.tmp {target}", stdin=text)


def _read_json(state: dict, name: str) -> dict:
    out = ssh.remote(state, f"cat {_path(state, name)} 2>/dev/null || true")
    try:
        data = json.loads(out)
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def read_marker(state: dict) -> dict:
    return _read_json(state, MARKER)


def write_marker(state: dict, **changes) -> None:
    write_remote(state, MARKER, json.dumps({**read_marker(state), **changes}, indent=2) + "\n")


def read_connection(state: dict) -> dict:
    data = _read_json(state, f"{PRIVATE}/connection.json")
    if not data.get("postgres") or not data.get("redis"):
        raise DataMachineError("This data machine is not set up yet.")
    return data


def write_home(state: dict, home: dict) -> None:
    """Record which front's machine runs the GPU services and Label Studio."""
    write_remote(state, f"{PRIVATE}/connection.json",
                 json.dumps({**read_connection(state), "home": home}, indent=2) + "\n")


def check_front_name(state: dict, front_id: str, public_key: str) -> None:
    """Two fronts with one name would take each other's background jobs."""
    other = _read_json(state, f"{PRIVATE}/fronts.json").get(front_id)
    if other and other.get("key") != public_key:
        raise DataMachineError(f"Another front is already called {front_id}. Choose a different name.")


def register_front(state: dict, front_id: str, public_key: str) -> None:
    fronts = _read_json(state, f"{PRIVATE}/fronts.json")
    fronts[front_id] = {"key": public_key, "attached_at": timezone.now().isoformat(timespec="seconds")}
    write_remote(state, f"{PRIVATE}/fronts.json", json.dumps(fronts, indent=2) + "\n")


def prepare(state: dict) -> None:
    """Create the folders and start Postgres and Redis. Safe to run again: passwords
    that exist are kept, and data is never touched."""
    root = _root(state)
    if state["report"].get("docker") != "yes":
        raise DataMachineError(f"User {state['username']} cannot run docker there. Run this there once, then "
                               f"test again: sudo usermod -aG docker {state['username']}")
    if not read_marker(state):
        others = [n for n in ssh.remote(state, f"ls -A {root}").split("\n") if n and n not in OWN_FOLDERS]
        if others:
            raise DataMachineError(f"{state['root_path']} already holds other files, such as {others[0]}. Choose "
                                   f"another data folder: the switch removes everything there that is not ours.")
    try:
        address = socket.gethostbyname(state["host"])
    except OSError as exc:
        raise DataMachineError(f"The address {state['host']} could not be looked up.") from exc
    ssh.remote(state, f"umask 022 && mkdir -p {root}/incoming {root}/archive && "
                      f"umask 077 && mkdir -p {PRIVATE}/dumps")
    passwords = _read_json(state, f"{PRIVATE}/connection.json")
    pg = (passwords.get("postgres") or {}).get("password") or secrets.token_hex(24)
    redis = (passwords.get("redis") or {}).get("password") or secrets.token_hex(24)
    # connection.json before the containers: Postgres only reads its password when
    # its volume is new, so a password that was used must never be lost.
    write_remote(state, f"{PRIVATE}/connection.json", json.dumps({
        **passwords,
        "postgres": {"host": address, "port": 5432, "db": "fleet", "user": "fleet", "password": pg},
        "redis": {"host": address, "port": 6379, "password": redis},
    }, indent=2) + "\n")
    write_remote(state, f"{PRIVATE}/.env",
                 f"LAN_IP={address}\nPOSTGRES_PASSWORD={pg}\nREDIS_PASSWORD={redis}\n")
    write_remote(state, f"{PRIVATE}/docker-compose.yml", COMPOSE.read_text())
    # Downloads the two images the first time.
    ssh.remote(state, f"cd {PRIVATE} && docker compose up -d --wait 2>&1 | tail -n 5; "
                      f"docker compose ps --status running -q postgres redis | wc -l | grep -qx 2 || "
                      f"{{ docker compose logs --tail 5 >&2; exit 1; }}", timeout=900)
    if not read_marker(state):
        write_marker(state, schema=1, id=secrets.token_hex(8), status=EMPTY,
                     created_at=timezone.now().isoformat(timespec="seconds"))


def psql(state: dict, script: str, *, timeout: float = 60) -> str:
    """Run SQL in the data machine's Postgres, as the fleet user."""
    return ssh.remote(state, f"cd {PRIVATE} && docker compose exec -T postgres "
                             f"psql -v ON_ERROR_STOP=1 -U fleet -d fleet -At", stdin=script, timeout=timeout)


def check_reachable(server: dict) -> None:
    """Postgres and Redis must answer from this front, not only over SSH."""
    import psycopg
    import redis

    pg, rd = server["postgres"], server["redis"]
    try:
        psycopg.connect(host=pg["host"], port=pg["port"], dbname=pg["db"], user=pg["user"],
                        password=pg["password"], connect_timeout=5).close()
    except psycopg.OperationalError as exc:
        raise DataMachineError(f"Postgres at {pg['host']}:{pg['port']} does not answer from this front "
                               f"({str(exc).strip().splitlines()[-1]}). Check the firewall.") from exc
    try:
        redis.Redis(host=rd["host"], port=rd["port"], password=rd["password"],
                    socket_connect_timeout=5, socket_timeout=5).ping()
    except redis.RedisError as exc:
        raise DataMachineError(f"Redis at {rd['host']}:{rd['port']} does not answer from this front "
                               f"({exc}). Check the firewall.") from exc
