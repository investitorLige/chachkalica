"""What this front knows about its data machine: one JSON file on the front.

Not in the database, because the database is one of the things on the data
machine. ``fleetsite/settings.py`` reads this before Django is set up, so it must
not import Django. The file holds the database password: mode 0600.

``server`` is the data machine's own ``connection.json``, copied when the
front attaches; see :mod:`datamachine.server`.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

DEFAULTS = {
    "host": "", "port": 22, "username": "chachkalica", "root_path": "/data/chachkalica",
    "host_key": "",
    # Set only once files and database have both been switched over.
    "attached": False,
    # The files there are kept in project folders (datamachine/organize.py).
    "organized": False,
    "front_id": "",
    "server": None,
    # The last connection test.
    "status": "", "error": "", "report": {}, "checked_at": None,
}


def front_dir() -> Path:
    return Path(os.getenv("FRONT_DIR") or Path(__file__).resolve().parent.parent / "front")


def path() -> Path:
    return front_dir() / "data-machine.json"


def load() -> dict:
    return {**DEFAULTS, **read_json(path())}


def save(state: dict) -> dict:
    write_json(path(), {k: state[k] for k in DEFAULTS if k in state})
    return state


def update(**changes) -> dict:
    return save({**load(), **changes})


def read_json(file: Path) -> dict:
    try:
        data = json.loads(file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def write_json(file: Path, data: dict) -> None:
    file.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=file.parent, suffix=".tmp")  # 0600 from the start
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2)
        os.replace(tmp, file)
    except BaseException:
        os.unlink(tmp)
        raise


def apply_to_environment(state: dict) -> None:
    """Point this process at the data machine (called by settings, when attached)."""
    server = state["server"]
    pg, redis = server["postgres"], server["redis"]
    os.environ.update({
        "POSTGRES_HOST": pg["host"], "POSTGRES_PORT": str(pg["port"]), "POSTGRES_DB": pg["db"],
        "POSTGRES_USER": pg["user"], "POSTGRES_PASSWORD": pg["password"],
        "REDIS_URL": f"redis://:{redis['password']}@{redis['host']}:{redis['port']}/0",
    })
    if state.get("front_id"):
        os.environ["FRONT_ID"] = state["front_id"]
    # GPU services and Label Studio run on one front's machine (the "home" front).
    # That front keeps its own addresses; every other one uses these.
    home = server.get("home") or {}
    if home.get("front_id") and home["front_id"] != state.get("front_id"):
        os.environ.update(home.get("environment") or {})
