"""Docker on this front's host, through the socket the app already has."""

from __future__ import annotations

import json
import os

from django.conf import settings

from datamachine.ssh import DataMachineError, run

#: Services that stay up while the others are stopped, or that hold no data.
KEEP = {"web", "postgres", "redis", "yt-pot-server"}


def docker(*args: str, check: bool = True, timeout: float = 60) -> str:
    try:
        return run(["docker", *args], timeout=timeout)
    except DataMachineError as exc:
        if check:
            raise
        return str(exc)


def inspect(name: str) -> dict | None:
    out = docker("inspect", name, check=False)
    try:
        return json.loads(out)[0]
    except (ValueError, IndexError):
        return None


def me() -> dict:
    """The container this process runs in."""
    found = inspect(os.uname().nodename)
    if not found:
        raise DataMachineError("This has to run inside the app's own container.")
    return found


#: Set on containers started by :func:`start_helper`. Not compose's own label, which
#: would make ``docker compose up --remove-orphans`` remove them.
PROJECT_LABEL = "chachkalica.project"


def project() -> str:
    labels = me()["Config"]["Labels"]
    name = labels.get("com.docker.compose.project") or labels.get(PROJECT_LABEL)
    if not name:  # an empty filter could match containers that are not ours
        raise DataMachineError("This app was not started with docker compose.")
    return name


def siblings() -> list[dict]:
    """Every running container of this compose project, as docker describes it."""
    ids = docker("ps", "-q", "--filter", f"label=com.docker.compose.project={project()}",
                 "--filter", "label=com.docker.compose.oneoff=False").split()
    return json.loads(docker("inspect", *ids)) if ids else []


def service_of(container: dict) -> str:
    return container["Config"]["Labels"].get("com.docker.compose.service", "")


def name_of(container: dict) -> str:
    return container["Name"].lstrip("/")


def label_studios() -> list[dict]:
    """The running Label Studio containers that use this front's data folder. Found by
    their mounts: names would match another stack's, and the database may be down."""
    ids = docker("ps", "-q", "--filter", "name=label-studio").split()
    ours = settings.FLEET_HOST_DATA_DIR.rstrip("/")
    return [c for c in (json.loads(docker("inspect", *ids)) if ids else [])
            if ours and any(m["Destination"].startswith("/label-studio/data/local")
                            and (m["Source"] + "/").startswith(ours + "/") for m in c["Mounts"])]


def start_helper(name: str, *command: str, options: tuple[str, ...] = ()) -> None:
    """Run a management command in its own container: it outlives this one, which
    the switch restarts. Same image, network, environment and folders as web."""
    container = me()
    old = inspect(name)
    if old and old["State"]["Running"]:
        raise DataMachineError("It is already running.")
    docker("rm", "-f", name, check=False)
    args = ["run", "-d", "--name", name, "--label", f"{PROJECT_LABEL}={project()}", *options]
    for network in list(container["NetworkSettings"]["Networks"])[:1]:
        args += ["--network", network]
    for host in container["HostConfig"].get("ExtraHosts") or []:
        args += ["--add-host", host]
    for value in container["Config"]["Env"]:
        args += ["-e", value]
    host_app = None
    for m in container["Mounts"]:
        if m["Type"] != "bind" or m["Destination"] == "/host-app":
            continue
        option = "" if m["RW"] else ":ro"
        if m.get("Propagation") in ("rslave", "rshared"):
            option += ("," if option else ":") + m["Propagation"]
        args += ["-v", f"{m['Source']}:{m['Destination']}{option}"]
        if m["Destination"] == "/app/data":
            host_app = os.path.dirname(m["Source"])
    host_app = host_app or next((m["Source"] for m in container["Mounts"]
                                 if m["Destination"] == "/host-app"), None)
    if host_app:
        # The folder around data/: to rename data/, and to see what is mounted on it
        # now. A bind of data/ itself stays with whatever was there at the start.
        args += ["-v", f"{host_app}:/host-app:rslave"]
    docker(*args, container["Image"], "python", "manage.py", *command)


def running(name: str) -> bool:
    found = inspect(name)
    return bool(found and found["State"]["Running"])
