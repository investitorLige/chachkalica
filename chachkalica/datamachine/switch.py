"""Switching this front between its own data and the data machine.

Three ways, all run by ``manage.py data_machine switch`` in a container of its own
(:func:`datamachine.docker.start_helper`), because they stop and restart the app:

``migrate``  this front's files and database move to an empty data machine
``attach``   this front starts using a data machine that already holds data
``detach``   this front goes back to its own data

Nothing is deleted. Local files are renamed to ``data.local`` and the local
database is left as it was, so ``detach`` brings back exactly what was here.

Progress goes to ``<front>/switch.json``. While it says "running", the app answers
every request with "moving" (:mod:`datamachine.guard`). ``attached`` is written to
the front's state only after files and database have both been checked, and a
failure before that point starts everything again on the local data.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
import time
from datetime import datetime
from pathlib import Path

from django.conf import settings

from datamachine import docker as dk
from datamachine import mount, server, ssh, transfer, watch
from datamachine import state as front_state
from datamachine.ssh import DataMachineError

CONTAINER = "chachkalica-data-switch"
MODES = ("migrate", "attach", "detach")
HOST_APP = Path("/host-app")

#: Addresses other fronts need, when GPU services run on this one: environment
#: variable -> port published on this host.
SHARED_SERVICES = {
    "TRAINING_SERVICE_URL": ("trainer", 8201), "SAM_BACKEND_URL": ("sam-backend", 9090),
    "VLM_BACKEND_URL": ("vlm-backend", 9091), "GENAUG_BACKEND_URL": ("genaug-backend", 9092),
}


def status_file() -> Path:
    return front_state.front_dir() / "switch.json"


def status() -> dict:
    return front_state.read_json(status_file())


def is_running() -> bool:
    return status().get("state") == "running"


class Log:
    def __init__(self, mode: str):
        self.data = {"state": "running", "mode": mode, "steps": [], "started_at": time.time()}
        self.write()

    def write(self):
        self.data["updated_at"] = time.time()
        front_state.write_json(status_file(), self.data)

    def step(self, text: str):
        self.data["steps"].append({"text": text, "at": time.time()})
        self.data.pop("progress", None)
        self.write()
        print(text, flush=True)

    def progress(self, value: dict):
        self.data["progress"] = value
        self.write()

    def finish(self, state: str, **extra):
        self.data.update(state=state, finished_at=time.time(), **extra)
        self.write()


# ── what must be true first ──────────────────────────────────────────────────


def busy(*, attached: bool) -> list[str]:
    """Work in progress that a switch would interrupt. While attached, Redis and the
    database are shared: only what runs on, or waits for, this front counts then."""
    import django_rq
    from rq import Worker

    out = []
    connection = django_rq.get_connection("default")
    here = {c["Config"]["Hostname"] for c in dk.siblings()}
    running = [w for w in Worker.all(connection=connection) if w.hostname in here and w.get_current_job_id()]
    if running:
        out.append(f"{len(running)} background job(s) running")
    for name in ("default", "metrics") if attached else ("default", "metrics", "gpu"):
        queue = django_rq.get_queue(name)
        waiting = len(queue) + queue.deferred_job_registry.count
        if waiting:
            out.append(f"{waiting} job(s) waiting in {name}")
    if not attached:
        from training.models import GpuJob

        live = GpuJob.objects.filter(status__in=GpuJob.LIVE_STATUSES).count()
        if live:
            out.append(f"{live} GPU job(s) running or queued")
    return out


def local_summary() -> dict:
    """Whether this front holds work of its own."""
    from django.contrib.auth import get_user_model
    from fleet.models import Dataset

    return {"users": get_user_model().objects.count(), "datasets": Dataset.objects.count()}


def blockers(state: dict, mode: str) -> list[str]:
    out = []
    if mode == "detach":
        return busy(attached=True) if state["attached"] else ["This front is not attached."]
    if state["attached"]:
        return ["This front is already attached."]
    if state["status"] != "ok":
        return [state["error"] or "Test the connection first."]
    marker = state["report"].get("status")
    if not marker:
        return ["Set up the data machine first."]
    if mode == "migrate":
        if marker != server.EMPTY:
            out.append("This data machine already holds data. Attach to it instead.")
        if state["report"].get("rsync") != "yes":
            out.append("rsync is not installed on the data machine.")
    elif marker != server.READY:
        out.append("This data machine is still empty.")
    out += busy(attached=False)
    return out


# ── pieces ───────────────────────────────────────────────────────────────────


def _stop_app(log: Log) -> list[str]:
    log.step("Stopping workers, GPU services and Label Studio")
    names = [dk.name_of(c) for c in dk.siblings() if dk.service_of(c) not in dk.KEEP]
    names += [dk.name_of(c) for c in dk.label_studios()]
    if names:
        dk.docker("stop", *names, timeout=300)
    return names


def _restart_app(names: list[str], log: Log) -> None:
    log.step("Starting everything again")
    web = [dk.name_of(c) for c in dk.siblings() if dk.service_of(c) == "web"]
    failed = [n for n in [*web, *names] if "rror" in dk.docker("restart", n, check=False, timeout=180)]
    if failed:
        log.data["warning"] = "These containers did not start: " + ", ".join(failed)


def _counts_local() -> dict[str, int]:
    from django.db import connection

    with connection.cursor() as cursor:
        cursor.execute("select tablename from pg_tables where schemaname = 'public' order by 1")
        tables = [row[0] for row in cursor.fetchall()]
        out = {}
        for table in tables:
            cursor.execute(f"select count(*) from {connection.ops.quote_name(table)}")
            out[table] = cursor.fetchone()[0]
    return out


def _counts_remote(state: dict, tables) -> dict[str, int]:
    sql = "\n".join(f"select '{t}', count(*) from \"{t}\";" for t in tables)
    rows = (line.rsplit("|", 1) for line in server.psql(state, sql, timeout=600).splitlines())
    return {name: int(count) for name, count in rows}


def _move_database(state: dict, log: Log) -> None:
    log.step("Copying the database")
    local = next((dk.name_of(c) for c in dk.siblings() if dk.service_of(c) == "postgres"), None)
    if not local:
        raise DataMachineError("This front's own Postgres container was not found.")
    db = settings.DATABASES["default"]
    dump = f"dumps/moved-{datetime.now():%Y%m%d-%H%M%S}.dump"
    with tempfile.TemporaryDirectory() as tmp:
        known = Path(tmp) / "known_hosts"
        ssh.write_known_hosts(state, known)
        source = subprocess.Popen(["docker", "exec", local, "pg_dump", "-U", db["USER"], "-Fc", db["NAME"]],
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        sink = subprocess.run([*ssh.command(state, known), ssh.destination(state), f"umask 077; cat > {server.PRIVATE}/{dump}"],
                              stdin=source.stdout, capture_output=True)
        source.stdout.close()
        error = source.stderr.read().decode()
        if source.wait() or sink.returncode:
            raise DataMachineError(f"The database could not be copied: {error or sink.stderr.decode()}")
    log.step("Restoring the database on the data machine")
    # Only ever reached while the marker says "empty": this clears a failed earlier try.
    server.psql(state, "drop schema public cascade; create schema public;")
    ssh.remote(state, f"cd {server.PRIVATE} && docker compose exec -T postgres pg_restore --no-owner "
                      f"--exit-on-error -U fleet -d fleet < {dump}", timeout=3600)
    log.step("Checking the database")
    here = _counts_local()
    there = _counts_remote(state, here)
    wrong = [f"{t} ({n} here, {there.get(t)} there)" for t, n in here.items() if there.get(t) != n]
    if wrong:
        raise DataMachineError("The copied database differs: " + ", ".join(wrong[:5]))


def _set_data_aside(log: Log) -> None:
    data, aside = HOST_APP / "data", HOST_APP / "data.local"
    if aside.exists():
        raise DataMachineError("data.local already exists from an earlier switch; move it away first.")
    log.step("Setting this front's own files aside as data.local")
    os.rename(data, aside)
    data.mkdir()


def _put_data_back() -> None:
    data, aside = HOST_APP / "data", HOST_APP / "data.local"
    if aside.exists():
        data.rmdir()  # refuses unless empty: never hides files
        os.rename(aside, data)


def _home(front_id: str) -> dict:
    """What other fronts need to reach the services that run on this machine."""
    address = os.environ.get("FRONT_ADDRESS") or _lan_address()
    present = {dk.service_of(c) for c in dk.siblings()}
    env = {name: f"http://{address}:{port}" for name, (service, port) in SHARED_SERVICES.items()
           if service in present}
    return {"front_id": front_id, "address": address, "environment": {**env, "FLEET_LS_HOST": address}}


def _lan_address() -> str:
    """This host's address as the data machine sees it (from the SSH session)."""
    out = ssh.remote(front_state.load(), "echo ${SSH_CONNECTION%% *}").strip()
    if not out:
        raise DataMachineError("This machine's own address could not be found; set FRONT_ADDRESS.")
    return out


def _recreate_label_studios(log: Log) -> None:
    """Label Studio must see the whole data folder through the mount; its projects
    and annotations are in its own volume and stay."""
    from fleet.models import Annotator
    from fleet.services import provisioning

    for annotator in Annotator.objects.filter(kind=Annotator.LABEL_STUDIO, status=Annotator.ACTIVE):
        if dk.inspect(annotator.container_name):
            log.step(f"Recreating Label Studio for {annotator.username}")
            provisioning.recreate_container(annotator)


# ── the three switches ───────────────────────────────────────────────────────


def run(mode: str, front_id: str = "", force: bool = False) -> None:
    """The body of ``manage.py data_machine switch``. ``force`` is for detaching from
    a data machine that will not come back: changes not uploaded yet are lost."""
    force = force and mode == "detach"
    log = Log(mode)
    stopped: list[str] = []
    try:
        state = front_state.load() if mode == "detach" else ssh.test(front_state.load())
        problems = [] if force else blockers(state, mode)
        if problems:
            raise DataMachineError(". ".join(problems))
        if mode == "detach" and not force:
            log.step("Waiting for the last changes to reach the data machine")
            mount.wait_for_uploads()
        stopped = _stop_app(log)
        if mode == "detach":
            if not force:
                mount.wait_for_uploads()
            _detach(log)
        else:
            _attach(state, mode, front_id or settings.FRONT_ID, log)
    except Exception as exc:  # noqa: BLE001 - shown on the settings page
        if stopped:
            _restart_app(stopped, log)
        log.finish("error", error=str(exc))
        raise
    _restart_app(stopped, log)
    log.finish("done")


def _attach(state: dict, mode: str, front_id: str, log: Log) -> None:
    connection = server.read_connection(state)
    server.check_reachable(connection)
    if mode == "migrate":
        log.step("Copying the files that changed since the last copy")
        transfer.copy(state, delete=True, on_progress=log.progress)
        log.step("Comparing the files on both sides")
        left = transfer.differences(state)
        if left:
            raise DataMachineError(f"{len(left)} file(s) still differ, such as {left[0]}")
        _move_database(state, log)
        server.write_home(state, _home(front_id))
        connection = server.read_connection(state)
    server.check_front_name(state, front_id, ssh.public_key())
    server.register_front(state, front_id, ssh.public_key())
    _set_data_aside(log)
    try:
        log.step("Connecting the data folder to the data machine")
        mount.mount(state)
        if mode == "migrate":
            _recreate_label_studios(log)
            server.write_marker(state, status=server.READY)
        front_state.update(attached=True, server=connection, front_id=front_id)
        ssh.test(front_state.load())  # so the page shows the machine as it is now
        watch.start()
    except BaseException:
        front_state.update(attached=False, server=None)
        watch.stop()
        mount.unmount()
        _put_data_back()
        raise


def _detach(log: Log) -> None:
    log.step("Disconnecting from the data machine")
    watch.stop()
    mount.unmount()
    _put_data_back()
    front_state.update(attached=False, server=None)
