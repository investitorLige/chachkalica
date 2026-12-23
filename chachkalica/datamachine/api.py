"""JSON API behind Settings -> Data machine and the first-run setup page."""

from __future__ import annotations

import functools
import hmac
import json
import time

from django.conf import settings
from django.db import InterfaceError, OperationalError
from django.http import JsonResponse
from django.urls import path
from django.views.decorators.csrf import ensure_csrf_cookie
from django.views.decorators.http import require_GET, require_POST

from datamachine import docker as dk
from datamachine import guard, mount, organize, server, ssh, switch, transfer
from datamachine import state as front_state
from datamachine.management.commands.data_machine import setup_code
from datamachine.ssh import DataMachineError


def _by_code(request) -> bool:
    given = request.headers.get("X-Setup-Code") or ""
    return bool(given) and hmac.compare_digest(given.strip(), setup_code())


def access(request) -> str:
    """"" when allowed, else why not: "code" (nobody can sign in here: ask for the
    setup code), "login" or "forbidden"."""
    if _by_code(request):
        return ""
    try:
        user = request.user
        if user.is_authenticated:
            return "" if user.is_active and user.is_superuser else "forbidden"
        from django.contrib.auth import get_user_model

        # A fresh front has no accounts yet, and one whose mount is gone serves no login page.
        return "login" if get_user_model().objects.exists() and not guard.problem() else "code"
    except (OperationalError, InterfaceError):
        return "code"


def view(fn):
    @functools.wraps(fn)
    def wrapper(request, *args, **kwargs):
        why = access(request)
        if why:
            return JsonResponse({"access": why, "error": {
                "code": "Enter this front's setup code.", "login": "Sign in first.",
                "forbidden": "Only an administrator can change the data machine."}[why]},
                status=401 if why == "login" else 403)
        try:
            return fn(request, *args, **kwargs)
        except DataMachineError as exc:
            return JsonResponse({"error": str(exc)}, status=400)
    return wrapper


def _body(request) -> dict:
    try:
        data = json.loads(request.body or b"{}")
    except ValueError:
        data = {}
    return data if isinstance(data, dict) else {}


def _local() -> dict:
    try:
        return switch.local_summary()
    except (OperationalError, InterfaceError):
        return {"users": None, "datasets": None}


def _progress(status: dict, container: str) -> dict | None:
    if not status:
        return None
    # Its container is gone but it never finished: killed, or the machine restarted.
    if status.get("state") == "running" and not dk.running(container) \
            and not (container == organize.CONTAINER and time.time() - status.get("started_at", 0) < 1800):
        status = {**status, "state": "error", "error": "It was interrupted. Start it again."}
        front_state.write_json(
            {switch.CONTAINER: switch, transfer.CONTAINER: transfer, organize.CONTAINER: organize}[container]
            .status_file(), status)
    return status


def describe() -> dict:
    state = front_state.load()
    moving = _progress(switch.status(), switch.CONTAINER)
    local = _local()
    # The front whose data is moved is "main"; it keeps its name if it attaches again.
    # A new front has to be given a name: nothing in its container says which machine it is on.
    suggested = state["front_id"] or ("" if state["report"].get("status") == server.READY else "main")
    return {
        "config": {k: state[k] for k in ("host", "port", "username", "root_path")},
        "configured": bool(state["host"]),
        "attached": state["attached"],
        "front_id": state["front_id"] or settings.FRONT_ID,
        "suggested_front_id": suggested,
        "public_key": ssh.public_key(),
        "connection": {"status": state["status"], "error": state["error"], "checked_at": state["checked_at"],
                       "report": state["report"], "host_key_saved": bool(state["host_key"])},
        "local": local,
        "mount": {"mounted": mount.is_current(state) if state["host"] else False,
                  "cache": mount.stats() if state["attached"] else None,
                  "cache_max_age_days": 7, "cache_min_free_percent": int(mount.CACHE_MIN_FREE * 100)},
        "organized": state["organized"],
        "organize": _progress(organize.status(), organize.CONTAINER) if state["attached"] else None,
        "copy": _progress(transfer.status(), transfer.CONTAINER),
        "switch": moving,
        "problem": guard.problem() if not (moving and moving["state"] == "running") else "moving",
    }


@require_GET
@ensure_csrf_cookie
@view
def detail(request):
    return JsonResponse(describe())


@require_GET
def brief(request):
    """For the prompt every signed-in user gets: is a data machine attached?"""
    state = front_state.load()
    return JsonResponse({"attached": state["attached"], "configured": bool(state["host"]),
                         "can_attach": bool(request.user.is_authenticated and request.user.is_superuser)})


def _not_busy() -> dict:
    if switch.is_running():
        raise DataMachineError("This front is switching over right now.")
    return front_state.load()


@require_POST
@view
def account(request):
    """The first administrator, on a front that has no accounts at all."""
    from django.contrib.auth import get_user_model
    from django.contrib.auth.password_validation import validate_password
    from django.core.exceptions import ValidationError

    User, body = get_user_model(), _body(request)
    if User.objects.exists():
        raise DataMachineError("This front already has accounts. Sign in with one of them.")
    username, password = str(body.get("username") or "").strip(), str(body.get("password") or "")
    user = User(username=username, is_staff=True, is_superuser=True)
    try:
        validate_password(password, user)
        user.set_password(password)
        user.full_clean()
    except ValidationError as exc:
        raise DataMachineError(" ".join(exc.messages)) from exc
    user.save()
    return JsonResponse(describe())


@require_POST
@view
def save(request):
    state = _not_busy()
    config = ssh.clean_config(_body(request))
    if state["attached"] and any(state[k] != v for k, v in config.items()):
        raise DataMachineError("Detach this front before pointing it at something else.")
    if transfer.status().get("state") == "running" and dk.running(transfer.CONTAINER):
        raise DataMachineError("Stop the copy before changing the connection.")
    if config["host"] != state["host"]:
        state["host_key"] = ""  # another machine: learn its key afresh
    state = front_state.update(**config, host_key=state["host_key"])
    ssh.test(state)
    return JsonResponse(describe())


@require_POST
@view
def test(request):
    ssh.test(_not_busy())
    return JsonResponse(describe())


@require_POST
@view
def forget_key(request):
    if _not_busy()["attached"]:
        raise DataMachineError("Detach this front first.")
    front_state.update(host_key="", status="", error="", report={})
    return JsonResponse(describe())


@require_POST
@view
def prepare(request):
    state = ssh.test(_not_busy())
    if state["status"] != "ok":
        raise DataMachineError(state["error"])
    server.prepare(state)
    server.check_reachable(server.read_connection(state))
    ssh.test(state)
    return JsonResponse(describe())


@require_POST
@view
def copy_start(request):
    state = ssh.test(_not_busy())
    problems = [p for p in switch.blockers(state, "migrate")
                if "job(s)" not in p]  # the copy does not disturb them
    if problems:
        raise DataMachineError(" ".join(problems))
    try:
        limit = max(0, int(_body(request).get("limit_mb") or 0))
    except (TypeError, ValueError):
        raise DataMachineError("Speed limit: enter a number of MB per second.") from None
    dk.start_helper(transfer.CONTAINER, "data_machine", "copy", "--limit-mb", str(limit))
    front_state.write_json(transfer.status_file(), {"state": "running"})
    return JsonResponse(describe())


@require_POST
@view
def copy_stop(request):
    dk.docker("rm", "-f", transfer.CONTAINER, check=False)
    front_state.write_json(transfer.status_file(), {**transfer.status(), "state": "stopped"})
    return JsonResponse(describe())


@require_POST
@view
def switch_start(request):
    body, state = _body(request), _not_busy()
    mode = body.get("mode")
    if mode not in switch.MODES:
        raise DataMachineError("Unknown switch.")
    if transfer.status().get("state") == "running" and dk.running(transfer.CONTAINER):
        raise DataMachineError("The copy is still running. Let it finish or stop it first.")
    args = ["data_machine", "switch", mode]
    if mode != "detach":
        state = ssh.test(state)
        front_id = str(body.get("front_id") or "").strip()
        if not ssh.FRONT_RE.fullmatch(front_id):
            raise DataMachineError("Front name: use lowercase letters, digits and dashes.")
        if mode == "attach":
            server.check_front_name(state, front_id, ssh.public_key())
        args += ["--front-id", front_id]
    problems = switch.blockers(state, mode)
    if problems:
        raise DataMachineError(" ".join(problems))
    dk.start_helper(switch.CONTAINER, *args)
    front_state.write_json(switch.status_file(), {"state": "running", "mode": mode, "steps": []})
    return JsonResponse(describe())


@require_POST
@view
def organize_start(request):
    if not _not_busy()["attached"]:
        raise DataMachineError("Attach this front first.")
    dk.start_helper(organize.CONTAINER, "data_machine", "organize")
    front_state.write_json(organize.status_file(), {"state": "running", "started_at": time.time()})
    return JsonResponse(describe())


urlpatterns = [
    path("data-machine", detail),
    path("data-machine/brief", brief),
    path("data-machine/account", account),
    path("data-machine/save", save),
    path("data-machine/test", test),
    path("data-machine/forget-key", forget_key),
    path("data-machine/prepare", prepare),
    path("data-machine/copy", copy_start),
    path("data-machine/copy/stop", copy_stop),
    path("data-machine/switch", switch_start),
    path("data-machine/organize", organize_start),
]
