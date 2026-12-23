"""Keeps the app from working on the wrong data, or on none.

* While a switch runs, every page but the settings is closed: opening an eval can
  save computed results beside it, and files must hold still while they are compared.
* While this front is attached but its mount is missing, requests get a plain
  "not connected" answer and background jobs wait instead of running.
* If the data machine's database cannot be reached, the same page is shown
  instead of an error.

The settings API stays reachable in all three cases.
"""

from __future__ import annotations

import logging
import time

from django.conf import settings
from django.db import InterfaceError, OperationalError
from django.http import HttpResponse, JsonResponse

from datamachine import mount, switch
from datamachine import state as front_state

logger = logging.getLogger(__name__)

API = "/api/data-machine"
#: Always answered: the settings page, what it loads, and its API.
OPEN = (API, "/app/setup", "/static/", "/health")
_TTL = 2.0
_cache: dict[str, tuple[float, str]] = {}


def problem() -> str:
    """Why this front cannot work on its data right now, or ""."""
    now = time.monotonic()
    at, text = _cache.get("problem", (-_TTL, ""))
    if now - at < _TTL:
        return text
    if switch.is_running():
        text = "moving"
    elif settings.DATA_MACHINE_ATTACHED and not mount.is_current(front_state.load()):
        text = "unmounted"
    else:
        text = ""
    _cache["problem"] = (now, text)
    return text


MESSAGES = {
    "moving": "This front is switching its data over. It opens again when that is done.",
    "unmounted": "This front is not connected to its data machine right now.",
    "database": "The data machine's database does not answer.",
}


def _answer(request, why: str):
    text = MESSAGES[why]
    if request.path.startswith("/api/") or request.path == "/hook":
        return JsonResponse({"error": text, "data_machine": why}, status=503)
    return HttpResponse(
        f"<!doctype html><meta charset=utf-8><title>Chachkalica</title>"
        f"<body style='font:16px sans-serif;max-width:36em;margin:15vh auto;padding:0 1em'>"
        f"<h1 style='font-size:22px'>{text}</h1><p><a href='/app/setup'>Open the data machine page</a></p>",
        status=503)


class DataMachineMiddleware:
    """First in MIDDLEWARE, so it also catches the session lookup failing."""

    def __init__(self, get_response):
        self.get_response = get_response

    def __call__(self, request):
        if request.path.startswith(OPEN):
            return self.get_response(request)
        why = problem()
        if why:
            return _answer(request, why)
        return self.get_response(request)


class DatabaseDownMiddleware:
    """Turns "the database is unreachable" into the page that can fix it. Placed
    last, next to the views: Django converts exceptions between middlewares."""

    def __init__(self, get_response):
        self.get_response = get_response

    def __call__(self, request):
        return self.get_response(request)

    def process_exception(self, request, exc):
        if settings.DATA_MACHINE_ATTACHED and isinstance(exc, (OperationalError, InterfaceError)) \
                and not database_answers():
            return _answer(request, "database")
        return None


def database_answers() -> bool:
    import psycopg

    db = settings.DATABASES["default"]
    try:
        psycopg.connect(host=db["HOST"], port=db["PORT"], dbname=db["NAME"], user=db["USER"],
                        password=db["PASSWORD"], connect_timeout=3).close()
        return True
    except psycopg.OperationalError:
        return False


def wait_until_ready(*, timeout: float = 600) -> None:
    """For background jobs: right after a reboot the mount may be seconds behind."""
    deadline = time.monotonic() + timeout
    while (why := problem()):
        if time.monotonic() > deadline:
            raise RuntimeError(MESSAGES[why])
        logger.warning("waiting before starting a job: %s", MESSAGES[why])
        time.sleep(5)
