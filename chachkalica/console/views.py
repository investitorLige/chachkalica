"""Serves the built React app for every ``/app/...`` path (client-side routing)."""

from pathlib import Path

from django.conf import settings
from django.contrib.admin.views.decorators import staff_member_required
from django.contrib.auth import get_user_model
from django.http import HttpResponse
from django.shortcuts import redirect

INDEX = Path(__file__).resolve().parent / "static" / "console" / "app" / "index.html"


def app(request, path=""):
    """The console. ``/app/setup`` opens without signing in, since a front with no
    data machine may have no accounts to sign in with; its API asks for the code."""
    if path.strip("/") == "setup":
        return _index(request)
    if not request.user.is_authenticated and _is_fresh():
        return redirect("/app/setup")
    return _signed_in(request)


def _is_fresh() -> bool:
    return not settings.DATA_MACHINE_ATTACHED and not get_user_model().objects.exists()


def _index(request):
    if not INDEX.is_file():
        return HttpResponse(
            "The console has not been built. Run `npm run build` in chachkalica/frontend.",
            status=503, content_type="text/plain",
        )
    # Read per request in DEBUG so a rebuild shows up without a restart.
    if settings.DEBUG or not hasattr(app, "_html"):
        app._html = INDEX.read_text()
    response = HttpResponse(app._html)
    response["Cache-Control"] = "no-cache"
    return response


_signed_in = staff_member_required(login_url="/admin/login/")(_index)
